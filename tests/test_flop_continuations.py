"""Accuracy contracts for live heads-up flops, independent of the GTO benchmark."""

from collections import Counter
from itertools import combinations
import random

import eval7
import numpy as np
import pytest

from poker_coach.calculation import Calculation
from poker_coach.solver import RustCFR, Spot
from poker_coach.solver.public_chance import river_cycles
from poker_coach.solver.rust_cfr import solver_rs, _FlopPlan

native = pytest.mark.skipif(
    getattr(solver_rs, "SOLVER_REVISION", 0) < 15, reason="requires solver_rs 15"
)


def cards(text):
    return [eval7.Card(x) for x in text.split()]


BOARD = cards("Jh Ts 7h")
LEFT = [tuple(cards(h)) for h in ("Ah Kh", "7c 7d", "9c Qd", "As Ks")]
RIGHT = [tuple(cards(h)) for h in ("Kh Ah", "8h 9h", "Ks 7d")]
WEIGHTS = [[0.35, 0.6, 0.4, 1.0], [1.0, 0.2, 0.6]]


@pytest.mark.parametrize("count", [1, 2, 3, 5, 7, 24, 25, 48])
def test_cycles_balance_both_streets_and_avoid_reverse_pairs(count):
    deck = list(range(49))
    turns, rivers = river_cycles(deck, count, random.Random(12))
    assert sorted(turns) == deck
    pairs = [(t, r) for t, row in zip(turns, rivers) for r in row]
    assert len(set(pairs)) == 49 * count
    assert all(t != r for t, r in pairs)
    assert Counter(r for _, r in pairs) == dict.fromkeys(deck, count)
    assert len({frozenset(pair) for pair in pairs}) == 49 * min(count, 24)


def brute_equity(hand, opponents, weights):
    wins = total = 0.0
    for other, weight in zip(opponents, weights):
        if not set(hand).isdisjoint(other):
            continue
        dead = set(BOARD + list(hand) + list(other))
        for t, r in combinations([c for c in eval7.Deck().cards if c not in dead], 2):
            public = [*BOARD, t, r]
            a, b = [eval7.evaluate([*h, *public]) for h in (hand, other)]
            wins += weight * ((a > b) + 0.5 * (a == b))
            total += weight
    return wins / total


@native
@pytest.mark.parametrize("rake,cap", [(0, 0), (0.05, 1.0), (0.45, 99)])
def test_turn_shove_ev_matches_all_runouts_with_rake_and_shared_cards(rake, cap):
    # Both check the flop. At SPR 1 the only turn bet is all-in.
    # First policy: 2/3 check, 1/3 shove, 1/2 call facing a pot-size bet.
    # A closed form follows even when a sampled river is blocked for both hands.
    s = RustCFR(
        flop_cards=10,
        flop_sampling="balanced",
        flop_iterations=1,
        max_raises=0,
        flop_sizes=(),
        flop_turn_sizes=(1.0,),
        flop_river_sizes=(),
    )
    s.alternate = s.exact_flop = True
    s.audit_rake = (rake, cap)
    pot = 12.0
    args = (BOARD, LEFT, RIGHT, *WEIGHTS, pot, pot)
    for player, hands, opp in [(0, LEFT, RIGHT), (1, RIGHT, LEFT)]:
        path = [(1, 0)] if player else []
        acts, _, values, gap = s.inspect(*args, player=player, path=path)
        assert acts == [("check", 0.0)]
        assert gap >= 0
        for hand, actual in zip(hands, values[0], strict=True):
            equity = brute_equity(hand, opp, WEIGHTS[1 - player])
            unbet = pot - min(rake * pot, cap)
            called = equity * (3 * pot - min(rake * 3 * pot, cap)) - pot
            win_by_fold = (1 / 3 if player == 0 else 2 / 9) * 0.5
            expected = (
                (4 / 9) * equity * unbet + (5 / 18) * called + win_by_fold * unbet
            )
            assert actual == pytest.approx(expected, abs=1e-9)


@native
def test_when_only_turn_betting_remains_match_full_rivers_and_best_response(
    monkeypatch,
):
    s = RustCFR(
        flop_cards=10,
        flop_sampling="balanced",
        flop_iterations=5,
        flop_sizes=(),
        flop_turn_sizes=(0.5,),
        flop_river_sizes=(),
    )
    s.alternate = s.exact_flop = True
    s.audit_rake = (0.05, 0.95)
    args = (BOARD, LEFT, RIGHT, *WEIGHTS, 12, 90, 0)
    sampled = s.inspect(*args)
    monkeypatch.setattr(s, "_flop_plan", lambda ranges: _FlopPlan(49, 48, True))
    full = s.inspect(*args)
    assert len(s._cache) == 2
    np.testing.assert_allclose(sampled[2], full[2], atol=1e-9, rtol=0)
    assert sampled[3] == pytest.approx(full[3], abs=1e-9)


@native
def test_live_river_bets_change_payoffs_and_use_fresh_cache_entries():
    s = RustCFR(
        flop_cards=10, flop_iterations=6, max_raises=0, flop_sampling="balanced"
    )
    s.alternate = s.exact_flop = True
    spot = Spot(
        LEFT[0],
        BOARD,
        LEFT,
        RIGHT,
        12,
        90,
        False,
        hero_weights=WEIGHTS[0],
        villain_weights=WEIGHTS[1],
    )
    live = s.solve(spot)
    assert live.chance_diagnostics == dict(
        turns=49,
        rivers_per_turn=2,
        ordered_draws=98,
        exact_turn_showdown=True,
        full_enumeration=False,
    )
    assert s.solve(spot) == live
    s.flop_river_sizes = ()
    passive = s.solve(spot)
    assert [a.ev for a in passive.actions] != pytest.approx(
        [a.ev for a in live.actions]
    )
    s.nested = False
    assert s.solve(spot).chance_diagnostics["turns"] == 10
    assert len(s._cache) == 3


@native
def test_layout_stable_for_flop_permutations_and_shared_across_ranges():
    s = RustCFR.for_mode("standard")
    a = s._flop_plan([LEFT, RIGHT])
    b = s._flop_plan([RIGHT, LEFT])
    assert a == b == _FlopPlan(49, 2, True)
    shows, cards_a, _, weights, _ = s._layout(BOARD, a)
    assert len(shows) == 98
    assert s._layout(BOARD[::-1], b)[1] == cards_a
    assert weights[0] == pytest.approx(1 / 45)
    assert weights[1:] == pytest.approx([48 / (44 * 2)] * 49)
    s.flop_seed = 19
    assert s._layout(BOARD, a)[1] != cards_a
    assert s._flop_plan([LEFT * 120, RIGHT * 120]).conditional
    assert not s._flop_plan([LEFT * 200, RIGHT * 200]).conditional
    assert (
        not s.configured(Calculation(mode="fast"))._flop_plan([LEFT, RIGHT]).conditional
    )
    texture = s.configured(Calculation(flop_texture=True))
    assert not texture._flop_plan([LEFT, RIGHT]).conditional
    s.flop_cards = 49
    assert s._flop_plan([LEFT, RIGHT]).diagnostics()["full_enumeration"]


@native
def test_river_wagers_change_only_the_sampled_excess_over_checkdown():
    # OOP checks through to a pot-sized river bet or check. Compute the
    # first policy directly, without calling the engine's chance evaluator.
    s = RustCFR(
        flop_cards=10,
        flop_sampling="balanced",
        flop_iterations=1,
        max_raises=0,
        flop_sizes=(),
        flop_turn_sizes=(),
        flop_river_sizes=(1.0,),
    )
    s.alternate = s.exact_flop = True
    s.audit_rake = (0.05, 1.0)
    pot = 12.0
    left, right = [LEFT[0]], [RIGHT[1]]
    plan = s._flop_plan([left, right])
    boards = s._layout(BOARD, plan)[0]
    _, _, ev, _ = s.inspect(BOARD, left, right, [1.0], [1.0], pot, pot, 0)
    check_pot = pot * 0.95
    expected = check_pot * brute_equity(left[0], right, [1.0])
    dead = set(left[0] + right[0])
    for board in boards:
        if not dead.isdisjoint(board):
            continue
        a, b = [eval7.evaluate([*h, *board]) for h in (left[0], right[0])]
        share = (a > b) + 0.5 * (a == b)
        called = share * (3 * pot - 1.0) - pot
        # The 4/9 check-check branch contributes no excess.
        excess = check_pot / 6 + 5 / 18 * called - 5 / 9 * share * check_pot
        expected += excess * 48 / (45 * 44 * plan.rivers)
    assert ev[0][0] == pytest.approx(expected, abs=1e-10)


@native
def test_medium_and_high_profiles_keep_their_actual_chance_budget():
    for mode, rivers in (("standard", 2), ("accurate", 3), ("maximum", 7)):
        s = RustCFR.for_mode(mode)
        plan = s._flop_plan([LEFT, RIGHT])
        assert plan == _FlopPlan(49, rivers, True)
        assert len(s._layout(BOARD, plan)[0]) == 49 * rivers
    assert s._flop_plan([LEFT * 30, RIGHT * 30]).rivers == 5


@native
def test_wide_sparse_ranges_match_compact_payoffs_and_response():
    other = [c for c in eval7.Deck().cards if c not in BOARD]
    extra = [h for h in combinations(other, 2) if h not in LEFT + RIGHT][:70]
    solver = RustCFR(
        flop_cards=10, flop_sampling="balanced", flop_iterations=4, max_raises=0
    )
    solver.alternate = solver.exact_flop = True
    pad = [0.0] * len(extra)
    for player in [0, 1]:
        path = [(1, 0)] if player else []
        compact = solver.inspect(
            BOARD, LEFT, RIGHT, *WEIGHTS, 12, 72, player, path=path
        )
        wide = solver.inspect(
            BOARD,
            LEFT + extra,
            RIGHT + extra,
            WEIGHTS[0] + pad,
            WEIGHTS[1] + pad,
            12,
            72,
            player,
            path=path,
        )
        assert compact[0] == wide[0]
        for field in [1, 2]:
            np.testing.assert_allclose(
                compact[field],
                np.asarray(wide[field])[:, : len(WEIGHTS[player])],
                atol=1e-10,
            )
        assert compact[3] == pytest.approx(wide[3], abs=1e-10)


@native
def test_memory_retry_preserves_actions_and_equity_and_reports_reduced_sample(
    monkeypatch,
):
    spot = Spot(LEFT[0], BOARD, LEFT, RIGHT, 12, 90, False)
    solver = RustCFR.for_mode("standard")
    solver.flop_iterations = 2
    reference = solver.solve(spot)
    real_solve = solver_rs.solve

    def limited(*args, **kwargs):
        if len(args[6][1]) > 1:
            raise solver_rs.StrategyMemoryError("test strategy limit")
        return real_solve(*args, **kwargs)

    monkeypatch.setattr(solver_rs, "solve", limited)
    fresh = RustCFR.for_mode("standard")
    fresh.flop_iterations = 2
    reduced = fresh.solve(spot)
    assert reduced.chance_diagnostics["turns"] == 49
    assert reduced.chance_diagnostics["requested_rivers"] == 2
    assert reduced.chance_diagnostics["rivers_per_turn"] == 1
    assert reduced.equity == pytest.approx(reference.equity)
    assert [(a.kind, a.amount) for a in reduced.actions] == [
        (a.kind, a.amount) for a in reference.actions
    ]

    def allocation_failure(*args, **kwargs):
        raise MemoryError("allocator")

    monkeypatch.setattr(solver_rs, "solve", allocation_failure)
    with pytest.raises(MemoryError, match="allocator"):
        fresh.solve(spot)
    monkeypatch.setattr(solver_rs, "solve", real_solve)
    assert fresh.solve(spot) == reference


@native
def test_observed_bet_probability_uses_joint_mass_including_both_players_blockers():
    s = RustCFR(
        flop_cards=10, flop_iterations=8, max_raises=0, flop_sampling="balanced"
    )
    s.alternate = s.exact_flop = True
    args = (BOARD, LEFT, RIGHT, *WEIGHTS, 12, 90)
    acts, frequency, *_ = s.inspect(*args, player=0)
    bet = acts.index(("bet", 6))
    joint = [
        a * sum(b for v, b in zip(RIGHT, WEIGHTS[1]) if set(v).isdisjoint(h))
        for h, a in zip(LEFT, WEIGHTS[0])
    ]
    expected = np.dot(joint, frequency[bet]) / sum(joint)
    spot = Spot(
        RIGHT[2],
        BOARD,
        RIGHT,
        LEFT,
        12,
        90,
        True,
        facing_bet=6,
        hero_weights=WEIGHTS[1],
        villain_weights=WEIGHTS[0],
    )
    result = s.solve(spot)
    assert result.chance_diagnostics["line_probability"] == pytest.approx(expected)


@native
def test_rare_line_warning_survives_app_explanation(monkeypatch):
    from poker_coach import coach
    from poker_coach.state import GameState

    solver = RustCFR.for_mode("fast")
    solve = solver.solve

    def rare(spot):
        report = solve(Spot(LEFT[0], BOARD, LEFT, RIGHT, 12, 90, False))
        report.chance_diagnostics["line_probability"] = 0.0001
        return report

    monkeypatch.setattr(solver, "solve", rare)
    monkeypatch.setattr(coach, "SOLVER", solver)
    state = GameState(
        hero_cards="Ah Kh",
        board="Jh Ts 7h",
        pot=12,
        stack=90,
        hero_pos="BB",
        villain_pos="BTN",
        preflop_line="villain_open_hero_call",
        calculation=Calculation(mode="fast"),
    )
    report = coach.analyze(state)
    assert "редкая линия флопа" in report.diagnostics
    assert any("реже чем в 1%" in x for x in report.reasons)
