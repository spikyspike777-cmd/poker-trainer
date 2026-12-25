from dataclasses import replace
import random

import numpy as np
import pytest

from poker_coach import coach, contest, ranges, session
from poker_coach.calculation import Calculation
from poker_coach.solver import RustCFR, Spot, evidence, multiway
from poker_coach.solver.rust_cfr import solver_rs, _flop_edges, _rank_vector
from poker_coach.state import GameState, to_eval7

rust = pytest.mark.skipif(getattr(solver_rs, "SOLVER_REVISION", 0) < 7, reason="requires solver_rs 7")


def cards(text):
    return to_eval7(text.split())


def spot():
    x = [tuple(cards(pair)) for pair in ("As Qh", "Ks Kc", "7s 7d", "Js Ah", "5c 4d", "Ad 6d")]
    y = [tuple(cards(pair)) for pair in ("As Qh", "Td Tc", "Kc 9c", "7h 7d", "Js 9d", "9c Jc")]
    return Spot(
        x[0],
        cards("Kh Ts 7c 2h 4c"),
        x,
        y,
        16,
        80,
        False,
        hero_weights=[1, 4, 5, 3, 2, 7],
        villain_weights=[3, 2, 2, 7, 9, 1],
    )


def state(**cfg):
    return GameState(
        hero_cards="As Qh",
        board="Kh Ts 7c 2h 4c",
        pot=20,
        stack=40,
        hero_pos="BTN",
        villain_pos="BB",
        preflop_line="hero_open_villain_call",
        infer_line=True,
        calculation=Calculation(mode="fast", **cfg),
    )


@rust
def test_checkdown_matrix_matches_full_deck_even_with_shared_cards():
    s = spot()

    def solve(k, control):
        solver = RustCFR(
            flop_cards=k, flop_sizes=(), flop_turn_sizes=(), flop_river_sizes=(), flop_iterations=1
        )
        solver.exact_flop = control
        return solver.inspect(
            s.board[:3], s.hero_range, s.villain_range, s.hero_weights, s.villain_weights, 16, 80, 0
        )

    full = solve(49, False)
    for k in (3, 9):
        approx = solve(k, True)
        np.testing.assert_allclose(approx[2], full[2], atol=1e-10)
        assert approx[3] == pytest.approx(0, abs=1e-10)


@rust
def test_equity_canonicalization_and_tensor_parity():
    s = spot()
    r = [s.hero_range, s.villain_range]
    board = s.board[:3]
    prior = _flop_edges(board, r)
    trans = str.maketrans("shdc", "hdcs")
    remap = lambda cards: to_eval7([str(c).translate(trans) for c in cards])
    assert prior == _flop_edges(remap(board)[::-1], [[tuple(remap(h)) for h in hs] for hs in r])
    assert _flop_edges(board, r, gpu=True) == pytest.approx(prior)
    torch = pytest.importorskip("torch")
    from poker_coach.solver.accelerate import tensor_edges

    rows = [[_rank_vector(tuple(board), hand) for hand in hs] for hs in r]
    assert tensor_edges(*rows, torch, "cpu") == pytest.approx(prior)


@rust
def test_dcfr_budget_and_cache_separation():
    solver = RustCFR.for_mode("fast")
    solver.iterations = 8
    plain = solver.configured(Calculation(mode="fast", algorithm="plus"))
    dcfr = solver.configured(Calculation(mode="fast", algorithm="dcfr"))
    a, b = plain.solve(spot()), dcfr.solve(spot())
    assert "CFR+" in a.name and "DCFR" in b.name
    assert a.actions != b.actions
    assert sum(x.freq for x in b.actions) == pytest.approx(1)
    more = dcfr.configured(Calculation(mode="fast", adaptive=True, algorithm="dcfr")).solve(spot())
    assert 8 < more.iterations <= 16 and more.gap_bb < b.gap_bb
    assert b == dcfr.solve(spot())
    assert not dcfr.configured(Calculation(mode="fast"))._discount(3)


@rust
def test_refine_preserves_original_bets_and_requested_size():
    s = replace(spot(), requested_size=11.2)
    solver = RustCFR.for_mode("fast")
    extra = solver.configured(Calculation(mode="fast", refine=True, warm_start=True))
    a = solver.solve(s)
    b = extra.solve(s)
    assert "стартовая сеть" in b.name
    assert {x.amount for x in a.actions} < {x.amount for x in b.actions}
    assert "уточнение" in b.name and sum(x.freq for x in b.actions) == pytest.approx(1)
    assert (
        "стартовая сеть"
        not in solver.configured(Calculation(mode="fast", warm_start=True, rake_pct=4)).solve(s).name
    )
    # Step 05 extends the formerly opening-only refinement to a response node.
    facing=replace(s,facing_bet=4,requested_size=None)
    basic=solver.solve(facing); expanded=extra.solve(facing)
    assert {(a.kind,a.amount) for a in basic.actions} < {(a.kind,a.amount) for a in expanded.actions}
    assert any(e["status"]=="предложен" for e in expanded.sizing_events)


def test_replay_prices_no_double_conditioning_or_future_information():
    s = state().model_copy(
        update=dict(
            pot=38.0,
            history=[
                ("flop", "villain", "bet"),
                ("flop", "hero", "raise"),
                ("flop", "villain", "call"),
                ("river", "villain", "bet"),
            ],
            history_amounts=[5.0, 12.0, 0.0, 4.0],
            to_call=4.0,
        )
    )
    ev = list(evidence.observed(s))
    assert ev[1:] == [
        ("flop", "villain", "bet", 0.5),
        ("flop", "hero", "raise", 0.35),
        ("flop", "villain", "call", 0.35),
    ]
    paths=ranges._paths(s)  # reject impossible turn amounts instead of fixing a path count
    assert sum(paths.values())==pytest.approx(1) and len(paths)>=8
    assert all(flop==0 for _,(flop,turn) in paths)
    assert ranges._street_pressure(s)[0] == 0
    a = ranges.replay_fallback(s)
    b = ranges.replay_fallback(
        s.model_copy(
            update=dict(
                pot=34.0,
                to_call=0.0,
                history=s.history[:-1],
                history_amounts=s.history_amounts[:-1],
                hero_cards=["7s", "7h"],
            )
        )
    )
    assert a == b
    hands = spot().hero_range
    w = [1.0] * len(hands)
    posterior = lambda q: evidence.update(q, "villain", hands, w, current=False)
    assert posterior(s) == posterior(s.model_copy(update=dict(board=["Kh", "Ts", "7c", "6c", "8d"])))
    assert posterior(s) != posterior(s.model_copy(update=dict(history_amounts=[3.0, 12.0, 0.0, 4.0])))
    assert sum(posterior(s)) == pytest.approx(sum(w))
    assert min(posterior(s)) > 0


def test_bluff_blocker_and_price_likelihood():
    board = tuple(cards("Kh Jh 8h 4d 3s"))
    ace = evidence.strength(board, tuple(cards("Ah 2s")))
    plain = evidence.strength(board, tuple(cards("As 2s")))
    assert ace[0] == plain[0]
    assert evidence.likelihood("bet", 1.0, ace) > evidence.likelihood("bet", 1.0, plain)
    assert evidence.likelihood("call", 0.25, plain) > evidence.likelihood("call", 1.0, plain)


@rust
def test_robustness_checks_two_priors_and_does_not_mutate():
    query = state(range_sensitivity=True)
    data = query.model_dump()
    result = coach.analyze(query)
    assert len(result.sensitivity) == 2 and all("Диапазон" in x for x in result.sensitivity)
    assert data == query.model_dump()
    assert "из 2" in result.reasons[-1]


@rust
@pytest.mark.parametrize(
    "bets", [[10, 10], [10, 10, 10], [20, 10, 30, 30], [3, 5, 10, 20, 30, 40, 50, 60, 70]]
)
def test_tournament_terminal_payouts_match_independent_python(bets):
    rng = random.Random(310)
    seats = [(0, 0, bets[0], True), *((0, b, 0, True) for b in bets[1:])]
    scores = np.array([[rng.randint(0, 4) for _ in bets] for _ in range(60)])
    deals = [[([1, 0, 0], v) for v in row] for row in scores.tolist()]
    prizes = [60, 30, 10][: len(bets)]
    awards = contest.settle(bets, list(range(len(bets))), 0, scores, lambda v: 0.0)
    baseline = np.array([contest.icm(row, prizes, bets) for row in awards])
    for bounty in ([], list(range(1, len(bets) + 1))):
        _, ev, *_ = solver_rs.multiway(
            seats,
            0,
            sum(bets[1:]),
            0,
            [(2, bets[0])],
            1,
            1,
            False,
            (0.0, 0.0),
            deals,
            deals,
            tournament=(prizes, bets, bounty),
        )
        bonus = contest.knockout_value(awards, bets, list(range(len(bets))), scores, bounty) if bounty else 0
        np.testing.assert_allclose(np.array(ev)[:, 0], baseline + bonus, atol=1e-8)


@rust
def test_icm_multi_street_and_preview_with_bounty():
    t = session.fresh(3)
    t.update(tournament=True, payouts=[65, 35], pot=10, cards=["As", "Ks"], board=["Qs", "Ts", "4d", "6s"])
    for i, seat in enumerate(t["seats"]):
        seat.update(stack=15, bounty=5 + i)
    s = session.state(t).model_copy(
        update={"calculation": Calculation(mode="fast", multiway_cfr=True, rake_pct=8)}
    )
    result = coach.analyze(s)
    assert "MCCFR+" in result.source and "PKO" in result.source
    assert result.unit == "приз." and result.all_actions[0][-1] == 0
    assert not result.modeled and coach.analyze(s, heuristic=True).modeled
    assert session.fresh(3, t)["seats"][1]["bounty"] == 6


def test_more_detail_on_maximum():
    board = cards("Qs Ts 4d")
    a = multiway.encode(cards("As Ks"), board, board + cards("4s 2d"), 15)[0]
    b = multiway.encode(cards("As Ks"), board, board + cards("6s 2d"), 15)[0]
    assert a[0] == b[0] and a[1] != b[1]


@rust
def test_previous_street_reuse_requires_same_tree(monkeypatch):
    s = spot()
    solver = RustCFR.for_mode("fast")
    turn = replace(s, board=s.board[:4], facing_bet=7.0)
    solver.solve(turn)
    path = [(1, 0.0), (3, 7.0), (2, 0.0)]
    args = (
        turn.board,
        turn.hero_range,
        turn.villain_range,
        turn.hero_weights,
        turn.villain_weights,
        turn.pot,
        turn.stack,
    )
    ref = RustCFR.for_mode("fast").reach_after(*args, path)
    real = solver_rs.solve
    calls = []

    def count(*args, **kwargs):
        calls.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(solver_rs, "solve", count)
    assert solver.reach_after(*args, path) == ref
    assert not calls
    solver.reach_after(*args, [(1, 0.0), (3, 8.4), (2, 0.0)])
    assert len(calls) == 1


def test_preview_preserves_final_settings():
    s = state(progressive=True, sensitivity=True)
    assert coach.intermediate(s) is None
    s = s.model_copy(update={"calculation": s.calculation.model_copy(update={"mode": "accurate"})})
    a = coach.intermediate(s)
    assert a and a.all_actions and "Предварительный" in a.diagnostics and not a.sensitivity
    assert s.calculation.mode == "accurate" and s.calculation.sensitivity


@rust
def test_progressive_river_prefetch_is_usable(monkeypatch):
    from poker_coach.solver import rust_cfr

    queued = []
    monkeypatch.setattr(rust_cfr, "_prefetch", queued.append)
    solver = RustCFR.for_mode("fast").configured(Calculation(mode="fast", progressive=True))
    root = solver.solve(spot())
    assert len(queued) == 1
    queued[0]()
    assert len(queued) == 1
    hits = []
    original = solver_rs.solve

    def track(*args, **kwargs):
        hits.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(solver_rs, "solve", track)
    bets = [a.amount for a in root.actions if a.kind in ("bet", "allin")]
    for amount in bets:
        solver.solve(replace(spot(), facing_bet=amount))
    assert len(hits) == len(bets) - 1


def test_shared_prior_retains_other_seats_bets(monkeypatch):
    t = session.fresh(3)
    t.update(pot=36, cards=["As", "Ks"], board=["Qs", "Ts", "4d", "6s", "9c"])
    state = session.state(t).model_copy(
        update=dict(
            history=[("flop", "hero", "bet"), ("flop", "villain", "call"), ("flop", "v2", "call")],
            history_amounts=[6.0, 0.0, 0.0],
        )
    )
    seen = []
    original = ranges.flop_ranges

    def track(public):
        seen.append((public.pot, ranges._street_pressure(public)[0], public.history_amounts))
        return original(public)

    monkeypatch.setattr(ranges, "flop_ranges", track)
    multiway.public_ranges(state, state.contest.players)
    assert seen == [(24, 0.0, state.history_amounts)] * 3
