import sqlite3

import numpy as np
import pytest

from poker_coach import coach, contest, ranges, session
from poker_coach.calculation import Calculation
from poker_coach.solver import RustCFR, multiway, sensitivity, storage
from poker_coach.solver.rust_cfr import solver_rs
from poker_coach.state import GameState, to_eval7

rust = pytest.mark.skipif(not hasattr(solver_rs, "multiway"), reason="requires solver_rs 6")


def state(**options):
    return GameState(
        hero_cards="As Qh",
        board="Kh Ts 7c 2h 4c",
        pot=14,
        to_call=3,
        stack=40,
        hero_pos="BTN",
        villain_pos="BB",
        preflop_line="hero_open_villain_call",
        infer_line=True,
        calculation=Calculation(mode="fast", **options),
    )


def table(n=3):
    t = session.fresh(n)
    t.update(pot=12, cards=["As", "Ks"], board=["Qs", "Ts", "4d", "6s", "3h"])
    return session.state(t).model_copy(update={"calculation": Calculation(mode="fast", multiway_cfr=True)})


@rust
def test_asymmetric_pots_in_rust_match_reference():
    # A call ends the action, all other seats are all-in or folded.
    for bets, active, extra in [
        ([10, 30, 50], [True] * 3, 0),
        ([30, 10, 30, 18], [True, True, True, False], 5),
        ([5, 5, 5], [True] * 3, 10),
    ]:
        rng = np.random.default_rng(42)
        scores = rng.integers(1, 8, (50, len(bets)))
        deals = [[([1, 0, 0], x) for x in row] for row in scores.tolist()]
        seats = [(0, 0, bets[0], True), *((0, b, 0, live) for b, live in zip(bets[1:], active[1:]))]
        _, ev, *_ = solver_rs.multiway(
            seats, 0, sum(bets[1:]) + extra, 0, [(0, 0), (2, bets[0])], 1, 1, False, (0.05, 3), deals, deals
        )
        expected = contest.settle(
            bets, [i for i, f in enumerate(active) if f], extra, scores, lambda v: min(0.05 * v, 3)
        )
        assert np.allclose(np.array(ev)[:, 1], expected[:, 0] - bets[0])
        assert np.allclose(np.array(ev)[:, 0], 0)


@rust
def test_rust_trains_on_all_seats_and_repeatable():
    deals = [[([1, 2, 3], score) for score in [20, 10, 5]]] * 300
    seats = [(0, 0, 20, True)] * 3
    result = solver_rs.multiway(seats, 0, 10, 2, [(1, 0), (3, 5)], 1, 2, True, (0.0, 0.0), deals, deals)
    f, ev, count, truncated, visits, coverage = result
    assert coverage[0] > 0
    assert sum(f) == pytest.approx(1) and min(f) >= 0
    assert visits == 300 and count > 25 and not truncated
    # Rollouts can fold a winner later. Check expected payoff and chip bounds.
    assert np.min(np.mean(ev, axis=0)) >= 10
    assert np.min(ev) >= -20 and np.max(ev) <= 50
    assert result == solver_rs.multiway(
        seats, 0, 10, 2, [(1, 0), (3, 5)], 1, 2, True, (0.0, 0.0), deals, deals
    )


@rust
def test_actual_cards_only_in_evaluation():
    s = table()
    other = s.model_copy(update={"hero_cards": ["Kd", "Kh"]})
    assert multiway.public_ranges(s, s.contest.players) == multiway.public_ranges(
        other, other.contest.players
    )
    a = coach.analyze(s)
    assert "MCCFR+" in a.source and a.iterations == 800
    assert sum(f for _, _, f, _ in a.all_actions) == pytest.approx(1)
    assert a.equity == 1 and len(a.opponents) == 2
    assert a.converged is None
    assert all(not set(hand) & set(to_eval7(s.hero_cards)) for _, vr in a.opponents for hand in vr.combos)
    assert coach.analyze(s, heuristic=True).modeled


def test_bucket_no_future_leak():
    hand = to_eval7(["Ah", "Qh"])
    board = to_eval7(["Kh", "Th", "3s"])
    a, rank_a = multiway.encode(hand, board, board + to_eval7(["2c", "Jh"]), 8)
    b, rank_b = multiway.encode(hand, board, board + to_eval7(["2c", "5c"]), 8)
    assert a[:2] == b[:2] and rank_a != rank_b


def test_posterior_pressure_is_per_street_and_public():
    s = state()
    assert sum(ranges._paths(s).values()) == pytest.approx(1)
    assert len(ranges._paths(s)) == 4 * 25
    assert ranges._paths(s) == ranges._paths(
        s.model_copy(update={"board": s.board[:4] + ["Jd"], "hero_cards": ["6h", "5h"]})
    )
    assert sum(ranges._street_pressure(s)) < sum(ranges._street_pressure(s.model_copy(update={"pot": 50})))


@rust
def test_disk_cache_roundtrip_key_invalidation_and_failure(monkeypatch, tmp_path):
    file = tmp_path / "q.db"
    monkeypatch.setattr(storage, "location", lambda: file)
    s = state(disk_cache=True)
    a = coach.analyze(s)
    b = coach.analyze(s)
    assert "из кэша" in b.source and b.hand_ev == a.hand_ev and a.all_actions == b.all_actions
    assert ranges.matrix(b.villain) == ranges.matrix(a.villain)
    changed = s.model_copy(update={"calculation": Calculation(mode="fast", rake_pct=5, disk_cache=True)})
    assert "из кэша" not in coach.analyze(changed).source
    with sqlite3.connect(file) as db:
        db.execute("UPDATE cache SET data=x'0011'")
    assert coach.analyze(s).all_actions == a.all_actions
    monkeypatch.setattr(storage, "location", lambda: tmp_path)
    assert coach.analyze(s).all_actions == a.all_actions


@rust
def test_input_uncertainty(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "location", lambda: tmp_path / "s.db")
    s = state(sensitivity=True, disk_cache=True)
    old = s.model_dump()
    for name, q in sensitivity.variants(s):
        if name.startswith("Колл"):
            assert q.pot - q.to_call == pytest.approx(11)
    a = coach.analyze(s)
    assert len(a.sensitivity) == 6 and s.model_dump() == old
    b = coach.analyze(s)
    assert a.sensitivity == b.sensitivity and "из кэша" in b.source


@rust
def test_pot_relative_reraise_added():
    solver = RustCFR.accurate()
    hands = [tuple(to_eval7(h.split())) for h in ["As Kh", "Qh Qs", "Kd Kc"]]
    board = to_eval7("Jc 8c 7d 2s 3d".split())
    actions, *_ = solver.inspect(
        board, hands, hands, [1.0] * 3, [1.0] * 3, 12, 100, 0, path=[(3, 4), (3, 12)]
    )
    assert ("raise", 36) in actions and ("raise", 39) in actions


@rust
def test_turn_network_is_opt_in_and_isolated():
    from poker_coach.solver import Spot

    solver = RustCFR.for_mode("fast")
    hero = [tuple(to_eval7(h.split())) for h in ["As Kh", "Qh Qs", "Kd Kc"]]
    board = to_eval7("Jc 8c 7d 2s".split())
    spot = Spot(hero[0], board, hero, hero, 12, 30, False)
    neural = solver.configured(Calculation(mode="fast", turn_net=True))
    with_rake = neural.configured(Calculation(mode="fast", turn_net=True, rake_pct=5))
    result = neural.solve(spot)
    assert "нейросетевой" in result.name and result.converged is None
    assert with_rake.solve(spot).gap_bb is not None
    assert solver.solve(spot).gap_bb is not None
    assert neural._network(3) is None and neural._network(5) is None


@rust
def test_unseen_bucket_rollouts_are_reported():
    train = [[([1, 0, 0], x) for x in [20, 10, 5]]] * 50
    unseen = [[([8, 0, 0], x) for x in [20, 10, 5]]] * 20
    seats = [(0, 0, 20, True)] * 3
    _, ev, _, _, visits, coverage = solver_rs.multiway(
        seats, 0, 10, 0, [(1, 0), (3, 5)], 1, 2, True, (0.0, 0.0), train, unseen
    )
    assert visits == 0 and coverage == (0, 0, 80)
    assert np.allclose(ev, [10, 20])


@rust
def test_short_shove_leaves_bettor_only_call_or_fold():
    # A bet of 10, a short shove to 12, hero calls. The original bettor
    # cannot reopen. With a full raise to 20 a response tree must exist.
    deals = [[([1, 0, 0], rank) for rank in [10, 5, 15]]] * 100

    def nodes(amount):
        seats = [(0, 0, 100, True), (0, 10, 90, True), (0, amount, 0, True)]
        return solver_rs.multiway(
            seats, 0, 20 + amount, 0, [(2, amount)], 10, 2, True, (0.0, 0.0), deals, deals
        )[2]

    assert nodes(12) == 2
    assert nodes(20) > 2
