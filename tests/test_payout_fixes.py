"""Regression cases for tournament utility across the Python and Rust solvers."""

import numpy as np
import pytest

from poker_coach import coach, contest, requests, session, tournament
from poker_coach.calculation import Calculation
from poker_coach.state import Contest, TablePlayer, to_eval7


def test_winner_takes_all_has_no_bubble_premium_in_a_large_field():
    table = Contest(
        tournament=True,
        payouts=[100],
        assumed_count=998,
        assumed_stack=10,
        players=[
            TablePlayer(name="H", pos="BTN", stack=10),
            TablePlayer(name="V", pos="BB", stack=0, bet=10),
        ],
    )
    risk = tournament.risk_premium(table, 10)
    assert risk["chip_threshold"] == pytest.approx(0.5)
    assert risk["prize_threshold"] == pytest.approx(0.5)
    assert risk["risk_premium"] == pytest.approx(0)


def test_large_field_exact_top_two_and_conditional_later_prizes():
    stacks = tuple(range(1, 13))
    for payouts in ((100,), (60, 40), (60, 20, *([2] * 10))):
        prize, interval, draws = tournament.field_icm(stacks, payouts, stacks)
        assert prize == pytest.approx(contest.icm(stacks, payouts))
        assert draws == 0 and interval == (prize, prize)

    payouts = (50, 25, 15, 10)
    estimate, (lo, hi), draws = tournament.field_icm(stacks, payouts, stacks)
    exact = contest.icm(stacks, payouts)
    assert lo <= exact <= hi and draws == 2048
    assert estimate == pytest.approx(exact, abs=0.08)
    permuted = (stacks[0], *reversed(stacks[1:]))
    assert tournament.field_icm(permuted, payouts, permuted)[0] == estimate


def test_large_field_can_cancel_while_sampling():
    stacks = tuple(range(1, 50))
    token = requests.Request()
    with token.bind(), pytest.raises(requests.Cancelled):
        token.cancel()
        tournament.field_icm(stacks, (55, 30, 15), stacks)


def test_fractional_antes_do_not_break_simultaneous_bust_ties():
    # 0.1 BB in ante plus 0.2 BB invested equals 0.3 BB for the other seat.
    assert contest.icm([0, 0, 1], [60, 30, 10], [0.1 + 0.2, 0.3, 0.4]) == pytest.approx(
        20
    )


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_ante_only_knockout_splits_at_common_pot(fraction):
    # BB went all in with the ante. Two players split the common pot.
    payouts = tournament.bounty_ledger(
        [2.5, 2.5, 0.0, 8.0],
        [2.0, 2.0, 0.0, 0.0],
        [0, 1, 2],
        [9, 9, 3, 10],
        [0, 0, 6, 0],
        fraction,
    )
    assert payouts["cash"] == pytest.approx([3 * fraction, 3 * fraction, 0, 0])
    assert payouts["remaining"] == pytest.approx(
        [3 * (1 - fraction), 3 * (1 - fraction), 0, 0]
    )


def test_native_ante_only_knockout_separates_cash_and_carry():
    solver_rs = pytest.importorskip("solver_rs")
    if not hasattr(solver_rs, "PrizeReport"):
        pytest.skip("requires native PrizeReport")
    seats = [(0.0, 0.0, 2.0, True), (0.0, 2.0, 0.0, True), (0.0, 0.0, 0.0, True)]
    deals = [[([1, 0, 0], rank) for rank in [9, 9, 3]]]
    report = solver_rs.PrizeReport()
    solver_rs.multiway(
        seats,
        0,
        3.0,
        0,
        [(2, 2.0)],
        1,
        1,
        False,
        (0.0, 0.0),
        deals,
        deals,
        tournament=([10.0, 5.0], [2.0, 2.0, 1.0], [0.0, 0.0, 6.0]),
        prize_report=report,
    )
    chip, place, immediate, future = report.values[0]
    assert (chip, place, immediate, future) == pytest.approx((0.5, 7.5, 1.5, 1.5))


def test_short_bb_ante_does_not_make_sb_fold_to_a_nominal_blind(monkeypatch):
    t = session.fresh(3)
    t.update(tournament=True, payouts=[60, 40], ante=1.0, cards=["7d", "8h"])
    for p, stack in zip(t["seats"], [10, 10, 1]):
        p["stack"] = stack
    session.post_blinds(t)
    state = session.state(t)

    def deals(hero, ranges, board, n, **kwargs):
        hands = [tuple(to_eval7(cards)) for cards in [["As", "Ks"], ["Qc", "Jc"]]]
        return iter([(hands, to_eval7(["Qs", "Js", "Ts", "2c", "3d"]))] * n)

    monkeypatch.setattr(contest.calc, "joint_deals", deals)
    monkeypatch.setattr(
        contest, "preflop_defense", lambda *args: np.zeros(169, dtype=bool)
    )
    result = coach.analyze(state, heuristic=True)
    # After BTN folds, SB wins the ante and receives the unmatched 0.5 BB.
    assert result.raw_actions[0][0] == "fold"
    assert result.raw_actions[0][-1] == pytest.approx(
        contest.icm([10, 11, 0], [60, 40])
    )


def test_native_fixed_ko_retains_absolute_and_relative_values():
    solver_rs = pytest.importorskip("solver_rs")
    if not hasattr(solver_rs, "PrizeReport"):
        pytest.skip("requires native PrizeReport")
    t = session.fresh(3)
    t.update(
        tournament=True,
        payouts=[65, 35],
        pot=10.0,
        cards=["As", "Ks"],
        board="2s 3s 4s 5h 6d".split(),
        bounty_model="fixed",
    )
    for i, seat in enumerate(t["seats"]):
        seat.update(stack=15, bounty=5 + i)
    state = session.state(t).model_copy(
        update={"calculation": Calculation(mode="fast", multiway_cfr=True)}
    )
    a = coach.analyze(state)
    assert "фиксированный KO" in a.source and "MCCFR+" in a.source
    assert a.raw_origin == "абсолютная ожидаемая выплата"
    assert a.raw_actions[0][-1] > 0 and a.all_actions[0][-1] == 0
    for raw, ev, parts in zip(
        a.raw_actions, a.all_actions, a.tournament_values["actions"], strict=True
    ):
        assert raw[:3] == ev[:3]
        assert raw[-1] == pytest.approx(
            parts["placing"] + parts["immediate"] + parts["future"]
        )
        assert ev[-1] == pytest.approx(raw[-1] - a.raw_actions[0][-1])
