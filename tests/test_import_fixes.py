"""Imports and drills must use the cards, settings and legal actions at the decision."""

from dataclasses import replace
from pathlib import Path

import pytest

from poker_coach import betting, coach, hh, session_profile
from poker_coach.calculation import Calculation
from poker_coach.requests import Cancelled
from poker_coach.training_review import imported, select

ROYAL = (Path(__file__).parent / "data/royal_split.hh").read_text(encoding="utf-8")
SAMPLE = (Path(__file__).parents[1] / "samples/pokerstars_sample.txt").read_text(
    encoding="utf-8"
)
FIRST = hh.split_hands(SAMPLE)[0]


def test_import_caps_hu_tree_at_opponent_and_no_reraise(monkeypatch):
    raw = ROYAL.replace("Hero ($12", "Hero ($100").replace(
        "Hero: calls $4 and is all-in", "Hero: calls $4"
    )
    monkeypatch.setattr(
        hh,
        "analyze",
        lambda s: (
            coach.analyze(s, fast=True)
            if len(s.board) == 5
            else coach.Analysis("check")
        ),
    )
    hand = hh.parse_hand(raw)
    assert hand.decisions[1].state.stack == 8
    decision = hand.decisions[-1]
    assert (
        decision.state.stack,
        decision.state.to_call,
        decision.state.hero_invested,
    ) == (4, 4, 4)
    assert not betting.from_state(decision.state).can_raise
    drill = imported([hand])[-1]
    with pytest.raises(ValueError):
        drill.grade("raise", 12)
    if getattr(coach.SOLVER, "supports_path", False):
        assert {k for k, *_ in decision.advice.all_actions} == {"fold", "call"}
        assert drill.grade("call") == decision.ev_loss == 0
        assert drill.grade("fold") == pytest.approx(8, abs=1e-4)


def test_reimport_recalculates_changed_settings_without_duplicates(monkeypatch):
    archive = hh.ReviewImport()
    raw = ROYAL.split("*** FLOP")[0]
    assert len(archive.add(raw, state_only=True)) == 1
    calls = []

    def solve(s):
        calls.append(s.calculation.rake_pct)
        return coach.Analysis(
            "call",
            all_actions=[("call", 4, 1, -s.calculation.rake_pct), ("fold", 1, 0, 0)],
        )

    monkeypatch.setattr(hh, "analyze", solve)
    first = archive.add(raw)
    assert first[0].decisions[0].ev_loss == 0
    config = Calculation(rake_pct=5)
    second = archive.add("\ufeff" + raw.replace("\n", "\r\n"), config)
    assert len(second) == 1 and archive.duplicates == 1 and not archive.issues
    assert second[0].decisions[0].ev_loss == 5
    assert archive.add(raw, config) is second
    assert calls == [0, 5]


@pytest.mark.parametrize(
    "old,new",
    [
        ("2c 3c", "2c 2c"),
        ("2c 3c", "2c XX"),
        ("As Ks Qs", "As Ks 3c"),
        ("[As Ks Qs] [Js]", "[As Ks Td] [Js]"),
        ("Villain: shows [4h 5h]", "Villain: shows [3c 5h]"),
        ("$3 to $4", "$30 to $31"),
    ],
)
def test_bad_import_isolated_with_line_number(old, new):
    archive = hh.ReviewImport()
    broken = ROYAL.replace(old, new)
    sample = FIRST.replace("3d", "10d").replace("Ah Qh", "10h Qh")
    hands = archive.add("\ufeff" + broken + "\n" + sample, state_only=True)
    assert len(hands) == len(archive.issues) == 1
    assert "строка" in archive.issues[0][1]
    assert hands[0].hero_cards == ["Th", "Qh"] and hands[0].board[-1] == "Td"
    assert not archive.add(ROYAL, state_only=True)[0].decisions[0].state.villain_adj
    assert len(archive.hands) == 2 and not archive.issues


def test_import_ante_and_blind_price_preserved_in_drill():
    raw = FIRST.replace("Delta: posts", "Hero: posts the ante $0.02\nDelta: posts")
    hand = hh.parse_hand(raw, state_only=True)
    pre = hand.decisions[0].state
    assert pre.preflop_table.players[0].ante_paid == pytest.approx(0.2)
    assert pre.pot == pytest.approx(1.7)
    assert pre.to_call == imported([hand])[0].prompt()["to_call"] == 1


def test_four_bet_keeps_last_aggressor():
    raw = ROYAL.split("*** TURN")[0].replace("($12", "($100")
    hand = hh.parse_hand(
        raw.replace(
            "Hero: calls $3",
            "Hero: raises $6 to $10\nVillain: raises $12 to $22\nHero: calls $12",
        ),
        state_only=True,
    )
    assert hand.decisions[-1].state.preflop_line.value == "villain_3bet_hero_call"
    assert "4-бет" in hand.decisions[-1].note


def test_repeated_loss_must_repeat_in_filtered_subset():
    row = replace(imported([hh.parse_hand(FIRST, state_only=True)])[0], measured=1.0)
    deep = replace(
        row, hand_id="deep", state=row.state.model_copy(update={"stack": 150.0})
    )
    short = replace(
        row, hand_id="short", state=row.state.model_copy(update={"stack": 10.0})
    )
    assert select([row, deep, short], ("", "", "≤20"), repeated=True) == []
    assert select([row, deep, short], ("", "", ">60"), repeated=True) == [row, deep]


def test_cancelled_off_tree_review_is_not_a_completed_result():
    state = hh.parse_hand(FIRST, state_only=True).decisions[1].state
    base = coach.Analysis("check", all_actions=[("check", 0, 1, 0)])

    def cancelled(_):
        raise Cancelled("cancelled")

    with pytest.raises(Cancelled):
        session_profile.assess_move(state, {"kind": "bet", "to": 2.25}, base, cancelled)


def test_dead_small_blind_is_common_money_with_separate_net():
    raw = (
        FIRST.split("Hero: raises")[0].replace(
            "Delta: posts small blind",
            "Hero: posts small & big blinds $0.15\nDelta: posts small blind",
        )
        + "Hero: checks\n"
    )
    hand = hh.parse_hand(raw, state_only=True)
    state = hand.decisions[0].state
    assert (state.pot, state.hero_invested, state.to_call) == pytest.approx((3, 1, 0))
    assert betting.from_state(state).minimum == 2
    assert hand.net_bb == -1.5


def test_overbet_when_covering_compares_only_contestable_chips(monkeypatch):
    raw = (
        ROYAL.split("Hero: bets $4")[0].replace("Hero ($12", "Hero ($100")
        + "Hero: bets $20\n"
    )
    monkeypatch.setattr(
        hh,
        "analyze",
        lambda s: coach.Analysis(
            "check",
            all_actions=[("check", 0, 1, 4), ("allin", 8, 0, 3)]
            if len(s.board) == 5
            else [],
        ),
    )
    hand = hh.parse_hand(raw)
    d = hand.decisions[-1]
    assert d.played_total == 20
    assert d.ev_loss == imported([hand])[-1].grade("bet", 8) == 1
    assert "8 BB" in d.advice.reasons[0]


def test_nine_max_ledger_has_distinct_seats():
    raw = (
        FIRST.split("*** FLOP")[0]
        .replace(
            "Delta: posts small blind",
            "Seat 7: G ($10 in chips)\nSeat 8: H ($10 in chips)\nSeat 9: I ($10 in chips)\nDelta: posts small blind",
        )
        .replace("Fox: folds", "Fox: folds\nG: folds\nH: folds\nI: folds")
    )
    state = hh.parse_hand(raw, state_only=True).decisions[0].state
    assert {p.pos for p in state.preflop_table.players} == {
        "SB",
        "BB",
        "BTN",
        "CO",
        "HJ",
        "LJ",
        "UTG",
        "UTG+1",
        "UTG+2",
    }
