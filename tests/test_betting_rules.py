from copy import deepcopy

import pytest

from poker_coach import coach, preflop_gto, session
from poker_coach.state import GameState

LINE = "SB/call/BB/5.0bb/SB/18.0bb"


def spot(cards):
    return GameState(hero_cards=cards, board=[], hero_pos="BB", villain_pos="SB",
                     pot=23, stack=95, hero_invested=5, to_call=13,
                     preflop_line="other", preflop_actions=LINE)


@pytest.mark.parametrize("cards", ["Ah Ks", "Ac Qc", "Js Jc"])
def test_hand_source_and_legal_advice(cards):
    s = spot(cards)
    hit = preflop_gto.lookup(LINE, "BB", s.hero_cards)
    assert hit is not None and hit.exact
    assert not hit.same_sizes
    assert hit.source_line == "SB/call/BB/3.0bb/SB/14.0bb"
    result = coach.analyze(s)
    assert result.action != "raise" or 31 <= result.amount <= 100


@pytest.mark.parametrize("cards", ["Ah Ks", "Ac Qc", "Js Jc"])
def test_coach_never_recommends_illegal_raise(cards):
    result = coach.analyze(spot(cards))
    assert result.action != "raise" or 31 <= result.amount <= 100


def current(stack=100):
    t = session.fresh(2)
    t["hero"], t["villain"] = 1, 0
    t["cards"] = ["Ah", "Ks"]
    t["seats"][1]["stack"] = stack
    for i, k, v in ((0, "blind", .5), (1, "blind", 1), (0, "call", 0),
                    (1, "raise", 5), (0, "raise", 18)):
        session.action(t, i, k, v)
    return t


def test_reject_27_atomically_allow_31_and_short_allin():
    t = current()
    before = deepcopy(t)
    with pytest.raises(ValueError):
        session.action(t, 1, "raise", 27)
    assert t == before
    session.action(t, 1, "raise", 31)
    assert t["seats"][1]["bet"] == 31
    short = current(27)
    session.action(short, 1, "raise", 27)
    assert short["seats"][1]["stack"] == 0
