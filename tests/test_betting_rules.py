from copy import deepcopy
from pathlib import Path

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


def test_common_rust_python_vectors():
    from poker_coach.betting import Bounds
    for line in (Path(__file__).parent / "data/betting_cases.tsv").read_text().splitlines()[1:]:
        high, inc, maximum, target, opened, expected = map(float, line.split())
        assert Bounds(0, maximum, high, inc, bool(opened)).legal(target) == bool(expected)


def test_short_big_blind_keeps_bring_in_when_two_can_bet():
    t = session.fresh(3)
    t["seats"][2]["stack"] = .2
    session.action(t, 1, "blind", .5)
    session.action(t, 2, "blind", .2)
    assert t["call"] == 1
    session.action(t, 0, "call")
    assert t["seats"][0]["bet"] == 1


def test_refund_is_not_a_decision_or_a_profile_observation(tmp_path):
    from poker_coach.session_profile import observations
    t = session.fresh(2)
    t.update(hero=0, cards=["As", "Ks"], board=["2h","3d","4h"], pot=10)
    t["seats"][1]["stack"] = 4
    session.action(t, 0, "bet", 10)
    session.action(t, 1, "call")
    stats = observations([(1,t,0)])[1]
    session.change_cards(t, t["cards"], t["board"]+["6c"])
    assert t["events"][-1]["kind"] == "call"
    assert t["events"][-1]["refund"] == {"i": 0, "amount": 6}
    assert (t["pot"],t["seats"][0]["stack"]) == (18, 96)
    db = session.Journal(tmp_path / "old.sqlite")
    frame = db.save(1,t,"turn")
    restored = db.get(frame)
    assert observations([(1,restored,0)])[1] == stats
    db.db.close()


@pytest.mark.parametrize("final,reopens", [(19,False),(20,True),(21,True)])
def test_cumulative_reopening(final,reopens):
    t = session.fresh(4)
    t.update(pot=9, board=["2h","3c","4d"])
    t["seats"][1]["stack"], t["seats"][3]["stack"] = 14, final
    for i,k,v in [(0,"bet",10),(1,"raise",14),(2,"call",0),(3,"raise",final)]:
        session.action(t,i,k,v)
    if reopens:
        trial = deepcopy(t)
        session.action(trial,0,"raise",final + 10)
    else:
        with pytest.raises(ValueError):
            session.action(t,0,"raise",final + 10)
    session.action(t,0,"call")
    with pytest.raises(ValueError):
        session.action(t,2,"raise",final + 10)
