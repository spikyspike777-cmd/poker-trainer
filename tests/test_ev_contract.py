"""Offline acceptance checks. A shared royal flush has an analytical payout."""
import json
from pathlib import Path

import pytest

from poker_coach import coach, hh, session
from poker_coach.calculation import Calculation
from poker_coach.session_profile import assess_move, loss
from poker_coach.state import Contest, GameState, TablePlayer

DATA = Path(__file__).parent / "data"
HISTORY = (DATA / "royal_split.hh").read_text()


def manual():
    return GameState(hero_cards="2c 3c", board="As Ks Qs Js Ts", hero_pos="BB", villain_pos="BTN",
                     pot=20, stack=4, hero_invested=4, to_call=4, preflop_line="villain_open_hero_call",
                     history=[("river","hero","bet"),("river","villain","raise")], history_amounts=[4,8])


@pytest.mark.parametrize("route", ["manual", "saved", "hh", "covered"])
@pytest.mark.parametrize("rake", [0,5])
def test_shared_royal_at_decision(route, rake, monkeypatch):
    cfg = Calculation(mode="fast", rake_pct=rake)
    if not getattr(coach.SOLVER, "supports_path", False):
        pytest.skip("native solver required to replay bet→raise")
    if route in ("hh","covered"):
        monkeypatch.setattr(hh,"analyze",lambda st: coach.analyze(st,fast=True) if len(st.board)==5 else coach.Analysis("check"))
        sample = HISTORY
        if route == "covered":
            sample = sample.replace("Villain ($12","Villain ($32").replace("raises $4 to $8 and is all-in",
                     "raises $24 to $28 and is all-in").replace("*** SHOW DOWN ***",
                     "Uncalled bet ($20) returned to Villain\n*** SHOW DOWN ***")
        decision = hh.parse_hand(sample, calculation=cfg).decisions[-1]
        s,a = decision.state,decision.advice
        assert decision.ev_loss == 0
    else:
        s = manual() if route == "manual" else session.state(json.loads((DATA/"royal_split_frame.json").read_text()))
        a = coach.analyze(s.model_copy(update={"calculation":cfg}),fast=True)
    assert (s.pot,s.to_call,s.hero_invested,s.stack) == (20,4,4,4)
    d = {v["kind"]:v for v in a.action_values}
    assert d["fold"]["ev"] == pytest.approx(0)
    assert d["call"]["ev"] == pytest.approx(8-.12*rake,abs=.001)
    assert (d["call"]["paid_now"],d["call"]["total"]) == (4,8)
    assert a.raw_origin == "начало улицы" and a.raw_actions[0][-1] == pytest.approx(-4)
    assert a.ev_origin == "текущее решение"
    assert a.best_ev_action == d["call"]
    assert a.most_frequent_action == d["call"]


def test_icm_raw_and_relative_not_chip_ev():
    s=manual()
    s.contest=Contest(tournament=True,payouts=[80,20],players=[
        TablePlayer(name="H",pos="BB",stack=4,bet=4,prior=4),
        TablePlayer(name="V",pos="BTN",stack=0,bet=8,prior=4)])
    a=coach.analyze(s,fast=True)
    assert [r[-1] for r in a.all_actions] == pytest.approx([0,20])
    assert [r[-1] for r in a.raw_actions] == pytest.approx([30,50])
    assert "приз" in a.ev_unit and "фолд" in a.ev_origin


def test_off_tree_one_tree_only_and_unknown():
    s=manual().model_copy(update={"stack":50})
    base=coach.Analysis("call",all_actions=[("call",8,1,100),("fold",4,0,0)])
    def solve(st):
        assert st.requested_size==16
        return coach.Analysis("raise",all_actions=[("call",8,.9,5),("raise",16,.1,3)])
    a,gap,why=assess_move(s,{"kind":"raise","to":16},base,solve)
    assert not why and a is not base and gap==2
    for target in [None,6]:
        a,gap,why=assess_move(s,{"kind":"raise","to":target},base,lambda _:pytest.fail())
        assert a is base and gap is None and why
    assert loss([],{"kind":"fold"}) is None


def test_without_native_backend_reports_no_ev(monkeypatch):
    monkeypatch.setattr(coach,"SOLVER",None)
    a=coach.analyze(manual(),fast=True)
    assert not a.action_values and a.stop_reason=="EV не рассчитан"


def test_legacy_report_does_not_change_raw_origin():
    saved=session.pack_analysis(coach.Analysis("call"))
    for attr in ("ev_origin","raw_origin","action_values","raw_actions"):
        saved.pop(attr,None)
    a=session.restore_analysis({"analysis":saved,"actions":[("fold",4,0,-4),("call",8,1,4)]})
    assert "старый" in a.ev_origin
    assert [x[-1] for x in a.all_actions]==[-4,4]
