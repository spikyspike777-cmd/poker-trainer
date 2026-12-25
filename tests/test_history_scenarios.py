from copy import deepcopy
import pytest
from poker_coach import coach,hh
from poker_coach.calculation import Calculation
from poker_coach.contest import public_prior
from poker_coach.solver.scenarios import apply,mixture,needed,reconstruct
from poker_coach.state import Contest,GameState,TablePlayer

def state(**kwargs):
    base=dict(hero_cards="As Qh",board="Kh Ts 7c 2h",pot=6,stack=37,hero_pos="BTN",villain_pos="BB",
              preflop_line="hero_open_villain_call",preflop_actions="BTN/3.0bb/BB/call",initial_hero_stack=40.)
    return GameState(**(base|kwargs))

def test_known_preflop_and_stack_collapse_ghost_bets():
    s=state();r=reconstruct(s);assert needed(s) and r["scenarios"]
    assert all(x["pot_flop"]==6 and all(amt==0 for amt in x["amounts"]) for x in r["scenarios"])
    assert r["discarded"]>0
    q=apply(s,r["scenarios"][0]);assert not needed(q)
    assert q.history==[("flop","villain","check"),("flop","hero","check")]

@pytest.mark.parametrize("event",[[("flop","villain","call")],[("flop","hero","raise"),("flop","villain","call")]])
def test_incomplete_or_impossible_suffix_is_not_complete(event):
    s=state(history=event,history_amounts=[0.]*len(event))
    assert needed(s)
    r=reconstruct(s)
    assert r["facts"] and (r["reasons"] or r["scenarios"])

def test_private_hand_conditioned_once_and_choose_one_action():
    first=coach.Analysis("call",all_actions=[("fold",0,0,0),("call",1,1,1),("raise",3,0,9)])
    second=coach.Analysis("fold",all_actions=[("fold",0,1,0),("call",1,0,-4),("raise",4,0,12)])
    actions,ws=mixture([(.5,first,.9,{}),(.5,second,.1,{})])
    assert ws==pytest.approx([.9,.1])
    assert {(k,sz) for k,sz,_,_ in actions}=={("call",1),("fold",0)}
    assert next(ev for k,_,_,ev in actions if k=="call")==pytest.approx(.5)
    second.ev_unit="приз.";assert not mixture([(.5,first,.9,{}),(.5,second,.1,{})])[0]

def test_multiway_preserves_contribution_identity():
    s=state(pot=36)
    s.contest=Contest(players=[TablePlayer(name=n,pos=p,stack=40,bet=0,prior=a)
                  for n,p,a in [("H","BTN",10),("X","BB",2),("Y","SB",24)]])
    assert public_prior(s,s.contest.players[1]).pot==12
    assert public_prior(s,s.contest.players[2]).pot==34
    assert s.pot==36

def test_import_exposes_only_earlier_known_facts():
    from pathlib import Path
    raw=(Path(__file__).parent/"data/royal_split.hh").read_text()
    a=hh.parse_hand(raw,state_only=True)
    b=hh.parse_hand(raw.replace("[Js]","[7h]").replace("[Ts]","[Td]").replace("Villain: shows [4h 5h]","Villain: shows [9d 6c]"),state_only=True)
    x=next(d.state for d in a.decisions if d.street=="flop");y=next(d.state for d in b.decisions if d.street=="flop")
    assert x==y and x.flop_start_pot==8 and x.preflop_hero_paid==4

def test_hidden_placeholder_cannot_change_public_preview():
    s=state(hero_cards="Jh Jd",board="8h 4c 2s Kd",hero_pos="BB",villain_pos="BTN",pot=12,stack=40,
            preflop_actions=None,infer_line=True,initial_hero_stack=None,
            history=[("flop","hero","check"),("flop","villain","bet"),("flop","hero","call")],history_amounts=[0.,3.,0.])
    from poker_coach.state import PreflopLine as L
    q=s.model_copy(update={"preflop_line":L.VILLAIN_3BET_HERO_CALL})
    a,b=coach.analyze(s,heuristic=True),coach.analyze(q,heuristic=True)
    assert (a.action,a.amount,a.equity,a.villain.combos,a.villain.weights)==(b.action,b.amount,b.equity,b.villain.combos,b.villain.weights)
