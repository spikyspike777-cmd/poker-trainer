from dataclasses import replace
import pytest
from poker_coach import coach,preflop_formats as pf,charts
from poker_coach.state import Contest,GameState,TablePlayer,PreflopLine as L

def spot(depth=12,payouts=(),ante=0.,n=2,line=""):
    positions={2:["SB","BB"],6:["SB","BB","UTG","HJ","CO","BTN"],9:["SB","BB","UTG","UTG+1","UTG+2","LJ","HJ","CO","BTN"]}[n]
    seats=[TablePlayer(name=f"Игрок {i+1}",pos=p,stack=depth-b,bet=b,active=i<2)
           for i,(p,b) in enumerate(zip(positions,[.5,1.]+[0.]*(n-2)))]
    ledger=Contest(players=seats,payouts=list(payouts),tournament=bool(payouts),ante=ante)
    return GameState(hero_cards="As Kd",hero_pos="SB",villain_pos=None,pot=1.5+ante,to_call=.5,stack=depth-.5,
                     hero_invested=.5,preflop_line="unopened",preflop_actions=line,preflop_table=ledger)

def test_key_includes_depth_seats_stacks_sizes_and_format():
    a=spot();base=pf.key(a,"")
    assert len({base,pf.key(spot(100),""),pf.key(spot(n=9),""),pf.key(spot(ante=1),""),pf.key(spot(payouts=[80,20]),""),pf.key(a,"SB/3.0bb")})==6
    assert pf.category("CO/2.5bb/BTN/call")=="сквиз-возможность"
    assert pf.category("SB/call")=="лимп"

def test_short_model_chip_and_icm_analytic(monkeypatch):
    # All eligible opponents call; .5 showdown equity; compare stacks 10/10.
    monkeypatch.setattr(pf,"strength_sums",lambda *a:dict(compatible=1225,calling=1225,boards_per_pair=2,wins=1225,ties=0,losses=1225))
    a=coach.analyze(spot(10));assert a.all_actions[0][3]==0 and a.all_actions[1][3]==pytest.approx(.5)
    b=coach.analyze(spot(10,payouts=(80,20)));assert [r[3] for r in b.raw_actions]==pytest.approx([48.5,50])
    assert [r[3] for r in b.all_actions]==pytest.approx([0,1.5])
    assert b.ev_unit=="единицы призовых выплат" and not b.has_frequencies

def test_blockers_enumeration_is_exact_board_outcomes_sampled():
    r=pf.strength_sums(("As","Kd"),"AA, KK",6)
    assert r["compatible"]==1225 and r["calling"]==6
    assert sum(r[k] for k in ("wins","ties","losses"))==36

def test_ako_depth_and_ante_have_explicit_sources():
    a,b,c=(coach.analyze(s) for s in (spot(12),spot(100,n=6),spot(12,ante=1)))
    assert a.preflop_context["engine"]==c.preflop_context["engine"]=="пуш/фолд"
    assert b.preflop_context["engine"]=="PokerBench" and b.preflop_context["matched"]
    assert c.preflop_context["ante"]==1 and not a.has_frequencies
    assert a.all_actions[1][3]!=c.all_actions[1][3]

def test_bubble_counts_folded_stacks_and_modes():
    s=spot(12,n=6,payouts=[60,30,10]);a=coach.analyze(s)
    assert a.preflop_context["format"]=="ICM" and len(a.preflop_context["stacks"])==6 and a.unit!="BB"
    t=s.preflop_table.model_copy(update={"payouts":[]})
    b=coach.analyze(s.model_copy(update={"preflop_table":t}))
    assert b.ev_unit=="турнирные BB" and b.preflop_context["format"]=="турнир по фишкам"

def test_unverified_depth_is_never_an_exact_table_match():
    s=GameState(hero_cards="As Kd",preflop_line="unopened",hero_pos="BTN",pot=1.5,stack=12.)
    a=coach.analyze(s);assert not a.preflop_context["matched"] and a.preflop_context["mismatches"] and not a.has_frequencies

def test_short_bb_price_and_covering_announcement():
    s=spot(10,n=6);t=s.preflop_table
    # Covering SB may only announce a full raise; excess returned without changing showdown EV.
    t.players[1].stack=.1
    a=coach.analyze(s);assert ("raise",2) in {(k,sz) for k,sz,_,_ in a.all_actions}
    assert a.preflop_context["matched_total"]==pytest.approx(1.1)
    t.players[1].bet=.2;t.players[1].stack=0;t.players[2].active=True
    hero=t.players[2];t.players=[hero,t.players[0],t.players[1],*t.players[3:]]
    q=GameState(hero_cards="As Kd",hero_pos="UTG",preflop_line="unopened",pot=.7,stack=hero.stack,to_call=1,preflop_table=t)
    a=coach.analyze(q);assert ("call",1.) in {(k,sz) for k,sz,_,_ in a.all_actions} and ("call",.5) not in {(k,sz) for k,sz,_,_ in a.all_actions}

def test_live_short_stack_cannot_match_deep_chart():
    s=spot(100,n=6);s.preflop_table.players[2].active=True;s.preflop_table.players[2].stack=7.
    a=coach.analyze(s);assert a.preflop_context["engine"]=="модель стола" and a.preflop_context["matched"] is not True

def test_game_entry_carries_public_ledger_not_bot_cards():
    from poker_coach.engine import Game
    g=Game(n_players=6);g.new_hand();s=g.state(g.to_act)
    ledger=s.preflop_table
    assert len(ledger.players)==6 and sum(p.bet for p in ledger.players)==s.pot
    assert all("cards" not in p.model_dump() for p in ledger.players)
