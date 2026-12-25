import pytest
from poker_coach.solver.sizing import joint_weights,plan
from poker_coach import coach
from poker_coach.state import GameState
from poker_coach.calculation import Calculation

def test_joint_reach_contains_both_policies_and_blockers():
    h=[(1,2),(3,4)];v=[(2,5),(6,7)]
    assert joint_weights(h,v,[1,1],[1,1])==[1,2]
    assert sum(joint_weights(h,v,[.001,.001],[1,1])) == pytest.approx(.003)

def test_live_budgets_and_required_size():
    acts=[(0,4,.1,0),(2,9,.2,1),(4,16,.7,2)]
    kw=dict(acts=acts,path=[(3,4),(3,9)],pot=10,stack=90,street=4,reach=.6,width=5,draws=4,requested=16)
    extra,rows=plan(**kw)
    assert len(extra)<=2 and all(14<=x<=90 for x in extra)
    assert rows[0]["status"]=="обязательный"
    e,rows=plan(**kw,byte_budget=1)
    assert not e and any("бюджет" in r["reason"] for r in rows)
    # Turn must account for all 48 rivers even with a small configured flop budget.
    assert max(r.get("estimated_nodes",0) for r in rows)==8*(1+48*5)
    e,rows=plan(**dict(kw,reach=.001))
    assert not e and any("редко" in r["reason"] for r in rows)
    assert rows[0]["status"]=="обязательный"

def test_illegal_user_size_keeps_river_solution():
    s=GameState(hero_cards="As Ks", board="Js 9s 2d 4c 5h",hero_pos="BB",villain_pos="BTN",
                pot=21.6,stack=65.9,hero_invested=4.1,to_call=5.4,preflop_line="villain_open_hero_call",
                history=[("river","hero","bet"),("river","villain","raise")],history_amounts=[4.1,9.5],
                calculation=Calculation(mode="fast"))
    before=s.model_dump()
    base=coach.analyze(s);bad=coach.analyze(s.model_copy(update={"requested_size":10.2}))
    assert base.all_actions==bad.all_actions and bad.sizing_events[-1]["status"]=="отклонён"
    assert "14.9" in bad.sizing_events[-1]["reason"] and s.model_dump()==before


def test_missing_raise_is_not_evidence_against_a_raise():
    import eval7
    from poker_coach.solver import RustCFR,Spot
    if not RustCFR.available():pytest.skip("нужен Rust")
    c=lambda text:[eval7.Card(x) for x in text.split()]
    h=[tuple(c(x)) for x in ("6c 8c","Td Jd","As Qh","5c 5s")]
    v=[tuple(c(x)) for x in ("4h 6h","9d 9h","Ac Tc","Kd Qd")]
    spot=Spot(h[0],c("9c 7s 5d 3c 2h"),h,v,8.,45.,False,path=[(3,4.),(3,8.)],
              hero_weights=[.4,.8,.7,.5],villain_weights=[.7,.9,.4,.6])
    solver=RustCFR.for_mode("fast")
    a=solver.solve(spot)
    b=solver.configured(Calculation(mode="fast",refine=True)).solve(spot)
    assert {x.kind for x in a.actions}=={"fold","call"}
    values={x.kind:x.ev for x in b.actions}
    assert values["raise"]>values["call"] and any(e["node_reach"]>.01 for e in b.sizing_events)
