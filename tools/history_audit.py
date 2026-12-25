"""Скрываем известные данные прошлого, не меняя решение и карты будущим исходом."""
import argparse
import json
from pathlib import Path
import statistics
from poker_coach import coach,hh
from poker_coach.calculation import Calculation
from poker_coach.solver.scenarios import needed,reconstruct
from poker_coach.session_profile import assess_move

def posterior(a):
    if not a.villain:return {}
    weights=a.villain.weights or [1.]*len(a.villain.combos);z=sum(weights) or 1.
    return {tuple(sorted(map(str,c))):w/z for c,w in zip(a.villain.combos,weights)}
def rm(state,ids):
    return state.model_copy(update={"history":[v for i,v in enumerate(state.history) if i not in ids],
                                   "history_amounts":[v for i,v in enumerate(state.history_amounts) if i not in ids]})
def masks(s):
    from poker_coach.state import PreflopLine
    pre=dict(infer_line=True,preflop_line=PreflopLine.HERO_OPEN_VILLAIN_CALL,preflop_actions=None,flop_start_pot=None,preflop_hero_paid=None)
    yield "префлоп",s.model_copy(update=pre)
    previous=[i for i,(street,actor,k) in enumerate(s.history) if street!=s.street]
    bet=next((i for i in previous if s.history[i][2] in ("bet","raise")),None)
    if bet is not None:yield "одна ставка",rm(s,{bet})
    if previous:
        street=s.history[previous[-1]][0]
        yield "улица",rm(s,{i for i in previous if s.history[i][0]==street})
    yield "всё до решения",rm(s,previous).model_copy(update=pre)
def run(paths,mode,limit):
    rows=[];missing=[];count=0
    for path in paths:
        for record in hh.split_hands(path.read_text()):
            hand=hh.parse_hand(record,calculation=Calculation(mode=mode),state_only=True)
            if not hand:continue
            for d in hand.decisions:
                s=d.state
                if not s or len(s.board)<4 or s.contest:continue
                a=coach.analyze(s);ref=posterior(a);count+=1
                for mask,q in masks(s):
                    b=coach.analyze(q);est=posterior(b);kind=b.action
                    total=(q.hero_invested+q.stack if kind=="allin" else b.amount if kind in ("bet","raise") else
                           q.hero_invested+min(q.to_call,q.stack) if kind=="call" else q.hero_invested)
                    _,loss,reason=assess_move(s,{"kind":kind,"to":total},a,coach.analyze)
                    rows.append(dict(hand=hand.hand_id,street=s.street,mask=mask,
                                     range_tv=.5*sum(abs(ref.get(k,0)-est.get(k,0)) for k in set(ref)|set(est)) if ref and est else None,
                                     advice_regret_bb=loss,skip=reason,scenarios=len(b.history_scenarios.get("scenarios",[]))))
                if count>=limit:break
            if count>=limit:break
        if count>=limit:break
    return dict(decisions=count,mode=mode,rows=rows,groups={k:{f:dict(n=len(v),denominator=len(group),median=statistics.median(v) if v else None)
              for f in ("range_tv","advice_regret_bb") for v in [[r[f] for r in group if r[f] is not None]]}
              for k in sorted({r["mask"] for r in rows}) for group in [[r for r in rows if r["mask"]==k]]},
              warning="Сравнение с полным разбором того же решения, а не с оптимальной игрой. Вскрытия в расчёт не передаются. Чужие активные столы не читаются.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("files",type=Path,nargs="+");p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=["fast","standard","accurate","maximum"],default="fast");p.add_argument("--limit",type=int,default=5)
    a=p.parse_args();a.out.write_text(json.dumps(run(a.files,a.mode,a.limit),indent=2,ensure_ascii=False)+"\n")
