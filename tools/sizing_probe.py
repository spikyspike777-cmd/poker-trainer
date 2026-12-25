"""Ценность советов в одном более широком контрольном дереве, не GTO-гарантия."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import eval7
from poker_coach.calculation import Calculation
from poker_coach.solver import RustCFR,Spot


def cards(text):return [eval7.Card(x) for x in text.split()]
def run():
    sides=[[tuple(cards(h)) for h in hs] for hs in (("As Ks","Ad Ah","Qc Qd","Tc 8c"),("Ac Kc","7c 7h","Qh Qs","8d Td"))]
    weights=[[1,.7,.5,.4],[1,.55,.5,.3]]
    rows=[];names=["fold","check","call","bet","raise","allin"]
    for board in ["Js 9s 2d","Js 9s 2d 4c","Js 9s 2d 4c 5h"]:
        for node,stack,path,target in [("OOP",65.,[],None),("чек-рейз",65.,[(1,0),(3,4.)],None),
                                      ("ререйз",65.,[(3,4.),(3,9.)],18.73),("короткий олл-ин",12.,[(3,4.),(3,9.)],12.),
                                      ("овербет",80.,[],19.75)]:
            player=len(path)%2;pot=10.;b=cards(board)
            base=RustCFR.for_mode("fast")
            spot=Spot(hero=sides[player][0],board=b,hero_range=sides[player],villain_range=sides[1-player],
                      pot=pot,stack=stack,hero_in_position=bool(player),path=path,requested_size=target,
                      hero_weights=weights[player],villain_weights=weights[1-player])
            start=perf_counter();old=base.solve(spot);before=perf_counter()-start
            start=perf_counter();new=base.configured(Calculation(mode="fast",refine=True)).solve(spot);after=perf_counter()-start
            chosen=[max(a.actions,key=lambda x:x.freq) for a in (old,new)]
            aggressive=[x.amount for x in chosen if x.kind in ("bet","raise","allin")]
            high=max((v for k,v in path if k>=3),default=0.);pairs=[v for k,v in path if k>=3]
            minimum=min(stack,(high+max(1.,high-(pairs[-2] if len(pairs)>1 else 0.))))
            candidates=[]
            for x in [*aggressive,target,minimum,min(stack,max(minimum,.63*pot+high)),stack]:
                if x is not None and x>high and x not in candidates and len(candidates)<4:candidates.append(x)
            # Both recommendations are valued in exactly this tree. Its broader native
            # profile is a control for abstraction, not an external ground truth.
            wider=RustCFR.for_mode("accurate")
            extra=next((v for k,v in path if k>=3),0.)
            data=wider._run(b,sides,weights,pot,stack,extra,True,player,0,path,
                            requested_size=target,alternatives=tuple(candidates))
            ev={(names[k],round(to,5)):v for k,to,_,v in data[0]}
            losses=[max(ev.values())-ev[(x.kind,round(x.amount,5))] for x in chosen]
            rows.append(dict(street=len(b),node=node,target=target,base_seconds=before,refined_seconds=after,
                             actions=[x.kind+":"+str(x.amount) for x in chosen],regret_bb=losses,
                             broad_actions=list(map(str,ev)),events=new.sizing_events))
    return dict(rows=rows,denominator=len(rows),note="Учебные малые диапазоны: контрольная абстракция шире; измерение не валидирует диапазоны реальных игроков.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(),ensure_ascii=False,indent=2)+"\n")
