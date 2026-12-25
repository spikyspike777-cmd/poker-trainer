"""Контроль 04: полное дерево порядка карт для небольших диапазонов и время всего solve."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import eval7
from poker_coach.calculation import Calculation
from poker_coach.solver import RustCFR,Spot


def cards(t):return [eval7.Card(x) for x in t.split()]
def run():
    b=cards("Qs Jh 2s")
    oop=[tuple(cards(x)) for x in ("As Ks","Ad Ah")]
    ip=[tuple(cards(x)) for x in ("Ac Kc","Qc Qd")]
    weights=[1.,.55]
    def make(k,method):
        return RustCFR(flop_cards=k,flop_sampling=method,flop_iterations=12,max_raises=0,
                       flop_sizes=(.5,),flop_turn_sizes=(.5,),flop_river_sizes=(.5,))
    # Future betting is enabled and checked, not merely terminal equity.
    rows=[]
    for method,k in [("balanced",49),("texture",49),("balanced",4),("texture",4),("balanced",12),("texture",12)]:
        solver=make(k,method); start=perf_counter()
        actions,freq,values,gap=solver.inspect(b,oop,ip,weights,weights,8.,8.,0)
        rows.append(dict(method=method,k=k,seconds=perf_counter()-start,actions=actions,ev=values,nashconv_half_bb=gap))
    oracle=rows[0]["ev"]
    for row in rows:
        row["max_abs_error_bb"]=max(abs(x-y) for a,b in zip(row["ev"],oracle) for x,y in zip(a,b))
    # Measure the actual high-level solve with independent validations, not a single inspect().
    example=Spot(hero=oop[0],board=b,hero_range=oop,villain_range=ip,pot=8.,stack=8.,hero_in_position=False,
                 hero_weights=weights,villain_weights=weights)
    end_to_end=[]
    for flag in (False,True):
        s=RustCFR.for_mode("fast").configured(Calculation(mode="fast",flop_texture=flag)); start=perf_counter()
        result=s.solve(example)
        end_to_end.append(dict(flop_texture=flag,seconds=perf_counter()-start,diagnostics=result.chance_diagnostics,
                               actions=[vars(a) for a in result.actions],optimization_gap_bb=result.gap_bb))
    return dict(control=rows,solve=end_to_end,note="Одна контролируемая задача с продолжением; это не оценка всей игры.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(),indent=2,ensure_ascii=False)+"\n")
