"""Сравнить старую и экспериментальную абстракцию через обычный coach.analyze."""
import argparse,json,time
from pathlib import Path
from poker_coach import coach,session
from poker_coach.calculation import Calculation

def run():
    out=[]
    for n in (3,4,6,9):
        t=session.fresh(n);t.update(cards=['As','Kd'],board=['7c','5d','2h','Ts','Qc'],pot=9,call=0)
        for i,p in enumerate(t['seats']):p['stack']=8+3*i
        for flag in (False,True):
            st=session.state(t).model_copy(update={'calculation':Calculation(mode='fast',multiway_cfr=True,multiway_refine=flag)})
            start=time.perf_counter();a=coach.analyze(st);out.append(dict(seats=n,experimental=flag,time=time.perf_counter()-start,source=a.source,action=a.action,amount=a.amount,actions=a.all_actions,diagnostics=a.multiway_diagnostics,note=a.diagnostics))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);a=p.parse_args();Path(a.out).write_text(json.dumps(run(),ensure_ascii=False,indent=2)+'\n')
