"""Парный эксперимент на замороженных флопах. Не переключает настройки приложения."""
import argparse
import json
from pathlib import Path
import statistics
from quality_cases import suite,digest
from quality_measure import measure,ref
from quality_report import quant,paired_p95_ci


def interpolate(points,x):
    """Interpolate inside observed support only, never extrapolate a speedup."""
    points=sorted(points)
    for observed,value in points:
        if observed==x:return value
    for (a,y),(b,z) in zip(points,points[1:]):
        if a<=x<=b and b>a:return y+(z-y)*(x-a)/(b-a)
    return None

def frontier(points):
    best=float("inf");out=[]
    for seconds,error in sorted(points):
        if error<best:
            out.append((seconds,error));best=error
    return out

def summary(rows,methods,draws,seed_count):
    out={};ids={r["id"] for r in rows}
    # All comparisons use the same positions and complete independent seed blocks.
    complete=sorted(i for i in ids if sum(r.get("action_ev_error") is not None for r in rows if r["id"]==i)==
                    len(methods)*len(draws)*seed_count)
    for method in methods:
        curve=[]
        for k in draws:
            cells=[[r for r in rows if r["id"]==i and r["method"]==method and r["draws"]==k] for i in complete]
            error=[statistics.mean(r["action_ev_error"] for r in block) for block in cells]
            timing=[statistics.median(r["seconds"] for r in block) for block in cells]
            loss=[statistics.mean(r["frequent_loss"] for r in block) for block in cells]
            gap=[statistics.mean(r["nashconv_half_pct"] for r in block) for block in cells]
            curve.append(dict(draws=k,n=len(cells),denominator=len(ids),time_p50=quant(timing,.5),
                              error_p95=quant(error,.95),loss_p95=quant(loss,.95),optimization_gap_p95=quant(gap,.95)))
        out[method]=curve
    if not complete:return dict(curves=out,comparable_positions=[],reason="нет полного пересечения")
    curves={m:frontier([(p["time_p50"],p["error_p95"]) for p in out[m]]) for m in methods}
    lo=max(min(x for x,y in vs) for vs in curves.values());hi=min(max(x for x,y in vs) for vs in curves.values())
    t=(lo+hi)/2 if hi>=lo else None
    tvals=[interpolate(curves[m],t) for m in methods] if t is not None else []
    inverse={m:[(y,x) for x,y in vs] for m,vs in curves.items()}
    lo=max(min(x for x,y in vs) for vs in inverse.values());hi=min(max(x for x,y in vs) for vs in inverse.values())
    err=(lo+hi)/2 if hi>=lo else None
    evals=[interpolate(inverse[m],err) for m in methods] if err is not None else []
    middle=draws[len(draws)//2]
    values=[[statistics.mean(r["action_ev_error"] for r in rows if r["method"]==m and r["id"]==i and r["draws"]==middle)
             for i in complete] for m in methods]
    return dict(curves=out,comparable_positions=complete,scheduled=len(ids),equal_time=dict(seconds=t,p95_errors=tvals),
                equal_error=dict(p95_error_pct_pot=err,seconds=evals),p95_delta_ci95_equal_draws=paired_p95_ci(*values),
                warning="Интерполяция только между измеренными точками; отсутствие пересечения не является ускорением.",
                default_changed=False)

def engine_hash():
    import hashlib
    root=Path(__file__).resolve().parents[1]
    return hashlib.sha256(b"".join((root/k).read_bytes() for k in ("poker_coach/solver/public_chance.py","poker_coach/solver/rust_cfr.py","tools/quality_measure.py","tools/ref_compare/src/main.rs","tools/ref_compare/Cargo.lock","solver_rs/src/lib.rs","solver_rs/src/flop.rs"))).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count",type=int,default=100);p.add_argument("--draws",nargs="+",type=int,default=[4,8,12])
    p.add_argument("--seeds",type=int,nargs="+",default=[29,137]);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reuse-rows",type=Path,help="Готовые наблюдения из того же эксперимента с совпадающими отпечатками")
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--split",default="development",choices=["development","heldout"])
    a=p.parse_args()
    if min([a.count,*a.draws])<1 or max(a.draws)>49 or len(set(a.seeds))<2:p.error("Нужны положительные бюджеты и хотя бы два независимых seed")
    jobs=[j for j in suite(a.split) if len(j["board"])==3][:a.count];rows=[];methods=["balanced","texture"]
    a.cache.mkdir(parents=True,exist_ok=True)
    import hashlib
    root=Path(__file__).parent
    version=hashlib.sha256((root/"ref_compare/src/main.rs").read_bytes()+(root/"ref_compare/Cargo.lock").read_bytes()).hexdigest()
    saved={}
    if a.reuse_rows:
        archive=json.loads(a.reuse_rows.read_text()); fingerprint=archive.get("engine_hash")
        if fingerprint!=engine_hash():raise ValueError("Исходники измерения не совпадают")
        for row in archive["rows"]:saved[(row["hash"],row["method"],row["draws"],row["seed"])]=row
    for j in jobs:
        path=a.cache/(digest([j,version,320])+".json")
        if not path.exists():
            reference=ref(dict(j,memory_limit_bytes=320*1024**2))
            path.write_text(json.dumps(reference))
        reference=json.loads(path.read_text())
        for k in a.draws:
            for index,seed in enumerate(a.seeds):
                # Alternate order within the pair to reduce thermal/cache order effects.
                for method in methods[::(-1 if index%2 else 1)]:
                    previous=saved.get((digest(j),method,k,seed))
                    if previous is not None:
                        rows.append(previous);continue
                    result=measure(j,k,False,320,sampling=method,seed=seed,reference=reference)
                    rows.append(dict(id=j["id"],hash=digest(j),method=method,draws=k,seed=seed,**result))
        print(j["id"],len(rows),"расчётов",flush=True)
    report=dict(summary=summary(rows,methods,a.draws,len(a.seeds)),rows=rows,methods=methods,seeds=a.seeds,engine_hash=engine_hash())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
if __name__=="__main__":main()
