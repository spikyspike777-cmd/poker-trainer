"""Frozen position-wise audit; --baseline compares the same private inputs, not cohorts."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from quality_cases import digest, suite, SEEDS

FIELDS=("action_ev_error","policy_ev_error","frequent_loss","app_loss","nashconv_half_pct","ref_nashconv_half_pct","seconds","ref_seconds","peak_mb","ref_peak_mb")
def quant(values,q):
    s=sorted(values)
    if not s:return None
    x=(len(s)-1)*q;i=int(x)
    return s[i]+(s[min(i+1,len(s)-1)]-s[i])*(x-i)

def interval(values,seed=3003,q=.5):
    if not values:return None
    rng=random.Random(seed)
    boot=[quant(rng.choices(values,k=len(values)),q) for _ in range(600)]
    return [quant(boot,.025),quant(boot,.975)]
def group(rows):
    out={}
    for key in FIELDS:
        vals=[r[key] for r in rows if key in r]
        out[key]=dict(n=len(vals),denominator=len(rows),median=quant(vals,.5),p95=quant(vals,.95),median_ci95=interval(vals),p95_ci95=interval(vals,q=.95))
    out["material_miss"]=dict(n=sum(r.get("material_miss_n",0) for r in rows),denominator=sum(r.get("material_miss_d",0) for r in rows),
                              definition="hands with >1% pot loss divided by reachable hands whose reference EV spread exceeds 1% pot")
    out["hands"]=dict(n=sum(r.get("hands_seen",0) for r in rows),denominator=sum(r.get("hands_total",0) for r in rows))
    out["reasons"]=dict(Counter(r[k] for r in rows for k in ("skip","app_skip") if k in r))
    return out

def paired_p95_ci(x,y):
    if not x:return None
    rng=random.Random(3017);diff=[]
    for _ in range(600):
        ids=rng.choices(range(len(x)),k=len(x))
        diff.append(quant([y[i] for i in ids],.95)-quant([x[i] for i in ids],.95))
    return [quant(diff,.025),quant(diff,.975)]

def paired(old,new):
    a={r["id"]:r for r in old["rows"]};b={r["id"]:r for r in new["rows"]}
    if a.keys()!=b.keys() or any(a[k]["hash"]!=b[k]["hash"] for k in a):raise ValueError("unpaired input fingerprint")
    if old["settings"]!=new["settings"]:raise ValueError("unpaired benchmark settings")
    results={}
    for f in FIELDS:
        ids=[i for i in a if f in a[i] and f in b[i]]
        x,y=[a[i][f] for i in ids],[b[i][f] for i in ids]
        delta=[v-u for u,v in zip(x,y)]
        missing=[i for i in a if f in a[i] and f not in b[i]]
        results[f]=dict(n=len(delta),denominator=len(a),lost_ids=missing,delta_median=quant(delta,.5),ci95=interval(delta),
                        p95_delta=quant(y,.95)-quant(x,.95) if x else None,p95_delta_ci95=paired_p95_ci(x,y))
    return results

def run(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SEEDS,default="development");p.add_argument("--case")
    p.add_argument("--smoke",action="store_true");p.add_argument("--tree-only",action="store_true")
    p.add_argument("--draws",type=int,default=8);p.add_argument("--timeout",type=float,default=240)
    p.add_argument("--memory-mb",type=int,default=320);p.add_argument("--no-app",action="store_true")
    p.add_argument("--report",type=Path);p.add_argument("--baseline",type=Path);p.add_argument("--worker",action="store_true")
    args=p.parse_args(argv)
    if args.worker:
        from quality_measure import measure,ref
        from quality_tree import difference,native_tree
        j=json.load(sys.stdin)
        if args.tree_only:
            gate=difference(native_tree(j),ref(dict(j,tree_only=True))["tree"])
            result=dict(skip="tree mismatch",first_branch=gate) if gate else dict(verified_tree=True)
        else:result=measure(j,args.draws,not args.no_app,args.memory_mb)
        print(json.dumps(result,allow_nan=False));return
    if not args.report:p.error("--report required")
    if not(args.timeout>0 and args.memory_mb>0 and args.draws>0):p.error("positive budgets required")
    start_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    jobs=list(suite(args.split))
    if args.case:
        jobs=[j for j in jobs if j["id"]==args.case]
        if not jobs:p.error("unknown --case")
    elif args.smoke:
        indices={3:{0,1},4:{0,2},5:{1,3}}
        jobs=[j for j in jobs if int(j["id"].split("-")[-1]) in indices[len(j["board"])]]
    subprocess_env=dict(os.environ,OPENBLAS_NUM_THREADS="1",RAYON_NUM_THREADS=os.environ.get("RAYON_NUM_THREADS","2"))
    rows=[]
    for j in jobs:
        cmd=[sys.executable,__file__,"--worker","--draws",str(args.draws),"--memory-mb",str(args.memory_mb)]
        if args.no_app:cmd.append("--no-app")
        if args.tree_only:cmd.append("--tree-only")
        from quality_measure import REF
        if not REF.is_file():raise RuntimeError("build tools/ref_compare with --locked first")
        start=time.monotonic()
        try:
            # One subprocess per spot gives genuine (not cumulative) peak RSS and independent timeout.
            with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                  text=True,start_new_session=True,env=subprocess_env) as proc:
                try:stdout,stderr=proc.communicate(input=json.dumps(j),timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    import signal
                    os.killpg(proc.pid,signal.SIGKILL);proc.communicate();raise
                if proc.returncode:result=dict(skip="worker failed",detail=stderr[-1600:])
                else:result=json.loads(stdout)
        except subprocess.TimeoutExpired:result=dict(skip="wall-time limit")
        row=dict(id=j["id"],hash=digest(j),street=len(j["board"]),spr=j["spr"],texture=j["texture"],preflop=j["preflop"],
                 range_source=j["range_source"],node=("oop-root","ip-check","ip-vs-bet","oop-vs-raise")[0 if not j["probe"] else
                 1 if j["probe"][0][0]=="check" else min(3,len(j["probe"])+1)],wall=time.monotonic()-start,**result)
        rows.append(row)
        print(j["id"],row.get("skip","ok"),round(row["wall"],2),flush=True)
    from poker_coach.solver.rust_cfr import solver_rs
    import re
    lock=(Path(__file__).parent/"ref_compare/Cargo.lock").read_text()
    ref_rev=re.search(r'postflop-solver[^\n]*#([a-f0-9]{40})',lock).group(1)
    report=dict(schema=1,split=args.split,seed=SEEDS[args.split],native_revision=solver_rs.SOLVER_REVISION,
                ref_revision=ref_rev,native_commit=start_commit,
                settings=dict(draws=args.draws,memory_mb=args.memory_mb,timeout=args.timeout,no_app=args.no_app,tree_only=args.tree_only),
                warning="½ NashConv описывает оптимизацию внутри дерева; ошибка EV измеряет расхождение двух движков. Ни одна величина не подтверждает достоверность исходных диапазонов.",
                evaluated=sum("skip" not in r for r in rows),scheduled=len(rows),groups={"all":group(rows)},rows=rows)
    for k in ("street","node","range_source","spr","texture","preflop"):
        for v in sorted({r[k] for r in rows}):report["groups"][f"{k}={v}"]=group([r for r in rows if r[k]==v])
    report["worst"]={}
    for metric in ("app_loss","frequent_loss","action_ev_error"):
        report["worst"][metric]=[dict(id=r["id"],value=r[metric],reproduce=f"PYTHONPATH=. python tools/solver_suite.py quality --split {args.split} --case {r['id']} --draws {args.draws} --report replay.json")
                                  for r in sorted((r for r in rows if metric in r),key=lambda x:-x[metric])[:10]]
    if args.baseline:report["paired"]=paired(json.loads(args.baseline.read_text()),report)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    fatal=any(r.get("skip") in ("tree mismatch","worker failed","wall-time limit") for r in rows)
    if fatal:raise SystemExit(2)
    if args.baseline:
        for k in ("action_ev_error","frequent_loss","app_loss"):
            before=json.loads(args.baseline.read_text())["groups"]["all"][k]
            current=report["groups"]["all"][k]; ci=report["paired"][k]["ci95"]
            diff=report["paired"][k]; tail=diff["p95_delta_ci95"]
            if diff["lost_ids"] or current["n"]<before["n"] or (ci and ci[0]>.05) or (tail and tail[0]>.05):
                raise SystemExit(f"Regression: {k}; paired 95% CI {ci}; coverage {current['n']}/{before['n']}")

if __name__=="__main__":run()
