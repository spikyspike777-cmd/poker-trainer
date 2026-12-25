"""Compare betting edges of the installed engine to the independent Rust ActionTree."""
from __future__ import annotations
from functools import lru_cache

NAMES=("fold","check","call","bet","raise","allin")
def label(k,x):
    return f"{k}:{round(100*x) if k not in ('fold','check','call') else 0}"
def native_tree(job, *, max_raises=1):
    from poker_coach.solver.rust_cfr import solver_rs
    if not hasattr(solver_rs,"audit_street"):
        raise RuntimeError("Rebuild native solver with audit_street")
    out={}
    @lru_cache(maxsize=None)
    def tree(pot,stack,street):
        return solver_rs.audit_street(pot,stack,[.5],max_raises if street==len(job["board"]) else 0,3.)
    def walk(pot,stack,st,node,path):
        kind,_actor,c,acts,children=tree(pot,stack,st)[node]
        if kind==2:
            if st<5 and stack>c[0]+1e-8:
                walk(pot+2*c[0],stack-c[0],st+1,0,path+"/next")
        elif kind==0:
            tags=[label(NAMES[k],v) for k,v in acts]
            out[path]=tags
            for tag,child in zip(tags,children,strict=True):
                walk(pot,stack,st,child,path+"/"+tag)
    walk(job["pot"],job["stack"],len(job["board"]),0,"root")
    return out

def difference(a,b):
    for path in sorted(a.keys() | b.keys(), key=lambda p:(p.count("/"),p)):
        if sorted(a.get(path,[])) != sorted(b.get(path,[])) or (path in a)!=(path in b):
            return dict(path=path,native=a.get(path),reference=b.get(path))
    return None

def validate_job(job):
    b=job["board"]
    if len(set(b))!=len(b): raise ValueError("duplicate board")
    for pos in ("oop","ip"):
        hands,w=job[pos],job["w_"+pos]
        ids=[tuple(sorted(h)) for h in hands]
        if len(set(ids))!=len(ids) or len(w)!=len(hands) or not all(0<x<=1 for x in w):raise ValueError("range/weight mismatch")
        if any(len(set(h))!=2 or set(b)&set(h) for h in hands):raise ValueError("blocked range")
