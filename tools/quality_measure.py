"""One position per process: independent tree, reach-corrected EV and peak RSS."""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import time

import eval7
import numpy as np
from compare_ref import REF
from quality_tree import difference, native_tree, validate_job, label
from poker_coach import coach
from poker_coach.calculation import Calculation
from poker_coach.solver import RustCFR
from poker_coach.state import GameState


def ref(job):
    return json.loads(subprocess.check_output([str(REF)],input=json.dumps([job]).encode()))[0]

def rss_mb(who):
    # Linux reports KiB, Darwin reports bytes. CI runs Linux.
    return resource.getrusage(who).ru_maxrss / (1024**2 if sys.platform=="darwin" else 1024)

def get_metric(job, measured, reference, hero, native_reach):
    acts, freq, ev, gap = measured
    node=reference["probe"]
    keys=lambda rows: [label(k,v) for k,v in rows]
    na,ra=keys(acts),keys(node["actions"])
    if set(na)!=set(ra):raise ValueError(f"probe actions differ: {na}, {ra}")
    index=[ra.index(k) for k in na]
    ids=[tuple(sorted(h)) for h in node["hands"]]
    private=[tuple(sorted(h)) for h in job[hero]]
    if set(ids)!=set(private):raise ValueError("reference private cards differ")
    permutation=[ids.index(h) for h in private]
    for i,ni in enumerate(permutation):
        if not job["probe"] and abs(node["weights"][ni]-job["w_"+hero][i])>1e-5:
            raise ValueError("reference starting weight differs")
    w=np.asarray(node["reach"])[permutation]
    m=w>1e-12
    # A conditional native EV for an unreachable hand is not an observation.
    if native_reach is not None: m &= np.asarray(native_reach)>1e-12
    total=len(m); observed=int(np.sum(m))
    if not observed:return dict(skip="zero joint reach at probe",hands_seen=0,hands_total=total)
    weights=w[m];weights=weights/weights.sum(); scale=100/job["pot"]
    theirs=np.array(node["ev"])[index][:,permutation][:,m]
    ours=np.array(ev)[:,m]+node["paid"]  # Rust raw EV has its origin at the start of this street.
    policy=np.array(freq)[:,m]
    other=np.array(node["strategy"])[index][:,permutation][:,m]
    ids2=np.arange(observed)
    choice=np.argmax(policy,axis=0)
    eloss=np.max(theirs,axis=0)-theirs[choice,ids2]
    # Compare values of actions and policies separately. Sign convention: larger is better.
    wrong=(eloss*scale>1.0); material=(np.ptp(theirs,axis=0)*scale>1.0)
    result=dict(hands_seen=observed,hands_total=total,
                action_ev_error=float(np.dot(np.mean(np.abs(ours-theirs),axis=0),weights)*scale),
                policy_ev_error=float(np.dot(abs(np.sum(policy*ours,axis=0)-np.sum(other*theirs,axis=0)),weights)*scale),
                frequent_loss=float(np.dot(eloss,weights)*scale),
                material_miss_n=int(np.sum(wrong & material)),material_miss_d=int(np.sum(material)),
                nashconv_half_pct=float(gap*scale),ref_nashconv_half_pct=reference["exploitability_bb"]*scale)
    return result

def app_decision(job,result, hero, refnode, deck):
    from poker_coach.state import PreflopLine as L
    player=0 if hero=="oop" else 1
    # Selecting a fixed, positive-reach private hand measures the actual decision delivered
    # to the user (which has its own ranges/tree). It is priced only at an exact reference edge.
    reachable=[i for i,w in enumerate(refnode["reach"]) if w>1e-12]
    if not reachable:return dict(app_skip="reference zero reach")
    import hashlib, random
    seed=int.from_bytes(hashlib.sha256(job["id"].encode()).digest()[:8],"big")
    rng=random.Random(seed)
    reach=[refnode["reach"][i] for i in reachable]
    h=rng.choices(reachable,weights=reach,k=1)[0]
    c=[0.,0.];history=[];amounts=[]
    for i,(k,v) in enumerate(job["probe"]):
        actor=i%2; kind=k if k not in ("allin",) else "raise" if max(c) else "bet"
        history.append((["flop","turn","river"][len(job["board"])-3],"hero" if actor==player else "villain",kind))
        amounts.append(v if kind in ("bet","raise") else 0)
        if kind in ("bet","raise"):c[actor]=v
    line=(L.HERO_3BET_VILLAIN_CALL if player==0 else L.VILLAIN_3BET_HERO_CALL) if job["preflop"]=="3bet" else (L.VILLAIN_OPEN_HERO_CALL if player==0 else L.HERO_OPEN_VILLAIN_CALL)
    s=GameState(hero_cards=[str(deck[x]) for x in refnode["hands"][h]],board=[str(deck[x]) for x in job["board"]],
                hero_pos=("BB","BTN")[player],villain_pos=("BTN","BB")[player],preflop_line=line,
                pot=job["pot"]+sum(c),stack=job["stack"]-c[player],hero_invested=c[player],to_call=max(c)-c[player],
                history=history,history_amounts=amounts,calculation=Calculation(mode="fast",rake_pct=job["rake_pct"],cap_bb=job["cap_bb"]))
    # fast_mode suppresses retrospective street re-solving; select Fast in both model and analysis.
    a=coach.analyze(s,fast=True); key=label(a.action,job["stack"] if a.action=="allin" else a.amount or 0)
    labels=[label(k,v) for k,v in refnode["actions"]]
    metadata=dict(app_action=key,app_source=a.source,app_hand=s.hero_cards,app_reference_range=job["range_source"],app_hand_probability=refnode["reach"][h]/sum(reach),app_hand_seed=seed)
    if key not in labels:return dict(**metadata,app_skip="application action size absent in reference tree")
    values=[row[h] for row in refnode["ev"]]
    return dict(**metadata,app_loss=100*(max(values)-values[labels.index(key)])/job["pot"])

def measure(job,draws=8,with_app=True,memory_mb=320, *, sampling="balanced",seed=0,reference=None,
            nested=True,flop_iterations=32):
    validate_job(job)
    gate=difference(native_tree(job),ref(dict(job,tree_only=True))["tree"])
    if gate:return dict(skip="tree mismatch",first_branch=gate)
    start=time.monotonic()
    if reference is None:reference=ref(dict(job,memory_limit_bytes=int(memory_mb*1024**2)))
    if "skip" in reference:return reference
    if "probe" not in reference:return dict(skip="probe missing after path replay")
    ref_seconds=time.monotonic()-start
    deck=eval7.Deck().cards
    cards=lambda h:[deck[x] for x in h]
    hs=[[tuple(cards(h)) for h in job[pos]] for pos in ("oop","ip")]
    path=[(1,0) if k=="check" else (3,v) for k,v in job["probe"]]
    player=len(path)%2; hero=("oop","ip")[player]
    solver=RustCFR(bet_sizes=(.5,),turn_sizes=(.5,),flop_sizes=(.5,),max_raises=1,
                   turn_river_sizes=(.5,),flop_turn_sizes=(.5,),flop_river_sizes=(.5,),turn_river_raises=0,
                   iterations=96,turn_iterations=48,flop_iterations=flop_iterations,flop_cards=draws,flop_sampling=sampling)
    solver.flop_seed=seed
    solver.nested=nested
    solver.alternate=True;solver.exact_flop=True;solver.audit_rake=(job["rake_pct"]/100,job["cap_bb"])
    args=(cards(job["board"]),*hs,job["w_oop"],job["w_ip"],job["pot"],job["stack"])
    start=time.monotonic()
    value=solver.inspect(*args,player=player,path=path)
    reach=solver.reach_after(*args,path=path) if path else (job["w_oop"],job["w_ip"])
    from poker_coach.solver.rust_cfr import hand_values
    hv=hand_values(hs[player],hs[1-player],reach[player],reach[1-player],value[1],value[2])
    joint=[hv.get(str(a)+str(b),(0,0))[0] for a,b in hs[player]]
    result=get_metric(job,value,reference,hero,joint)
    result.update(seconds=time.monotonic()-start,ref_seconds=ref_seconds,reference_alloc_bytes=reference["reference_alloc_bytes"])
    if with_app and not result.get("skip"):result.update(app_decision(job,result,hero,reference["probe"],deck))
    result.update(peak_mb=rss_mb(resource.RUSAGE_SELF),ref_peak_mb=rss_mb(resource.RUSAGE_CHILDREN))
    return result
