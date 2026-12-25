"""Offline gates for the independent, frozen multi-street benchmark."""
import collections
import json
from pathlib import Path
import subprocess
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from quality_cases import board_key,suite
from quality_tree import difference,native_tree,validate_job
from quality_report import group,paired
from compare_ref import REF
from poker_coach.solver.rust_cfr import solver_rs

def test_frozen_inputs():
    seen=set()
    for split,sizes in (("development",[100,50,50]),("heldout",[40,20,20])):
        jobs=list(suite(split))
        assert [sum(len(x["board"])==n for x in jobs) for n in (3,4,5)]==sizes
        for j in jobs:
            validate_job(j)
            signature=board_key(j["board"])
            assert signature not in seen;seen.add(signature)
        for street in (3,4,5):
            cells={(x["texture"],tuple(k for k,v in x["probe"])) for x in jobs if len(x["board"])==street}
            # A zero stack is encoded as an all-in raise, so more than one string may denote the same node.
            assert len(cells)>=16

def test_actual_raise_mutation_breaks_tree():
    if not REF.exists() or not hasattr(solver_rs,"audit_street"):pytest.skip("build locked reference and native backend")
    j=next(x for x in suite("development") if len(x["board"])==3 and x["spr"]==3)
    r=json.loads(subprocess.check_output([str(REF)],input=json.dumps([dict(j,tree_only=True)]).encode()))[0]["tree"]
    assert difference(native_tree(j),r) is None
    d=difference(native_tree(j,max_raises=0),r)
    assert "/bet:" in d["path"] and any("raise" in a for a in d["reference"])
    native=native_tree(j)
    # Force a different future policy on the INDEPENDENT builder, not in the JSON comparator.
    altered=dict(j,tree_only=True,audit_caps=False,raises="",future_raises="2x",add_allin=0.)
    baseline=dict(altered,future_raises="")
    a,b=json.loads(subprocess.check_output([str(REF)],input=json.dumps([baseline,altered]).encode()))
    delta=difference(a["tree"],b["tree"])
    assert "/next/" in delta["path"]

def test_paired_coverage_unknown_is_not_zero():
    rows=[dict(id="a",hash="1",app_loss=.2),dict(id="b",hash="2",app_skip="off tree")]
    g=group(rows)
    assert g["app_loss"]["n"]==1 and g["app_loss"]["denominator"]==2
    assert g["app_loss"]["median"]==.2 and g["reasons"]=={"off tree":1}
    r=dict(rows=rows,settings={})
    assert paired(r,r)["app_loss"]["delta_median"]==0
    with pytest.raises(ValueError):paired(r,dict(rows=[dict(id="a",hash="3")],settings={}))
    swapped=dict(rows=[dict(id="a",hash="1"),dict(id="b",hash="2",app_loss=20)],settings={})
    assert paired(r,swapped)["app_loss"]["lost_ids"]==["a"]
