from copy import deepcopy
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import frame_audit as f
def row(i="one",split="test"):
    return dict(id=i,source="mock",origin="real",theme="t",client="test",table=None,hand=None,session=None,split=split,
                rules="NLHE",width=100,height=100,scale=1,seats=6,labels="проверка",verified=True,independent=True,
                truth=f.complete({"pot":f.obs(10),"call":f.obs(0),"board":f.obs(status="absent")}),pred={"pot":f.obs(11,confidence=.93),"call":f.obs()})
def test_all_denominators_and_zero_are_distinct():
    j=f.summarize([row()]);g=j["groups"][0];p=g["fields"]["pot"];c=g["fields"]["call"]
    assert(p["all_frames"],p["labelled"],p["visible"],p["wrong_high_score"])==(1,1,1,1)
    assert c["visible"]==1 and c["misses"]==1 and g["fields"]["ante"]["labelled"]==0
    assert g["full_state_correct"]==0 and g["manual_field_corrections_median"] is None
def test_split_duplicates_and_transforms():
    a=row();b=row("two","train");b["sha256"]=a["sha256"]="abc"
    with pytest.raises(ValueError):f.summarize([a,b])
    b=dict(a,id="two",origin="transform",width=50,root_frame="one")
    r=f.summarize([a,b]);assert r["unique"]==1 and r["transformation_groups"][0]["size"][0]==50
    c=dict(a,id="three",split="train",session="other",theme_holdout=True)
    with pytest.raises(ValueError):f.summarize([a,c])
def test_ev_requires_paired_same_unit_tree_and_trusted_inputs():
    a=row();ev=dict(origin="текущее решение",unit="BB",inputs_verified=True,same_action_tree=True,
                   confirmed_action="call",ocr_action="fold",confirmed_tree_action_ev={"call":8.,"fold":0.})
    a["paired_confirmed_loss"]=ev;r=f.metrics([a]);assert r["ev_loss_bb"]==dict(n=1,denominator=1,median=8.)
    for k,v in (("unit","приз."),("inputs_verified",False),("same_action_tree",False),("ocr_action","bet")):
        b=deepcopy(a);b["paired_confirmed_loss"][k]=v;assert f.metrics([b])["ev_loss_bb"]["n"]==0
def test_production_reader_never_receives_labels_or_future(tmp_path,monkeypatch):
    from PIL import Image
    from poker_coach import vision
    import json
    a=row();a.update(local_image="now.png",notes="do not send",width=8,height=6,hand="blind")
    Image.new("RGB",(8,6),(23,11,7)).save(tmp_path/"now.png")
    p=tmp_path/"manifest.json";p.write_text(json.dumps({"frames":[a]}));calls=[]
    def spy(rgb,*,ocr):
        calls.append((rgb.shape,tuple(rgb[0,0])));return vision.Reading()
    monkeypatch.setattr(vision,"read",spy);r=f.evaluate(p,tmp_path)
    assert calls==[((6,8,3),(23,11,7))] and "notes" not in repr(r)
