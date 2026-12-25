"""Офлайн-аудит проверенных полей. Никаких ников, чата, путей и картинок в отчёте."""
import argparse,hashlib,json,math,statistics
from collections import defaultdict,Counter
from pathlib import Path
from itertools import combinations
FIELDS=("role","hero","board","dealer","active","visible_hand_mask","visible_card_seats","hero_stack","stacks","bets","pot","actions","call","unit","sb","bb","ante")
STATUSES={"value","absent","invisible","unlabelled"}
def obs(value=None,status=None,confidence=None):
    return {"status":status or ("invisible" if value is None else "value"),"value":value,"confidence":confidence}
def complete(data):
    return {f:data.get(f,obs(status="unlabelled")) for f in FIELDS}
def fingerprints(path):
    from PIL import Image,ImageOps
    raw=Path(path).read_bytes()
    with Image.open(path) as im:
        im=ImageOps.grayscale(im);normal=im.resize((96,54))
        return hashlib.sha256(raw).hexdigest(),hashlib.sha256(normal.tobytes()).hexdigest(),im.size
def validate(frames):
    ids=set();group={};hashes={};roles={}
    for x in frames:
        for k in ("id","source","origin","theme","client","split","session","table","hand","width","height","scale","seats","rules","labels","truth","verified","independent"):
            if k not in x:raise ValueError("Нет поля "+k)
        if x["origin"]=="transform" and not x.get("root_frame"):raise ValueError("У преобразованного кадра нет оригинала")
        if x["id"] in ids:raise ValueError("Повтор ID кадра")
        ids.add(x["id"])
        # If session boundaries are unknown, treat this full source as a single group.
        session=(x["source"],x["session"] or "неразделённый источник")
        if group.setdefault(session,x["split"])!=x["split"]:raise ValueError("Одна сессия попала в разные части")
        if x.get("theme_holdout"):roles[x["theme"]]="heldout"
        for h in (x["id"],x.get("sha256"),x.get("pixel_hash"),x.get("root_frame")):
            if h and hashes.setdefault(h,x["split"])!=x["split"]:raise ValueError("Дубликат/вариант попал в разные части")
        if set(x["truth"])-set(FIELDS):raise ValueError("Неизвестное поле разметки")
        for f,v in x["truth"].items():
            if v.get("status") not in STATUSES or (v["status"]=="value")!=(v.get("value") is not None):raise ValueError("Неверное состояние разметки "+f)
    for x in frames:
        if roles.get(x["theme"]) and (x["split"]!="heldout" or x.get("used_for_training")):
            raise ValueError("Тема переноса пересекается с обучением")
def same(field,t,p):
    if t["status"]!=p["status"]:return False
    if t["status"]!="value":return True
    a,b=t.get("value"),p.get("value")
    if field=="dealer" and isinstance(a,list) and isinstance(b,list) and len(a)==2 and len(b)==2:
        return math.dist(a,b)<.038 # нормализованные XY, фиксировано до проверки
    if field in ("pot","bb","ante","call") and all(isinstance(z,(int,float)) for z in (a,b)):return abs(a-b)<1e-5
    if field=="hero":return sorted(a)==sorted(b)
    if field=="actions":return sorted(a)==sorted(b)
    return a==b
def actionable(t):
    # Unknown is a valid annotation but cannot make a playable decision state.
    critical=("role","hero","pot","hero_stack","actions","call","unit","bb","dealer","active","stacks","bets")
    return (all(t[f]["status"]=="value" for f in critical) and bool(t["hero"]["value"])
            and bool(t["actions"]["value"]) and t["role"]["value"]=="игрок"
            and t["board"]["status"] in ("value","absent") and t["ante"]["status"] in ("value","absent"))

def metrics(rows):
    results={}
    for f in FIELDS:
        all_den=len(rows);labeled=nonempty=n_ok=ok_visible=miss=confwrong=scored=high=0
        bins=defaultdict(list)
        for r in rows:
            t=complete(r["truth"])[f];p=r["pred"].get(f,obs())
            if t["status"]=="unlabelled":continue
            labeled+=1;match=same(f,t,p);n_ok+=match
            if t["status"]=="value":
                nonempty+=1;ok_visible+=match;miss+=p["status"]!="value"
            if p.get("confidence") is not None:
                scored+=1
                c=float(p["confidence"]);bins["<0.8" if c<.8 else "0.8–0.95" if c<.95 else "≥0.95"].append((c,int(match)))
                if p["confidence"]>=.8:high+=1;confwrong+=not match
        results[f]=dict(correct=n_ok,labelled=labeled,all_frames=all_den,visible_correct=ok_visible,visible=nonempty,misses=miss,
                        wrong_high_score=confwrong,confidence_available=scored,above_threshold=high,score_threshold=.8,score_bins={k:dict(n=len(v),mean_score=statistics.mean(i[0] for i in v),observed_accuracy=statistics.mean(i[1] for i in v)) for k,v in bins.items()})
    numeric_seats={}
    for f in ("stacks","bets"):
        correct=den=missing=unknown=unknown_as_zero=0
        for r in rows:
            expected=complete(r["truth"])[f]
            if expected["status"]!="value" or not isinstance(expected["value"],list):continue
            got=r["pred"].get(f,obs()).get("value") or []
            for i,val in enumerate(expected["value"]):
                read=got[i] if i<len(got) else None
                if val is None:unknown+=1;unknown_as_zero+=read==0;continue
                den+=1;missing+=read is None;correct+=read==val
        numeric_seats[f]=dict(correct=correct,visible=den,misses=missing,unknown=unknown,unknown_misread_as_zero=unknown_as_zero)
    full=[];edits=[];loss=[];partial=[];eligible=0
    for r in rows:
        t=complete(r["truth"]);known=[f for f in FIELDS if t[f]["status"]!="unlabelled"]
        errors=sum(not same(f,t[f],r["pred"].get(f,obs())) for f in known)
        if known:partial.append(errors)
        if len(known)==len(FIELDS) and actionable(t):
            full.append(not errors);edits.append(errors)
        v=r.get("paired_confirmed_loss")
        if v and v.get("origin")=="текущее решение" and v.get("unit")=="BB" and v.get("inputs_verified") and v.get("same_action_tree"):
            ev=v.get("confirmed_tree_action_ev",{})
            if v.get("ocr_action") in ev and v.get("confirmed_action") in ev:
                loss.append(ev[v["confirmed_action"]]-ev[v["ocr_action"]])
    return dict(n=len(rows),fields=results,seat_numbers=numeric_seats,all_fields_annotated=sum(all(v['status']!='unlabelled' for v in complete(r['truth']).values()) for r in rows),real_frames=sum(r["origin"]=="real" for r in rows),
                rechecked_frames=sum(r.get("verified",False) for r in rows),fully_labelled=len(full),full_state_correct=sum(full),manual_field_corrections_median=statistics.median(edits) if edits else None,
                known_fields_corrections_median=statistics.median(partial) if partial else None,corrections_unit="группы полей; список стеков считается одним полем",
                ev_loss_bb=dict(n=len(loss),denominator=len(rows),median=statistics.median(loss) if loss else None))
def reading(r,w,h):
    seats=list(r.seats);order=sorted(seats,key=lambda s:math.atan2(s.y-h/2,s.x-w/2))
    if order:
        # External seat index: bottom centre, then clockwise on screen toward the left.
        anchor=max(range(len(order)),key=lambda i:order[i].y-.12*abs(order[i].x-w/2))
        order=order[anchor:]+order[:anchor]
    role="наблюдатель" if r.observer else "игрок" if r.hero else None
    d=[s for s in seats if s.dealer]
    def seat_values(func):
        return [func(s) for s in order] if order else None
    confidence=min((x.score for x in r.cards),default=None)
    result=dict(role=obs(role),hero=obs(sorted(r.hero) if r.hero else None,confidence=confidence),board=obs(r.board,"value" if r.board else "absent",confidence),
                dealer=obs([d[0].x/w,d[0].y/h] if len(d)==1 else None),active=obs(seat_values(lambda s:s.active)),
                visible_hand_mask=obs([i for i,s in enumerate(order) if s.active] if order else None),visible_card_seats=obs(len([s for s in order if s.active]) if order else None),hero_stack=obs(r.stack),
                stacks=obs(seat_values(lambda s:s.stack)),bets=obs(seat_values(lambda s:s.bet)),pot=obs(r.pot,confidence=r.pot_score or None),
                actions=obs(sorted(r.actions)) if r.actions else obs(status="absent" if getattr(r,"controls_seen",False) else "invisible"),call=obs(r.to_call),unit=obs(getattr(r,"unit",None)),sb=obs(getattr(r,"small_blind",None)),bb=obs(r.blind),ante=obs(r.ante))
    for key in ('unit','bb','sb','pot','hero_stack','call','ante'):
        raw=[e['score'] for e in r.field_evidence.get(key,[]) if e['value']==result[key].get('value') and e.get('score') is not None]
        if raw:result[key]['confidence']=min(raw)
    return result
def summarize(rows):
    validate(rows);dedup=[];removed=[];parents={}
    def root(x):
        while parents.setdefault(x,x)!=x:
            parents[x]=parents[parents[x]];x=parents[x]
        return x
    for r in rows:
        k=root(r["id"])
        for v in (r.get("root_frame"),r.get("sha256"),r.get("pixel_hash")):
            if v:parents[root(v)]=k
    seen=set()
    for r in sorted(rows,key=lambda x:(x["origin"]!="real",not x["verified"],x["id"])):
        k=root(r["id"])
        if k in seen:removed.append(r["id"]);continue
        seen.add(k);dedup.append(r)
    groups=defaultdict(list)
    for r in dedup:
        groups[(r["origin"],r["theme"],r["width"],r["height"])].append(r)
    eligible=[r for r in dedup if r["origin"]=="real" and r["rules"]=="NLHE" and r["verified"] and r["independent"]
              and actionable(complete(r["truth"])) and all(t["status"]!="unlabelled" for t in complete(r["truth"]).values())]
    transformed=defaultdict(list)
    for r in rows:
        if r["origin"]=="transform":transformed[(r["theme"],r["width"],r["height"])].append(r)
    return dict(schema=1,scheduled=len(rows),unique=len(dedup),removed=removed,real_independent_fully_verified=len(eligible),
                transformation_groups=[dict(origin="transform",theme=k[0],size=k[1:],**metrics(v)) for k,v in sorted(transformed.items())],
                verified_themes=sorted({r["theme"] for r in eligible}),target=dict(real_independent=300,themes=3),
                groups=[dict(origin=k[0],theme=k[1],size=k[2:],**metrics(v)) for k,v in sorted(groups.items())],
                cases=[dict(id=r["id"],wrong=[f for f,t in complete(r["truth"]).items() if t["status"]!="unlabelled"
                           and not same(f,t,r["pred"].get(f,obs()))]) for r in dedup],
                warning="Числа по размеченным полям не являются точностью целого состояния. Ошибка EV измеряется лишь при подтверждённых входах, одинаковом дереве и точке отсчёта; отсутствие измерения не означает нулевую потерю.")
def evaluate(manifest,root,ocr=True):
    import numpy as np
    from PIL import Image
    from poker_coach import vision
    frames=json.loads(Path(manifest).read_text())["frames"];validate(frames)
    out=[];root=Path(root).resolve()
    for x in frames:
        p=(root/x["local_image"]).resolve()
        if not p.is_relative_to(root):raise ValueError("Файл вне разрешённой папки")
        sha,thumb,wh=fingerprints(p)
        if x.get("sha256") and x["sha256"]!=sha:raise ValueError("Изменился исходный кадр: "+x["id"])
        if tuple(wh)!=(x["width"],x["height"]):raise ValueError("Не совпадают размеры кадра")
        # Only the current RGB frame is sent to the offline reader, never truth/hand log/successors.
        with Image.open(p) as im:rr=vision.read(np.asarray(im.convert("RGB")),ocr=ocr)
        out.append(dict(x,sha256=sha,pixel_hash=thumb,pred=reading(rr,*wh)))
    return summarize(out)
def main():
    from PySide6.QtGui import QGuiApplication
    app=QGuiApplication.instance() or QGuiApplication([])
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--no-ocr",action="store_true");a=p.parse_args()
    a.out.write_text(json.dumps(evaluate(a.manifest,a.inputs,not a.no_ocr),indent=2,ensure_ascii=False)+"\n")
if __name__=="__main__":main()
