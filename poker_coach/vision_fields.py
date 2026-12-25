"""Локальные данные OCR: сомнение не подменяется числом, первоисточник не теряется."""
from functools import lru_cache
import hashlib,math,re
from pathlib import Path
from .table_reader import number

def record(r,field,value,source,box=None,raw=None,score=None,unit=None):
    if value is None:return
    q=dict(value=value,source=source,box=list(map(float,box)) if box is not None else None,
           raw=raw,score=float(score) if score is not None else None,unit=unit)
    rows=r.field_evidence.setdefault(field,[])
    if q not in rows:rows.append(q)
def amount_bb(raw,blind,unit):
    if raw is None:return None
    if isinstance(raw,(int,float)):value=float(raw)
    else:
        text=str(raw).strip()
        if re.search(r"(?i)(?:bb|бб)$",text) and re.search(r"[$€£₽]",text):return None
        value=number(text)
        if re.search(r"(?i)(?:bb|бб)$",text):unit="BB"
    if value is None or not math.isfinite(value) or value<0:return None
    if unit=="BB":return value
    return value/blind if unit in ("USD","EUR","GBP","RUB","play_money_chips","chips") and blind and math.isfinite(blind) and blind>0 else None
def detector(r,source):
    for c in r.cards:
        owner="hero" if c.card in r.hero else "board" if c.card in r.board else "other_cards"
        record(r,owner,c.card,source,c.box,c.card,c.score)
    for idx,seat in enumerate(r.seats):
        xy=(seat.x-3,seat.y-3,6,6)
        for key in ("stack","bet","active","dealer","position"):
            val=getattr(seat,key)
            if val not in (None,""):record(r,f"seat.{idx}.{key}",val,source,xy)
    for name,value in (("role","наблюдатель" if r.observer else "игрок" if r.hero else None),
                       ("hero_stack",r.stack),("pot",r.pot),("call",r.to_call),("unit",r.unit),("bb",r.blind),("sb",r.small_blind),("ante",r.ante)):
        record(r,name,value,source,score=r.pot_score or None if name=="pot" else None,unit=r.unit)
def conflicts(r):
    xs=[]
    for f in ("pot","bb","call","unit"):
        original=[v for v in r.field_evidence.get(f,[]) if v["source"]=="локальный OCR"]
        if len({(str(x["value"]),x.get("unit")) for x in original})>1:xs.append(f)
    if any("равно близки" in n for n in r.notes):xs.append("место героя")
    return xs

def problems(r):
    errors=[]
    if not r.unit:errors.append("Не подтверждены единицы сумм: BB, фишки или валюта.")
    if len(r.pairs)>1 and not r.hero:errors.append("Выберите свою открытую руку, остальные не считаются картами героя.")
    if conflicts(r) and not getattr(r,"conflicts_confirmed",False):errors.append("Противоречивые кандидаты: "+", ".join(conflicts(r))+". Сверьте исходные фрагменты.")
    if r.fixed_limit:errors.append("Стол с фиксированным лимитом не подходит для NLHE.")
    if len(r.hero)!=2:errors.append("Не подтверждена рука героя.")
    if len(r.board) not in (0,3,4,5) or len(set(r.hero+r.board))!=len(r.hero+r.board):errors.append("Неполный борд или повтор карты.")
    if r.stack is None or r.stack<=0:errors.append("Неизвестен положительный остаток стека.")
    if r.to_call is None:errors.append("Цена колла неизвестна. Ноль означает подтверждённый чек.")
    if r.pot is None or r.pot<=0:errors.append("Не подтверждён банк.")
    if not r.blind:errors.append("Не подтверждён размер BB.")
    if r.to_call is not None and r.pot is not None and r.to_call>r.pot:errors.append("Цена колла больше банка.")
    if r.stack is not None and r.to_call is not None and r.to_call>r.stack:errors.append("Цена колла больше доступного стека; проверьте принимаемую часть.")
    commits=sum(s.bet or 0 for s in r.seats)
    if r.pot is not None and commits>r.pot+.01 and r.pot_includes_bets is not False:errors.append("Сумма ставок больше показанного банка.")
    if commits and r.pot_includes_bets is None:errors.append("Неизвестно, включены ли текущие ставки в банк.")
    return errors
def nearest_pair(r,x,y):
    candidates=[]
    for pair in r.pairs:
        hits=[h for h in r.cards if h.card in pair]
        if len(hits)!=2:continue
        d=min(math.hypot(x-(h.box[0]+h.box[2]/2),y-(h.box[1]+h.box[3]/2)) for h in hits)
        if d<=2*max(h.height for h in hits):candidates.append((d,pair))
    return min(candidates,key=lambda a:a[0])[1] if candidates else None
@lru_cache(maxsize=1)
def weights_version():
    home=Path(__file__).parent/"data"
    return {f:hashlib.sha256((home/f).read_bytes()).hexdigest()[:16] for f in
            ("table_yolo.npz","table_glyphs.npz","classic_detector.npz","classic_cards.npz","classic_pot.npz") if (home/f).is_file()}
