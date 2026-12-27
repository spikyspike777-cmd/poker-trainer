"""Read local PP-OCRv4 output without using names or hand history in the chat."""

import math
import re
from functools import lru_cache

import numpy as np

from .table_reader import Seat, number, set_positions


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


def scan(rgb):
    rows, _ = _engine()(np.ascontiguousarray(rgb[:, :, ::-1]), use_cls=False)
    return rows or []


def _in_bb(label):
    return bool(re.search(r"(bb|бб)$", label, re.I))


def _text_seats(reading, items, h, w, amount_of=number):
    """Fallback for unknown layouts. Require several distinct name/stack pairs around the felt."""
    hand = [c for c in reading.cards if c.card in reading.hero]
    if len(hand) != 2 or len(reading.pairs) != 1 or reading.observer:
        return []
    amounts = [(x, y, v) for x, y, t, confidence in items
               if confidence >= .9 and (v := amount_of(t)) is not None]
    seats = []
    for x, y, name, confidence in items:
        if confidence < .92 or not re.fullmatch(r"[\w.-]{2,24}", name):
            continue
        if sum(ch.isalpha() for ch in name) < 2 or name.lower() in (
            "folded", "пас", "сбросил", "allin", "олл-ин", "ва-банк", "fold", "call", "all-in", "check", "raise", "bet", "pot", "total", "банк", "колл", "рейз", "bb", "бб"
        ):
            continue
        if abs(x - w/2) < .22*w and abs(y - h/2) < .23*h:
            continue
        matches = [(a, b, v) for a, b, v in amounts if abs(a-x) < .045*w and .01*h < b-y < .055*h]
        if len(matches) != 1:
            continue
        a, b, value = matches[0]
        if any(s.nickname == name or math.hypot(s.x-a, s.y-b) < .06*h for s in seats):
            return []
        seats.append(Seat(round((x+a)/2), round((y+b)/2), value, nickname=name))
    if not 2 <= len(seats) <= 9:
        return []
    cx = round(np.mean([c.blob_box[0] + c.blob_box[2]/2 for c in hand]))
    cy = round(np.mean([c.blob_box[1] + c.height/2 for c in hand]))
    radius = min(2.3 * hand[0].blob_box[2], .21*h)
    near = [s for s in seats if math.hypot(s.x-cx, s.y-cy) < radius]
    if len(near) > 1:
        return []
    if not near:
        # The local player's plaque may be hidden behind the two open cards.
        if len(seats) == 9 or len(seats) < 3 or math.hypot(cx-w/2, cy-h/2) < .14*h:
            return []
        seats.append(Seat(cx, cy, reading.stack))
    if max(s.x for s in seats)-min(s.x for s in seats) < .38*w:
        return []
    reading.notes.append("Места определены по никам и стекам. Проверьте рассадку, дилера и активных игроков")
    return seats


def apply_text(reading, rows, shape):
    from .vision_fields import record
    h, w = shape[:2]
    items = []; rects={}
    def save(key,value,raw,x,y,score,units=None):record(reading,key,value,"локальный OCR",rects.get((x,y)),raw,score,units)
    for polygon, label, confidence in rows:
        if confidence < 0.83:
            continue
        poly=np.asarray(polygon);x,y=np.mean(poly,axis=0);xmin,ymin=poly.min(axis=0);xmax,ymax=poly.max(axis=0)
        rects[(x,y)]=(xmin,ymin,xmax-xmin,ymax-ymin)
        items.append((x, y, label.strip(), float(confidence)))
    widths = [b.w / 290 for b in reading.boxes if b.kind == "seat"]
    unit = np.median(widths) if widths else w / 1920

    def near(x, y, dx, dy):
        return min(
            (
                (abs(a - x) + 2 * abs(b - y), v)
                for a, b, v in amounts
                if abs(a - x) < dx * unit and abs(b - y) < dy * unit
            ),
            default=(0, None),
        )[1]

    # Grey pre-action checkboxes also say Call/Fold but are not available actions.
    preselect = any(
        y > 0.78 * h and re.search(r"call any|check/fold", t, re.IGNORECASE) for x, y, t, _ in items
    )
    reading.controls_seen=True if preselect else None
    if preselect:
        reading.to_call = None
        reading.actions.clear()
    in_bb = None
    ante_bb = False
    for x, y, t, score in items:
        if y < 0.12 * h:
            if re.search(r"\b(tournament|турнир|mtt|sit[ &-]*(?:n[ -]*)?go)\b", t, re.I):
                reading.tournament = True
            ante = re.search(
                r"(?:bb ante|big blind ante|анте бб|бб анте)\s*[:=]?\s*([\d.,]+[kк]?)(?:\s*(bb|бб)\b)?",
                t,
                re.I,
            )
            if ante:
                reading.tournament = True
                reading.ante = number(ante[1])
                ante_bb = bool(ante[2])
            if re.search(r"(?<!no )(?<!pot )\blimit hold", t, re.IGNORECASE) and not re.search(
                r"(no|pot)[ -]*limit", t, re.IGNORECASE
            ):
                reading.fixed_limit = True
                reading.notes.append("Распознан Limit Hold’em. Авторазбор отключён, тренер рассчитан на No Limit.")
            m = re.search(r"([$€£₽S]?[\d.,]+[kкKК]?)\s*/\s*([$€£₽S]?[\d.,]+[kкKК]?)", t)
            if m:
                sb, bb = [number(v.lstrip("S")) for v in m.groups()]
                if sb and bb and sb <= bb <= 4 * sb:
                    reading.blind=reading.raw_blind=bb;reading.small_blind=sb
                    reading.unit=("play_money_chips" if re.search(r"play money|игровые фишки",t,re.I) else "USD" if "$" in t or "USD" in t else
                                  "EUR" if "€" in t else "GBP" if "£" in t else "RUB" if "₽" in t else "chips")
                    save("sb",sb,m[1],x,y,score,reading.unit);save("bb",bb,m[2],x,y,score,reading.unit)
                    save("unit",reading.unit,reading.unit,x,y,score)
        if 0.1 * h < y < 0.77 * h and 0.17 * w < x < 0.83 * w:
            m = re.fullmatch(r"(?:(?:total|общий)\s*)?(?:pot|банк)\s*[:：]?\s*(.*)", t, re.IGNORECASE)
            if m:
                amount = m[1]
                if not amount:
                    # OCR can split the label and amount into two boxes on the same line.
                    right = [v for a, b, v, _ in items if 0 < a-x < 185*unit and abs(b-y) < 14*unit
                             and number(v) is not None]
                    if len(right) == 1:
                        amount = right[0]
                if (value:=number(amount)) is not None:
                    save("pot",value,amount,x,y,score,"BB" if _in_bb(amount) else reading.unit)
                    if ("total" in t.lower() or "общий" in t.lower() or (reading.boxes and reading.unit)):reading.pot_includes_bets=True
                    reading.pot, reading.pot_score = value, score
                    in_bb = _in_bb(amount)

    # Keep one unit system for all fields even when a client mixes chips and BB.
    chip_blind = reading.blind
    header_unit=reading.unit
    def native_unit(text):
        if _in_bb(text):return "BB"
        for c,k in (("$","USD"),("€","EUR"),("£","GBP"),("₽","RUB")):
            if c in text:return k
        return "BB" if in_bb else header_unit
    if in_bb is None:
        in_bb = sum(_in_bb(t) and number(t) is not None for _, _, t, _ in items) >= 2
        if in_bb:
            reading.notes.append("Единицы BB определены по подписям сумм. Проверьте банк и колл")
    if in_bb:
        if reading.ante is not None and chip_blind and not ante_bb:
            reading.ante /= chip_blind
        reading.blind = 1.0;reading.unit="BB"
    elif ante_bb and chip_blind and reading.ante is not None:
        reading.ante *= chip_blind

    def amount_of(text):
        value = number(text)
        if value is not None and chip_blind:
            if not in_bb and _in_bb(text):
                return value * chip_blind
            if in_bb and re.search(r"[$€£₽]|[kкmм]$", text, re.I):
                return value / chip_blind
        return value

    amounts = [(x, y, n) for x, y, t, _ in items if (n := amount_of(t)) is not None]
    for x, y, t, score in items:
        if preselect or y < 0.7 * h or x < 0.24 * w:
            continue
        m = re.fullmatch(
            r"(call|колл|raise(?:\s*to)?|bet|fold|check|чек|фолд|рейз|all.in)\s*[:：]?\s*([$€£₽\d., \u00a0\u202f]*(?:[kкmм]\s*)?(?:bb|бб)?)",
            t,
            re.IGNORECASE,
        )
        if not m:
            continue
        verb = {"raise to":"raise","колл":"call","рейз":"raise","чек":"check","фолд":"fold","all-in":"allin","all in":"allin"}.get(m[1].lower(),m[1].lower())
        value = amount_of(m[2]) if m[2] else near(x, y + 33 * unit, 85, 21)
        reading.controls_seen=True
        reading.actions[verb] = value
        save("actions",verb,m[1],x,y,score)
        if verb in ("call","check"):save("call",0. if verb=="check" else value,m[2] or verb,x,y,score,reading.unit)
        if verb in ("call", "колл") and value is not None:
            reading.to_call = value
        if verb in ("check", "чек"):
            reading.to_call = 0.0
    if reading.controls_seen is None and reading.boxes and len(reading.seats)>=2 and reading.unit and not any(b.kind=="action" for b in reading.boxes):reading.controls_seen=True
    if not reading.seats:
        reading.seats = _text_seats(reading, items, h, w, amount_of)
        return
    for index,s in enumerate(reading.seats):
        # Only accept a single name-shaped token in the seat header.
        names = [t for x, y, t, score in items if abs(x-s.x) < 110*unit and
                 -50*unit < y-s.y < 8*unit and score >= .9 and
                 re.fullmatch(r"[\w.-]{2,24}", t) and any(c.isalpha() for c in t)
                 and t.lower() not in ("allin","олл-ин","ва-банк","folded","пас","сбросил","fold", "call", "raise", "bet", "check", "all-in", "dealer", "bb")]
        if len(names) == 1:
            s.nickname = names[0]
        value = near(s.x, s.y + 23 * unit, 80, 19)
        if value is not None:
            s.stack = value
            candidates=[(abs(px-s.x)+2*abs(py-s.y-23*unit),px,py,raw,score) for px,py,raw,score in items
                        if abs(px-s.x)<80*unit and abs(py-s.y-23*unit)<19*unit and amount_of(raw)==value]
            if candidates:
                _,px,py,raw,score=min(candidates)
                save(f"seat.{index}.stack",number(raw),raw,px,py,score,native_unit(raw))
        status = [
            t.lower()
            for x, y, t, score in items
            if abs(x - s.x) < 100 * unit and abs(y - s.y) < 45 * unit and score >= 0.92
        ]
        if any(re.fullmatch(r"all[ -]?in|олл[ -]?ин|ва-банк", v) for v in status):
            s.stack, s.active = 0.0, True
            s.nickname = (
                ""
                if s.nickname.lower() in status and s.nickname.lower() in ("allin", "олл-ин")
                else s.nickname
            )
        elif any(v in ("folded", "пас", "сбросил", "sitting out", "вне игры") for v in status):
            s.active = False
        s.position = ""
    cx, cy = np.mean([(s.x, s.y) for s in reading.seats], axis=0)
    for b in reading.boxes:
        if b.kind != "bet":
            continue
        value = near(b.x, b.y, 54, 18)
        if value is not None:
            seat = min(
                reading.seats,
                key=lambda s: math.hypot(s.x - cx - 1.5 * (b.x - cx), s.y - cy - 1.5 * (b.y - cy)),
            )
            seat.bet = value
    set_positions(reading.seats)
