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


def _text_seats(reading, items, h, w):
    """Fallback for unknown layouts. Require several distinct name/stack pairs around the felt."""
    hand = [c for c in reading.cards if c.card in reading.hero]
    if len(hand) != 2 or len(reading.pairs) != 1 or reading.observer:
        return []
    amounts = [(x, y, v) for x, y, t, confidence in items
               if confidence >= .9 and (v := number(t)) is not None]
    seats = []
    for x, y, name, confidence in items:
        if confidence < .92 or not re.fullmatch(r"[\w.-]{2,24}", name):
            continue
        if sum(ch.isalpha() for ch in name) < 2 or name.lower() in (
            "fold", "call", "all-in", "check", "raise", "bet", "pot", "total", "банк", "колл", "рейз", "bb", "бб"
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
    h, w = shape[:2]
    items = []
    for polygon, label, confidence in rows:
        if confidence < 0.83:
            continue
        x, y = np.mean(polygon, axis=0)
        items.append((x, y, label.strip(), float(confidence)))
    amounts = [(x, y, n) for x, y, t, _ in items if (n := number(t)) is not None]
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
    if preselect:
        reading.to_call = None
    in_bb = False
    for x, y, t, score in items:
        if y < 0.12 * h:
            if re.search(r"(?<!no )(?<!pot )\blimit hold", t, re.IGNORECASE) and not re.search(
                r"(no|pot)[ -]*limit", t, re.IGNORECASE
            ):
                reading.fixed_limit = True
                reading.notes.append("Распознан Limit Hold’em. Авторазбор отключён, тренер рассчитан на No Limit.")
            m = re.search(r"([$€£S]?[\d.,]+)\s*/\s*([$€£S]?[\d.,]+)", t)
            if m:
                sb, bb = [number(v.lstrip("S")) for v in m.groups()]
                if sb and bb and sb <= bb <= 4 * sb:
                    reading.blind = bb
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
                if value := number(amount):
                    reading.pot, reading.pot_score = value, score
                    in_bb = bool(re.search(r"(bb|бб)$", amount, re.IGNORECASE))
        if preselect or y < 0.7 * h or x < 0.24 * w:
            continue
        m = re.fullmatch(
            r"(call|колл|raise(?:\s*to)?|bet|fold|check|чек|фолд|рейз|all.in)\s*[:：]?\s*([$€£\d., ]*(?:[kкmм]\s*)?(?:bb|бб)?)",
            t,
            re.IGNORECASE,
        )
        if not m:
            continue
        verb = m[1].lower()
        value = number(m[2]) if m[2] else near(x, y + 33 * unit, 85, 21)
        reading.actions[verb] = value
        if verb in ("call", "колл") and value is not None:
            reading.to_call = value
        if verb in ("check", "чек"):
            reading.to_call = 0.0
    if in_bb:
        reading.blind = 1.0
    if not reading.seats:
        reading.seats = _text_seats(reading, items, h, w)
        return
    for s in reading.seats:
        # Only accept a single name-shaped token in the seat header.
        names = [t for x, y, t, score in items if abs(x-s.x) < 110*unit and
                 -50*unit < y-s.y < 8*unit and score >= .9 and
                 re.fullmatch(r"[\w.-]{2,24}", t) and any(c.isalpha() for c in t)
                 and t.lower() not in ("fold", "call", "raise", "bet", "check", "all-in", "dealer", "bb")]
        if len(names) == 1:
            s.nickname = names[0]
        value = near(s.x, s.y + 23 * unit, 80, 19)
        if value is not None:
            s.stack = value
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
