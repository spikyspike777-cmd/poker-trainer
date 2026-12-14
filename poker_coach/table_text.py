"""Read local PP-OCRv4 output without using names or hand history in the chat."""

import math
import re
from functools import lru_cache

import numpy as np

from .table_reader import number, set_positions


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


def scan(rgb):
    rows, _ = _engine()(np.ascontiguousarray(rgb[:, :, ::-1]), use_cls=False)
    return rows or []


def apply_text(reading, rows, shape):
    h, w = shape[:2]
    items = []
    for polygon, label, confidence in rows:
        if confidence < 0.83:
            continue
        x, y = np.mean(polygon, axis=0)
        items.append((x, y, label.strip(), float(confidence)))
    amounts = [(x, y, n) for x, y, t, _ in items if (n := number(t)) is not None]
    unit = np.median([b.w / 290 for b in reading.boxes if b.kind == "seat"]) if reading.seats else w / 1920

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
            m = re.fullmatch(r"(?:total\s*)?(?:pot|банк)\s*[:：]?\s*(.+)", t, re.IGNORECASE)
            if m and (value := number(m[1])):
                reading.pot, reading.pot_score = value, score
                in_bb = bool(re.search(r"(bb|бб)$", m[1], re.IGNORECASE))
        if preselect or y < 0.7 * h or x < 0.24 * w:
            continue
        m = re.fullmatch(
            r"(call|колл|raise(?:\s*to)?|bet|fold|check|чек|фолд|рейз|all.in)\s*[:：]?\s*([$€£\d., ]*(?:bb|бб)?)",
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
    if not reading.seats:
        return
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
