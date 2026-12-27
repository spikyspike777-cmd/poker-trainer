"""Resolve table detections into visible amounts, positions and exposed cards."""

import math
import re
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import table_net as net


@dataclass
class Seat:
    x: int
    y: int
    stack: float | None = None
    bet: float | None = None
    active: bool = False
    dealer: bool = False
    position: str = ""
    hero: bool = False
    nickname: str = ""


def number(text):
    """Parse 1,250.50 / 1 250,50 / 1250 BB, without conflating the units."""
    text = re.sub(r"(?i)[$€£₽\s]|bb$|бб$", "", text.strip())
    suffix = text[-1:].lower()
    multiplier = {"k": 1_000, "к": 1_000, "m": 1_000_000, "м": 1_000_000}.get(suffix, 1)
    if multiplier > 1:
        text = text[:-1]
    if len(text) > 16 or not re.fullmatch(r"\d+(?:[.,]\d+)*", text):
        return None
    parts = re.split("[.,]", text)
    if len(parts) == 1:
        return float(text) * multiplier
    decimal = len(parts[-1]) <= 2 or parts[0] == "0"
    whole = parts[:-1] if decimal else parts
    if any(len(part) != 3 for part in whole[1:]):
        return None
    return float("".join(whole) + ("." + parts[-1] if decimal else "")) * multiplier


def read_amount(rgb, x, y, width, height, *, pot=False, muted=False):
    """Bright text line around a box centre, height is the expected digit height."""
    h, w = rgb.shape[:2]
    x, y, width, height = [round(v) for v in (x, y, width, height)]
    if height < 6:
        return None
    region = rgb[max(0, y - height) : min(h, y + height + 1), max(0, x - width // 2) : min(w, x + width // 2)]
    if not region.size:
        return None
    g = region[:, :, 1].astype(np.float32)
    if muted and g.max() < 150:
        g *= 2.6
    objects = ndimage.find_objects(ndimage.label(g > 143)[0])
    digits = []
    for sy, sx in objects:
        dh, dw = sy.stop - sy.start, sx.stop - sx.start
        if not (0.67 * height <= dh <= 1.24 * height and 0.13 * height <= dw <= height):
            continue
        if abs((sy.start + sy.stop) / 2 - height) > 0.67 * height:
            continue
        piece = g[sy, sx]
        char, score = net.classify(np.maximum(0, piece - 60))
        digits.append((sx.start, sx.stop, char, score, sy.stop))
    digits.sort()
    if pot:  # Skip "Pot:" at the start of the label.
        digits = digits[3:]
    if not digits:
        return None
    text = ""
    prev = None
    for start, end, c, score, base in digits:
        if c not in "0123456789" or score < 0.55:
            # Currency symbols are taller than ordinary digits.
            if not text and len(digits) > 1 and c in ("?", "s", "S"):
                continue
            return None
        if prev is not None:
            gap = g[max(0, base - round(height * 0.24)) : base + 2, prev:start]
            if start - prev > height * 1.05:
                return None
            if gap.size and (gap > 145).any() and start - prev >= height * 0.22:
                text += "."
        text += c
        prev = end
    return number(text)


def set_positions(seats):
    occupied = [s for s in seats if s.stack is not None or s.active or s.dealer]
    n = len(occupied)
    if not 2 <= n <= 9 or sum(s.dealer for s in occupied) != 1:
        return
    cx = sum(s.x for s in seats) / len(seats)
    cy = sum(s.y for s in seats) / len(seats)
    occupied.sort(key=lambda s: math.atan2(s.y - cy, s.x - cx))
    btn = next(i for i, s in enumerate(occupied) if s.dealer)
    names = (
        ["BTN", "BB"]
        if n == 2
        else ["BTN", "SB", "BB"] + ["UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO"][9 - n :]
    )
    if n in (6, 7, 8):
        names[3:] = ["UTG"] + ["UTG+1", "LJ", "HJ", "CO"][8 - n :]
    for i, name in enumerate(names):
        occupied[(btn + i) % n].position = name


def read_indices(rgb, boxes):
    """Refine the YOLO box against white card boundaries; tolerate a hidden lower half."""
    from .vision import CardHit

    hits = []
    for b in boxes:
        if b.kind != "card":
            continue
        x0, y0 = max(0, int(b.x - b.w * 0.85)), max(0, int(b.y - b.h * 0.9))
        crop = rgb[y0 : int(b.y + b.h * 0.85), x0 : int(b.x + b.w * 0.85)]
        if not crop.size:
            continue
        objs = ndimage.find_objects(ndimage.label(crop.min(2) > 185)[0])
        for sy, sx in objs:
            cw, ch = sx.stop - sx.start, sy.stop - sy.start
            x, y = x0 + sx.start, y0 + sy.start
            if not (
                0.65 * b.w < cw < 1.38 * b.w
                and 0.55 * cw < ch < 1.65 * cw
                and abs(x + cw / 2 - b.x) < 0.45 * cw
            ):
                continue
            g = 1 - rgb[y : y + round(0.70 * cw), x + round(0.033 * cw) : x + round(0.32 * cw)].min(2) / 255.0
            rank, rs = net.classify(g[round(0.033 * cw) : round(0.407 * cw)])
            suit, ss = net.classify(g[round(0.407 * cw) :, : round(0.253 * cw)])
            if rank not in "AKQJT98765432" or suit not in "shdc" or min(rs, ss) < 0.6:
                continue
            hits.append(
                CardHit(
                    rank + suit,
                    min(rs, ss),
                    (x + int(0.06 * cw), y + int(0.06 * cw), cw // 4, cw // 3),
                    len(hits),
                    ch,
                    (x, y, cw, ch),
                )
            )
            break
    return hits


def dealer_seat(seats, d, rgb):
    # This nine-seat skin places the button off-axis, sometimes closer to the next seat.
    if 7 <= len(seats) <= 9:
        layout = np.array(
            [
                (960, 770),
                (529, 675),
                (382, 465),
                (444, 261),
                (715, 161),
                (1204, 161),
                (1477, 261),
                (1539, 465),
                (1392, 675),
            ]
        )
        buttons = np.array(
            [
                (836, 661),
                (603, 539),
                (512, 393),
                (678, 301),
                (913, 235),
                (1205, 262),
                (1358, 339),
                (1405, 535),
                (1233, 610),
            ]
        )
        coords = np.array([(s.x, s.y) for s in seats])
        scale = np.ptp(coords, axis=0) / np.ptp(layout, axis=0)
        if min(scale) > 0:
            mapped = (coords - coords.min(0)) / scale + layout.min(0)
            distances = np.linalg.norm(mapped[None, :, :] - layout[:, None, :], axis=2)
            if distances.min(0).max() < 55 and len(set(distances.argmin(0))) == len(seats):
                for i in np.flatnonzero(distances.min(1) > 55):
                    x, y = (layout[i] - layout.min(0)) * scale + coords.min(0)
                    seats.append(Seat(round(x), round(y)))
                coords = np.array([(s.x, s.y) for s in seats])
                mapped = (coords - coords.min(0)) / scale + layout.min(0)
                distances = np.linalg.norm(mapped[None, :, :] - layout[:, None, :], axis=2)
                # Verify the distinctive red emblem inside the white button.
                markers = []
                for i, (x, y) in enumerate(buttons * scale + coords.min(0) - layout.min(0) * scale):
                    dx, dy = np.rint(scale * 30).astype(int)
                    crop = rgb[max(0, int(y) - dy) : int(y) + dy, max(0, int(x) - dx) : int(x) + dx]
                    red = (crop[:, :, 0] > 150) & (crop[:, :, 1] < 50) & (crop[:, :, 2] < 50)
                    for sy, sx in ndimage.find_objects(ndimage.label(red)[0]):
                        if (
                            26 * scale[0] < sx.stop - sx.start < 34 * scale[0]
                            and 15 * scale[1] < sy.stop - sy.start < 29 * scale[1]
                        ):
                            markers.append(i)
                if len(markers) == 1:
                    return seats[distances[markers[0]].argmin()]
                if d is None:
                    return None
                point = (np.array([d.x, d.y]) - coords.min(0)) / scale + layout.min(0)
                offset = np.linalg.norm(buttons - point, axis=1)
                if offset.min() < 65:
                    return seats[distances[offset.argmin()].argmin()]
    return min(seats, key=lambda s: math.hypot(s.x - d.x, s.y - d.y)) if d else None


def analyze_table(rgb):
    boxes = net.detect(rgb)

    def group(kind):
        return [b for b in boxes if b.kind == kind]

    players, stacks = group("seat"), group("stack")
    if len(players) < 4 or len(stacks) < 4:
        return None
    unit = float(np.median([b.w for b in players])) / 290
    if unit <= 0 or len(players) > 10:
        return None
    # Guard against applying a client-specific decoder to unrelated scenes.
    matches = [(s, min(stacks, key=lambda b: math.hypot(s.x - b.x, s.y + 22 * unit - b.y))) for s in players]
    if sum(abs(s.x - b.x) < 70 * unit and abs(s.y + 22 * unit - b.y) < 25 * unit for s, b in matches) < 4:
        return None
    # Match the median card scale to recover cards missed by the detector.
    card_boxes = group("card")
    hits = read_indices(rgb, boxes)
    if card_boxes:
        width = np.median([b.w for b in card_boxes])
        mask = rgb.min(2) > 185
        for sy, sx in ndimage.find_objects(ndimage.label(mask)[0]):
            bw, bh = sx.stop - sx.start, sy.stop - sy.start
            if not (0.8 * width < bw < 1.28 * width and 0.58 * bw < bh < 1.6 * bw):
                continue
            x, y = sx.start + bw / 2, sy.start + bh / 2
            if any(
                abs(sx.start - c.blob_box[0]) < bw * 0.4 and abs(sy.start - c.blob_box[1]) < bh * 0.4
                for c in hits
            ):
                continue
            if any(abs(y - b.y) < 0.35 * bh and abs(x - b.x) < 2.5 * bw for b in card_boxes):
                hits.extend(read_indices(rgb, [net.Box("card", x, y, bw, bh, 0.5)]))
    seats = []
    for s, b in matches:
        stack = None
        if abs(s.x - b.x) < 80 * unit and abs(s.y + 22 * unit - b.y) < 26 * unit:
            stack = read_amount(rgb, b.x, b.y, 147 * unit, 18 * unit, muted=True)
        back = any(
            abs(c.x - s.x) < 77 * unit and abs(c.y - s.y + 66 * unit) < 35 * unit for c in group("back")
        )
        seats.append(Seat(round(s.x), round(s.y), stack, active=back))
    cx, cy = np.mean([(s.x, s.y) for s in seats], axis=0)

    def nearest(x, y):
        return min(seats, key=lambda s: math.hypot(s.x - x, s.y - y))

    dealers = group("dealer")
    dealer = dealer_seat(seats, dealers[0] if dealers else None, rgb)
    if dealer:
        dealer.dealer = True
    for bet in group("bet"):
        seat = nearest(cx + (bet.x - cx) * 1.5, cy + (bet.y - cy) * 1.5)
        value = read_amount(rgb, bet.x, bet.y, 100 * unit, 16 * unit)
        if value is not None:
            seat.bet = value
    pots = group("pot")
    pot = read_amount(rgb, pots[0].x, pots[0].y, 181 * unit, 16 * unit, pot=True) if pots else None
    actions = sorted(group("action"), key=lambda b: b.x)
    call = None
    if len(actions) == 3:
        b = actions[1]
        call = read_amount(rgb, b.x, b.y + 18 * unit, 158 * unit, 23 * unit)
    for c in hits:
        x, y, cw, ch = c.blob_box
        if ch < cw:
            nearest(x + cw / 2, y + ch + 44 * unit).active = True
    set_positions(seats)
    return boxes, seats, hits, pot, call


def select_hand(reading, hero):
    """Match the visible hand to a nearby seat; recompute after a manual selection."""
    reading.hero = list(hero)
    if reading.seats:
        reading.stack = None
        reading.hero_pos = reading.villain_pos = ""
    for s in reading.seats:
        s.hero = False
    hand = [c for c in reading.cards if c.card in hero]
    if len(hand) != 2 or not reading.seats:
        return
    x = np.mean([c.blob_box[0] + c.blob_box[2] / 2 for c in hand])
    y = np.mean([c.blob_box[1] + c.height / 2 for c in hand])
    ranked=sorted(reading.seats,key=lambda s:math.hypot(s.x-x,s.y-y))
    if len(ranked)>1 and math.hypot(ranked[1].x-x,ranked[1].y-y)-math.hypot(ranked[0].x-x,ranked[0].y-y)<max(6.,.35*hand[0].blob_box[2]):
        note="Карты равно близки к двум местам: выберите место, стек и позицию вручную."
        if note not in reading.notes:reading.notes.append(note)
        return
    seat=ranked[0]
    if math.hypot(seat.x - x, seat.y - y) < 2.3 * hand[0].blob_box[2]:
        seat.hero = seat.active = True
        # A visible hand can establish occupancy when both the stack and
        # the card backs were obscured during the initial position pass.
        if not seat.position:
            set_positions(reading.seats)
        reading.stack = seat.stack
        reading.hero_pos = seat.position
        others = [s for s in reading.seats if s.active and not s.hero]
        # Prefer the unique opponent whose bet explains the enabled call amount.
        if reading.to_call:
            target = (seat.bet or 0) + reading.to_call
            matched = [s for s in reading.seats if not s.hero and s.bet and math.isclose(s.bet, target)]
            if len(matched) == 1:
                others = matched
        reading.villain_pos = others[0].position if len(others) == 1 else ""
