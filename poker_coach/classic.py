"""Six-seat PokerStars table profile learned from archived observer windows."""

import math

import numpy as np

from . import table_net as net


def amount(crop):
    """Require the Pot label, a dollar sign and a visible decimal separator for cents."""
    import cv2 as cv

    params = net.weights("classic_pot")
    if params is None or not crop.size:
        return None
    g = crop[:, :, 1]
    objects = cv.connectedComponentsWithStats((g > 175).astype("uint8"))[2][1:]
    boxes = sorted([tuple(b[:4]) for b in objects if 10 <= b[3] <= 19])
    if not 5 <= len(boxes) <= 10 or boxes[3][3] < 17:
        return None
    chars = ""
    last = None
    for x, y, w, h in boxes[4:]:
        if not (6 <= w <= 14 and 13 <= h <= 17):
            return None
        if last is not None and (g[y + h - 4 : y + h + 1, last:x] > 175).any():
            chars += "."
        sample = cv.resize(g[y : y + h, x : x + w], (12, 18))
        distances = ((params["refs"] - sample) ** 2).mean((1, 2))
        if distances.min() > 1800:
            return None
        chars += str(params["labels"][distances.argmin()])
        last = x + w
    if (
        chars.count(".") > 1
        or ("." in chars and len(chars.split(".")[1]) != 2)
        or ("." not in chars and chars.startswith("0"))
    ):
        return None
    return float(chars)


def faces(rgb, boxes, unit):
    import cv2 as cv

    from .vision import CardHit

    hits = []
    if not boxes:
        return []
    white = cv.inRange(rgb, (180, 180, 180), (255, 255, 255))
    for x, y, w, h, _ in cv.connectedComponentsWithStats(white)[2][1:]:
        if not (61 * unit < w < 83 * unit and 50 * unit < h < 117 * unit):
            continue
        # A single proposal can seed the search for adjacent cards in the same row.
        if not any(abs(b.x - x - w / 2) < w * 2.6 and abs(b.y - y - h / 2) < h * 0.48 for b in boxes):
            continue
        crop = rgb[y : y + round(w * 52 / 73), x : x + round(w * 26 / 73)]
        card, score = net.classic_card(crop)
        if card is None or score < 0.7:
            continue
        hits.append(
            CardHit(
                card,
                score,
                (int(x), int(y), int(w // 3), int(w // 3)),
                len(hits),
                int(h),
                tuple(map(int, (x, y, w, h))),
            )
        )
    return hits


def layout_scale(players, pot):
    """Reject other clients and use the panel spacing to refine the model's scale."""
    unit = float(np.median([s.w for s in players])) / 251
    if unit < 0.35:
        return None
    offsets = np.array([(484, -43), (484, 236), (0, 392), (-479, 236), (-479, -43), (-1, -149)])
    deltas = np.array([(s.x - pot.x, s.y - pot.y) for s in players])
    distances = np.linalg.norm(deltas[:, None, :] / unit - offsets, axis=2)
    indices = distances.argmin(1)
    if len(set(indices)) != len(players) or distances.min(1).max() > 100:
        return None
    expected = offsets[indices]
    scale = (expected * deltas).sum() / np.square(expected).sum()
    if np.linalg.norm(deltas / scale - expected, axis=1).max() > 46:
        return None
    return float(scale)


PROFILE_TAG="classic-observer-v1"

def analyze(rgb):
    from .table_reader import Seat, set_positions

    boxes = net.detect(rgb, "classic_detector")

    def group(kind):
        return [b for b in boxes if b.kind == kind]

    players, stacks, pots = group("seat"), group("stack"), group("pot")
    if not (2 <= len(players) <= 6 and len(stacks) >= 2):
        return None
    # A full set of panels still locates the table when the pot temporarily disappears.
    if len(players) == 6:
        xs = sorted(s.x for s in players)
        ys = sorted(s.y for s in players)
        pots.append(net.Box("pot", (xs[0] + xs[-1]) / 2, ys[0] + (ys[-1] - ys[0]) * 149 / 541, 0, 0, 0))
    for pot in pots:
        unit = layout_scale(players, pot)
        if unit is not None:
            break
    else:
        return None
    if sum(
        any(abs(b.x - s.x) < 62 * unit and abs(b.y - s.y - 17 * unit) < 20 * unit for b in stacks)
        for s in players
    ) < min(3, len(players)):
        return None
    seats = []
    for s in players:
        active = any(
            abs(b.x - s.x) < 60 * unit and abs(b.y - s.y + 60 * unit) < 26 * unit for b in group("back")
        )
        seats.append(Seat(round(s.x), round(s.y), active=active))

    def nearest(x, y):
        return min(seats, key=lambda s: math.hypot(s.x - x, s.y - y))

    if markers := group("dealer"):
        d = markers[0]
        nearest(d.x, d.y).dealer = True
    hits = faces(rgb, group("card"), unit)
    for c in hits:
        x, y, w, h = c.blob_box
        if h < w:
            nearest(x + w / 2, y + h + 40 * unit).active = True
    set_positions(seats)
    x, y = round(pot.x), round(pot.y)
    dx, dy = round(80 * unit), round(21 * unit)
    region = rgb[max(y - dy, 0) : y + dy, max(x - dx, 0) : x + dx]
    value = amount(region) if 0.94 < unit < 1.06 else None
    return boxes, seats, hits, value, None
