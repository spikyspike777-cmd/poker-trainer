"""One set of saved action prices for hand history, session review and drills."""

from dataclasses import dataclass
from math import isfinite

# Accommodate up to one tenth of a percentage point of accumulated rounding.
# Never rescale a partial distribution. Malformed/duplicate entries invalidate it.
FREQUENCY_TOLERANCE = 0.001
SIZE_TOLERANCE = 1e-9
FORCED_TOLERANCE = 1e-8  # same call/all-in canonicalization as rated_actions


def available(b):
    return (["fold", "call"] if b.due else ["check"]) + (
        ["raise" if b.high else "bet"] if b.can_raise else []
    )


def finite(x):
    try:
        return type(x) in (float, int) and isfinite(x)
    except OverflowError:
        return False


def normalize(kind, to, bounds):
    if kind not in ("fold", "check", "call", "bet", "raise", "allin"):
        return None
    if bounds is None:
        return (kind, to) if finite(to) and to >= 0 else None
    b = bounds
    if kind in ("fold", "check"):
        return (kind, b.paid) if kind == ("fold" if b.due else "check") else None
    if not finite(to):
        return None
    if kind == "allin":
        if abs(to - b.maximum) > FORCED_TOLERANCE:
            return None
        kind = ("raise" if b.high else "bet") if b.can_raise else "call"
    if kind == "call":
        return (kind, b.paid + b.due) if b.due and abs(to - b.paid - b.due) <= FORCED_TOLERANCE else None
    return (kind, to) if kind == ("raise" if b.high else "bet") and b.legal(to) else None


@dataclass(frozen=True)
class Action:
    kind: str
    total: float
    added: float | None
    ev: float
    frequency: float | None
    saved_total: float | None = None


def validated_prices(entries, b=None, *, confirm_frequencies=False):
    good, conflicts, saved = {}, set(), {}
    frequency_ok = confirm_frequencies
    for item in entries if isinstance(entries, (tuple, list)) else ():
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            frequency_ok = False
            continue
        kind, to, f, ev = item
        key = normalize(kind, to, b)
        if key is None or not finite(ev):
            frequency_ok = False
            continue
        if key in good:
            frequency_ok = False
            if ev != good[key][0]:
                conflicts.add(key)
            continue
        good[key] = (ev, f)
        # Older exercise fingerprints used the raw marker for check/fold.
        saved[key] = to if kind in ("check", "fold") and finite(to) else key[1]
        if not finite(f) or not 0 <= f <= 1:
            frequency_ok = False
    if frequency_ok and abs(sum(f for ev, f in good.values()) - 1) > FREQUENCY_TOLERANCE + 1e-12:
        frequency_ok = False
    if b and set(available(b)) != {k for k, t in good}:
        frequency_ok = False
    return [
        Action(k, t, max(0, t - b.paid) if b else None, ev, f if frequency_ok else None, saved[k, t])
        for (k, t), (ev, f) in good.items()
        if (k, t) not in conflicts
    ]


def matches(x, key):
    return bool(key and x.kind == key[0] and abs(x.total - key[1]) <= SIZE_TOLERANCE)


def price_loss(rows, key):
    """Compare only an unambiguous node and the best alternative in this tree."""
    played = [row for row in rows if matches(row, key)]
    if len(played) != 1:
        return None
    return round(max(x.ev for x in rows) - played[0].ev, 8)
