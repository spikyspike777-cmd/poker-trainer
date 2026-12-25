"""Small river policy prior. Inference uses only NumPy, never the queried hand."""

from functools import lru_cache
from pathlib import Path

import eval7
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "data" / "river_policy.npz"


def features(board, ranges, weights, stack_pot):
    scores = [np.array([eval7.evaluate([*board, *h]) for h in hs]) for hs in ranges]
    cards = [
        np.array([sum(1 << (4 * c.rank + c.suit) for c in h) for h in hs], dtype=np.uint64) for hs in ranges
    ]
    live = (cards[0][:, None] & cards[1]) == 0
    delta = np.sign(scores[0][:, None] - scores[1])
    out = []
    for p in (0, 1):
        m, d = (live, delta) if not p else (live.T, -delta.T)
        opp = np.asarray(weights[1 - p], dtype=float)
        opp = opp / max(opp.sum(), 1e-12)
        mass = m * opp
        avail = mass.sum(axis=1)
        win = (mass * (d > 0)).sum(axis=1) / np.maximum(avail, 1e-12)
        tie = (mass * (d == 0)).sum(axis=1) / np.maximum(avail, 1e-12)
        eq = win + tie * 0.5
        own = np.asarray(weights[p], dtype=float)
        own = own / max(own.sum(), 1e-12)
        out.append(
            np.column_stack(
                [
                    eq,
                    eq * eq,
                    tie,
                    1 - avail,
                    ((d < 0) * opp * (~m)).sum(axis=1),
                    np.full_like(eq, p),
                    np.full_like(eq, own @ eq),
                    np.full_like(eq, own @ (eq > 0.9)),
                    np.full_like(eq, min(2.0, np.log1p(stack_pot) / 2)),
                ]
            ).astype("f")
        )
    return out


@lru_cache(maxsize=1)
def _load():
    if not MODEL.exists():
        return None
    with np.load(MODEL, allow_pickle=False) as data:
        return tuple(data[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))


def policy(board, ranges, weights, spr):
    layers = _load()
    if layers is None:
        return None
    w1, b1, w2, b2, w3, b3 = layers

    def predict(x):
        h = np.maximum(0, x @ w1 + b1)
        h = np.maximum(0, h @ w2 + b2)
        return (1 / (1 + np.exp(-np.clip(h @ w3 + b3, -7, 7)))).ravel().tolist()

    return tuple(map(predict, features(board, ranges, weights, spr)))
