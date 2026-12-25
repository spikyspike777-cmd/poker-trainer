"""Public action likelihoods used where replaying an exact line is impossible.

The distributions are explicit modelling assumptions. They are not learned HUD
frequencies. Never condition both the prior and the solver on the same action.
"""

from bisect import bisect_left, bisect_right
from functools import lru_cache
from itertools import combinations
from math import exp

import eval7

from ..state import to_eval7

STREETS = ("flop", "turn", "river")


def observed(state):
    """Infer prices from street totals. A raise is the increase / pot after call."""
    rows = {s: [] for s in STREETS}
    for i, (street, actor, kind) in enumerate(state.history):
        if street in rows:
            amount = state.history_amounts[i] if i < len(state.history_amounts) else 0
            rows[street].append((actor, kind, amount))
    current = state.street
    start = state.pot - (
        sum(p.bet for p in state.contest.players)
        if state.contest
        else state.to_call + 2 * state.hero_invested
    )
    for street in reversed(STREETS[: STREETS.index(current) + 1]):
        entries = rows[street]
        if not entries:
            continue
        paid = {}
        price = 0.0
        amounts = []
        for actor, kind, to in entries:
            before = sum(paid.values()) + max(0.0, price - paid.get(actor, 0.0))
            if kind in ("bet", "raise"):
                inc = to - price
                if to > price:
                    paid[actor] = price = to
                amounts.append((actor, kind, inc, before))
            elif kind == "call":
                paid[actor] = price
                amounts.append((actor, kind, 0.0, before))
            elif kind == "check":
                amounts.append((actor, kind, 0.0, before))
        if street != current:
            # At least one opponent matched a bet if we reached the next street.
            start -= max(sum(paid.values()), 2 * price)
        last = None
        for actor, kind, inc, before in amounts:
            if kind in ("bet", "raise"):
                last = inc / (start + before) if inc > 0 and start > 0 else None
            yield street, actor, kind, last if kind != "check" else None


@lru_cache(maxsize=256)
def distribution(board):
    deck = [c for c in eval7.Deck().cards if c not in board]
    return sorted(eval7.evaluate([*board, *h]) for h in combinations(deck, 2))


@lru_cache(maxsize=32000)
def strength(board, hand):
    values = distribution(board)
    value = eval7.evaluate([*board, *hand])
    q = (bisect_left(values, value) + bisect_right(values, value)) / (2 * len(values))
    # A lone high card of a possible flush suit removes nut combinations.
    blocker = 0.0
    draw = 0.0
    for c in hand:
        n = sum(x.suit == c.suit for x in board)
        held = sum(x.suit == c.suit for x in hand)
        if n >= 3 and n + held < 5 and c.rank >= 10:
            blocker = max(blocker, (c.rank - 9) / 3)
        if len(board) < 5 and n + held == 4:
            draw = 1.0
    if len(board) < 5:
        ranks = {c.rank for c in (*board, *hand)}
        if 12 in ranks:
            ranks.add(-1)
        outs = set()
        for start in range(-1, 9):
            run = set(range(start, start + 5))
            missing = run - ranks
            if len(missing) == 1 and any(c.rank in run for c in hand):
                outs.update(missing)
        draw = max(draw, min(1.0, 0.45 * len(outs)))
    return q, draw, blocker


def likelihood(kind, size, features, bluffs=1.0, ip=False):
    q, draw, blocker = features
    size = 0.65 if size is None else min(4.0, max(0.02, size))
    pressure = size / (0.5 + size)
    strong = 1 / (1 + exp(-13 * (q - 0.52 - 0.38 * pressure)))
    if kind == "check":
        return 0.92 - (0.64 if ip else 0.32) * strong - 0.12 * draw
    if kind == "call":
        return 0.025 + 0.78 / (1 + exp(-10 * (max(q, 0.67 * draw) - 0.24 - 0.48 * pressure))) * (
            1 - 0.55 * strong
        )
    if kind not in ("bet", "raise"):
        return 1.0
    bluff = min(1.0, max(0.1, bluffs) * (0.09 + 0.33 * draw + 0.22 * blocker)) * (1 - q) ** 1.4
    value = strong ** (1.7 if kind == "raise" else 1.0)
    return min(0.99, 0.015 + 0.83 * value + bluff * (1 - 0.5 * pressure))


def update(state, who, hands, weights, *, current, bluffs=1.0, ip=False, implied=None):
    """Bayes update for each observed action, scaled to preserve the input mass."""
    events = [(s, k, r) for s, a, k, r in observed(state) if a == who and (current or s != state.street)]
    if current and implied and not any(s == state.street for s, _, _ in events):
        events.append((state.street, *implied))
    prior = list(weights)
    board = to_eval7(state.board)
    for street, kind, size in sorted(events, key=lambda e: STREETS.index(e[0])):
        visible = tuple(board[: 3 + STREETS.index(street)])
        post = [
            w * likelihood(kind, size, strength(visible, tuple(h)), bluffs, ip)
            for h, w in zip(hands, prior, strict=True)
        ]
        mass = sum(post)
        if mass > 0:
            scale = sum(prior) / mass
            prior = [x * scale for x in post]
    return prior


def tilt(board, hands, weights, amount):
    """Perturb relative masses smoothly, keeping existing zeroes and blockers."""
    base = list(weights) if weights is not None else [1.0] * len(hands)
    if not amount:
        return base
    out = [
        w * exp(amount * (2 * strength(tuple(board), tuple(h))[0] - 1))
        for h, w in zip(hands, base, strict=True)
    ]
    scale = sum(base) / (sum(out) or 1.0)
    return [w * scale for w in out]
