"""No-limit betting legality. Amounts are in BB, raises are street totals."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

EPS = 1e-6


@dataclass(frozen=True)
class Bounds:
    paid: float
    stack: float
    high: float
    increment: float
    reopened: bool = True
    opponent: bool = True
    complete: bool = True

    @property
    def due(self):
        return min(self.stack, max(0., self.high - self.paid))

    @property
    def maximum(self):
        return self.paid + self.stack

    @property
    def full_minimum(self):
        return self.high + self.increment

    @property
    def minimum(self):
        return min(self.maximum, self.full_minimum)

    @property
    def can_raise(self):
        return self.opponent and self.reopened and self.maximum > self.high + EPS

    def legal(self, target):
        return (isfinite(target) and self.can_raise and target > self.high + EPS
                and self.minimum - EPS <= target <= self.maximum + EPS)

    def validate(self, target):
        if not self.legal(target):
            if not self.opponent:
                raise ValueError("Нет соперника, который может ответить на повышение")
            if not self.reopened:
                raise ValueError("Неполный олл-ин не открыл право повторного рейза")
            raise ValueError(f"Недопустимый размер ставки: минимум {self.minimum:g} BB, "
                             f"максимум {self.maximum:g} BB (итог за улицу)")


@dataclass
class Round:
    high: float = 0.
    increment: float = 1.
    acted: dict = field(default_factory=dict)
    complete: bool = True

    def observe(self, actor, kind, total):
        if kind == "blind":
            self.high = max(self.high, total)
            return
        if kind in ("bet", "raise"):
            delta = total - self.high
            if delta + EPS >= self.increment:
                self.increment = delta
            if delta <= EPS:
                self.complete = False
            self.high = max(self.high, total)
        if kind in ("check", "call", "bet", "raise"):
            self.acted[actor] = self.high

    def bounds(self, actor, paid, stack, high, opponent=True):
        known = self.complete and abs(high - self.high) < EPS
        # If only a snapshot is present the last full raise cannot exceed
        # the highest contribution. Do not invent a smaller full raise.
        inc = self.increment if known else max(1., high)
        previous = self.acted.get(actor)
        reopened = previous is None or high - previous + EPS >= inc
        return Bounds(paid, stack, high, inc, reopened, opponent, known)


def refund(contributions):
    """Unmatched excess over the second highest, folded chips included."""
    ordered = sorted(enumerate(contributions), key=lambda x: -x[1])
    i, top = ordered[0]
    return i, max(0., top - ordered[1][1]) if len(ordered) > 1 else top


def from_session(t, i):
    pre = not t["board"]
    import_index = {0:"preflop", 3:"flop", 4:"turn", 5:"river"}
    street = import_index[len(t["board"])]
    r = Round(1. if pre else 0.)
    for event in t["events"]:
        if event["street"] == street and event["kind"] not in ("refund",):
            r.observe(event["i"], event["kind"], event["to"])
    seats = t["seats"]
    p = seats[i]
    high = max(q["bet"] for q in seats)
    callable_seats = sum(q["active"] and q["stack"] > EPS for q in seats)
    if pre and ((t["pot"] > 0 and callable_seats >= 2) or high >= 1):
        high = max(1., high)
    if i == t["hero"]:
        high = max(high, p["bet"] + t["call"])
    opponent = any(j != i and q["active"] and q["stack"] > EPS and
                   q["stack"] + q["bet"] > high + EPS for j, q in enumerate(seats))
    return r.bounds(i, p["bet"], p["stack"], high, opponent)


def call_terms(state):
    """Eligible pot before a call and amount still due, both in BB.

    Keep the ledger intact. Chips over the caller's cap can belong to
    somebody else's side pot. Antes are common money, never live bets.
    """
    table = state.contest or (state.preflop_table if not state.board else None)
    if table is None:
        cost = min(state.to_call, state.stack)
        return state.pot - (state.to_call - cost), cost
    hero = table.players[0]
    cost = min(hero.stack, max(0., ledger_high(table.players, not state.board) - hero.bet))
    cap = hero.prior + hero.bet + hero.stack
    excess = sum(max(0., seat.prior + seat.bet - cap) for seat in table.players[1:])
    return max(0., state.pot - excess), cost


def effective_hu(s):
    """Remove only uncallable heads-up excess, not contributions to multiway side pots."""
    if not s.board or s.contest or s.extra_villains or s.to_call <= s.stack:
        return s
    excess = s.to_call - s.stack
    amounts = list(s.history_amounts)
    if amounts and len(amounts) == len(s.history) and s.history[-1] in (
            (s.street, "villain", "bet"), (s.street, "villain", "raise")):
        amounts[-1] = s.hero_invested + s.stack
    context = s.betting_context
    if context is not None:
        context = context.model_copy(update={"high": s.hero_invested + s.stack, "opponent": False})
    return s.model_copy(update={"pot": s.pot - excess, "to_call": s.stack,
                                "history_amounts": amounts, "betting_context": context})


def ledger_high(seats,pre):
    """Цена номинального BB сохраняется, пока другой игрок может ответить."""
    actual=max(p.bet for p in seats if p.active)
    short_bb=any(p.active and p.pos=="BB" and p.bet<1-EPS and p.stack<=EPS for p in seats)
    return max(1.,actual) if pre and short_bb and any(p.active and p.stack>EPS for p in seats[1:]) else actual

def from_state(s):
    pre = not s.board
    r = Round(1. if pre else 0.)
    actor = s.hero_pos if pre else "hero"
    paid = s.hero_invested
    if pre:
        # Legacy API supplied only remaining stack and the price. Explicit
        # hand history is stronger evidence than an assumed forced blind.
        toks = (s.preflop_actions or "").split("/")
        for who, kind in zip(toks[::2], toks[1::2]):
            if kind.endswith("bb"):
                try:
                    value = float(kind[:-2])
                except ValueError:
                    r.complete = False
                    continue
                r.observe(who, "raise", value)
            elif kind in ("call", "check", "fold"):
                r.observe(who, kind, r.high)
            else:
                r.complete = False
        if not paid and not s.contest:
            paid = r.acted.get(actor, {"SB": .5, "BB": 1.}.get(actor, 0.))
    else:
        for index, (street, who, kind) in enumerate(s.history):
            if street != s.street:
                continue
            if kind in ("bet", "raise") and (index >= len(s.history_amounts) or not s.history_amounts[index]):
                r.complete = False
                continue
            total = s.history_amounts[index] if kind in ("bet", "raise") else r.high
            r.observe(who, kind, total)
    high = max(1. if pre else 0., paid + s.to_call)
    opponent = True
    stack = s.stack
    table = s.contest or (s.preflop_table if pre else None)
    if table:
        seats = table.players
        paid, stack = seats[0].bet, seats[0].stack
        high = max(ledger_high(seats,pre),paid)
        opponent = any(q.active and q.stack > EPS and q.bet + q.stack > high + EPS for q in seats[1:])
    if s.betting_context is not None:
        c = s.betting_context
        return Bounds(paid, stack, c.high, c.increment, c.reopened, c.opponent and opponent, c.complete)
    return r.bounds(actor, paid, stack, high, opponent)
