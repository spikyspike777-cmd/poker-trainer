"""Queues for local, blind exercises. No Qt, session mutations or solving."""
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from random import Random

from .betting import from_state
from .training_review import select, aggregate_unit

ERROR = 1e-6


def legal_kinds(r):
    b = from_state(r.state)
    return (['fold', 'call'] if b.due else ['check']) + (
        ['raise' if b.high else 'bet'] if b.can_raise else [])


def rated_actions(r):
    """Only finite, legal alternatives; all-in labels resolve through betting bounds."""
    if r.state is None:
        return []
    b = from_state(r.state)
    kinds = legal_kinds(r)
    result = []
    for kind, to, _, ev in r.alternatives:
        if not isinstance(ev, (float, int)) or not isfinite(ev):
            continue
        if kind == 'allin' and abs(to - b.maximum) <= 1e-8:
            kind = ('raise' if b.high else 'bet') if b.can_raise else 'call'
        if kind not in kinds or kind in ('bet', 'raise') and not b.legal(to):
            continue
        if kind == 'call' and abs(to - b.paid - b.due) > 1e-8:
            continue
        result.append((kind, to, ev))
    return result


def build_queue(rows, limit=10, errors=False, seed=None):
    rng = Random(seed)
    candidates = select(rows)
    rng.shuffle(candidates)
    chosen, seen, reasons = [], set(), Counter()
    for r in candidates:
        hand = (r.source, r.hand_id)
        if r.state is None:
            reasons['нет состояния до хода'] += 1
        elif len({(k, to) for k,to,ev in rated_actions(r)}) < 2:
            reasons['нет двух оценённых легальных альтернатив'] += 1
        elif errors and (r.measured is None or r.measured <= ERROR):
            reasons['нет измеренной ошибки'] += 1
        elif hand in seen:
            reasons['другой момент той же раздачи'] += 1
        else:
            chosen.append(r)
            seen.add(hand)
    return chosen[:limit], len(chosen), reasons


@dataclass(frozen=True)
class Attempt:
    decision: object
    kind: str
    to: float | None
    loss: float | None


class Series:
    def __init__(self, rows):
        self.rows = list(rows)
        self.index = 0
        self.attempts = {}

    @property
    def current(self):
        return self.rows[self.index]

    def answer(self, kind, to=None):
        if self.index in self.attempts:
            return self.attempts[self.index]
        r = self.current
        loss = r.grade(kind, to)
        item = Attempt(r, kind, to if kind in ('bet', 'raise') else None, loss)
        self.attempts[self.index] = item
        return item

    def skip(self):
        self.attempts.setdefault(self.index, Attempt(self.current, 'skip', None, None))

    def mistakes(self):
        return [a.decision for a in self.attempts.values() if a.loss is not None and a.loss > ERROR]

    def statistics(self):
        values = list(self.attempts.values())
        rated = [a for a in values if a.loss is not None]
        skipped = sum(a.kind == 'skip' for a in values)
        unit_means = {}
        for unit in ('BB', 'турнирные BB'):
            losses = [a.loss for a in rated if aggregate_unit(a.decision) == unit]
            if losses:
                unit_means[unit] = sum(losses) / len(losses)
        return len(values) - skipped, skipped, len(rated), unit_means
