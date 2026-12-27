"""Read-only statistics on the stored decision, not a new solve."""

from dataclasses import dataclass
from collections import Counter, defaultdict
from .action_prices import FORCED_TOLERANCE, normalize, validated_prices
from .betting import from_state
from .training_review import aggregate_unit, select
from .training_series import ERROR


def actions(r):
    bounds = from_state(r.state) if r.state else None
    return validated_prices(
        r.alternatives, bounds, confirm_frequencies=r.frequency_scope in ("exact", "abstract")
    )


def played(r):
    b = from_state(r.state) if r.state else None
    to = r.effective_total if r.effective_total is not None else r.total
    return normalize(r.kind, to, b)


def answer_key(r, attempt):
    if attempt is None:
        return None
    b = from_state(r.state) if r.state else None
    to = b.paid + b.due if b and attempt.kind == "call" else attempt.to
    return normalize(attempt.kind, to, b)


MIN_RATED_HANDS = 10
MIN_ERROR_HANDS = 3
ADDITIVE_UNITS = {"BB", "турнирные BB"}


@dataclass(frozen=True)
class LossCell:
    rows: tuple
    rated: int
    total: float | None
    average: float | None

    def value(self, average=False):
        return self.average if average else self.total


def loss_cell(rows):
    rows = tuple(select(rows))
    values = [r.measured for r in rows if r.measured is not None]
    units = {aggregate_unit(r) for r in rows}
    total = sum(values) if values and len(units) == 1 and units <= ADDITIVE_UNITS else None
    return LossCell(rows, len(values), total, total / len(values) if total is not None else None)


def cells(rows):
    buckets = defaultdict(list)
    for r in select(rows):
        p, st, _, _, _ = r.filters()
        buckets[aggregate_unit(r), p, st].append(r)
    return {k: loss_cell(v) for k, v in buckets.items()}


def actual_family(r):
    key = played(r) if r.state else None
    return key[0] if key else r.kind


@dataclass(frozen=True)
class Leak:
    key: tuple
    cell: LossCell
    actions: tuple
    rated_hands: int
    repeat: tuple


def leaks(rows, average=False, restricted=False):
    """Use all active decisions. Count distinct real hands, not recurrent frames."""
    buckets = defaultdict(list)
    for r in select(rows):
        p, st, _, _, sit = r.filters()
        buckets[p, st, sit, aggregate_unit(r)].append(r)
    patterns = []
    for key, items in buckets.items():
        group = loss_cell(items)
        rated = len({(r.source, r.hand_id) for r in items if r.measured is not None})
        by = defaultdict(list)
        for r in items:
            by[actual_family(r)].append(r)
        parts = []
        repeat = []
        for kind, rs in by.items():
            hands = {(r.source, r.hand_id) for r in rs if r.measured is not None and r.measured > ERROR}
            piece = loss_cell(rs)
            parts.append((kind, piece, len(hands)))
            if (
                not restricted
                and rated >= MIN_RATED_HANDS
                and len(hands) >= MIN_ERROR_HANDS
                and group.total is not None
            ):
                repeat.append(kind)
        parts.sort(key=lambda t: (t[1].value(average) is None, -(t[1].value(average) or 0), t[0]))
        patterns.append(Leak(key, group, tuple(parts), rated, tuple(repeat)))
    return sorted(
        patterns, key=lambda t: (t.cell.value(average) is None, -(t.cell.value(average) or 0), t.key)
    )


def cohort_entry(r):
    if aggregate_unit(r) not in ADDITIVE_UNITS:
        return "не подтверждена общая шкала выплат"
    if not r.state:
        return "нет состояния"
    if r.frequency_scope != "exact":
        return "частоты группы рук" if r.frequency_scope == "abstract" else "нет подтверждённых частот"
    xs = actions(r)
    if not xs or any(x.frequency is None for x in xs):
        return "неполное или противоречивое распределение"
    key = played(r)
    if not key:
        return "неподтверждённое сыгранное действие"
    mass = Counter()
    for x in xs:
        mass[x.kind] += x.frequency
    if key[0] not in mass:
        return "нет сыгранного семейства"
    p, st, _, _, sit = r.filters()
    b = from_state(r.state)
    signature = (
        r.source,
        aggregate_unit(r),
        p,
        st,
        sit,
        tuple(sorted(mass)),
        bool(b.due and abs(b.due - b.stack) <= FORCED_TOLERANCE),
    )
    return signature, key[0], mass


@dataclass(frozen=True)
class Comparison:
    signature: tuple
    members: tuple
    player: dict
    model: dict
    examples: dict
    reasons: dict
    total: int


def comparisons(rows):
    members = select(rows)
    groups = defaultdict(list)
    reasons = Counter()
    for r in members:
        entry = cohort_entry(r)
        if isinstance(entry, str):
            reasons[entry] += 1
        else:
            signature, kind, mass = entry
            groups[signature].append((r, kind, mass))
    results = []
    for signature, cohort in sorted(groups.items(), key=lambda t: (-len(t[1]), t[0])):
        n = len(cohort)
        families = signature[-2]
        observed = {k: tuple(r for r, kind, dist in cohort if kind == k) for k in families}
        player = {k: len(observed[k]) / n for k in families}
        model = {k: sum(dist[k] for r, kind, dist in cohort) / n for k in families}
        excluded = reasons.copy()
        other = len(members) - sum(reasons.values()) - n
        if other:
            excluded["другая ситуация или набор действий"] = other
        results.append(
            Comparison(
                signature,
                tuple(r for r, _, _ in cohort),
                player,
                model,
                observed,
                dict(excluded),
                len(members),
            )
        )
    return results, dict(reasons)
