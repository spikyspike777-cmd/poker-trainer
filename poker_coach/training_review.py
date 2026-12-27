"""Единая неизменяемая карточка *до* решения. Здесь нет исхода/карт следующих улиц."""

from dataclasses import dataclass
from collections import Counter, defaultdict
import json
from .state import GameState
from .action_prices import finite, price_loss, validated_prices
from .betting import from_state


@dataclass
class Decision:
    source: str
    hand_id: str
    step: int
    state: GameState | None
    street: str
    kind: str
    total: float | None
    alternatives: tuple = ()
    unit: str = "BB"
    measured: float | None = None
    reason: str = ""
    locator: tuple = ()
    frequency_scope: str = "unknown"  # exact, abstract, none or unknown
    valuation_source: str = ""
    origin: str = "отсчёт не указан"
    effective_total: float | None = None

    def __post_init__(self):
        for name in ("total", "effective_total"):
            x = getattr(self, name)
            if x is not None and (not finite(x) or x < 0):
                setattr(self, name, None)
        if not isinstance(self.unit, str) or not self.unit:
            self.unit = "единица неизвестна"
        if not isinstance(self.origin, str):
            self.origin = "отсчёт не указан"
        if not isinstance(self.valuation_source, str):
            self.valuation_source = ""
        if self.frequency_scope not in ("exact", "abstract", "unknown", "none"):
            self.frequency_scope = "unknown"
        # Corrupt saves must not poison an entire group's statistics.
        if self.measured is not None and not (finite(self.measured) and self.measured >= 0):
            self.measured = None
            self.reason = self.reason or "некорректная оценка EV"

    @property
    def key(self):
        return f"{self.source}:{self.hand_id}:{self.step}"

    def filters(self):
        s = self.state
        if s is None:
            return ("?", self.street, "?", "?", "?")
        # Depth is the recorded stack at this decision, including street chips.
        depth = s.stack + (s.hero_invested or 0)
        return (
            s.hero_pos,
            self.street,
            "≤20" if depth <= 20 else "21–60" if depth <= 60 else ">60",
            "≤10" if s.pot <= 10 else "10–40" if s.pot <= 40 else ">40",
            "несколько соперников" if s.extra_villains else "ответ на ставку" if s.to_call else "без ставки",
        )

    def prompt(self):
        if self.state is None:
            raise ValueError("Нет проверенного состояния перед ходом.")
        s = self.state
        b = from_state(s)
        return dict(
            hand=self.hand_id,
            step=self.step + 1,
            street=self.street,
            position=s.hero_pos,
            hero=list(s.hero_cards),
            board=list(s.board),
            pot=s.pot,
            stack=s.stack,
            to_call=b.due,
            history=list(s.history),
            amounts=list(s.history_amounts),
            preflop=s.preflop_actions,
        )

    def grade(self, kind, to=None):
        b = from_state(self.state)
        if kind in ("bet", "raise"):
            if kind != ("raise" if b.high else "bet") or not finite(to) or not b.legal(to):
                raise ValueError("Недопустимый размер ставки/рейза.")
        elif kind not in (("fold", "call") if b.due else ("check",)):
            raise ValueError("Такой ход сейчас недоступен.")
        target = to if kind in ("bet", "raise") else b.paid + (b.due if kind == "call" else 0)
        # Do not match an unpriced manual size to a neighbouring tree node.
        return price_loss(validated_prices(self.alternatives, b), (kind, target))

    def packed(self):
        return dict(
            source=self.source,
            hand_id=self.hand_id,
            step=self.step,
            state=self.state.model_dump(mode="json") if self.state else None,
            street=self.street,
            kind=self.kind,
            total=self.total,
            alternatives=self.alternatives,
            unit=self.unit,
            measured=self.measured,
            reason=self.reason,
            frequency_scope=self.frequency_scope,
            valuation_source=self.valuation_source,
            origin=self.origin,
            effective_total=self.effective_total,
        )

    @classmethod
    def unpack(cls, row):
        return cls(**{**row, "state": GameState.model_validate(row["state"]) if row.get("state") else None})


def frequency_scope(source, confirmed):
    if not confirmed or not isinstance(source, str) or not source.strip():
        return "none" if confirmed is False else "unknown"
    low = source.split(" · диапазоны — ")[0].casefold()
    if any(x in low for x in ("эвристик", "heuristic")):
        return "none"
    if any(x in low for x in ("mccfr", "групп похож", "кластер", "абстракт", "чарт", "префлоп-таблица")):
        return "abstract"
    # Legacy reports have no typed provenance. A non-empty label alone is
    # insufficient evidence that the policy is for this exact private hand.
    if low.startswith(("rustcfr", "свой солвер на rust (", "свой солвер ривера (")):
        return "exact"
    return "unknown"


def analysis_metadata(a):
    if a is None:
        return {}
    try:
        confirmed = a.has_frequencies
    except (TypeError, ValueError):
        confirmed = False
    return dict(
        frequency_scope=frequency_scope(a.source, confirmed), valuation_source=a.source, origin=a.ev_origin
    )


def journal_metadata(report, actions):
    """Metadata and the independently stored action array must describe the same solve."""
    a = report.get("analysis") or {}
    if not isinstance(a, dict):
        return {}
    source = a.get("source") or ""
    values = a.get("action_values") or []
    confirmed = (
        a.get("modeled") is False
        and bool(actions)
        and isinstance(values, list)
        and len(values) == len(actions)
        and all(isinstance(v, dict) for v in values)
    )
    if confirmed:
        try:
            if any(
                not finite(v.get("frequency"))
                or not finite(v.get("total"))
                or not finite(v.get("ev"))
                or v.get("unit", a.get("ev_unit")) != a.get("ev_unit")
                or v.get("source", source) != source
                or v.get("origin", a.get("ev_origin")) != a.get("ev_origin")
                for v in values
            ):
                raise ValueError("inconsistent saved policy")
            expected = sorted((v["kind"], v["total"], v["frequency"], v["ev"]) for v in values)
            confirmed = expected == sorted(tuple(x) for x in actions)
        except (KeyError, TypeError, ValueError):
            confirmed = False
    scope = (
        frequency_scope(source, True) if confirmed else ("none" if a.get("modeled") is True else "unknown")
    )
    return dict(
        frequency_scope=scope,
        valuation_source=source,
        origin=a.get("ev_origin") or "старый отчёт: отсчёт не указан",
    )


def analysis_for_display(report, state):
    """Make the inspector follow the same evidence rules as journal exercises.

    Never modify a stored report or use the cleaned copy for a new calculation.
    """
    from .session import restore_analysis

    a = restore_analysis(report)
    raw = a.all_actions if isinstance(a.all_actions, (list, tuple)) else ()
    scope = journal_metadata(report, raw).get("frequency_scope")
    b = from_state(state) if state is not None else None
    rows = validated_prices(raw, b, confirm_frequencies=scope in ("exact", "abstract"))
    a.all_actions = [(x.kind, x.total, x.frequency or 0.0, x.ev) for x in rows]
    # The compact mix can be missing or stale, so derive it from checked rows.
    a.mix = [
        (x.kind, x.added if x.kind == "call" else x.total, x.frequency, x.ev)
        for x in sorted(rows, key=lambda x: x.frequency or 0.0, reverse=True)
        if x.frequency
    ]
    if not a.mix:
        a.most_frequent_action = None
    values = a.action_values if isinstance(a.action_values, list) else ()
    a.action_values = [
        v
        for v in values
        if isinstance(v, dict)
        and isinstance(v.get("kind"), str)
        and finite(v.get("total"))
        and finite(v.get("paid_now"))
        and v["paid_now"] >= 0
    ]
    return a


def imported(hands):
    return [
        reconcile(
            Decision(
                "PokerStars",
                h.hand_id,
                i,
                d.state,
                d.street,
                "bet" if d.actual.startswith("бет ") else d.kind,
                d.played_total,
                tuple(d.advice.all_actions if d.advice else ()),
                d.ev_unit or "BB",
                d.ev_loss,
                d.loss_reason or d.note,
                (h.hand_id, i),
                effective_total=getattr(d, "effective_total", None),
                **analysis_metadata(d.advice),
            )
        )
        for h in hands
        for i, d in enumerate(h.decisions)
    ]


def reconcile(r):
    # Some old imports matched a nearby tree size. Never give it that price.
    from .strategy_review import actions, played

    if r.state and r.alternatives:
        xs = actions(r)
        r.measured = price_loss(xs, played(r))
        if r.measured is not None:
            r.reason = ""
        else:
            r.reason = r.reason or "сыгранный размер не оценён"
    return r


def read_report(raw):
    try:
        report = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return report if isinstance(report, dict) else {}


def journal_entries(store, game):
    """The session summary and drills must count identical events and prices."""
    from . import session

    for j, h in enumerate(store.hands(game)):
        frames = store.frames(h["id"])
        for idx, (left, right) in enumerate(zip(frames, frames[1:])):
            old = store.get(left["id"])
            new = store.get(right["id"])
            if any(t.get(flag) for t in (new, old) for flag in ("replay", "practice", "exercise")) or right[
                "caption"
            ].startswith("История ·"):
                continue
            prior = old["events"]
            events = new["events"]
            if events[: len(prior)] != prior:
                continue
            added = [e for e in events[len(prior) :] if e["kind"] not in ("blind", "refund")]
            if len(added) != 1:
                continue
            e = added[0]
            if e["i"] != old["hero"] or e.get("backfill"):
                continue
            rec = read_report(left["report"])
            reason = ""
            try:
                s = (
                    GameState.model_validate(rec["solve_state"])
                    if rec.get("solve_state")
                    else session.state(old)
                )
            except (ValueError, TypeError, KeyError) as err:
                s = None
                reason = str(err)
            raw = rec.get("actions")
            alts = tuple(raw) if isinstance(raw, (list, tuple)) else ()
            loss = None
            review = rec.get("ev_review")
            explanation = review.get("reason") if isinstance(review, dict) else None
            if isinstance(review, dict) and (review.get("kind"), review.get("to")) != (
                e["kind"],
                e.get("to"),
            ):
                explanation = None
            reason = reason or (
                explanation
                if isinstance(explanation, str) and explanation
                else "нет расчёта"
                if not rec
                else "нет EV у источника"
                if not alts
                else "для старого отчёта настройки неизвестны"
                if not rec.get("solve_state")
                else "сыгранный размер не оценён"
            )
            unit = (rec["analysis"].get("ev_unit") if isinstance(rec.get("analysis"), dict) else None) or (
                "единицы призовых выплат"
                if rec.get("unit") == "приз."
                else "турнирные BB"
                if old.get("tournament")
                else "BB"
            )
            row = Decision(
                "Журнал",
                str(h["id"]),
                left["id"],
                s,
                e["street"],
                e["kind"],
                e.get("to"),
                alts,
                unit,
                loss,
                reason,
                (j, idx),
                **journal_metadata(rec, alts),
            )
            yield reconcile(row), e, rec


def journal(store, game):
    return [decision for decision, _, _ in journal_entries(store, game)]


def select(rows, filters=(), repeated=False):
    unique = {r.key: r for r in rows}
    visible = [
        r
        for r in unique.values()
        if all(not wanted or wanted == seen for wanted, seen in zip(filters, r.filters()))
    ]
    if not repeated:
        return visible

    def family(r):
        position, street, _, _, situation = r.filters()
        return position, street, r.kind, situation, aggregate_unit(r)

    errors = [r for r in visible if r.measured is not None and r.measured > 1e-6]
    hands = defaultdict(set)
    for r in errors:
        hands[family(r)].add((r.source, r.hand_id))
    return [r for r in errors if len(hands[family(r)]) >= 2]


def summary(rows):
    groups = loss_groups(rows)
    losses = {}
    for g in groups:
        if g.loss is not None:
            losses[g.unit] = g.loss
        elif g.rated == 1:
            # One individual prize assessment is safe to show, but never sum them.
            losses[g.unit] = next(r.measured for r in g.decisions if r.measured is not None)
    return dict(total=sum(len(g.decisions) for g in groups), rated=sum(g.rated for g in groups), loss=losses)


# Saved reports have no currency or common payout-scale identifier. Never
# invent comparability from identical payout numbers in different tournaments.
def aggregate_unit(r):
    table = (r.state.contest or r.state.preflop_table) if r.state else None
    if r.unit == "BB" and table and table.tournament:
        return "турнирные BB"
    return r.unit or "единица неизвестна"


@dataclass(frozen=True)
class LossGroup:
    name: str
    unit: str
    decisions: tuple
    rated: int
    loss: float | None
    average: float | None

    def metric(self, by_average):
        return self.average if by_average else self.loss


def loss_groups(rows, dimension=None, by_average=False):
    """Row membership, coverage and statistics come from the same unique keys."""
    buckets = defaultdict(list)
    for r in select(rows):
        name = r.filters()[dimension] if dimension is not None else "Все"
        buckets[name, aggregate_unit(r)].append(r)
    result = []
    for (name, unit), members in buckets.items():
        values = [r.measured for r in members if r.measured is not None]
        total = sum(values) if values and unit in ("BB", "турнирные BB") else None
        result.append(
            LossGroup(
                name,
                unit,
                tuple(members),
                len(values),
                total,
                total / len(values) if total is not None else None,
            )
        )

    # A prize value and chip loss are not commensurate, even for sorting.
    def order(g):
        v = g.metric(by_average)
        return g.unit, v is None, -(v or 0.0), g.name

    return sorted(result, key=order)


def missing_reasons(rows):
    return Counter(r.reason or "нет сохранённой оценки" for r in select(rows) if r.measured is None)
