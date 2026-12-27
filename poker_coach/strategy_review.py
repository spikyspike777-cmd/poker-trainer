"""Read-only statistics on the stored decision, not a new solve."""
from dataclasses import dataclass
from math import isfinite
from .betting import from_state
from .training_review import aggregate_unit, select
from .training_series import legal_kinds, ERROR

# Accommodate up to one tenth of a percentage point of accumulated rounding.
# Never rescale a partial distribution. Malformed/duplicate entries invalidate it.
FREQUENCY_TOLERANCE = .001
SIZE_TOLERANCE = 1e-9


def finite(x):
    return type(x) in (float, int) and isfinite(x)


def normalize(kind, to, bounds):
    if kind not in ('fold','check','call','bet','raise','allin'):
        return None
    if bounds is None:
        return (kind, to) if finite(to) else None
    b = bounds
    if kind in ('fold', 'check'):
        return (kind,b.paid) if kind == ('fold' if b.due else 'check') else None
    if not finite(to):
        return None
    if kind == 'allin':
        if abs(to-b.maximum)>SIZE_TOLERANCE:
            return None
        kind = ('raise' if b.high else 'bet') if b.can_raise else 'call'
    if kind == 'call':
        return (kind,b.paid+b.due) if b.due and abs(to-b.paid-b.due)<=SIZE_TOLERANCE else None
    return (kind,to) if kind==('raise' if b.high else 'bet') and b.legal(to) else None


@dataclass(frozen=True)
class Action:
    kind: str
    total: float
    added: float | None
    ev: float
    frequency: float | None


def actions(r):
    b = from_state(r.state) if r.state else None
    good, conflicts = {}, set()
    frequency_ok = r.frequency_scope in ('exact', 'abstract')
    for item in r.alternatives or ():
        if not isinstance(item,(list,tuple)) or len(item)!=4:
            frequency_ok=False
            continue
        kind,to,f,ev=item
        key=normalize(kind,to,b)
        if key is None or not finite(ev):
            frequency_ok=False
            continue
        if key in good:
            frequency_ok=False
            if ev!=good[key][0]:
                conflicts.add(key)
            continue
        good[key]=(ev,f)
        if not finite(f) or not 0<=f<=1:
            frequency_ok=False
    if frequency_ok and abs(sum(f for ev,f in good.values())-1)>FREQUENCY_TOLERANCE+1e-12:
        frequency_ok=False
    if b and set(legal_kinds(r)) != {k for k,t in good}:
        frequency_ok=False
    return [Action(k,t,max(0,t-b.paid) if b else None,ev,f if frequency_ok else None)
            for (k,t),(ev,f) in good.items() if (k,t) not in conflicts]


def played(r):
    b=from_state(r.state) if r.state else None
    to=r.effective_total if r.effective_total is not None else r.total
    return normalize(r.kind,to,b)


def matches(x, key):
    return bool(key and x.kind==key[0] and abs(x.total-key[1])<=SIZE_TOLERANCE)


def answer_key(r, attempt):
    if attempt is None:
        return None
    b=from_state(r.state) if r.state else None
    to = b.paid+b.due if b and attempt.kind=='call' else attempt.to
    return normalize(attempt.kind,to,b)
