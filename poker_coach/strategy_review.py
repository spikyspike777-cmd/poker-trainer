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
FORCED_TOLERANCE = 1e-8  # same call/all-in canonicalization as rated_actions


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
        if abs(to-b.maximum)>FORCED_TOLERANCE:
            return None
        kind = ('raise' if b.high else 'bet') if b.can_raise else 'call'
    if kind == 'call':
        return (kind,b.paid+b.due) if b.due and abs(to-b.paid-b.due)<=FORCED_TOLERANCE else None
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

from collections import Counter, defaultdict

MIN_RATED_HANDS = 10
MIN_ERROR_HANDS = 3
ADDITIVE_UNITS = {'BB','турнирные BB'}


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
    total = sum(values) if values and len(units)==1 and units <= ADDITIVE_UNITS else None
    return LossCell(rows,len(values),total,total/len(values) if total is not None else None)


def cells(rows):
    buckets=defaultdict(list)
    for r in select(rows):
        p,st,_,_,_=r.filters()
        buckets[aggregate_unit(r),p,st].append(r)
    return {k:loss_cell(v) for k,v in buckets.items()}


def actual_family(r):
    key=played(r) if r.state else None
    return key[0] if key else r.kind


@dataclass(frozen=True)
class Leak:
    key: tuple
    cell: LossCell
    actions: tuple
    rated_hands: int
    repeat: tuple


def leaks(rows,average=False,restricted=False):
    """Use all active decisions. Count distinct real hands, not recurrent frames."""
    buckets=defaultdict(list)
    for r in select(rows):
        p,st,_,_,sit=r.filters()
        buckets[p,st,sit,aggregate_unit(r)].append(r)
    patterns=[]
    for key,items in buckets.items():
        group=loss_cell(items)
        rated=len({(r.source,r.hand_id) for r in items if r.measured is not None})
        by=defaultdict(list)
        for r in items:
            by[actual_family(r)].append(r)
        parts=[];repeat=[]
        for kind,rs in by.items():
            hands={(r.source,r.hand_id) for r in rs if r.measured is not None and r.measured>ERROR}
            piece=loss_cell(rs)
            parts.append((kind,piece,len(hands)))
            if not restricted and rated>=MIN_RATED_HANDS and len(hands)>=MIN_ERROR_HANDS and group.total is not None:
                repeat.append(kind)
        parts.sort(key=lambda t:(t[1].total is None,-(t[1].total or 0),t[0]))
        patterns.append(Leak(key,group,tuple(parts),rated,tuple(repeat)))
    return sorted(patterns,key=lambda t:(t.cell.value(average) is None,-(t.cell.value(average) or 0),t.key))


def cohort_entry(r):
    if aggregate_unit(r) not in ADDITIVE_UNITS:
        return 'не подтверждена общая шкала выплат'
    if not r.state:
        return 'нет состояния'
    if r.frequency_scope!='exact':
        return 'частоты группы рук' if r.frequency_scope=='abstract' else 'нет подтверждённых частот'
    xs=actions(r)
    if not xs or any(x.frequency is None for x in xs):
        return 'неполное или противоречивое распределение'
    key=played(r)
    if not key:
        return 'неподтверждённое сыгранное действие'
    mass=Counter()
    for x in xs:
        mass[x.kind]+=x.frequency
    if key[0] not in mass:return 'нет сыгранного семейства'
    p,st,_,_,sit=r.filters()
    b=from_state(r.state)
    signature=(r.source,aggregate_unit(r),p,st,sit,tuple(sorted(mass)),bool(b.due and abs(b.due-b.stack)<=FORCED_TOLERANCE))
    return signature,key[0],mass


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
    members=select(rows)
    groups=defaultdict(list)
    reasons=Counter()
    for r in members:
        entry=cohort_entry(r)
        if isinstance(entry,str):reasons[entry]+=1
        else:
            signature,kind,mass=entry
            groups[signature].append((r,kind,mass))
    results=[]
    for signature,cohort in sorted(groups.items(),key=lambda t:(-len(t[1]),t[0])):
        n=len(cohort); families=signature[-2]
        observed={k:tuple(r for r,kind,dist in cohort if kind==k) for k in families}
        player={k:len(observed[k])/n for k in families}
        model={k:sum(dist[k] for r,kind,dist in cohort)/n for k in families}
        excluded=reasons.copy()
        other=len(members)-sum(reasons.values())-n
        if other:excluded['другая ситуация или набор действий']=other
        results.append(Comparison(signature,tuple(r for r,_,_ in cohort),player,model,observed,
                                  dict(excluded),len(members)))
    return results,dict(reasons)
