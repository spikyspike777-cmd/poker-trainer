"""Plan local alternative edges; never copy EV between different trees."""
import math
from ..betting import EPS

def joint_weights(hands, opponents, own, other):
    """Unnormalised compatible mass per hand at this exact history."""
    from collections import defaultdict
    blocked=defaultdict(float);same=defaultdict(float);total=sum(other)
    for (a,b),w in zip(opponents,other):
        blocked[a]+=w;blocked[b]+=w;same[frozenset((a,b))]+=w
    return [max(0.,w*(total-blocked[a]-blocked[b]+same[frozenset((a,b))])) for (a,b),w in zip(hands,own)]


def plan(acts, path, pot, stack, street, reach, width, draws, requested=None,
         node_budget=24000, byte_budget=96*1024**2,range_aggression=0.,rivers_per_turn=None):
    amounts=[v for k,v in path if k>=3]
    high=amounts[-1] if amounts else 0.
    previous=amounts[-2] if len(amounts)>1 else 0.
    minimum=min(stack,high+max(1.,high-previous))
    aggression=[a for a in acts if a[0]>=3]
    totals=sorted({a[1] for a in aggression})
    rows=[]; accepted=[]
    if requested is not None:
        rows.append(dict(total=requested,status="обязательный" if any(abs(q-requested)<EPS for q in totals) else "отклонён",
                         reason="размер из ввода; сохраняется в обоих деревьях" if any(abs(q-requested)<EPS for q in totals) else "нет в первом дереве"))
    if high>=stack-EPS:return [],rows
    best=max((e[3] for e in acts),default=0)
    active=sorted(aggression,key=lambda a:(-a[3],-a[2]))
    # An abstraction with zero aggressive edges contains no evidence that a raise is bad.
    exploratory=not active and high<stack-EPS
    important=exploratory or bool(active and (sum(a[2] for a in active)>.03 or range_aggression>.03 or best-active[0][3]<.02*pot))
    pivot=active[0][1] if active else minimum
    street_count=6-street
    pot_called=pot+2*high; rest=stack-high
    geom=high+pot_called*.5*(math.expm1(math.log1p(2*rest/pot_called)/street_count))
    points=sorted(set([minimum,*totals,stack]))
    below=max((x for x in points if x<pivot-EPS),default=minimum)
    above=min((x for x in points if x>pivot+EPS),default=stack)
    suggestions=[((below+pivot)/2,"ниже лучшего размера"),((above+pivot)/2,"выше лучшего размера"),
                 (geom,"геометрическое распределение стека"),(minimum,"легальный минимум"),(stack,"олл-ин")]
    if exploratory:
        suggestions=[(min(stack,max(minimum,high+.25*pot_called)),"проверка ранее не представленного рейза"),(minimum,"легальный минимум")]
    # Cost estimate for the added subtrees only; the engine's original profile still governs the base tree.
    futures=5-street
    first_draws=48 if street==4 else max(1,draws)
    rivers = rivers_per_turn if rivers_per_turn is not None else min(48, max(1, draws))
    estimate=8*(1+first_draws*5 if futures else 1)*(1+rivers*4 if futures==2 else 1)
    estimate_bytes=estimate*(max(2,width)*32+192)
    for value,source in suggestions:
        value=min(stack,max(minimum,round(value,2)))
        def add(status,reason):rows.append(dict(total=value,status=status,reason=reason,source=source,
                                               estimated_nodes=estimate,estimated_bytes=estimate_bytes))
        if any(abs(q-value)<max(.005,.012*max(1.,value)) for q in [*totals,*accepted]):
            add("объединён","совпадает с имеющимся или очень близким размером");continue
        # A committed input path is the decision actually being reviewed, even if its
        # equilibrium reach is tiny. Permit one conservative exploration, not a subtree sweep.
        if not important or (reach<.01 and not (exploratory and path)):
            add("отклонён","узел достигается редко или первый проход не показывает ценности повышения");continue
        if len(accepted)>=(1 if exploratory else 2) or (len(accepted)+1)*estimate>node_budget or (len(accepted)+1)*estimate_bytes>byte_budget:
            add("отклонён","исчерпан бюджет ветвей или оценка памяти");continue
        accepted.append(value)
        add("предложен","первый рейз в сыгранном узле; остальные ходы пересчитаны" if exploratory else "включён в одно общее уточнённое дерево")
    return accepted,rows
