"""Сценарии пропущенной истории: факты неизменны, цены в BB от текущего решения."""
from collections import Counter
import math
from ..state import PreflopLine as L, POSITIONS
from ..calculation import texture
from ..state import to_eval7

STREETS=("flop","turn","river")
NAMES={"flop":"флоп","turn":"тёрн","river":"ривер"}
ACTIONS={"check":"чек","call":"колл","bet":"бет","raise":"рейз"}
LINE_NAMES={"open":"опен","three":"3-бет","limp":"лимп","four":"4-бет"}
def records(s,street):
    return [(actor,kind,s.history_amounts[i] if i<len(s.history_amounts) else 0.)
            for i,(st,actor,kind) in enumerate(s.history) if st==street]

def closed(rows,oop):
    """Replay the whole street: a terminal token alone does not prove a full history."""
    actor=oop; other={"hero":"villain","villain":"hero"};high=0.;last=1.;paid={"hero":0.,"villain":0.}
    checks=0
    for i,(who,kind,to) in enumerate(rows):
        if who!=actor:return False
        due=high-paid[who]
        if kind=="check":
            if due>1e-6:return False
            checks+=1
            if checks==2:return i==len(rows)-1
        elif kind=="call":
            return due>1e-6 and i==len(rows)-1
        elif kind in ("bet","raise"):
            if (kind=="bet")!=(high==0) or to+1e-6<high+last:return False
            last=to-high;high=to;paid[who]=to
        else:return False
        actor=other[actor]
    return False

def preflop_paid(state):
    """Known street contribution of the hero; no inference from an unsized all-in."""
    if state.preflop_hero_paid is not None:return state.preflop_hero_paid
    if not state.preflop_actions:return None
    xs=state.preflop_actions.split("/");high=1.;paid={};seen=set()
    if len(xs)%2:return None
    for pos,value in zip(xs[::2],xs[1::2]):
        p="BTN" if pos=="SB" and state.hero_pos=="BTN" else pos
        if value.endswith("bb"):
            try:high=float(value[:-2])
            except ValueError:return None
            if not math.isfinite(high) or high<=0:return None
            paid[p]=high
        elif value=="call":paid[p]=high
        elif value=="fold":pass
        else:return None
        seen.add(p)
    hero="BTN" if state.hero_pos=="SB" and "BTN" in seen else state.hero_pos
    return paid.get(hero)

def needed(s):
    if s.scenario_selected or not s.board or s.contest or s.extra_villains or not s.villain_pos:return False
    return bool(s.infer_line or any(not closed(records(s,k),"villain" if s.in_position else "hero") for k in STREETS[:len(s.board)-3]))

def compatible(known, proposed):
    """Known actions are an ordered subsequence. Numeric amounts override model sizing."""
    j=0
    for actor,kind,total in proposed:
        if j==len(known):break
        who,k,v=known[j]
        if (who,k)==(actor,kind) and (k not in ("bet","raise") or v<=0 or abs(total-v)<.011):
            j+=1
    return j==len(known)

def branches(state,street,end):
    known=records(state,street); oop,ip=(("villain","hero") if state.in_position else ("hero","villain"))
    if closed(known,oop) and known[0][0]==oop and all(x[0]!=y[0] for x,y in zip(known,known[1:])) and all(
            amount>0 for _,k,amount in known if k in ("bet","raise")):
        yield known,max([0.,*[amt for _,k,amt in known if k in ("bet","raise")]]),1.
        return
    wet=texture(to_eval7(state.board[:3+STREETS.index(street)]))=="wet"
    check=.32 if wet else .46
    yield [(oop,"check",0.),(ip,"check",0.)],0.,check
    sizes={round(end*f/(1+2*f),4):w for f,w in ((1/3,.35),(.75,.4),(1.5,.25))}
    observed=[v for _,k,v in known if k in ("bet","raise") and v>0]
    if street=="flop" and state.flop_start_pot is not None:
        observed.append((end-state.flop_start_pot)/2)
    if street=="flop" and state.initial_hero_stack is not None and preflop_paid(state) is not None:
        start=state.pot-state.to_call-2*state.hero_invested
        observed.append(state.initial_hero_stack-state.stack-state.hero_invested-preflop_paid(state)-(start-end)/2)
    prior_paid=sum(2*max([0.,*[v for _,k,v in records(state,st) if k in ("bet","raise")]]) for st in STREETS[:STREETS.index(street)])
    if prior_paid and end>prior_paid:
        for f in (1/3,.75,1,1.5):sizes.setdefault(round((end-prior_paid)*f/(1+2*f),4),.15)
    for v in observed:
        if v>0:sizes.setdefault(round(v,4),.3)
    scale=sum(sizes.values())
    for last,weight in sorted(sizes.items()):
        for leader,caller,lead_prob in ((oop,ip,.38),(ip,oop,.62)):
            prefix=[] if leader==oop else [(oop,"check",0.)]
            base=(1-check)*weight/scale*lead_prob
            yield [*prefix,(leader,"bet",last),(caller,"call",0.)],last,base*.82
            first=next((v for _,k,v in known if k=="bet" and v>0),round(last/2.5,4))
            yield [*prefix,(leader,"bet",first),(caller,"raise",last),(leader,"call",0.)],last,base*.18

def reconstruct(state,limit=3):
    pot=state.pot-state.to_call-2*state.hero_invested
    if pot<=0:return dict(scenarios=[],other=0.,discarded=1.,reasons={"банк не включает историю":1.})
    candidates=[(pot,1.,[])]; rejected=Counter()
    for street in reversed(STREETS[:len(state.board)-3]):
        new=[]
        for end,w,future in candidates:
            for events,paid,p in branches(state,street,end):
                before=end-2*paid; q=w*p; observed=records(state,street)
                high=0.;last=1.;actor=None;invalid=False
                for who,k,v in events:
                    if actor==who:invalid=True
                    if k in ("bet","raise"):
                        if v+1e-5<high+last:invalid=True
                        last=v-high;high=v
                    actor=who
                if before<1.5-1e-6:rejected["не сходится банк"]+=q;continue
                if invalid or not compatible(observed,events):rejected["не совпадает порядок, размер или минимум"]+=q;continue
                if state.initial_hero_stack is not None and paid+state.hero_invested+state.stack>state.initial_hero_stack+.01:
                    rejected["превышен известный начальный стек"]+=q;continue
                new.append((before,q,[(street,events),*future]))
        new.sort(key=lambda t:-t[1])
        rejected["лимит гипотез"]+=sum(x[1] for x in new[80:]);candidates=new[:80]
    options=[]
    if state.infer_line and not state.preflop_actions:
        # The missing category is a hypothesis; when no separate limp/4bet range is
        # available its source must be stated rather than represented as solved.
        first=POSITIONS.index(state.hero_pos)<POSITIONS.index(state.villain_pos)
        single=L.HERO_OPEN_VILLAIN_CALL if first else L.VILLAIN_OPEN_HERO_CALL
        three=L.VILLAIN_3BET_HERO_CALL if first else L.HERO_3BET_VILLAIN_CALL
        options=[("open",5.6,.64,single),("three",18.5,.20,three),("limp",2.4,.12,single),("four",43.,.04,three)]
    else:
        three=state.preflop_line in (L.HERO_3BET_VILLAIN_CALL,L.VILLAIN_3BET_HERO_CALL)
        options=[("three" if three else "open",18.5 if three else 5.6,1.,state.preflop_line)]
    pf_paid=preflop_paid(state)
    out=[]
    for base,w,history in candidates:
        if state.flop_start_pot is not None and abs(base-state.flop_start_pot)>.011:
            rejected["не совпадает известный банк флопа"]+=w;continue
        for key,center,p,line in options:
            likelihood=math.exp(-.5*(math.log(base/center)/.47)**2) if len(options)>1 else 1.
            details=[f"{NAMES[st]}: "+", ".join(ACTIONS[k]+(f" {v:g}" if k in ("bet","raise") else "") for _,k,v in es) for st,es in history]
            events=[(st,who,k) for st,es in history for who,k,v in es]
            amounts=[v for st,es in history for who,k,v in es]
            previous_paid=(pot-base)/2
            if (state.initial_hero_stack is not None and state.stack+state.hero_invested+previous_paid+(pf_paid or 0.)>
                    state.initial_hero_stack+.01):
                rejected["превышен известный начальный стек"]+=w*p;continue
            out.append(dict(weight=w*p*likelihood,preflop=key,line=line.value,pot_flop=round(base,4),
                            events=events,amounts=amounts,label="; ".join([LINE_NAMES[key],*details]),
                            approximate_range=key in ("limp","four")))
    denom=sum(x["weight"] for x in out)
    if denom:
        for x in out:x["weight"]/=denom
    out.sort(key=lambda x:-x["weight"])
    return dict(scenarios=out[:limit],other=sum(x["weight"] for x in out[limit:]) if limit is not None else 0.,
                discarded=min(1.,sum(rejected.values())),reasons={k:v for k,v in rejected.items() if v},
                facts=[(st,actor,k,state.history_amounts[i] if i<len(state.history_amounts) else None)
                       for i,(st,actor,k) in enumerate(state.history)],
                inference="Модельные вероятности среди совместимых сценариев; отброшенная масса относится к исходному априорному набору.")

def apply(state,row):
    current=[(k,state.history_amounts[i] if i<len(state.history_amounts) else 0.) for i,k in enumerate(state.history) if k[0]==state.street]
    return state.model_copy(update=dict(infer_line=False,scenario_selected=True,preflop_line=L(row["line"]),
                             history=[*(tuple(e) for e in row["events"]),*[k for k,v in current]],history_amounts=[*row["amounts"],*[v for k,v in current]]))


def recover_single_bet(state):
    """Fill just one missing bet before a recorded call, without changing the saved facts."""
    if (state.scenario_selected or state.infer_line or state.flop_start_pot is None
            or len(state.board) < 4 or state.contest or state.extra_villains or not state.villain_pos
            or len(state.history) != len(state.history_amounts)):
        return None

    oop, ip = ("villain", "hero") if state.in_position else ("hero", "villain")
    gap = None
    paid = 0.
    for street in STREETS[:len(state.board) - 3]:
        rows = records(state, street)
        if closed(rows, oop):
            paid += max([0., *[v for _, k, v in rows if k in ("bet", "raise")]])
            continue
        tokens = [(actor, kind) for actor, kind, _ in rows]
        if gap or tokens not in ([(ip, "call")], [(oop, "check"), (oop, "call")]):
            return None
        gap = street
    if not gap:
        return None

    # In a closed HU street that continued to the next card both players
    # matched the same amount. Require an independent known starting pot.
    end = state.pot - state.to_call - 2 * state.hero_invested
    size = round((end - state.flop_start_pot) / 2 - paid, 6)
    if size < 1 - 1e-6:
        return None
    note = reconstruct(state)
    if (len(note["scenarios"]) != 1 or note["other"]
            or note["reasons"].get("лимит гипотез")):
        return None
    row = note["scenarios"][0]
    call = next(i for i, (st, _, kind) in enumerate(state.history) if st == gap and kind == "call")
    actor = ip if state.history[call][1] == oop else oop
    events = list(state.history)
    amounts = list(state.history_amounts)
    events.insert(call, (gap, actor, "bet"))
    amounts.insert(call, size)
    if (row["approximate_range"] or call >= len(row["events"])
            or row["events"] != events[:len(row["events"])]
            or any(e[0] != state.street for e in events[len(row["events"]):])
            or abs(row["amounts"][call] - size) > 1e-4):
        return None
    corrected = state.model_copy(update=dict(history=events, history_amounts=amounts, scenario_selected=True))
    who = "героя" if actor == "hero" else "соперника"
    note["status"] = (f"Предположение по банку и коллу · ставка {who} {size:g} BB "
                      f"({NAMES[gap]}). Проверьте восстановленный ход.")
    note["question"] = "Подтвердите ставку перед коллом."
    return corrected, note


def mixture(branches):
    """Choose one publicly available action after conditioning on the known private hand once."""
    if len(branches)<2:return [],[]
    first=branches[0][1]
    if any((a.ev_origin,a.ev_unit)!=(first.ev_origin,first.ev_unit) for _,a,_,_ in branches):return [],[]
    masses=[public_prior*hero_probability for public_prior,_,hero_probability,_ in branches]
    if sum(masses)<=0:return [],[]
    weights=[w/sum(masses) for w in masses]
    maps=[{(kind,round(total,6)):ev for kind,total,_,ev in a.all_actions} for _,a,_,_ in branches]
    common=set.intersection(*(set(m) for m in maps))
    rows=[(k,v,0.,sum(w*m[k,v] for w,m in zip(weights,maps))) for k,v in sorted(common)]
    return rows,weights


def explain(state,base,can_solve,solve,legal):
    from copy import copy
    note=reconstruct(state);base.history_scenarios=note
    note["question"]="Уточните прошлую улицу и итоговый размер ставки: это меняет диапазоны."
    note["status"] = ("Показаны возможные линии. Их EV по отдельности не рассчитывался."
                      if note["scenarios"] else "Подходящих линий нет. Проверьте банк и историю.")
    if not can_solve or state.calculation.mode not in ("accurate","maximum") or not note["scenarios"]:return base
    if len(note["scenarios"])==1 and note.get("other",0.)<=1e-10:
        row=note["scenarios"][0]
        if not row["approximate_range"]:
            branch=solve(apply(state,row))
            note["status"]="Условная оценка единственной совместимой линии в рассмотренной модели; факты и восстановленные действия разделены."
            branch.history_scenarios=note;branch.reasons=[note["status"],*branch.reasons]
            return branch
        note["status"]="Для оставшейся гипотезы нет отдельного проверенного диапазона."
        return base
    branches=[]
    for row in note["scenarios"]:
        if row["approximate_range"]:
            row["skip"]="нет отдельного полного диапазона для этой линии";continue
        choice=apply(state,row)
        try:a=solve(choice)
        except ValueError as exc:
            row["skip"]=str(exc);continue
        if not a.all_actions:
            row["skip"]="нет EV на этой ветке";continue
        h=state.hero_cards
        mass=sum(a.hand_ev.get(h[i]+h[1-i],(0.,0.))[0] for i in (0,1))
        totalmass=sum(v[0] for v in a.hand_ev.values())
        if not totalmass or not mass:
            row["skip"]="нет измеренного веса наблюдаемой руки в сценарии";continue
        prob=mass/totalmass
        row["hand_likelihood"]=prob;branches.append((row["weight"],a,prob,row))
    rows,weights=mixture(branches)
    if len(rows)<2:
        note["status"]="Недостаточно сценариев с общей парой легальных действий и известной достижимостью руки; условные EV не дают апостериорных вероятностей."
        return base
    from ..ranges import VillainRange
    aggregate={}
    for w,(_,result,_,row) in zip(weights,branches):
        row["conditional_weight"]=w
        if result.villain:
            hs=result.villain.combos;ws=result.villain.weights or [1.]*len(hs);mass=sum(ws)
            for hand,value in zip(hs,ws):
                k=tuple(sorted(hand,key=str));aggregate[k]=aggregate.get(k,0.)+w*value/max(mass,1e-12)
    out=copy(base)
    if aggregate:
        out.villain=VillainRange(list(aggregate),"Смесь рассмотренных сценариев",100*len(aggregate)/1326,True,list(aggregate.values()))
        out.opponents=[("Соперник",out.villain)]
    out.equity=(sum(w*a.equity for w,(_,a,_,_) in zip(weights,branches))
                if all(a.equity is not None for _,a,_,_ in branches) else None)
    out.all_actions=rows;out.mix=[];out.hand_ev={};out.raw_actions=list(rows);out.raw_origin=base.ev_origin
    out.modeled=True;out.converged=out.gap_bb=None;out.iterations=sum(a.iterations for _,a,_,_ in branches)
    out.action_values=[];out.best_ev_action=out.most_frequent_action=None;out.close_decision=False
    kind,total,_,_=max(rows,key=lambda x:x[3]);out.action=kind
    out.amount=state.to_call if kind=="call" else total if kind in ("bet","raise") else None
    covered=sum(x[0] for x in branches)
    note["solved_public_mass"]=covered
    note["status"]=f"Приближённое усреднение общих действий по {len(branches)} сценариям (до наблюдения руки покрыто {covered:.0%} массы)."
    out.source="Сценарная оценка: одно решение для всех скрытых вариантов"
    out.sizing="";out.diagnostics=note["status"];out.sizing_events=[];out.chance_diagnostics={}
    out.reasons=[note["status"],"Вес сценария учитывает известные карты героя и совместимые руки соперника. Оптимизируется одно действие, а не разные ходы для скрытых вариантов."]
    out=legal(state,out);out.stop_reason="лимит рассмотренных сценариев"
    for action in out.action_values:action["stop"]=out.stop_reason
    return out
