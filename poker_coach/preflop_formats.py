"""Контекст префлопа, точная поддержка таблицы и условная модель пуш/фолд."""
from dataclasses import dataclass,asdict
from functools import lru_cache
from itertools import combinations
import random, math
import eval7
from . import charts
from .state import PreflopLine as L
from .preflop_gto import abstract

REVISION=1
@dataclass(frozen=True)
class Key:
    revision:int
    seats:int|None
    positions:tuple
    active:tuple
    effective:float
    stacks:tuple
    ante:float|None
    format:str
    payouts:tuple
    rake:tuple
    bets:tuple
    line:str
    balance_known:bool

def key(s,line):
    table=s.contest or s.preflop_table
    if table:
        ps=table.players;seats=len(ps)
        active=tuple(p.pos for p in ps if p.active)
        totals=tuple(round(p.stack+p.bet,6) for p in ps)
        effective=min(totals[0],max([t for t,p in zip(totals[1:],ps[1:]) if p.active] or [totals[0]]))
        return Key(REVISION,seats,tuple(p.pos for p in ps),active,effective,totals,round(table.ante,6),
                   "ICM" if table.payouts else ("турнир по фишкам" if table.tournament else "кэш"),
                   tuple(table.payouts),(s.calculation.rake_pct,s.calculation.cap_bb),tuple(p.bet for p in ps),line,True)
    depth=s.stack+s.hero_invested
    if s.preflop_opponent_total is not None:depth=min(depth,s.preflop_opponent_total)
    return Key(REVISION,s.preflop_seats,tuple(s.preflop_positions or [s.hero_pos,s.villain_pos]),tuple(s.preflop_active),
               round(depth,6),(s.stack+s.hero_invested,s.preflop_opponent_total),s.preflop_ante,
               "кэш",(),(s.calculation.rake_pct,s.calculation.cap_bb),(s.hero_invested,s.to_call),line,
               s.preflop_opponent_total is not None)

def category(line):
    tokens=line.split("/")[1::2]
    n=sum(v.endswith("bb") or v=="allin" for v in tokens)
    if n>=3:return "4-бет+"
    if n==2:return "3-бет"
    if n and "call" in tokens[tokens.index(next(x for x in tokens if x.endswith("bb") or x=="allin"))+1:]:return "сквиз-возможность"
    return "опен" if n else ("лимп" if "call" in tokens else "неоткрытый")

def describe(s,a,line,engine,closest=None,hit=None):
    k=key(s,line)
    params=asdict(k)
    params.update(line_type=category(line),engine=engine,grid_nearest=min((10,20,40,100),key=lambda d:abs(k.effective-d)))
    mismatch=[]
    if engine in ("PokerBench","учебный чарт"):
        if k.seats!=6:mismatch.append("число мест не подтверждено" if k.seats is None else f"{k.seats} мест вместо 6")
        if not k.balance_known or abs(k.effective-100)>.011:mismatch.append(f"эффективный стек {k.effective:g} BB" if k.balance_known else "стек оппонента неизвестен")
        ledger=s.contest or s.preflop_table
        if ledger and any(abs(p.stack+p.bet-100)>.011 for p in ledger.players if p.active):
            mismatch.append("стеки активных игроков отличаются от 100 BB")
        if k.ante!=0:mismatch.append("анте неизвестно" if k.ante is None else f"анте {k.ante:g} BB")
        if k.format!="кэш":mismatch.append(k.format)
        if k.rake[0]:mismatch.append("иной рейк")
        if hit and not hit.same_sizes:mismatch.append("иная линия размеров")
        if hit and not hit.exact:mismatch.append("соседняя стартовая рука")
    params.update(nearest=closest,matched=not mismatch if engine in ("PokerBench","учебный чарт") else None,
                  mismatches=mismatch,frequency_source=None)
    a.preflop_context=params
    if engine in ("PokerBench","учебный чарт"):
        a.source+=" · "+("перенос ближайшего сценария" if mismatch else "параметры модели совпадают")
        a.reasons.append("Ближайшая база: кэш 6-max, 100 BB, без анте. "+("Различия: "+", ".join(mismatch)+"." if mismatch else "Совпадают проверяемые параметры.")+
                         " Для метки действия частоты не известны.")
    elif engine=="модель стола":
        a.reasons.append(f"Контекст: {k.seats} мест, {k.format}, эффективный стек до {k.effective:g} BB. Оценка модели заданных стеков, не таблица равновесия.")
    return a

@lru_cache(maxsize=256)
def strength_sums(hero, defender_text, reps=48):
    """Enumerate all compatible private hands; sample only public boards repeatably."""
    hs=tuple(map(eval7.Card,hero));blocked=set(hs);deck=[c for c in eval7.Deck().cards if c not in blocked]
    defend={frozenset(c) for c in charts.combos(defender_text)}
    wins=ties=losses=live=0
    rng=random.Random(137)
    for pair in combinations(deck,2):
        if frozenset(pair) not in defend:continue
        live+=1;remaining=[c for c in deck if c not in pair]
        for _ in range(reps):
            board=rng.sample(remaining,5);h=eval7.evaluate([*hs,*board]);v=eval7.evaluate([*pair,*board])
            wins+=h>v;ties+=h==v;losses+=h<v
    return dict(compatible=len(deck)*(len(deck)-1)//2,calling=live,wins=wins,ties=ties,losses=losses,boards_per_pair=reps)

def short(s,a,line):
    """HU showdown-only restricted game; prescribed opponent range is NOT a Nash response."""
    t=s.contest or s.preflop_table
    if t is None:return None
    ids=[i for i,p in enumerate(t.players) if p.active]
    if len(ids)!=2 or ids[0]!=0 or s.board:return None
    v=ids[1];h,op=t.players[0],t.players[v];eff=min(h.bet+h.stack,op.bet+op.stack)
    if t.other_stacks or t.assumed_count:return None
    if eff>20.001 or eff<1 or h.bounty or any(p.bounty for p in t.players):return None
    open_now=(h.pos in ("SB","BTN") and op.pos=="BB" and op.bet>h.bet and op.bet<=1.00001
              and not any(k in ("call","allin") or k.endswith("bb") for k in line.split("/")[1::2]) and op.stack>0)
    facing=op.bet>h.bet and (op.stack<=1e-8 or op.bet>=h.bet+h.stack-1e-8)
    if not (open_now or facing):return None
    from .contest import icm
    # In a six-/nine-handed pot require actual folds; their stacks still enter ICM.
    if open_now and (h.bet>.501 or h.bet<.499):return None
    spec=charts.shove_policy(eff,facing)
    data=strength_sums(tuple(s.hero_cards),spec)
    if not data["calling"]:return None
    n=data["calling"]*data["boards_per_pair"]
    win,split,loss=(data[k]/n for k in ("wins","ties","losses"))
    pcall=1. if facing else data["calling"]/data["compatible"]
    base=[p.stack for p in t.players]
    # Fold concedes the entire current pot. All-in calls put in only matched chips.
    def value(outcome,chip=False):
        stacks=base.copy()
        if outcome=="fold":stacks[v]+=s.pot
        elif outcome=="take":stacks[0]+=s.pot
        else:
            c0=max(0.,eff-h.bet);c1=max(0.,eff-op.bet)
            refund=max(0.,op.bet-eff)
            stacks[0]-=c0;stacks[v]-=c1;stacks[v]+=refund
            gross=s.pot+c0+c1-refund
            fee=0 if t.tournament else s.calculation.fee(gross)
            share={"win":1.,"tie":.5,"lose":0.}[outcome]
            stacks[0]+=(gross-fee)*share;stacks[v]+=(gross-fee)*(1-share)
        if t.payouts and not chip:return icm(tuple(stacks),tuple(t.payouts),tuple(p.stack+p.bet+p.prior+p.ante_paid for p in t.players))
        return stacks[0]
    origin=value("fold")
    ev=(1-pcall)*value("take")+pcall*(win*value("win")+split*value("tie")+loss*value("lose"))-origin
    kind="call" if facing else ("allin" if h.stack+h.bet<=op.stack+op.bet+1e-8 else "raise")
    # A covering player announces a legal full raise; chips above the effective cap return uncalled.
    from .betting import from_state
    target=(min(h.bet+h.stack,op.bet) if facing else max(eff,from_state(s).minimum) if kind=="raise" else h.stack+h.bet)
    a.action=kind if ev>=0 else "fold";a.amount=min(h.stack,op.bet-h.bet) if a.action=="call" else (target if a.action=="raise" else None)
    a.source="Условная модель пуш/фолд · перебор закрытых рук, выборка бордов"
    a.modeled=True;a.equity=win+.5*split;a.all_actions=[("fold",h.bet,0.,0.),(kind,target,0.,ev)]
    a.unit="приз." if t.payouts else "BB";a.mix=[]
    a.raw_actions=[(k,v,f,origin+value) for k,v,f,value in a.all_actions] if t.payouts else list(a.all_actions)
    if t.payouts:
        from .tournament import risk_premium
        chip_ev=(1-pcall)*value('take',True)+pcall*sum(p*value(k,True) for p,k in ((win,'win'),(split,'tie'),(loss,'lose')))-value('fold',True)
        a.tournament_values=dict(actions=[dict(action=k,to=to,chip_bb=float(chip_ev if k!='fold' else 0.),placing=raw,immediate=0.,future=0.) for k,to,_,raw in a.raw_actions],risk=risk_premium(t,s.pot),external=0,assumed=0,icm_draws=0)
    a.raw_origin="абсолютная ожидаемая выплата" if t.payouts else "текущее решение"
    a.reasons=[f"Соперник {'пушит' if facing else 'принимает пуш'} с фиксированным учебным диапазоном {spec}. Это ограниченная модель, не равновесие.",
               f"Полный перебор {data['compatible']} совместимых рук соперника, из них {data['calling']} в диапазоне; по {data['boards_per_pair']} воспроизводимых бордов. Анте включено в банк."]
    describe(s,a,line,"пуш/фолд")
    a.preflop_context.update(enumeration=data,assumed_range=spec,probability_call=pcall,fold_baseline_raw=origin,
                             declared_total=target,matched_total=eff)
    return a
