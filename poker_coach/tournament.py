"""Утилита турнирных выплат. Денежные компоненты не складываются с chip EV."""
from functools import lru_cache
import math
import numpy as np

def bounty_ledger(stacks,levels,active,ranks,heads,immediate=.5,model='progressive'):
    n=len(stacks)
    if not 0<=immediate<=1 or model not in ('progressive','fixed') or not (len(levels)==len(heads)==len(ranks)==n):
        raise ValueError('Проверьте правила и число баунти.')
    cash=np.zeros(n);carry=np.zeros(n);remain=np.asarray(heads,dtype=float).copy()
    f=1. if model=='fixed' else immediate
    for i,head in enumerate(heads):
        if not head or stacks[i]>1e-7 or levels[i]<=0:continue
        can=[j for j in active if j!=i and stacks[j]>1e-7 and levels[j]+1e-7>=levels[i]]
        if not can:continue
        best=max(ranks[j] for j in can);win=[j for j in can if ranks[j]==best];remain[i]-=head
        for j in win:
            cash[j]+=head*f/len(win);carry[j]+=head*(1-f)/len(win);remain[j]+=head*(1-f)/len(win)
    return dict(cash=cash,carried=carry,remaining=remain)

@lru_cache(maxsize=4096)
def field_icm(stacks,payouts,initial,draws=2048):
    from .contest import icm
    if len(stacks)<=9 or stacks[0]<=1e-8:
        x=icm(stacks,payouts,initial);return x,(x,x),0
    if len(stacks)>2000 or draws<64 or any(not math.isfinite(x) or x<0 for x in stacks):raise ValueError('Некорректное поле для выборочного ICM.')
    # Порядок независимых экспонент с интенсивностями по числу фишек = модель ICM.
    # Одинаковые случайные числа для альтернатив, но не один усреднённый стек.
    rng=np.random.default_rng(814902);rates=np.asarray(stacks);pay=np.zeros(len(stacks));pay[:len(payouts)]=payouts
    values=[]
    for start in range(0,draws,128):
        m=min(128,draws-start);raw=rng.exponential(1,(m,len(stacks)))
        race=np.divide(raw,rates,out=np.full_like(raw,np.inf),where=rates>0)
        rank=(race[:,1:]<race[:,0,None]).sum(axis=1);values.extend(pay[rank])
    avg=float(np.mean(values));rad=max(payouts)*math.sqrt(math.log(40)/(2*draws))
    return avg,(max(0.,avg-rad),min(max(payouts),avg+rad)),draws

def fields(table):
    known=tuple(table.other_stacks)
    return known+(table.assumed_stack,)*table.assumed_count if table.assumed_count else known

def risk_premium(table,pot):
    from .contest import settle
    ps=table.players;live=[p for p in ps if p.active]
    if not table.payouts or len(live)!=2:return None
    h,v=live
    if v.stack>1e-7 or h.bet>=v.bet:return None
    cost=min(h.stack,v.bet-h.bet);ordered=[h,v]+[p for p in ps if not p.active]
    prior=[p.prior+p.bet for p in ordered];dead=max(0.,pot-sum(prior))
    stacks=[p.stack for p in ordered];heads=[p.bounty for p in ordered];external=fields(table)
    start=tuple(p.stack+p.bet+p.prior+p.ante_paid for p in ordered)+external
    def utility(paid,actors,win):
        ranks=[int(i==win) for i in range(len(ordered))];levels=[p+x for p,x in zip(prior,paid)]
        gain=settle(levels,actors,dead,np.array([ranks]),lambda p:0.)[0]
        final=tuple(stacks[i]-paid[i]+gain[i] for i in range(len(stacks)))
        part=field_icm(final+external,tuple(table.payouts),start)[0]
        ledger=bounty_ledger(final,levels,actors,ranks,heads,table.immediate_fraction,table.bounty_model)
        return part+ledger['cash'][0]+sum(ledger['remaining'])*final[0]/sum(final+external)
    zeros=[0.]*len(ordered);paid=[cost,*zeros[1:]]
    f=utility(zeros,[1],1);w=utility(paid,[0,1],0);l=utility(paid,[0,1],1)
    if w<=l+1e-8:return None
    chip=cost/(sum(prior)+dead+cost-max(0.,v.bet-(h.bet+cost)))
    break_even=(f-l)/(w-l)
    return dict(chip_threshold=chip,prize_threshold=break_even,risk_premium=break_even-chip,assumption='Два исхода без ничьих; расчёт для известного олл-ина.')
