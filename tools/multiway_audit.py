"""Малое полностью перечислимое трёхместное дерево ривера. Не оценка всего NLHE."""
import argparse,json
from itertools import product
from math import prod
from fractions import Fraction as F
import eval7
BOARD='2c 4d 7h 9s Jc'.split()
POOLS=[['AcAd','QhQd'],['AcKc','JhJd'],['QhQs','7c7d']]
WEIGHTS=[[3,1],[2,1],[4,1]]
PROFILE=((F(3,4),F(1,4)),(F(1,3),F(2,3)),(F(1,4),F(1,2),F(3,4),F(1,3)))

def exact_deals():
    for idx in product(*(range(len(r)) for r in POOLS)):
        cards=[(POOLS[i][n][:2],POOLS[i][n][2:]) for i,n in enumerate(idx)]
        if len(set(BOARD+sum(map(list,cards),[])))!=11:continue
        ranks=[eval7.evaluate([eval7.Card(x) for x in BOARD+list(h)]) for h in cards]
        yield idx,ranks,prod(WEIGHTS[i][n] for i,n in enumerate(idx))
def terminal(initial,paid,active,ranks,dead=0):
    """Отдельный бухгалтерский эталон. Основной банк и каждый порог распределены независимо."""
    levels=[a+b for a,b in zip(initial,paid)];money=[-F(x) for x in paid]
    def split(total,candidates):
        if not total:return
        best=max(ranks[i] for i in candidates);w=[i for i in candidates if ranks[i]==best]
        for i in w:money[i]+=F(total,len(w))
    players=[i for i,v in enumerate(active) if v];split(dead,players)
    low=0
    for level in sorted(set(levels)-{0}):
        matched=[i for i,x in enumerate(levels) if x>=level];pot=(level-low)*len(matched);low=level
        if len(matched)==1:money[matched[0]]+=pot;continue
        split(pot,[i for i in matched if active[i]] or players)
    return money
def evaluate(policy=PROFILE,native=False):
    from solver_rs import audit_terminal
    deals=list(exact_deals());mass=sum(x[2] for x in deals);ev=[F(0)]*3
    for idx,ranks,w in deals:
        def walk(path,p,paid,active):
            actor=len(path)
            if path==[0] or actor==3:
                delta=terminal([0]*3,paid,active,ranks,6) if not native else list(map(F,audit_terminal([0.]*3,paid,active,ranks,6.,(0.,0.))))
                for i in range(3):ev[i]+=F(w,mass)*p*delta[i]
                return
            chance=policy[actor][idx[actor] if actor<2 else 2*idx[actor]+path[-1]]
            for go in [0,1]:
                next_paid=paid[:];next_active=active[:];next_paid[actor]=2*go
                if actor and not go:next_active[actor]=False
                walk(path+[go],p*(chance if go else 1-chance),next_paid,next_active)
        walk([],F(1),[0]*3,[True]*3)
    return ev
def audit():
    before=evaluate();native=evaluate(native=True);gains=[];native_gains=[]
    for i,priv in enumerate(PROFILE):
        joint=[];rs=[]
        # Одна политика на все совместимые скрытые руки соперника.
        for rule in product((F(0),F(1)),repeat=len(priv)):
            policy=list(PROFILE);policy[i]=rule;joint.append(evaluate(policy)[i]);rs.append(evaluate(policy,True)[i])
        gains.append(max(joint)-before[i]);native_gains.append(max(rs)-native[i])
    return dict(joint=[dict(private_indices=i,mass=w) for i,r,w in exact_deals()],reference_ev=list(map(float,before)),native_ev=list(map(float,native)),
                deviation=list(map(float,gains)),native_deviation=list(map(float,native_gains)),max_ev_diff=max(abs(float(x-y)) for x,y in zip(before,native)),
                warning='Полный перебор лишь малого дерева после двух чеков, ограничены размеры и ответы. Выгода отклонения от фиксированного профиля не является гарантией сходимости мультивей.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);a=p.parse_args()
    from pathlib import Path
    Path(a.out).write_text(json.dumps(audit(),ensure_ascii=False,indent=2)+'\n')
