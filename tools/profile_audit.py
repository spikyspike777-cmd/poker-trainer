"""Хронологическая проверка локальных АНOНИМНЫХ ответов на ставку (без карт и исходов)."""
import argparse,json,math,random
from collections import defaultdict
from pathlib import Path
from poker_coach.profile import BASE_FOLD_TO_BET as BASE,posterior_rate
from poker_coach.session_profile import features,predict_fold,context_fold

def synthetic():
    r=random.Random(58212);rows=[]
    for n in range(1250):
        i=n%5;street=r.choice(['flop','turn','river']);size=r.choice([.33,.75,1.3]);pos=r.choice(['BTN','BB'])
        p=max(.03,min(.97,[.66,.25,.13,.43,.33][i]+(size-.6)*.18+.04*(street=='river')))
        rows.append(dict(time=n,id=n,room='учебный',player=str(i),street=street,position=pos,size=size,fold=int(r.random()<p)))
    return rows

def metrics(p,y):
    bins=defaultdict(list)
    for a,b in zip(p,y):bins[min(9,int(a*10))].append((a,b))
    n=len(p)
    return dict(n=n,log_loss=-sum(b*math.log(max(1e-10,a))+(1-b)*math.log(max(1e-10,1-a)) for a,b in zip(p,y))/n,
                brier=sum((a-b)**2 for a,b in zip(p,y))/n,calibration=[dict(bin=k,n=len(v),mean=sum(a for a,b in v)/len(v),observed=sum(b for a,b in v)/len(v)) for k,v in sorted(bins.items())])
def run(data):
    ids=set();rows=[]
    for r in sorted(data,key=lambda x:x['time']):
        key=r['room'],r['id'],r['player'],r.get('event',0)
        if key in ids or r.get('replay') or r.get('unknown') or r.get('fold') not in (0,1):continue
        ids.add(key);rows.append(r)
    if len(rows)<20:raise ValueError('Недостаточно подтверждённых наблюдений для трёх временных частей.')
    dates=sorted({r['time'] for r in rows})
    if len(dates)<5:raise ValueError('Нужно не менее пяти разных временных меток.')
    cut1,cut2=dates[int(.6*len(dates))],dates[int(.8*len(dates))]
    train=[r for r in rows if r['time']<cut1];valid=[r for r in rows if cut1<=r['time']<cut2];test=[r for r in rows if cut2<=r['time']]
    def fs(r):return features(dict(street=r['street'],pos=r['position'],facing=r['size'],pot=1+r['size']))
    def hist(train):
        h=defaultdict(list)
        for r in train:h[r['room'],r['player']].append((fs(r),r['fold']))
        return h
    def preds(h,part,cap,old_mode=None):
        result=[];memo={}
        for r in part:
            x=fs(r);person=(r['room'],r['player']);key=person,tuple(x)
            if key not in memo:
                evidence=h[person]
                weights=[(1 if z[1:4]==x[1:4] else .25)*(.7 if z[5]!=x[5] else 1)/(1+4*abs(x[4]-z[4])) for z,y in evidence]
                p,_=context_fold(evidence,x,cap=cap)
                if old_mode:
                    old_prior=round((sum(y for _,y in evidence)+4*BASE)/(len(evidence)+4),2) if len(evidence)>=12 else BASE
                    mass=sum(weights);p=(sum(w*y for w,(_,y) in zip(weights,evidence))+12*old_prior)/(mass+12) if mass>=3 else old_prior
                    if old_mode=='neural':
                        net=predict_fold(evidence,x)
                        if net is not None:p=(net+p)/2
                memo[key]=p
            result.append(memo[key])
        return metrics(result,[r['fold'] for r in part])
    h=hist(train);grid={c:preds(h,valid,c) for c in (.08,.15,.25,.4,.6)}
    winner=min(grid,key=lambda c:(grid[c]['log_loss'],c));h=hist(train+valid)
    return dict(train=len(train),validation=len(valid),holdout=len(test),chosen_cap=winner,validation_log_loss={k:v['log_loss'] for k,v in grid.items()},
       test=dict(population=metrics([BASE]*len(test),[r['fold'] for r in test]),bayes_validation_cap=preds(h,test,winner),bayes_shipped_cap025=preds(h,test,.25),previous_default=preds(h,test,winner,'baseline'),previous_with_optional_network=preds(h,test,winner,'neural')))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jsonl',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[json.loads(line) for line in a.jsonl.read_text().splitlines() if line.strip()] if a.jsonl else synthetic()
    result=run(rows);result['предыдущая_модель']='Восстановлена исходная формула с исправленным извлечением третьего элемента: в опубликованном старом коде оценка при достаточной массе падала.';result['источник']='локальные предоставленные наблюдения' if a.jsonl else 'синтетический контроль, не реальные игроки'
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
