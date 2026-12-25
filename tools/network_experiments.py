"""Два раздельных CPU-эксперимента: калибровка только выхода сохранённых сетей по development."""
import argparse,gzip,json,tempfile,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from tools.quality_cases import suite,board_key
from poker_coach import valuenet
from poker_coach.solver import RustCFR,warm
from poker_coach.valuenet.gen import CARDS,solve_target
from poker_coach.valuenet.evaluate import unpack,forward

def groups(street):
    path=Path(__file__).parent.parent/'docs/evidence/03-development.json.gz'
    base={r['id']:r for r in json.load(gzip.open(path))['rows']}
    dev=[j for j in suite('development') if len(j['board'])==street and j['rake_pct']==0]
    dev.sort(key=lambda j:-(base[j['id']].get('action_ev_error') or 0))
    train=dev[:8]
    for texture in ('monotone','paired','connected','dry'):
        row=next((x for x in dev if x['texture']==texture and x not in train),None)
        if row:train.append(row)
    held=[j for j in suite('heldout') if len(j['board'])==street and not j['rake_pct']][:8]
    assert not {board_key(j['board']) for j in train}&{board_key(j['board']) for j in held}
    return train,held

def convert(j):
    return [CARDS[i] for i in j['board']], [[(CARDS[a],CARDS[b]) for a,b in j[s]] for s in ('oop','ip')],[np.asarray(j[k])/sum(j[k]) for k in ('w_oop','w_ip')]
def solve(j,iterations,policy=False,net=None,seat=0):
    b,h,w=convert(j);engine=RustCFR(bet_sizes=(.5,),turn_sizes=(.5,),turn_river_sizes=(.5,),turn_river_raises=0,max_raises=1,iterations=iterations,turn_iterations=iterations,value_net=net);engine._warm=lambda street:policy and street==5
    start=time.perf_counter();a,f,e,gap=engine.inspect(b,*h,*w,j['pot'],j['stack'],seat,[(1,0.)] if seat else []);return np.array(f),np.array(e),time.perf_counter()-start

def experiment(mode):
    train,held=groups(5 if mode=='policy' else 4);x=[];y=[];old=warm.policy;loaded=None
    z=np.load(valuenet.DEFAULT);oldnet=unpack(z)
    for j in train:
        b,h,w=convert(j)
        if mode=='policy':
            logits=old(b,h,w,j['spr'])
            for seat in (0,1):
                f,e,t=solve(j,192,seat=seat);raw=np.clip(logits[seat],1e-5,1-1e-5);x.extend(np.log(raw/(1-raw)));y.extend(1-f[0])
        else:
            ctx,feats,target=solve_target(j['board'],j['pot'],j['stack'],[list(map(tuple,j['oop'])),list(map(tuple,j['ip']))],w,64,(.5,),0)
            x.extend(np.concatenate(forward(oldnet,ctx,feats,w)));y.extend(np.concatenate(target))
    x=np.array(x);y=np.array(y);xs=np.arange(.5,1.51,.05)
    factor=float(min(xs,key=lambda c:np.mean(((1/(1+np.exp(-c*x)) if mode=='policy' else c*x)-y)**2)))
    with tempfile.TemporaryDirectory() as td:
        if mode=='continuation':
            data={k:z[k].copy() for k in z.files};out=unpack(data)
            # wo — view на blob; bo — скаляр рядом непосредственно после wo.
            for hd in out['heads']:
                p=(hd['wo'].ctypes.data-data['blob'].ctypes.data)//data['blob'].itemsize
                data['blob'][p:p+len(hd['wo'])+1]*=factor
            file=Path(td)/'candidate.npz';np.savez(file,**data);loaded=valuenet.load(file)
        rows=[]
        for j in held:
            _,oracle,_=solve(j,256);_,hands,w=convert(j);weights=w[0]*np.array([sum(v for b,v in zip(hands[1],w[1]) if set(h).isdisjoint(b)) for h in hands[0]]);weights/=weights.sum()
            for model in ('без сети','комплектная','кандидат'):
                use=model!='без сети';c=factor if model=='кандидат' else 1.
                def candidate(*a):
                    result=old(*a);out=[]
                    for entry in result:
                        p=np.clip(entry,1e-5,1-1e-5);out.append((1/(1+np.exp(-c*np.log(p/(1-p))))).tolist())
                    return tuple(out)
                for it in (16,64):
                    with patch.object(warm,'policy',candidate):
                        f,_,elapsed=solve(j,it,policy=mode=='policy' and use,net=(loaded if model=='кандидат' else valuenet.load()) if use and mode=='continuation' else None)
                    loss=float(np.sum(weights*(oracle.max(axis=0)-(f*oracle).sum(axis=0)))/j['pot']*100)
                    rows.append(dict(id=j['id'],model=model,iterations=it,loss_pct=loss,seconds=elapsed))
    thresholds=[]
    for name in ('без сети','комплектная','кандидат'):
        for it in (16,64):
            block=[r for r in rows if r['model']==name and r['iterations']==it]
            thresholds.append(dict(model=name,iterations=it,n=len(block),median_loss_pct=float(np.median([r['loss_pct'] for r in block])),p95_loss_pct=float(np.percentile([r['loss_pct'] for r in block],95)),median_s=float(np.median([r['seconds'] for r in block])),below_1pct=sum(r['loss_pct']<=1 for r in block)))
    return dict(experiment=mode,train=[j['id'] for j in train],test=[j['id'] for j in held],scale=factor,summary=thresholds,rows=rows,note='Подбор только по ошибкам development и разным текстурам. Скорость до общей цели: доля позиций с потерей частотной стратегии ≤1% банка при фиксированных бюджетах; эталон — 256 итераций полного дерева на CPU, не доказанное равновесие.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['continuation','policy']);p.add_argument('--out',required=True);a=p.parse_args();Path(a.out).write_text(json.dumps(experiment(a.mode),ensure_ascii=False,indent=2)+'\n')
