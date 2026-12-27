"""Сопоставление двух офлайн-наблюдений. Это гипотезы, а не сохранённые действия."""
from collections import deque
from copy import deepcopy
from hashlib import sha256
import json
from . import betting

def fingerprint(r):
    # Не хранить исходное изображение, имена или текст: только отпечаток состояния.
    data=[sorted(r.hero),r.board,r.unit,r.blind,r.pot,r.pot_includes_bets,r.to_call,r.stack,r.observer,r.hero_pos,r.villain_pos,r.ante,r.tournament,r.fixed_limit,sorted(r.actions.items()),sorted(sorted(pair) for pair in r.pairs),r.controls_seen,r.small_blind,
          sorted((round(s.x,2),round(s.y,2),s.nickname or '',s.position or '',s.stack,s.bet,
              bool(s.active),bool(s.hero),bool(s.dealer)) for s in r.seats)]
    return sha256(json.dumps(data,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def new_hand_signals(old,r):
    if not old.get('seen') and not old.get('events'):return []
    signs=[]
    if r.hero and old['cards'] and set(r.hero)!=set(old['cards']):signs.append('другая рука героя')
    if old['board'] and r.board[:len(old['board'])]!=old['board']:signs.append('борд сброшен или заменён')
    btn=next((x for x in r.seats if x.dealer),None)
    prev=next((x for x in old['seats'] if x['pos']=='BTN'),None)
    if btn and prev and prev['name'] and btn.nickname and prev['name']!=btn.nickname:signs.append('сменился дилер')
    if r.pot is not None and r.unit and (r.unit=='BB' or r.blind):
        pot = r.pot
        if r.pot_includes_bets is False:
            # An incomplete collected pot is only a lower bound. It cannot
            # establish a new hand if some contributions are still unknown.
            if not r.seats or any(s.bet is None for s in r.seats):
                return signs
            pot += sum(s.bet for s in r.seats)
        if pot / (1 if r.unit == "BB" else r.blind) + 1e-5 < old["pot"]:
            signs.append("уменьшился банк")
    return signs

def enumerate_gap(old,end,visible,limit=450,max_actions=5):
    """Ограниченный поиск; отсутствие второй линии не доказывает её невозможность."""
    from . import session as m
    n=len(old['seats']);oldseats=old['seats'];after=end['seats']
    if not visible or len(visible)!=n:return [],False
    if any(v.stack is None or v.bet is None for v in visible):return [],False
    advanced=old['board']!=end['board']
    if advanced and (old['board']!=end['board'][:len(old['board'])] or
            list(m.STREETS).index(len(end['board']))!=list(m.STREETS).index(len(old['board']))+1):return [],False
    if any(abs(a['stack']+a['bet']-b['stack']-b['bet'])>.00001 for a,b in zip(oldseats,after)) and not advanced:return [],False
    if abs(sum(s['stack'] for s in oldseats)+old['pot']-sum(s['stack'] for s in after)-end['pot'])>.00001:return [],False
    if any(k.endswith(('.bet','.stack')) for k in end['pins']):return [],False
    actors=[i for i,p in enumerate(oldseats) if p['active'] and p['stack']>1e-6]
    dealer=next((i for i,p in enumerate(oldseats) if p['pos']=='BTN'),None)
    if dealer is None:return [],False
    street=m.STREETS[len(old['board'])];recent=[e for e in old['events'] if e['street']==street and e['kind'] not in ('blind','refund')]
    start=(recent[-1]['i']+1 if recent else dealer+(1 if old['board'] else 0 if n==2 else 3))%n
    high=max(p['bet'] for p in oldseats)
    if not recent and high>(0 if old['board'] else 1):
        # A player who just shoved still determines the next actor.
        highs = [i for i, p in enumerate(oldseats) if p["active"] and p["bet"] == high]
        if len(highs)!=1:return [],False
        start=(highs[0]+1)%n
    pending=sorted(actors,key=lambda i:(i-start)%n)
    if recent:
        done=set()
        for e in reversed(recent):
            done.add(e['i'])
            if e['kind'] in ('bet','raise'):break
        pending=[i for i in pending if i not in done or oldseats[i]['bet']+1e-6<high]
    target=[round(p['bet']+p['stack']-q['stack'],6) for p,q in zip(oldseats,after)]
    want_active=[p['active'] for p in after]
    if not any(t>p['bet']+1e-6 for t,p in zip(target,oldseats)) and want_active==[s['active'] for s in oldseats] and not advanced:return [],False
    queue=deque([(deepcopy(old),pending,0)]);found=[];seen=set();count=0;cut=False
    def equal(t):
        return abs(t['pot']-end['pot'])<1e-5 and all(abs(a['stack']-b['stack'])<1e-5 and
            abs(a['bet']-b['bet'])<1e-5 and a['active']==b['active'] for a,b in zip(t['seats'],after))
    while queue and count<limit and len(found)<5:
        t,pend,depth=queue.popleft();count+=1
        check=t
        if advanced and not pend:
            check=deepcopy(t);m.change_cards(check,end['cards'],end['board'])
        if depth and (not advanced or not pend) and equal(check):
            seq=t['events'][len(old['events']):]
            key=tuple((e['i'],e['kind'],e['to']) for e in seq)
            if key not in seen:seen.add(key);found.append(seq)
            continue
        if not pend:continue
        if depth>=max_actions:cut=True;continue
        i,*rest=pend;seat=t['seats'][i];b=betting.from_session(t,i)
        if not seat['active'] or seat['stack']<=0:queue.append((t,rest,depth));continue
        opts=[]
        if not want_active[i]:opts.append(('fold',0))
        else:
            if b.due<=1e-6:opts.append(('check',0))
            elif seat['bet']+b.due<=target[i]+1e-6:opts.append(('call',0))
            if b.can_raise:
                sizes={target[i],b.minimum,*target}
                for size in sorted(sizes):
                    if size<=target[i]+1e-6 and b.legal(size):opts.append(('raise' if b.high else 'bet',size))
        for kind,to in opts:
            u=deepcopy(t)
            try:m.action(u,i,kind,to)
            except ValueError:continue
            if u['pot']>end['pot']+1e-5:continue
            if kind in ('bet','raise'):
                rem=[j%n for j in range(i+1,i+n) if u['seats'][j%n]['active'] and u['seats'][j%n]['stack']>1e-6]
            else:rem=[j for j in rest if u['seats'][j]['active'] and u['seats'][j]['stack']>1e-6]
            if sum(s['active'] for s in u['seats'])<2:rem=[]
            queue.append((u,rem,depth+1))
    return found,cut or bool(queue)
