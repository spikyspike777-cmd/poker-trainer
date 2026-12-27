from dataclasses import replace
from poker_coach.training_review import Decision
from poker_coach.strategy_review import cells, leaks

def examples():
    return [Decision('Журнал',str(i),0,None,'flop','call',2,measured=x)
            for i,x in enumerate([.7,.3,.2]+[0]*7+[None,None])]

def test_pattern_and_hand_counts():
    xs=examples()
    c=cells(xs+[xs[0]])['BB','?','flop']
    assert (c.rated,len(c.rows),c.total,c.average)==(10,12,1.2,.12)
    assert leaks(xs)[0].repeat==('call',)
    assert not leaks(xs,restricted=True)[0].repeat
    xs[:3]=[replace(x,hand_id='a',step=i) for i,x in enumerate(xs[:3])]
    assert not leaks(xs)[0].repeat
    prize=replace(xs[0],unit='призовые')
    assert cells([prize])['призовые','?','flop'].total is None
