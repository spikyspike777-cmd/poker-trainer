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

def test_strategy_cohort_on_matched_decisions_and_same_weight():
    from pathlib import Path
    from poker_coach import hh
    from poker_coach.training_review import imported
    from poker_coach.strategy_review import comparisons
    d=next(x for x in imported(hh.ReviewImport().add(Path('samples/pokerstars_sample.txt').read_text(),state_only=True)) if x.street=='flop' and x.kind=='fold')
    xs=[]
    for i,f in enumerate((.2,.4,.6,.8)):
        xs.append(replace(d, hand_id=str(i),kind='call' if i<3 else 'raise',total=16.5 if i<3 else 30,
                          alternatives=(('fold',5.5,0,0),('call',16.5,f,1),('raise',30,(1-f)/2,.5),('raise',31,(1-f)/2,.4)),frequency_scope='exact'))
    cs,_=comparisons(xs+[replace(xs[0],hand_id='x',frequency_scope='unknown'),xs[0]])
    c,=cs
    assert (len(c.members),c.total,c.player['call'],c.model['call'])==(4,5,.75,.5)
    assert c.model['raise']==.5
    assert len(c.examples['call'])==3
    for extra in [replace(xs[0],unit='призовые'),replace(xs[0],frequency_scope='abstract'),replace(xs[0],alternatives=xs[0].alternatives[:-1]),
                  replace(xs[0],alternatives=(('fold',5.5,float('nan'),0),)+xs[0].alternatives[1:])]:
        assert not comparisons([extra])[0]
