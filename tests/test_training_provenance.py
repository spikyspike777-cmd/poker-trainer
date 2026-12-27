from poker_coach.coach import Analysis
from poker_coach.training_review import Decision, analysis_metadata, journal_metadata

def test_provenance_legacy_and_conflict():
    d=Decision('Журнал','1',0,None,'turn','call',2)
    assert Decision.unpack(d.packed()).frequency_scope=='unknown'
    packed=d.packed()
    for key in ('frequency_scope','origin','valuation_source','effective_total'):
        packed.pop(key)
    assert Decision.unpack(packed).frequency_scope=='unknown'
    a=Analysis('call', source='RustCFR', all_actions=[('call',2,1.,1.)])
    assert analysis_metadata(a)['frequency_scope']=='exact'
    a.modeled=True
    assert analysis_metadata(a)['frequency_scope']=='none'
    a.modeled=False
    a.source='MCCFR+'
    assert analysis_metadata(a)['frequency_scope']=='abstract'
    meta=dict(modeled=False,source='RustCFR',action_values=[dict(kind='call',total=2,frequency=1.,ev=1.)])
    assert journal_metadata({'analysis':meta},a.all_actions)['frequency_scope']=='exact'
    assert journal_metadata({'analysis':meta},[('call',2,1.,0)])['frequency_scope']=='unknown'
    assert journal_metadata({},a.all_actions)['frequency_scope']=='unknown'

def test_no_nearby_or_invalid_price():
    from dataclasses import replace
    from pathlib import Path
    from poker_coach import hh
    from poker_coach.training_review import imported,reconcile
    from poker_coach.strategy_review import actions
    cards=imported(hh.ReviewImport().add(Path('samples/pokerstars_sample.txt').read_text(),state_only=True))
    d=next(x for x in cards if x.street=='flop' and x.kind=='fold')
    xs=(('fold',5.5,.1,0.),('call',16.5,.3,1.),('raise',30.,.6,.5))
    r=replace(d,kind='raise',total=30.000001,alternatives=xs,frequency_scope='exact')
    result=actions(r)
    assert [round(x.added,8) for x in result]==[0,11,24.5]
    assert max(result,key=lambda x:x.frequency).kind=='raise'
    assert max(result,key=lambda x:x.ev).kind=='call'
    assert reconcile(r).measured is None
    r.effective_total=30.
    assert reconcile(r).measured==.5
    r.alternatives+=(('raise',31,'bad',None),)
    assert all(x.frequency is None for x in actions(r))

def test_bad_old_report_does_not_block_adjacent_frames():
    import json
    from poker_coach import session
    from poker_coach.training_review import journal
    t=session.fresh(2);t['cards']=['As','Kd']
    session.action(t,0,'blind',.5);session.action(t,1,'blind',1)
    import copy
    nxt=copy.deepcopy(t);session.action(nxt,0,'call')
    class Saved:
        def hands(self,_): return [{'id':0},{'id':1}]
        def get(self,i): return nxt if i%2 else t
        def frames(self,h):
            raw={'analysis':None,'ev_review':'legacy','actions':[None]} if h==0 else {'actions':[['fold',0,0,1.],['call',1,0,0.]]}
            return [{'id':2*h,'report':json.dumps(raw)},{'id':2*h+1,'caption':'Сделан ход'}]
    rows=journal(Saved(),0)
    assert [r.measured for r in rows]==[None,1.]


def test_bad_old_amounts_and_unit_remain_inspectable():
    packed=Decision('Журнал','1',0,None,'turn','call',2).packed()
    packed.update(total='broken',effective_total=True,unit=[],frequency_scope={})
    row=Decision.unpack(packed)
    assert row.total is None and row.effective_total is None
    assert row.frequency_scope=='unknown' and row.unit=='единица неизвестна'
