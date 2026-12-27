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
