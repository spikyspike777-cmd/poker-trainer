from copy import deepcopy
import pytest
from poker_coach import session as live,vision
from poker_coach.table_reader import Seat
from poker_coach.session_gap import new_hand_signals

def frame(a=0,b=0):
    return vision.Reading(hero=['As','Kd'],board=['7c','4h','2d'],unit='BB',blind=1,pot=10+a+b,
        pot_includes_bets=True,to_call=0,seats=[Seat(23,80,100-a,a,True,True,'BTN',True,'P0'),
            Seat(61,14,100-b,b,True,False,'BB',False,'P1')])

def test_two_possible_paths_not_one_confirmed_history():
    t,_,_=live.merge(live.fresh(),frame(),1)
    u,notes,event=live.merge(t,frame(9,3),1)
    assert event['ambiguous'] and not u['events']
    paths={tuple((e['kind'],e['to']) for e in p) for p in event['alternatives']}
    assert (('bet',3),('raise',9)) in paths
    assert (('check',0),('bet',1),('raise',3),('raise',9)) in paths
    assert not live.proposal_events(event)
    assert live.merge(u,frame(9,3),1)[2] is None
    old=t['seats'][1]['seat_id'];assert live.fresh(2,t)['seats'][1]['seat_id']==old

def test_new_hand_requires_multiple_signals_for_ui():
    t,_,_=live.merge(live.fresh(),frame(),1);r=frame();r.board=[];r.hero=['Qh','Qd'];r.pot=1.5
    assert len(new_hand_signals(t,r))>=2

def test_version_replays_later_call_and_restores_original_report(tmp_path):
    path=tmp_path/'journal.sqlite';db=live.Journal(path);g=db.new_game(2);h=db.hands(g)[0]['id'];t=live.fresh(2)
    cards=['As','Kd'];board=['2s','7c','Jd'];t['cards']=cards
    def save():return db.save(h,t,'шаг')
    save()
    def act(i,k,a=0):
        live.action(t,i,k,a);return save()
    def street(b):live.change_cards(t,cards,b);save()
    act(0,'blind',.5);act(1,'blind',1);act(0,'raise',3);act(1,'call');street(board)
    act(1,'check');edit=act(0,'bet',3);act(1,'call');street(board+['Tc']);act(1,'check');act(0,'bet',4);act(1,'call')
    street(board+['Tc','4h']);last=act(1,'check')
    with db.db:db.db.execute('UPDATE frames SET report=? WHERE id=?',('{"old":true}',last))
    db.correct_event(h,edit,5)
    assert (db.get(last)['pot'],[p['stack'] for p in db.get(last)['seats']])==(24,[88,88])
    assert db.frames(h)[-1]['report'] is None
    db.db.close();db=live.Journal(path);db.rollback_revision(h)
    assert (db.get(last)['pot'],[p['stack'] for p in db.get(last)['seats']])==(20,[90,90])
    assert db.frames(h)[-1]['report']=='{"old":true}'

def test_impossible_correction_is_atomic(tmp_path):
    path=tmp_path/'db';db=live.Journal(path);h=1;t=live.fresh(2);db.save(h,t,'начало')
    live.action(t,0,'blind',.5);f=db.save(h,t,'SB');before=deepcopy(db.get(f))
    with pytest.raises(ValueError):db.correct_event(h,f,999)
    assert db.get(f)==before and not db.db.execute('SELECT count(*) FROM hand_revisions').fetchone()[0]
