from copy import deepcopy
from poker_coach import session
from test_profile_counts import fold_hand,hist
def latest_hand(db,g):return db.hands(g)[-1]['id']
def test_same_nick_in_two_rooms_and_renamed_person_are_not_conflated(tmp_path):
    db=session.Journal(tmp_path/'rooms.sqlite')
    ga=db.new_game(3,room='A');ha=latest_hand(db,ga);a=fold_hand()[1];a['seats'][1].update(name='Same',player_id='acct-1');db.save(ha,a,'one');db.new_hand(ga,session.fresh(3,a))
    gb=db.new_game(3,room='B');hb=latest_hand(db,gb);b=fold_hand()[1];b['seats'][1].update(name='Same',player_id='acct-2');db.save(hb,b,'one')
    ha2=db.new_hand(ga,session.fresh(3,a)); hb2=db.new_hand(gb,session.fresh(3,b))
    assert [h for h,t,i in db.previous('Renamed',ha2,player_id='acct-1') if t['events']]==[ha]
    assert [h for h,t,i in db.previous('Same',hb2,player_id='acct-2')]==[hb]
    db.db.close()
def test_future_manual_profile_update_does_not_change_older_frame(tmp_path):
    db=session.Journal(tmp_path/'future.sqlite');g=db.new_game(3,room='A');h=latest_hand(db,g);t=fold_hand()[1]
    a=db.save(h,t,'first');db.set_profile('P1',{'FOLD':22},at_frame=a);b=db.save(h,t,'next');db.set_profile('P1',{'FOLD':95},at_frame=b)
    assert db.profile('P1',at_frame=a)=={'FOLD':22} and db.profile('P1',at_frame=b)=={'FOLD':95}
def test_stable_person_id_survives_next_hand():
    t=session.fresh(3);t['seats'][1].update(name='Display',player_id='room-account-82')
    assert session.fresh(3,t)['seats'][1].get('player_id')=='room-account-82'
def test_late_old_hand_edit_does_not_leak_into_earlier_asof_profile(tmp_path):
    from poker_coach.session_profile import observations
    db=session.Journal(tmp_path/'asof.sqlite');g=db.new_game(3,room='A');h=latest_hand(db,g)
    orig=hist(h,[])[1];db.save(h,orig,'then known');future=db.new_hand(g,session.fresh(3,orig))
    before=observations(db.previous('P1',future))[1]
    late=fold_hand(h)[1];db.save(h,late,'older hand supplemented AFTER future began')
    assert observations(db.previous('P1',future))[1]==before,'the updated observation did not yet exist at this decision'

def test_two_actual_folds_count_far_less_than_two_hundred():
    from poker_coach.profile import posterior_rate
    assert .3<posterior_rate(2,2,.3)<.4<posterior_rate(200,200,.3)<=.55

def test_legacy_not_historical_and_requires_explicit_promotion(tmp_path):
    import json
    d=session.Journal(tmp_path/'legacy.sqlite');fid=d.frames(1)[0]['id'];data={'FOLD':99,'notes':'учебная заметка'}
    with d.db:d.db.execute('INSERT INTO profiles VALUES(?,?)',('P1',json.dumps(data)))
    assert d.profile('P1',at_frame=fid)=={} and d.legacy_profile('P1')==data
    later=d.save(1,d.get(fid),'сверено');d.set_profile('P1',d.legacy_profile('P1'),at_frame=later)
    assert d.profile('P1',at_frame=later)==data and d.profile('P1',at_frame=fid)=={}

def test_real_adjustment_uses_two_and_two_hundred_observed_responses():
    from poker_coach import session_profile as sp
    a,_,_=sp.adjustment([fold_hand(i) for i in range(2)],{},'flop',3,6,'SB')
    b,_,_=sp.adjustment([fold_hand(i) for i in range(200)],{},'flop',3,6,'SB')
    assert .3<a.fold_to_bet<.4<b.fold_to_bet<=.55
