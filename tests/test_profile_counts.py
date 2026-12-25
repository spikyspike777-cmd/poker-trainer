from poker_coach import session_profile as sp,session
def hist(id,moves,*,replay=False):
    t=session.fresh(3);t['board']=['7s','5d','2c'];t['replay']=replay;t['room']='study-room'
    for i,seat in enumerate(t['seats']):seat['name']=f'P{i}';seat['seat_id']=f'stable{i}'
    for i,k,street,bet,due,pot in moves:
        t['events'].append(dict(i=i,street=street,kind=k,to=bet,facing=due,pot=pot,pos=t['seats'][i]['pos'],paid=0 if k in ('check','fold') else bet))
        if k=='fold':t['seats'][i]['active']=False
    return (id,t,1)
def fold_hand(id=1):
 return hist(id,[(0,'raise','preflop',3,1,1.5),(1,'call','preflop',3,2.5,4.5),(1,'check','flop',0,0,6),(0,'bet','flop',3,0,6),(1,'fold','flop',0,3,9)])
def test_missing_response_is_not_a_nonfold():
 rows=[fold_hand(),hist(2,[(1,'check','flop',0,0,6),(0,'bet','flop',3,0,6)])]
 _,r,_=sp.observations(rows);assert r['FOLD']==(1,1)
def test_duplicate_frame_history_not_a_second_opportunity():
 a=fold_hand();_,r,e=sp.observations([a,a]);assert r['FOLD']==(1,1) and len(e)==1
def test_training_replay_not_counted_as_an_independent_hand():
 a=fold_hand(1);b=fold_hand(2);b[1]['replay']=True
 _,r,e=sp.observations([a,b]);assert r['FOLD']==(1,1) and len(e)==1
def test_checkraise_opportunity_only_once_after_bet_and_response():
 a=hist(1,[(1,'check','flop',0,0,10),(0,'bet','flop',3,0,10),(1,'raise','flop',9,3,13)])
 b=hist(2,[(1,'check','flop',0,0,10),(0,'check','flop',0,0,10)])
 c=hist(3,[(1,'check','flop',0,0,10),(0,'bet','flop',3,0,10)]) # no visible response
 _,r,_=sp.observations([a,b,c]);opts=[r[k] for k in ('XR','XRAISE','CHECKRAISE','CHECK_RAISE','CR') if k in r]
 assert opts and opts[0]==(1,1),r
