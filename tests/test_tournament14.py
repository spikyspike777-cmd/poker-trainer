import pytest,numpy as np
from tools.prize_audit import audit,fixture
from poker_coach.contest import knockout_value
from poker_coach.tournament import bounty_ledger,field_icm,risk_premium

def test_bubble_equal_external_wta():
    d=audit();assert d['risk']['risk_premium']==pytest.approx(3/34)
    assert d['large']['interval95'][0]<=100/30<=d['large']['interval95'][1]
    t=fixture();t.payouts=[100];assert risk_premium(t,10)['risk_premium']==pytest.approx(0)

@pytest.mark.parametrize('f',[0,.5,1])
def test_last_sidepot_and_ties(f):
    r=bounty_ledger([0,8,8,10],[5,5,5,0],[0,1,2],[1,8,8,20],[10,12,17,7],f)
    assert list(r['cash'])==pytest.approx([0,5*f,5*f,0])
    assert abs(sum(r['cash'])+sum(r['remaining'])-46)<1e-8
    for row in audit()['bounty']:assert row['cash'][0]==0 and sum(row['cash'])+sum(row['remaining'])==36

def test_folded_seat_does_not_need_private_cards():
    d,f=knockout_value(np.array([[16.,0.,10.]]),[8,8,0],[0,1],np.array([[2,1]]),[7,11,5],parts=True)
    assert d==pytest.approx([5.5]) and f[0]>0

def test_two_simultaneous_exits():
    s=(0,30,0,12);start=(8,10,8,16)
    assert field_icm(s,(60,25,10,5),start)==(7.5,(7.5,7.5),0)
