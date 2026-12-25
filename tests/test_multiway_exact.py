import importlib.util
from pathlib import Path
import pytest
from poker_coach import calc
from poker_coach.state import to_eval7
from poker_coach.solver.multiway import split_key

def load():
 p=Path(__file__).parents[1]/'tools'/'multiway_audit.py';spec=importlib.util.spec_from_file_location('audit_multiway',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def test_exact_fixed_policy_and_best_response_values():
    native=pytest.importorskip('solver_rs');
    if not hasattr(native,'audit_terminal'):pytest.skip('Нужна нативная ревизия 11')
    r=load().audit();assert sorted(x['mass'] for x in r['joint'])==[1,2,3,12]
    assert r['reference_ev']==pytest.approx([89/324,428/81,143/324])
    assert r['native_ev']==pytest.approx(r['reference_ev']);assert r['native_deviation']==pytest.approx([17/108,311/162,187/324])

def test_weighted_private_deals_correct_without_public_or_private_collisions():
    m=load();pools=[[tuple(to_eval7([v[:2],v[2:]])) for v in group] for group in m.POOLS];board=to_eval7(m.BOARD)
    from collections import Counter
    obs=Counter(tuple(pools[i].index(h) for i,h in enumerate(holes)) for holes,full in calc.joint_deals([],pools,board,10000,777,m.WEIGHTS))
    for key,_,mass in m.exact_deals():assert obs[key]/10000==pytest.approx(mass/18,abs=.018)

def test_same_blocker_information_after_global_suit_permutation():
    cards=lambda x:to_eval7(x.split());perm=str.maketrans('ch','hc');h='Ac Js';board='2c 4c 7h 9h'
    assert split_key(cards(h),cards(board))==split_key(cards(h.translate(perm)),cards(board.translate(perm)))
