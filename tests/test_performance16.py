import numpy as np,pytest,eval7
from poker_coach import calc,coach
from poker_coach.solver import accelerate,storage
from poker_coach.solver.rust_cfr import solver_rs,_flop_edges
from poker_coach.state import GameState,to_eval7
from poker_coach.native_version import REQUIRED
def test_card_public_cache_and_cpu_fallback(monkeypatch):
    b=to_eval7('As 9h 2c'.split());h=to_eval7('Ah Ks'.split())
    before=calc.outs(h,b);info=calc._public_outs.cache_info();assert calc.outs(h,b)==before and calc._public_outs.cache_info().hits>info.hits
    if not solver_rs:pytest.skip('нет нативного CPU')
    monkeypatch.setattr(accelerate,'cuda_edges',lambda *args:None)
    hs=[[tuple(h)],[tuple(to_eval7('4s 5h'.split()))]]
    assert list(_flop_edges(b,hs,True))==list(_flop_edges(b,hs,False))
def test_cache_damage_repaired_and_memory_key(tmp_path,monkeypatch):
    monkeypatch.setattr(storage,'location',lambda:tmp_path/'cache.db')
    s=GameState(hero_cards=['As','Kd'],pot=10,stack=40,hero_pos='BTN',preflop_line='unopened')
    def compute():return coach.Analysis('fold',all_actions=[('fold',0.,1.,0.)])
    storage.remember(s,None,False,compute)
    with storage.connect() as db:db.execute('update cache set data=?',(b'unreadable',))
    storage.remember(s,None,False,compute)
    assert 'из кэша' in storage.remember(s,None,False,lambda:pytest.fail('не починен кэш')).source
    alt=s.model_copy(update={'calculation':s.calculation.model_copy(update={'strategy_memory_mib':1})})
    assert storage.key(alt,None,False)!=storage.key(s,None,False)
def test_platform_launchers_agree():
    from pathlib import Path
    assert all('native_version import compatible' in Path(p).read_text() and '--locked' in Path(p).read_text() for p in ['start_windows.bat','start_linux.sh','start_mac.command'])
    if solver_rs:assert solver_rs.SOLVER_REVISION>=REQUIRED
