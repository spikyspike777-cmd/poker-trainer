import os,time,threading,pytest
from poker_coach import requests
from poker_coach.solver import RustCFR,Spot
from poker_coach.solver.rust_cfr import solver_rs
from poker_coach.state import to_eval7
def spot():
    def cards(s):return to_eval7(s.split())
    x=[tuple(cards(pair)) for pair in ("As Qh","Ks Kc","7s 7d","Js Ah","5c 4d","Ad 6d")]
    y=[tuple(cards(pair)) for pair in ("As Qh","Td Tc","Kc 9c","7h 7d","Js 9d","9c Jc")]
    return Spot(x[0],cards("Kh Ts 7c 2h 4c"),x,y,16,80,False,hero_weights=[1,4,5,3,2,7],villain_weights=[3,2,2,7,9,1])
@pytest.mark.skipif(solver_rs is None or not hasattr(solver_rs,"CancelFlag"),reason="Нужна нативная ревизия 10 для проверки отмены")
def test_actually_in_flight_native_work_stops_without_cached_result(monkeypatch):
    s=spot();rt=RustCFR(iterations=1000000);rt.adaptive=False
    token=requests.Request({'name':'testA'});assert token.native is not None
    entered=threading.Event();end=threading.Event();result=[];original=solver_rs.solve
    def wrapped(*a,**kw):
        entered.set();return original(*a,**kw)
    monkeypatch.setattr(solver_rs,'solve',wrapped)
    def calc():
        try:
            with token.bind():result.append(rt.solve(s))
        except Exception as exc:result.append(exc)
        finally:end.set()
    worker=threading.Thread(target=calc,daemon=True);worker.start()
    assert entered.wait(5);time.sleep(.03);assert worker.is_alive(),'work was not still in flight'
    start=time.monotonic();token.cancel();assert end.wait(3),'native cancellation was not picked up';worker.join(.1)
    assert len(result)==1 and isinstance(result[0],Exception),result
    assert not rt._cache
    other=requests.Request({'name':'testB'})
    with other.bind():fresh=RustCFR(iterations=4).solve(s)
    assert len(fresh.actions)>=2 and not other.stopped
    print('native latency seconds',round(time.monotonic()-start,4),'reason',str(result[0])[:90])
