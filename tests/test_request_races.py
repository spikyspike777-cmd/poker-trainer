import os,time,threading,sqlite3
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import pytest
from poker_coach import coach,session,ui,session_ui,requests
from poker_coach.solver import storage
from poker_coach.state import GameState
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QThread
def gs(pot):
    return GameState(hero_cards=['As','Kd'],board=['7c','4h','2d'],hero_pos='BB',villain_pos='BTN',preflop_line='villain_open_hero_call',pot=pot,stack=40,to_call=0)
def report(n):return coach.Analysis('bet',amount=n,source='QA-'+str(n),equity=.43,reasons=['QA-'+str(n)],all_actions=[('bet',n,1.,float(n))])
def spin(app,pred,wait=2):
 end=time.monotonic()+wait
 while time.monotonic()<end:
    app.processEvents()
    if pred():return True
    time.sleep(.005)
 return bool(pred())
@pytest.fixture(scope='module')
def app():return QApplication.instance() or QApplication([])
def fake_processor():
    start=threading.Event();release=threading.Event();done=threading.Event();seen=[]
    def f(st,*args,**kw):
        n=int(st.pot);seen.append(n)
        if n==10:start.set();release.wait(4);done.set()
        return report(n)
    return f,start,release,done,seen

def test_real_trainer_B_updates_overlay_before_late_A(app,monkeypatch):
    f,start,release,end,seen=fake_processor()
    monkeypatch.setattr(ui,'analyze',f);monkeypatch.setattr(ui,'intermediate',lambda s:None)
    t=ui.TrainerTab();o=ui.Overlay();o.mode='trainer';t.overlay=o;t.quick.setChecked(False)
    try:
        t.set_state(gs(10));t.run(None);assert spin(app,start.is_set)
        t.set_state(gs(12));t.run(None)
        assert spin(app,lambda:t.analysis and t.analysis.source=='QA-12',.9),(seen,t.coach.headline.text())
        assert not end.is_set() and '12' in o.headline.text()
        release.set();assert spin(app,end.is_set);spin(app,lambda:all(not j.isRunning() for j in t.findChildren(QThread)))
        assert t.analysis.source=='QA-12' and '12' in o.headline.text()
    finally:release.set();spin(app,lambda:all(not j.isRunning() for j in t.findChildren(QThread)),5);t.close();o.close()
def test_real_live_B_updates_journal_and_overlay_before_late_A(app,monkeypatch,tmp_path):
    f,start,release,end,seen=fake_processor()
    monkeypatch.setattr(session_ui,'analyze',f);monkeypatch.setattr(session_ui,'intermediate',lambda s:None)
    t=session_ui.LiveSession(tmp_path/'race.sqlite');o=ui.Overlay();o.mode='session';t.overlay=o
    def save(n):
        live=session.fresh(2);live.update(cards=['As','Kd'],board=['7c','4h','2d'],pot=n,call=0);t.save(live,'QA');return t.fid
    try:
        A=save(10);t.solve();assert spin(app,start.is_set);B=save(12);t.solve()
        def tagged(id):
            res=t.store.db.execute('select report from frames where id=?',(id,)).fetchone()[0];return None if res is None else res
        assert spin(app,lambda:tagged(B) and 'QA-12' in tagged(B),.9),(seen,t.coach.headline.text())
        assert not end.is_set() and tagged(A) is None and '12' in o.headline.text()
        release.set();assert spin(app,end.is_set);spin(app,lambda:all(not j.isRunning() for j in t.findChildren(QThread)))
        assert 'QA-12' in tagged(B) and tagged(A) is None and '12' in o.headline.text()
    finally:release.set();spin(app,lambda:all(not j.isRunning() for j in t.findChildren(QThread)),5);t.close();o.close()
def test_cancel_before_disk_commit_never_caches_old_advice(tmp_path,monkeypatch):
    monkeypatch.setattr(storage,'location',lambda:tmp_path/'cache.db')
    a=requests.Request(gs(10))
    def superseded():a.cancel();return report(10)
    try:
        with a.bind():storage.remember(gs(10),None,False,superseded)
    except requests.Cancelled:pass
    with storage.connect() as c:assert c.execute('SELECT COUNT(*) FROM cache').fetchone()[0]==0
