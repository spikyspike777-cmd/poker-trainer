"""Both desktop entry points consume saved data, never start an analysis."""
import json
from pathlib import Path
import socket

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QDialog, QPushButton
from poker_coach import coach, hh, session, session_ui, training_ui, ui, vision

app = QApplication.instance() or QApplication([])


def test_import_and_journal_open_the_same_offline_report(tmp_path, monkeypatch):
    attempted = []
    def unavailable(*args, **kwargs):
        attempted.append(True)
        raise AssertionError('The report must not run a solver, OCR, or network request')
    for module in (coach, hh, session_ui, ui):
        if hasattr(module, 'analyze'):
            monkeypatch.setattr(module, 'analyze', unavailable)
    monkeypatch.setattr(vision, 'read', unavailable)
    monkeypatch.setattr(socket.socket, 'connect', unavailable)
    later = training_ui.Later(QSettings(str(tmp_path/'prefs.ini'), QSettings.Format.IniFormat))
    monkeypatch.setattr(training_ui, 'Later', lambda: later)
    opened = []
    def click(widget, text):
        next(b for b in widget.findChildren(QPushButton) if b.text()==text).click()
    def modal(d):
        if not isinstance(d, training_ui.Report):
            assert d.windowTitle() == 'Итоги сессии'
            click(d, 'Фильтры и личные упражнения')
            return 0
        counts = []
        for i in range(5):
            d.dimension.setCurrentIndex(i)
            for j, g in enumerate(d.group_rows):
                d.pick(j, 0)
                assert [r.key for r in d.visible] == [r.key for r in g.decisions]
            d.reset()
            counts.append(len(d.visible))
        opened.append((d.source, counts))
        return 0
    monkeypatch.setattr(QDialog, 'exec', modal)
    tab = ui.SessionTab()
    tab.hands = hh.ReviewImport().add(Path('samples/pokerstars_sample.txt').read_text(),state_only=True)
    tab.loaded = True
    tab.analyzed_settings = tab.calculation
    tab.fill()
    tab._import_controls()
    click(tab, 'Упражнения')
    tab.close()
    live = session_ui.LiveSession(path=tmp_path/'game.db')
    db = live.store
    try:
        live.gid = db.new_game(2)
        hand = db.hands(live.gid)[0]['id']
        t = session.fresh(2)
        t['cards'] = ['As','Kd']
        db.save(hand,t,'начало')
        session.action(t,0,'blind',.5)
        db.save(hand,t,'SB')
        session.action(t,1,'blind',1)
        frame = db.save(hand,t,'BB')
        report = dict(actions=[['fold',0,0,0],['call',1,0,1.5]],
                      solve_state=session.state(t).model_dump(mode='json'))
        with db.db:
            db.db.execute('UPDATE frames SET report=? WHERE id=?',(json.dumps(report),frame))
        session.action(t,0,'call')
        db.save(hand,t,'колл')
        before = list(db.db.iterdump())
        live.summary()
        assert list(db.db.iterdump()) == before
    finally:
        live.close()
        db.db.close()
    assert opened == [('PokerStars',[8]*5),('Журнал',[1]*5)]
    assert not attempted
