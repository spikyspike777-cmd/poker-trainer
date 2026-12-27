from dataclasses import replace
from pathlib import Path
import pytest
from poker_coach import hh, coach
from poker_coach.training_review import imported, select
from poker_coach.training_series import build_queue, Series
from poker_coach.training_ui import Exercise, Later
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QSettings

app = QApplication.instance() or QApplication([])


def demo_rows():
    hands = hh.ReviewImport().add(Path('samples/pokerstars_sample.txt').read_text(), state_only=True)
    r = next(r for r in imported(hands) if r.street=='flop' and r.kind=='fold')
    state = r.state.model_copy(update={'hero_pos':'BB'})
    alts = (('fold',5.5,.1,0.), ('call',16.5,.9,1.), ('raise',30,0.,.5))
    return [replace(r, hand_id=str(i+1), state=state, alternatives=alts if i<8 else (),
                    measured=(1. if i%2 else 0.) if i<8 else None) for i in range(12)]


def test_series_contract(monkeypatch, tmp_path):
    import socket
    def forbidden(*args, **kwargs):
        pytest.fail('A training action tried to solve or use the network')
    monkeypatch.setattr(coach, 'analyze', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    rows = demo_rows()
    candidate = select(rows, ['BB','flop',None,None,'ответ на ставку'])
    cards, count, why = build_queue(candidate, 10, seed=7)
    assert len(cards)==count==8 and sum(why.values())==4
    assert build_queue(candidate, 10, seed=7)[0] == cards
    assert build_queue([*candidate, replace(cards[0],step=190)], 20, seed=1)[1] == 8
    assert build_queue(candidate, 20, errors=True, seed=0)[1] == 4
    snapshot = [r.packed() for r in rows]
    later = Later(QSettings(str(tmp_path/'case.ini'), QSettings.Format.IniFormat))
    dialog = Exercise(None, cards, later)
    for i in range(8):
        if i==2:
            dialog.skip()
            continue
        assert dialog.feedback.text() == ''
        assert dialog.theory.isHidden()
        dialog.action_buttons['fold' if i < 2 else 'call'].click()
        dialog.answer()
        dialog.answer()
        assert 'исходный ход' in dialog.feedback.text()
        dialog.advance()
    assert dialog.series.statistics() == (7,1,7,{'BB':2/7})
    assert [r.key for r in dialog.series.mistakes()] == [r.key for r in cards[:2]]
    assert [r.packed() for r in rows] == snapshot
    series = Series(cards)
    assert series.answer('raise',30.00001).loss is None

    # Two distinct sizes must not look identical in the revealed comparison.
    manual = Exercise(None, cards[0], later)
    manual.action_buttons['raise'].click()
    manual.amount.setValue(30.000001)
    manual.answer()
    assert '30,000001 BB' in manual.feedback.text()
    assert 'EV выбранного хода не измерено' in manual.feedback.text()
