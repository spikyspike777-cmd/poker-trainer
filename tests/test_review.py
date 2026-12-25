import pytest
from PySide6.QtWidgets import QApplication

from poker_coach import ui, vision
from poker_coach.context import with_context
from poker_coach.profile import Adjust

app = QApplication.instance() or QApplication([])


def test_chip_conversion_and_history():
    form = ui.TrainerTab()
    form.blind.setValue(50)
    form.apply_reading(vision.Reading(hero=["Th", "As"], board=["2s","3s","4h"],
                                     stack=1550, to_call=50), 250)
    state = form.state()
    assert (state.pot, state.stack, state.to_call) == (5, 31, 1)
    assert state.history == []
    form.actions_edit.setText("b50")
    assert form.state().history_amounts == [1]
    assert with_context(state, "note") is state
    adjusted = with_context(state, "note", lambda text, s: Adjust(label=text))
    assert adjusted.villain_adj.label == "note"
    form.apply_reading(vision.Reading(hero=["Th","As"]), None)
    assert not form.to_call.text() and not form.stack.text() and not form.pot.text()
    assert not form.actions_edit.text()


def test_preview_then_final(monkeypatch):
    form = ui.TrainerTab()
    form.picker.set_cards(["Th","As"], ["2s","3s","4h"])
    phases = []
    monkeypatch.setattr(ui, "analyze", lambda st, heuristic=False: ui.Analysis("check" if heuristic else "bet"))
    job = ui.AnalysisJob(0, form.state(), None, True, form)
    job.ready.connect(lambda *args: phases.append((args[-2].action, args[-1])))
    job.run()
    assert phases == [("check", True), ("bet", False)]
    form.pot.setValue(10)
    form._receive(0, form.state(), None, ui.Analysis("bet"), False)
    assert form.analysis is None


def test_ten_normalization():
    state = dict(hero_pos="BTN", preflop_line="unopened", pot=1.5)
    assert ui.GameState(hero_cards=["10H","as"], **state).hero_cards == ["Th","As"]
    with pytest.raises(ValueError, match="дважды"):
        ui.GameState(hero_cards=["10H","Th"], **state)


def test_button_history_and_amounts():
    form = ui.TrainerTab()
    form.picker.set_cards(["Th", "As"], ["2s", "3s", "4h", "Ks"])
    form.blind.setValue(10)
    form.pot.setValue(200)
    form.amount.setValue(30)
    for token in ("x", "b", "c", "|", "x", "undo", "b"):
        form.history_buttons[token].click()
    assert form.actions_edit.text() == "x b30 c | b30"
    assert form.state().to_call == 3
    assert form.state().history_amounts == [0, 3, 0, 3]
    form.to_call.setValue(15)
    with pytest.raises(ValueError, match="по истории|По истории"):
        form.state()


def test_async_overlay():
    from PySide6.QtCore import QEventLoop, QTimer
    form = ui.TrainerTab()
    form.overlay = ui.Overlay()
    form.overlay.review = True
    form.picker.set_cards(["Th", "As"], [])
    form.run(None)
    loop = QEventLoop()
    form.worker.finished.connect(loop.quit)
    QTimer.singleShot(5000, loop.quit)
    loop.exec()
    assert form.analysis and form.overlay.headline.text() == form.analysis.headline
    assert form.worker is None


def test_quiz_raise_size_with_history(monkeypatch):
    form = ui.TrainerTab()
    form.quiz_mode.setChecked(True)
    form.blind.setValue(10)
    form.apply_reading(vision.Reading(hero=["As", "Ac"], board=["2s", "3s", "4h"], stack=300), 240)
    form.actions_edit.setText("x b30 r90")
    assert form.state().hero_invested == 3
    form.raise_slider.setValue(0)
    assert form.raise_amount.value() == 150
    form.raise_slider.setValue(1000)
    assert form.raise_amount.value() == 330
    form.raise_amount.setText("180")
    monkeypatch.setattr(form, "_start_next", lambda: None)
    form.answer_btns["aggressive"].click()
    rev, state, answer, _ = form.pending
    assert answer == ("aggressive", 18)
    form.raise_slider.setValue(0)
    form._receive(rev, state, answer, ui.Analysis("raise", 21), False)
    assert "размер другой" in form.coach.pill.text()
    assert "18 BB" in form.coach.extra
    form.stack.setValue(60)
    assert not form.answer_btns["aggressive"].isEnabled()


def test_quiz_short_all_in():
    form = ui.TrainerTab()
    form.quiz_mode.setChecked(True)
    form.apply_reading(vision.Reading(hero=["As", "Ac"], board=["2s", "3s", "4h"],
                                      stack=4, to_call=3), 9)
    assert form.raise_amount.value() == 4
    assert form.answer_btns["aggressive"].isEnabled()
    assert not form.raise_slider.isEnabled()


def test_overlay_routes_and_updates(tmp_path, monkeypatch):
    from PySide6.QtGui import QImage
    from poker_coach import session_ui
    from poker_coach.table_reader import Seat

    session = session_ui.LiveSession(tmp_path / "overlay.sqlite")
    monkeypatch.setattr(session_ui, "LiveSession", lambda: session)
    w = ui.MainWindow()
    w.show()
    try:
        assert [w.nav.item(i).text() for i in range(w.nav.count())] == [
            "Игровая сессия", "Разбор ситуации", "Игра", "Разбор сессии", "Обучение"]
        assert w.tabs.currentWidget() is session
        session.btn_overlay.click()
        overlay = w.overlay
        assert overlay.mode == "session" and overlay.isVisible()
        image = QImage(100, 50, QImage.Format.Format_RGB888)
        image.fill(0)
        monkeypatch.setattr(session_ui, "image_task", lambda parent, caption, fn: fn())
        monkeypatch.setattr(session_ui, "accept", lambda *a: True)
        monkeypatch.setattr(vision, "read", lambda *a: vision.Reading(
            hero=["As", "Ac"], pot=1.5, unit='BB',blind=1,pot_includes_bets=True, seats=[
                Seat(50, 90, 90, 0, True, True, "BTN", True),
                Seat(40, 10, 90, 0, True, False, "BB")]))
        monkeypatch.setattr(session_ui, "analyze", lambda st: ui.Analysis("raise", 3))
        overlay.dropped.emit(image)
        assert session.job.wait(5000)
        app.processEvents()
        assert session.t["cards"] == ["As", "Ac"]
        assert overlay.headline.text() == "Рейз 3 bb"
        session.mode.setCurrentIndex(1)
        assert "Рейз" not in overlay.headline.text()
        overlay.source.buttons[1].click()
        assert overlay.review and w.tabs.currentWidget() is w.trainer
        w.trainer.apply_reading(vision.Reading(hero=["Ad", "Kd"],stack=100,to_call=1), 1.5)
        overlay.calculate.click()
        assert w.trainer.worker.wait(5000)
        app.processEvents()
        assert overlay.headline.text() == w.trainer.analysis.headline
        overlay.source.buttons[2].click()
        assert w.tabs.currentWidget() is w.game_tab
        assert overlay.live.isVisible() and not overlay.calculate.isVisible()
        monkeypatch.setattr(w.trainer, "load_screenshot", lambda image: None)
        w.review_shot(False, image)
        assert overlay.mode == "game" and overlay.isVisible()
    finally:
        w.close()
