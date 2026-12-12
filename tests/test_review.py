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
    assert form.to_call.value() == 0 and form.stack.value() == 5000 and not form.pot.text()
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
