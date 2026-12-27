"""Regression checks for the report, saved queue and blind practice."""
from dataclasses import replace
import json

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QPushButton

from poker_coach.training_ui import Exercise, Later, Report, bb
from poker_coach.ui_widgets import CardRow
from test_training_series import demo_rows


@pytest.fixture
def later(tmp_path):
    return Later(QSettings(str(tmp_path/'prefs.ini'), QSettings.Format.IniFormat))


def test_sort_uses_selected_metric_and_preserves_group(later):
    a, b, c, d = demo_rows()[:4]
    # Two smaller decisions together lose more than a single expensive one.
    rows = [replace(a, measured=2), replace(b, measured=2),
            replace(c, street='turn', measured=3),
            replace(d, unit='турнирные BB', measured=500)]
    w = Report(None, rows, later=later)
    w.dimension.setCurrentIndex(1)
    assert w.group_rows[0].name == 'flop'
    assert w.groups.item(1, 5).text() == '75%'
    w.pick(0, 0)
    w.list.setCurrentRow(1)
    w.sort.setCurrentIndex(1)
    assert w.group_rows[0].name == 'turn'
    assert [w.groups.item(i, 5).text() for i in range(3)] == ['100%', '67%', '100%']
    assert w.selected().key == b.key and w.groups.currentRow() == 1
    w.back.click()
    assert not w.groups.selectedItems() and len(w.visible) == 4


def test_saved_filters_ignore_bad_rows_and_other_sources(later):
    first, second = demo_rows()[:2]
    saved = replace(second, state=second.state.model_copy(update={'hero_pos':'BTN'}))
    later.s.setValue('v1', json.dumps([None, {}, saved.packed(),
                     replace(saved, source='Журнал', hand_id='other').packed()]))
    w = Report(None, [first], later=later)
    assert w.controls[0].findData('BTN') == -1
    w.controls[0].setCurrentIndex(1)
    w.mode.setCurrentIndex(2)
    assert w.controls[0].findData('BTN') > 0 and w.controls[0].currentIndex() == 0
    assert [d.key for d in w.visible] == [saved.key]
    w.pick(0, 0)
    w.remove()
    assert not w.visible and not w.train_button.isEnabled() and not w.drill
    assert [d.source for d in later.items()] == ['Журнал']
    w.reset()
    assert w.visible == [first]


def test_practice_keeps_live_cards_and_price_precision(later):
    a, b = demo_rows()[:2]
    target = 30 + 1/3
    a = replace(a, alternatives=(*a.alternatives[:2], ('raise', target, .1, 5)))
    dialog = Exercise(None, [a, b], later)
    assert [c.cards for c in dialog.page.findChildren(CardRow)] == [a.state.hero_cards, a.state.board]
    assert not dialog.feedback.text()
    dialog.action_buttons['raise'].click()
    preset = next(w for w in dialog.sizes.findChildren(QPushButton) if bb(target) in w.text())
    preset.click()
    dialog.answer()
    assert dialog.series.attempts[0].loss == 0
    dialog.advance()
    assert dialog.exact_target is None and not dialog.feedback.text()
    assert dialog.result_panel.isHidden()
    dialog.action_buttons['raise'].click()
    dialog.amount.setValue(30.000001)
    dialog.answer()
    assert dialog.series.attempts[1].loss is None


@pytest.mark.parametrize('decimal', [',', '.'])
def test_typed_size_on_russian_keyboard(later, decimal):
    from PySide6.QtTest import QTest
    dialog = Exercise(None, demo_rows()[:1], later)
    dialog.action_buttons['raise'].click()
    editor = dialog.amount
    editor.setValue(30)
    assert editor.text() == 'до 30 BB'
    editor.selectAll()
    QTest.keyClicks(editor, '30' + decimal + '125')
    editor.interpretText()
    assert editor.value() == 30.125
    dialog.answer()
    assert dialog.series.attempts[0].loss is None


def test_blind_practice_covers_and_restores_ancestors(later, monkeypatch):
    from PySide6.QtWidgets import QDialog
    from poker_coach.training_ui import BlindCover
    parent = QDialog()
    report = Report(parent, demo_rows(), later=later)
    parent.show()
    report.show()
    def enter(exercise):
        assert not exercise.feedback.text()
        for window in (report, parent):
            assert window.findChild(BlindCover).isVisible()
        exercise.answer()
        exercise.answer()
        return 0
    monkeypatch.setattr(Exercise, 'exec', enter)
    report.practice()
    assert len(report.progress.items()) == 1
    assert all(not c.isVisible() for c in parent.findChildren(BlindCover))
    report.close()
    parent.close()
