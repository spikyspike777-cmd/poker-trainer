from copy import deepcopy

import pytest
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QLabel
from poker_coach.analysis_ui import inspect
from poker_coach.coach import Analysis
from poker_coach.ranges import VillainRange
from poker_coach.ui_widgets import RangeMatrix

app = QApplication.instance() or QApplication([])


@pytest.mark.parametrize('payout', [{}, {'actions': []}])
@pytest.mark.parametrize('initial', [None, 'AKs'])
def test_range_switch_is_readonly(monkeypatch, payout, initial):
    analysis = Analysis('check', villain=VillainRange([('As', 'Ks')], 'тест', 1),
                        hand_ev={'AsKs': (1., .5)}, tournament_values=deepcopy(payout))
    original = deepcopy(analysis)
    def interact(dialog):
        matrix = dialog.findChild(RangeMatrix)
        player = dialog.findChild(QComboBox)
        def texts():
            return [x.text() for x in dialog.findChildren(QLabel)]
        if initial:
            assert any('AsKs' in s for s in texts())
        for _ in range(3):
            matrix.selected.emit('AKs')
            assert any('AsKs' in s and '%' in s for s in texts())
            player.setCurrentIndex(1)
            matrix.selected.emit('AKs')
            assert any('AsKs' in s and '+0.50' in s for s in texts())
            player.setCurrentIndex(0)
        assert analysis == original
    monkeypatch.setattr(QDialog, 'exec', interact)
    inspect(None, analysis, initial)



def test_hero_only_weighted_subset(monkeypatch):
    analysis = Analysis('check', hand_ev={'AsKs': (1., 2.), 'AhKh': (3., -1.),
                                         'AcAd': (4., 1.), 'AdJc': (0., 10.)})
    def interact(dialog):
        who, subset = dialog.findChildren(QComboBox)
        assert who.count() == 1
        subset.setCurrentIndex(2)
        dialog.findChild(RangeMatrix).selected.emit('AKs')
        texts = ' '.join(x.text() for x in dialog.findChildren(QLabel))
        assert '50.00%' in texts and 'EV группы -0.25 BB' in texts
        subset.setCurrentIndex(3)
        texts = ' '.join(x.text() for x in dialog.findChildren(QLabel))
        assert 'положительным весом' in texts and '-0.25 BB' not in texts
    monkeypatch.setattr(QDialog, 'exec', interact)
    inspect(None, analysis)


def test_no_phantom_hero_or_unmeasured_action_summary(monkeypatch):
    analysis = Analysis('call', villain=VillainRange([('As','Ks'), ('Ah','Ad')], 'тест', 1,
                        weights=[.0001, 1.]), hand_ev={'AsKs': (0., 20.)},
                        all_actions=[('fold', 0., .7, 0.), ('call', 1., .3, 1.)])
    def interact(dialog):
        assert dialog.findChild(QComboBox).count() == 1
        matrix = dialog.findChild(RangeMatrix)
        assert matrix.weights['AKs'] > 0
        matrix.selected.emit('AKs')
        texts = ' '.join(x.text() for x in dialog.findChildren(QLabel))
        assert 'AsKs' in texts and 'Лучший по EV — Колл' in texts
        assert 'Чаще всего — Фолд' in texts
    monkeypatch.setattr(QDialog, 'exec', interact)
    inspect(None, analysis)
