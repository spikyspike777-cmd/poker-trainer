"""Render review evidence using only the bundled sample and explicit demo prices.

QT_QPA_PLATFORM=offscreen python tools/capture_training_demo.py [light|dark]
"""
from pathlib import Path
import sys
import os
import tempfile
from dataclasses import replace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QComboBox, QDialog
from poker_coach import hh
from poker_coach.analysis_ui import inspect
from poker_coach.coach import Analysis
from poker_coach.ranges import VillainRange
from poker_coach.training_review import imported
from poker_coach.training_series import Attempt
from poker_coach.training_ui import Exercise, Later, Report
from poker_coach.ui_theme import theme


def main(mode):
    app = QApplication.instance() or QApplication([])
    theme.apply(mode)
    screen = app.primaryScreen().availableGeometry()
    out = ROOT/'docs'/'training-demo'
    out.mkdir(exist_ok=True)
    cases = imported(hh.ReviewImport().add((ROOT/'samples/pokerstars_sample.txt').read_text(), state_only=True))
    original = next(r for r in cases if r.street=='flop' and r.kind=='fold')
    known = (('fold',5.5,.1,0.), ('call',16.5,.8,1.), ('raise',30.,.1,.5))
    rows = []
    for i in range(12):
        # The demonstrated historical loss must match the revealed action,
        # even when the trainee chooses a different move.
        kind, total, _, _ = known[i % 3]
        row = replace(original, hand_id=f'Демо {i+1}', kind=kind, total=total,
                      alternatives=known if i < 8 else (), reason='' if i < 8 else 'нет сохранённых альтернатив')
        rows.append(replace(row, measured=row.grade(kind, total)))
    # A single costly BTN spot, versus repeated smaller losses from HJ.
    btn = next(r for r in cases if r.street=='flop' and r.filters()[0]=='BTN')
    btn = replace(btn, hand_id='Демо 13', alternatives=(('check',0,.5,2.),('bet',3,.5,0.)))
    rows.append(replace(btn, measured=btn.grade(btn.kind, btn.total)))
    def snap(w, name):
        w.show()
        app.processEvents()
        assert w.width() <= screen.width() and w.height() <= screen.height(), (name,w.size(),screen)
        image = w.grab()
        assert image.save(str(out/f'{mode}-{name}.png'))
        if os.environ.get('GITHUB_ACTIONS') and name.startswith('strategy-'):
            assert image.save(str(out/f'{mode}-{screen.width()}x{screen.height()}-{name}.png'))
        print(mode, screen.size().toTuple(), name, w.size().toTuple())
    with tempfile.TemporaryDirectory() as tmp:
        later = Later(QSettings(str(Path(tmp)/'demo.ini'), QSettings.Format.IniFormat))
        report = Report(None,rows,later=later)
        report.controls[1].setCurrentIndex(report.controls[1].findData('flop'))
        report.pick(0,0)
        snap(report, 'report')
        report.sort.setCurrentIndex(1)
        assert report.group_rows[0].name == 'BTN'
        snap(report, 'average')
        exercise = Exercise(None,rows[:8],later)
        snap(exercise,'before')
        exercise.action_buttons['raise'].click()
        exercise.amount.setValue(30)
        snap(exercise, 'raise')
        exercise.action_buttons['fold'].click()
        exercise.answer()
        snap(exercise,'after')
        exercise.advance()
        assert exercise.result_panel.isHidden() and not exercise.feedback.text()
        for r in rows[:3]:
            report.record_attempt(Attempt(r,'fold',None,1.))
            report.record_attempt(Attempt(r,'call',None,0.))
        with patch.object(QDialog,'exec',lambda w: snap(w,'progress')):
            report.show_progress()
        def matrix(w):
            w.findChildren(QComboBox)[0].setCurrentIndex(1)
            w.findChildren(QComboBox)[1].setCurrentIndex(2)
            from poker_coach.ui_widgets import RangeMatrix
            w.findChild(RangeMatrix).selected.emit('AKs')
            snap(w,'matrix')
        with patch.object(QDialog,'exec',matrix):
            inspect(None,Analysis('call',villain=VillainRange([('As','Ks')],'Демо',1),
                                  hand_ev={'AsKs':(1.,2.),'AhKh':(3.,-1.),'AcAd':(4.,1.)},
                                  all_actions=list(known),source='Демонстрационные оценки'))
        # Distinct known frequencies and EV leaders; explicit synthetic provenance.
        from poker_coach.strategy_ui import CompareActions, StrategyDialog, show_compare
        demo=[]
        for i in range(12):
            f=(.2,.4,.6,.8)[i%4]
            actual='call' if i<3 else 'raise'
            loss=(.7,.3,.2)[i] if i<3 else 0
            alts=(('fold',5.5,.1,0.),('call',16.5,f,1.-loss),('raise',30,1.-f-.1,1.))
            # Use the same hand and prices from the cohort through the blind retry.
            if i == 0:
                alts = (('fold',5.5,.1,0.), ('call',16.5,.2,.3), ('raise',30,.2,1.), ('raise',44,.5,.5))
            demo.append(replace(original,hand_id=str(i+1),kind=actual,
                                total=16.5 if actual=='call' else 30.,measured=loss if i<10 else None,
                                alternatives=alts if i<10 else (),frequency_scope='exact' if i<9 else 'unknown',
                                valuation_source='Демонстрационный расчёт',origin='текущее решение'))
        demo.append(replace(rows[-1],hand_id='13'))
        strategy=Report(None,demo,later=later)
        strategy.map_mode.setCurrentIndex(1)
        snap(strategy,'strategy-map')
        def cell(position):
            m=strategy.map
            m.pick_cell(m.pos.index(position),m.streets.index('flop'))
        cell('BTN');snap(strategy,'strategy-small')
        cell(original.filters()[0]);strategy.map.pick_choice()
        snap(strategy,'strategy-pattern')
        group=StrategyDialog(strategy,strategy.visible)
        snap(group,'strategy-cohort');group.close()
        comparison = demo[0]
        def comparison_dialog(dlg):
            widget = dlg.findChild(CompareActions)
            widget.table.selectRow(3)
            snap(dlg, tag)
            assert widget.table.horizontalScrollBar().maximum() == 0
            dlg.close()
        for tag,item in [('strategy-decision',comparison),('strategy-without-frequencies',replace(comparison,frequency_scope='unknown'))]:
            with patch.object(QDialog, 'exec', comparison_dialog):
                show_compare(strategy, item)
        def inspect_hand(dlg):
            snap(dlg,'strategy-inspector')
            widget=dlg.findChild(CompareActions)
            assert widget.table.horizontalScrollBar().maximum() == 0
            dlg.close()
        with patch.object(QDialog, 'exec', inspect_hand):
            inspect(None,Analysis("raise",amount=30,source="свой солвер на Rust (CFR+) · демонстрационные значения",
                                  hero_key='JJ', hand_ev={'JsJd':(1.,.51)}, all_actions=list(comparison.alternatives)),
                    state=comparison.state)
        blind=Exercise(strategy,[comparison],later);snap(blind,'strategy-before')
        blind.action_buttons['raise'].click();blind.amount.setValue(44);blind.answer()
        snap(blind,'strategy-after');blind.close();strategy.close()
        exercise.close()
        report.close()


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'light')
