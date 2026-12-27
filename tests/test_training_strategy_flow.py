from dataclasses import replace
from pathlib import Path
import socket

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication,QDialog,QLabel,QPushButton
from poker_coach import hh,coach,vision
from poker_coach.training_review import imported,Decision
from poker_coach.training_ui import Report,Later,Exercise,BlindCover
from poker_coach.strategy_ui import CompareActions,StrategyDialog

app=QApplication.instance() or QApplication([])


def test_map_to_comparison_to_blind_queue_and_return(tmp_path,monkeypatch):
    known=imported(hh.ReviewImport().add(Path('samples/pokerstars_sample.txt').read_text(),state_only=True))
    d=next(x for x in known if x.street=='flop' and x.kind=='fold')
    xs=[replace(d,hand_id=str(i),kind='call',total=16.5,alternatives=(('fold',5.5,.1,0),('call',16.5,.3,1),('raise',30,.6,.5)),
                frequency_scope='exact',measured=0.) for i in range(12)]
    before=[r.packed() for r in xs]
    def fail(*a,**kw):raise AssertionError('unexpected expensive operation')
    for target,attr in [(hh,'analyze'),(coach,'analyze'),(vision,'read'),(socket.socket,'connect')]:
        monkeypatch.setattr(target,attr,fail)
    later=Later(QSettings(str(tmp_path/'p.ini'),QSettings.Format.IniFormat))
    r=Report(None,xs,later=later);r.show();r.map_mode.setCurrentIndex(1)
    m=r.map;m.pick_cell(0,m.streets.index('flop'));m.pick_choice()
    original=list(m.path);keys=[x.key for x in r.visible]
    stages=[]
    def modal(dlg):
        dlg.show();app.processEvents()
        if isinstance(dlg,Exercise):
            assert not dlg.compare_answer.isVisible() and not dlg.feedback.text()
            assert r.findChild(BlindCover).isVisible() and len(dlg.series.rows)==5
            dlg.action_buttons['raise'].click();dlg.amount.setValue(30);dlg.answer()
            dlg.compare_answer.click();stages.append('train')
        elif isinstance(dlg,StrategyDialog):
            assert len(dlg.cohorts[0].members)==12
            dlg.pick(2);assert len(dlg.cohorts[0].members)==12
            stages.append('cohort')
        elif dlg.findChild(CompareActions):
            cmp=dlg.findChild(CompareActions);cmp.table.selectRow(2)
            assert '0,5' in cmp.detail.text();stages.append('compare')
        else:
            assert dlg.windowTitle()=='Тренировать выборку'
        dlg.close();return 1
    monkeypatch.setattr(QDialog,'exec',modal)
    r.compare_button.click();r.strategy_button.click();r.train_button.click()
    assert stages==['compare','cohort','compare','train']
    assert [x.key for x in r.visible]==keys and m.path==original and before==[x.packed() for x in xs]
    r.back.click();assert len(m.path)==1
    r.back.click();assert not m.path
    r.close()

def test_selected_action_does_not_change_strategy_denominator(tmp_path,monkeypatch):
    known=imported(hh.ReviewImport().add(Path('samples/pokerstars_sample.txt').read_text(),state_only=True))
    d=next(x for x in known if x.street=='flop' and x.kind=='fold')
    xs=[replace(d,hand_id=str(i),kind='call' if i<3 else 'raise',total=16.5 if i<3 else 30.,
                alternatives=(('fold',5.5,.1,0),('call',16.5,f,1),('raise',30,.9-f,.5)),
                frequency_scope='exact',measured=0.) for i,f in enumerate((.2,.4,.6,.8))]
    xs.append(replace(xs[0],hand_id='no freq',frequency_scope='unknown'))
    r=Report(None,xs,later=Later(QSettings(str(tmp_path/'p.ini'),QSettings.Format.IniFormat)))
    r.map_mode.setCurrentIndex(1);m=r.map;m.pick_cell(0,m.streets.index('flop'));m.pick_choice()
    m.choices.setCurrentIndex(next(i for i in range(m.choices.count()) if m.choices.itemData(i)[1]=='Колл'))
    m.pick_choice()
    assert len(r.visible)==4
    def check(dlg):
        c,=dlg.cohorts
        assert (len(c.members),c.total,c.player['call'],c.model['call'])==(4,5,.75,.5)
    monkeypatch.setattr(QDialog,'exec',check);r.compare_strategy()
    r.close()
