from pathlib import Path
import pytest
from poker_coach import hh
from poker_coach.training_review import imported,select,summary,Decision
from poker_coach.training_ui import Exercise,Report,Later
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication,QLabel
from dataclasses import replace
app=QApplication.instance() or QApplication([])
sample=Path('samples/pokerstars_sample.txt').read_text()
def test_import_transactions_repeats_and_reasons():
    first,second,third=hh.split_hands(sample);broken=second.replace('Hero: raises','Hero: teleports',1)
    if broken==second:broken=second.replace('Hero: calls','Hero: teleports',1)
    a=hh.ReviewImport();hands=a.add(first+'\n'+broken+'\n'+third,state_only=True)
    assert len(hands)==2 and len(a.issues)==1 and 'строка' in a.issues[0][1]
    a.add(first,state_only=True);assert a.duplicates==1 and len(a.hands)==2
def test_before_action_and_filter_mixed_units(tmp_path):
    a=hh.ReviewImport();events=imported(a.add(sample,state_only=True));r=next(e for e in events if e.street=='flop')
    assert len(r.prompt()['board'])==3 and 'advice' not in r.prompt() and 'result' not in r.prompt()
    r=replace(r,alternatives=(('check',0,.5,1.),('bet',3,.5,2.)),measured=1.)
    r2=replace(r,hand_id='second');r3=replace(r,unit='единицы призовых выплат',hand_id='third')
    assert summary(select([r,r,r2,r3]))['loss']=={'BB':2.,'единицы призовых выплат':1.}
    assert [x.hand_id for x in select([r,r2,r3],repeated=True)]==[r.hand_id,'second']
    later=Later(QSettings(str(tmp_path/'drills.ini'),QSettings.Format.IniFormat));w=Exercise(None,r,later)
    assert not w.feedback.text();old=r.state.model_dump();w.answer();assert '1 BB' in w.feedback.text() and r.state.model_dump()==old
    w.defer();assert later.items()[0].key==r.key;later.put(r,True);assert later.items()==[]
    report=Report(None,[r,r2,r3]);assert '3/3' in report.stat.text();report.mode.setCurrentIndex(1);assert report.list.count()==2
