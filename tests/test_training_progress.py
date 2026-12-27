from dataclasses import replace
from PySide6.QtCore import QSettings
from poker_coach.training_progress import Progress, progress_stats
from poker_coach.training_series import Attempt
from poker_coach.training_ui import Later
from test_training_series import demo_rows


def test_local_history_restart_pairing_and_reset(tmp_path):
    path = str(tmp_path / 'exercise.ini')
    def settings():
        return QSettings(path, QSettings.Format.IniFormat)
    history = Progress(settings())
    a,b = demo_rows()[:2]
    queue = Later(settings())
    queue.put(a)
    for r, loss in [(a,2.), (a,1.), (a,0.), (b,0.), (b,.5), (b,None)]:
        history.add(Attempt(r,'call',None,loss))
    changed = replace(b, alternatives=(('fold',5.5,.1,1.), ('call',16.5,.9,1.)))
    history.add(Attempt(changed,'fold',None,0.))
    history.add(Attempt(changed,'skip',None,None))
    rows = Progress(settings()).items()
    assert progress_stats(rows) == (3,8,{'BB': (2,1.,.25)})
    assert all('state' not in x and 'history' not in x for x in rows)
    history.clear()
    assert not history.items() and queue.items()[0].key==a.key
    for bad in ['bad json','{"invalid": true}', '[7, {"x":2}]']:
        history.s.setValue(history.KEY, bad)
        assert not history.items()
    history.add(Attempt(a,'fold',None,1.))
    assert len(history.items())==1


def test_scoped_reset_does_not_remove_other_sources(tmp_path):
    history = Progress(QSettings(str(tmp_path/'prefs.ini'), QSettings.Format.IniFormat))
    r = demo_rows()[0]
    for source in ('Журнал', 'PokerStars'):
        history.add(Attempt(replace(r, source=source), 'call', None, 0.))
    history.clear({'PokerStars'})
    assert [x['source'] for x in history.items()] == ['Журнал']
