from dataclasses import replace
from poker_coach.training_review import Decision, loss_groups, missing_reasons
from poker_coach.training_ui import Report
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])


def test_group_members_and_units():
    base = Decision('Журнал', 'a', 0, None, 'flop', 'check', 0)
    rows = [replace(base, hand_id=str(i), measured=x, reason='без оценки')
            for i, x in enumerate([0., .5, 1.5, None])]
    other = replace(rows[0], hand_id='tour', unit='турнирные BB', measured=20)
    prize = replace(other, hand_id='prize', unit='приз.', measured=4.)
    data = rows + [rows[0], other, prize]
    g = next(g for g in loss_groups(data, 1) if g.unit == 'BB')
    assert (len(g.decisions), g.rated, g.loss, g.average) == (4, 3, 2., 2 / 3)
    assert next(g for g in loss_groups(data) if g.unit == 'приз.').loss is None
    assert missing_reasons(data) == {'без оценки': 1}
    w = Report(None, data)
    w.dimension.setCurrentIndex(1)
    w.pick(next(i for i, g in enumerate(w.group_rows) if g.unit == 'BB'), 0)
    assert [r.key for r in w.visible] == [r.key for r in rows]
    assert '0,667' in w.stat.text()
    w.reset()
    assert len(w.visible) == 6
