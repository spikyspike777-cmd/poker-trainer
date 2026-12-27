"""Cross-check what is shown, saved and graded at each entry point."""

import json
from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QTextBrowser

from poker_coach import coach, session, session_profile, session_ui, strategy_ui
from poker_coach.strategy_review import leaks
from poker_coach.training_review import (
    analysis_for_display,
    frequency_scope,
    journal,
    journal_metadata,
    reconcile,
)
from poker_coach.training_series import Attempt
from test_training_series import demo_rows

app = QApplication.instance() or QApplication([])


def test_same_price_in_session_review_and_exercise():
    base = demo_rows()[0]
    for size, loss in [(30.0, 0.5), (30.000001, None)]:
        row = replace(base, kind="raise", total=size, effective_total=None)
        move = dict(kind="raise", to=size)
        assert session_profile.loss(row.alternatives, move) == loss
        assert session_profile.loss(row.alternatives, move, row.state) == loss
        assert reconcile(row).measured == row.grade("raise", size) == loss
        analysis = coach.Analysis("call", all_actions=list(row.alternatives))
        requested = []

        def solve(s):
            requested.append(s.requested_size)
            return analysis

        _, value, reason = session_profile.assess_move(row.state, move, analysis, solve)
        assert value == loss
        assert bool(reason) == (loss is None)
        assert requested == ([size] if loss is None else [])


def test_ambiguous_nodes_have_no_price():
    r = demo_rows()[0]
    move = {"kind": "raise", "to": 30}
    for size in (30, 30 + 5e-10):
        row = replace(r, alternatives=(*r.alternatives, ("raise", size, 0.1, 0.25)))
        assert session_profile.loss(row.alternatives, move, row.state) is None
        assert row.grade("raise", 30) is None
    with pytest.raises(ValueError):
        r.grade("raise", "broken")


def test_inspector_and_journal_share_provenance():
    row = demo_rows()[0]
    assert frequency_scope("неизвестный движок", True) == "unknown"
    a = coach.Analysis("call", source="свой солвер на Rust (CFR+)", all_actions=row.alternatives)
    a.action_values = [
        dict(kind=k, total=t, frequency=f, ev=ev, unit="BB") for k, t, f, ev in row.alternatives
    ]
    report = dict(analysis=session.pack_analysis(a), actions=list(row.alternatives))
    assert analysis_for_display(report, row.state).has_frequencies
    for extra in [dict(frequency=True), dict(unit="приз."), dict(source="MCCFR+"), dict(origin="другой")]:
        saved = {
            **report["analysis"],
            "action_values": [{**a.action_values[0], **extra}, *a.action_values[1:]],
        }
        altered = {**report, "analysis": saved}
        before = json.dumps(altered)
        assert journal_metadata(altered, altered["actions"])["frequency_scope"] == "unknown"
        display = analysis_for_display(altered, row.state)
        assert not display.mix and not display.has_frequencies
        assert [x[3] for x in display.all_actions] == [0, 1, 0.5]
        assert json.dumps(altered) == before


@pytest.mark.parametrize("bad", ["{", "[]", '{"actions":[null],"ev_review":"legacy"}'])
def test_unreadable_report_is_unrated_and_read_only(tmp_path, monkeypatch, bad):
    live = session_ui.LiveSession(path=tmp_path / "game.db")
    db = live.store
    try:
        live.gid = db.new_game(2)
        hand = db.hands(live.gid)[0]["id"]
        t = session.fresh(2)
        t["cards"] = ["As", "Kd"]
        session.action(t, 0, "blind", 0.5)
        session.action(t, 1, "blind", 1)
        frame = db.save(hand, t, "BB")
        with db.db:
            db.db.execute("UPDATE frames SET report=? WHERE id=?", (bad, frame))
        session.action(t, 0, "call")
        db.save(hand, t, "колл")
        before = list(db.db.iterdump())
        (r,) = journal(db, live.gid)
        assert r.measured is None
        results = []

        def modal(dlg):
            results.append(dlg.findChild(QTextBrowser).toPlainText())
            return 0

        monkeypatch.setattr(QDialog, "exec", modal)
        live.summary()
        assert "Покрытие EV: 0/1" in results[0] and "пропуск" in results[0]
        assert before == list(db.db.iterdump())
    finally:
        live.close()
        db.db.close()


def test_ordering_changes_with_metric_and_preview_matches_selected_action():
    rows = demo_rows()[:4]
    rows = [replace(r, kind="call", total=16.5, measured=0.4) for r in rows[:3]] + [
        replace(rows[3], measured=0.8)
    ]
    assert leaks(rows)[0].actions[0][0] == "call"
    assert leaks(rows, average=True)[0].actions[0][0] == "fold"
    m = strategy_ui.LossMap()
    m.changed.connect(lambda: m.render(rows, False, False))
    m.render(rows, False, False)
    col = m.streets.index("flop")
    m.pick_cell(0, col)
    assert "✓" in m.table.item(0, col).text()
    m.pick_choice()
    assert m.summary.text().startswith("Колл")
    m.choices.setCurrentIndex(1)
    assert m.summary.text().startswith("Фолд")
    m.pick_choice()
    assert m.render(rows, False, False) == rows[-1:] and m.comparison_rows == rows
    assert m.open.isHidden()
    m.close()


def test_examples_open_selected_hand_and_empty_family_has_no_link(monkeypatch):
    rows = [replace(r, kind="call", total=16.5, frequency_scope="exact") for r in demo_rows()[:3]]
    opened = []
    monkeypatch.setattr(strategy_ui, "show_compare", lambda parent, r: opened.append(r.key))
    d = strategy_ui.StrategyDialog(None, rows)
    d.show()
    app.processEvents()
    assert d.bars[0].x() == d.bars[1].x() and d.bars[0].width() == d.bars[1].width()
    d.examples.setCurrentRow(2)
    d.open_example.click()
    assert opened == [rows[2].key]
    d.pick(d.families.index("fold"))
    assert not d.open_example.isEnabled()
    assert not d.example_rows
    d.close()


def test_click_distinct_raise_sizes_and_no_frequency_fallback():
    prices = (
        ("fold", 5.5, 0.1, 0.0),
        ("call", 16.5, 0.2, 1.0),
        ("raise", 30, 0.3, 0.5),
        ("raise", 40, 0.4, 0.8),
    )
    r = replace(demo_rows()[0], alternatives=prices, frequency_scope="exact", kind="call", total=16.5)
    w = strategy_ui.CompareActions(r, Attempt(r, "raise", 30, 0.5))
    w.resize(760, 500)
    w.show()
    app.processEvents()
    assert w.table.currentRow() == 2 and not w.table.isColumnHidden(5)
    assert any("Чаще всего — Рейз до 40 BB" in x.text() for x in w.findChildren(QLabel))
    QTest.mouseClick(w.bar, Qt.MouseButton.LeftButton, pos=QPoint(int(w.bar.width() * 0.8), 12))
    assert w.table.currentRow() == 3 and "до 40 BB" in w.detail.text()
    w.close()
    w = strategy_ui.CompareActions(replace(r, frequency_scope="unknown"))
    assert w.bar.isHidden() and w.table.isColumnHidden(5) and w.table.currentRow() == 1
    w.close()


def test_same_hand_does_not_count_twice_or_pool_prizes():
    from poker_coach.training_review import select, summary

    r = replace(demo_rows()[0], measured=0.5)
    assert not select([r, replace(r, step=r.step + 1)], repeated=True)
    assert summary([r, r])["loss"] == {"BB": 0.5}
    prize = replace(r, unit="призовые")
    assert summary([prize, replace(prize, hand_id="other")]) == dict(rated=2, total=2, loss={})


def test_legacy_saved_exercise_does_not_keep_nearby_price(tmp_path):
    from PySide6.QtCore import QSettings
    from poker_coach.training_ui import Later

    q = Later(QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
    r = replace(demo_rows()[0], kind="raise", total=30.000001, measured=0.5)
    raw = json.dumps([r.packed()])
    q.s.setValue("v1", raw)
    assert q.items()[0].measured is None
    assert q.s.value("v1") == raw
