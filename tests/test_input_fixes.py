"""Regression cases for importing/changing a session without silently changing chips or players."""

import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QMessageBox

from poker_coach import session, session_ui, table_text, vision
from poker_coach.table_reader import Seat


def reading():
    return vision.Reading(
        unit="BB",
        blind=1,
        raw_blind=100,
        pot=10,
        pot_includes_bets=True,
        to_call=0,
        hero=["As", "Kd"],
        board=["2c", "5h", "Jd"],
        seats=[
            Seat(50, 90, 40, 0, True, True, "BTN", True, "Hero"),
            Seat(10, 12, 50, 0, True, False, "SB", False, "Alice"),
            Seat(90, 12, 75, 0, True, False, "BB", False, "Bob"),
        ],
    )


def test_change_level_keeps_other_players_chip_counts_and_prizes():
    t = session.fresh(3)
    t.update(
        tournament=True,
        blind=100,
        payouts=[90, 10],
        other_stacks=[120, 27],
        assumed_stack=30,
        assumed_count=7,
        ante=1,
    )
    t["seats"][1].update(bounty=5)
    new = session.fresh(3, t)
    session.change_level(new, 200)
    assert new["other_stacks"] == [60, 13.5]
    assert new["assumed_stack"] == 15 and new["assumed_count"] == 7
    assert (
        new["payouts"] == [90, 10]
        and new["seats"][1]["bounty"] == 5
        and new["ante"] == 1
    )
    assert t["other_stacks"] == [120, 27]


def test_import_ante_in_bb_does_not_convert_it_a_second_time():
    r = reading()
    r.tournament, r.ante = True, 1
    t, _, _ = session.merge(session.fresh(3), r, 100)
    assert t["blind"] == 100 and t["ante"] == 1
    assert session.state(t).contest.ante == 1


def test_new_hand_from_screenshot_stays_in_the_selected_session(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    tab = session_ui.LiveSession(tmp_path / "multiple.sqlite")
    first = tab.gid
    current, _, _ = session.merge(session.fresh(3), reading(), 100)
    assert tab.save(current, "Раздача")
    second = tab.store.new_game(3)
    tab.refresh()
    assert tab.gid == second
    untouched = tab.fid
    tab.games.setCurrentIndex(tab.games.findData(first))
    incoming = reading()
    incoming.hero = ["Ah", "Ks"]
    incoming.board = []
    incoming.pot = 1.5
    incoming.tournament = True
    incoming.ante = 1
    monkeypatch.setattr(session_ui, "image_task", lambda *args: incoming)
    monkeypatch.setattr(session_ui, "accept", lambda *args: True)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes
    )
    try:
        tab.load(image=QImage(80, 80, QImage.Format.Format_RGB888))
        assert tab.gid == first
        assert tab.t["cards"] == incoming.hero and tab.t["blind"] == 100
        assert tab.t["ante"] == 1 and len(tab.store.hands(first)) == 2
        assert tab.store.frames(tab.store.hands(second)[0]["id"])[-1]["id"] == untouched
    finally:
        tab.close()
        app.processEvents()


def test_no_seats_assign_stack_to_corrected_hero_not_previous_seat():
    r = reading()
    r.seats, r.hero_pos, r.villain_pos, r.stack = [], "BB", "BTN", 16
    t, _, _ = session.merge(session.fresh(3), r, 100)
    assert t["hero"] == 2 and t["villain"] == 0
    assert [s["stack"] for s in t["seats"]] == [100, 100, 16]
    assert t["known_stacks"] == [2]


def test_unknown_dealer_and_fold_do_not_disappear_when_next_photo_changes():
    r = reading()
    for s in r.seats:
        s.position = ""
        s.dealer = False
    t, _, _ = session.merge(session.fresh(3), r, 100)
    assert "dealer" in t["ocr_unresolved"]
    r.seats[2].active = False
    t, _, _ = session.merge(t, r, 100)
    assert {"dealer", "2.active"} <= set(t["ocr_unresolved"])
    r.pot = 11
    t, _, _ = session.merge(t, r, 100)
    assert {"dealer", "2.active"} <= set(t["ocr_unresolved"])
    with pytest.raises(ValueError, match="Неполный снимок.*дилер.*месте 3"):
        session.state(t)
    # Reappearance of the card backs retracts an unconfirmed fold.
    t, _, _ = session.merge(t, reading(), 100)
    assert t["seats"][2]["active"] and not t["ocr_unresolved"]


def test_observed_price_must_match_complete_bets_except_for_capped_calls():
    r = reading()
    r.seats[1].bet = 5
    r.to_call = 1
    t, _, _ = session.merge(session.fresh(3), r, 100)
    with pytest.raises(ValueError, match="Неполный снимок"):
        session.state(t)
    r.seats[0].stack = 1
    t, _, _ = session.merge(session.fresh(3), r, 100)
    assert session.state(t).to_call == 1


def test_missing_call_recovers_from_conserved_chips():
    r = reading()
    t, _, _ = session.merge(session.fresh(3), r, 100)
    r.seats[1].stack = 47
    r.seats[1].bet = None
    r.pot, r.to_call = 13, None
    update, _, proposal = session.merge(t, r, 100)
    assert proposal and update["seats"][1]["bet"] == 3
    assert session.state(update).to_call == 3
    assert not update["events"]


def test_screenshot_fold_does_not_become_a_confirmation_by_repetition():
    r = reading()
    t, _, _ = session.merge(session.fresh(3), r, 100)
    r.seats[2].active = False
    t, _, _ = session.merge(t, r, 100)
    r.pot += 1
    update, _, _ = session.merge(t, r, 100)
    assert "2.active" in update["ocr_unresolved"]


def test_bb_ante_exhausting_stack_preserves_nominal_bring_in():
    t = session.fresh(3)
    t.update(tournament=True, ante=1, cards=["As", "Kd"])
    t["seats"][2]["stack"] = 0.3
    session.post_blinds(t)
    assert t["seats"][2]["stack"] == 0
    assert t["pot"] == 0.8
    assert session.state(t).to_call == 1


def test_replayed_sizing_keeps_captions_and_later_player_identity_in_sync(tmp_path):
    db = session.Journal(tmp_path / "edit.sqlite")
    t = session.fresh(2)
    t.update(cards=["As", "Ks"], board=["2c", "4c", "7s"], pot=10)
    db.save(1, t, "Ручной стол")
    session.action(t, 1, "bet", 3)
    edit = db.save(1, t, "Игрок 2 · Бет 3")
    session.action(t, 0, "call")
    db.save(1, t, "Я · Колл 3")
    t["seats"][1].update(name="Alice", player_id="account-7")
    last = db.save(1, t, "Место · Alice")
    db.correct_event(1, edit, 4)
    assert db.get(last)["seats"][1]["player_id"] == "account-7"
    assert [r["caption"] for r in db.frames(1)[-3:]] == [
        "Игрок 2 · Бет 4",
        "Я · Колл 4",
        "Место · Alice",
    ]
    db.rollback_revision(1)
    assert db.get(last) == t
    assert [r["caption"] for r in db.frames(1)[-3:]] == [
        "Игрок 2 · Бет 3",
        "Я · Колл 3",
        "Место · Alice",
    ]


def test_editing_account_id_does_not_replace_other_players_hud(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QLineEdit, QPlainTextEdit

    app = QApplication.instance() or QApplication([])
    tab = session_ui.LiveSession(tmp_path / "profiles.sqlite")
    t = session.fresh(2)
    t["seats"][1].update(name="Alice", player_id="account-a")
    tab.save(t, "Данные")
    for identity, note in (("account-a", "one"), ("account-b", "two")):
        tab.store.set_profile(
            "Alice", {"notes": note}, player_id=identity, at_frame=tab.fid
        )

    def switch_id(d, *_):
        account = next(w for w in d.findChildren(QLineEdit) if w.text() == "account-a")
        account.setText("account-b")
        account.editingFinished.emit()
        assert d.findChild(QPlainTextEdit).toPlainText() == "two"
        return True

    monkeypatch.setattr(session_ui, "accept", switch_id)
    try:
        tab.seat(1)
        assert tab.store.profile("Alice", player_id="account-b")["notes"] == "two"
        assert tab.store.profile("Alice", player_id="account-a")["notes"] == "one"
    finally:
        tab.close()
        app.processEvents()


def test_ocr_preserves_chip_level_and_cyrillic_bb_ante():
    rows = [
        ([[200, 30]] * 4, "Турнир 100/200 Анте ББ 1 ББ", 0.99),
        ([[800, 450]] * 4, "Общий банк 12 ББ", 0.99),
        ([[1000, 900]] * 4, "Колл 2,5 ББ", 0.99),
    ]
    r = vision.Reading()
    table_text.apply_text(r, rows, (1080, 1920))
    assert (r.raw_blind, r.blind, r.unit, r.pot, r.to_call, r.ante) == (
        200,
        1,
        "BB",
        12,
        2.5,
        1,
    )


def test_selecting_a_hand_recalculates_positions_when_hero_plate_was_missing():
    from poker_coach.table_reader import select_hand, set_positions

    r = reading()
    p = r.seats[1]
    p.active = p.hero = False
    p.position, p.stack = "", None
    r.seats[0].hero = False
    set_positions(r.seats)
    r.cards = [
        vision.CardHit(c, 1, (x, 0, 2, 4), j, 6, (x, 0, 6, 6))
        for j, (c, x) in enumerate(zip(r.hero, (5, 11)))
    ]
    select_hand(r, r.hero)
    assert r.hero_pos == "SB" and p.hero
    assert [s.position for s in r.seats] == ["BTN", "SB", "BB"]


def test_all_in_player_can_set_price_without_being_an_actor():
    r = reading()
    r.to_call, r.pot = 5, 15
    r.seats[1].stack, r.seats[1].bet = 0, 5
    t, _, _ = session.merge(session.fresh(3), r, 100)
    r.pot = 20
    r.seats[2].stack, r.seats[2].bet = 70, 5
    u, _, proposal = session.merge(t, r, 100)
    assert proposal and (proposal["i"], proposal["kind"], proposal["paid"]) == (
        2,
        "call",
        5,
    )
    assert not u["events"]


def test_new_hand_detection_compares_like_for_like_pots():
    from poker_coach.session_gap import new_hand_signals

    r = reading()
    r.to_call, r.pot = 5, 15
    r.seats[1].bet = 5
    t, _, _ = session.merge(session.fresh(3), r, 100)
    r.board = []
    r.pot, r.pot_includes_bets = 10, False
    assert len(new_hand_signals(t, r)) == 1


def test_native_ruble_call_and_blind_with_locale_separators():
    r = vision.Reading()
    rows = [
        ([[200, 30]] * 4, "₽100/₽200", 0.99),
        ([[800, 450]] * 4, "Общий банк 2 000,00 ₽", 0.99),
        ([[1000, 900]] * 4, "Колл 1 250,50 ₽", 0.99),
    ]
    table_text.apply_text(r, rows, (1080, 1920))
    assert (r.raw_blind, r.unit, r.pot, r.to_call) == (200, "RUB", 2000, 1250.5)
