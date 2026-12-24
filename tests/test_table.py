import io
import json

import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from poker_coach import table_net, table_text, ui, vision, vision_remote
from poker_coach.table_reader import Seat, number, set_positions

app = QApplication.instance() or QApplication([])


@pytest.mark.parametrize(
    "text,expected",
    [
        ("$0.03", 0.03),
        ("1,561", 1561),
        ("1 234,50 ББ", 1234.5),
        ("1,250.50", 1250.5),
        ("$1.23.4", None),
        ("Call Any", None),
    ],
)
def test_numbers(text, expected):
    assert number(text) == expected


def test_positions_and_text():
    seats = [Seat(500, 100, 100, dealer=True), Seat(900, 400, 200), Seat(500, 700, 400), Seat(100, 400, 500)]
    set_positions(seats)
    assert [s.position for s in seats] == ["BTN", "SB", "BB", "CO"]
    r = vision.Reading(seats=seats, boxes=[table_net.Box("seat", 500, 100, 290, 96, 1)])

    def item(x, y, text):
        return ([[x, y]] * 4, text, 0.98)

    rows = [
        item(150, 10, "$0.01/S0.02"),
        item(500, 350, "Pot: $0.13"),
        item(500, 723, "$0.98"),
        item(800, 765, "Call"),
        item(800, 798, "$0.03"),
    ]
    table_text.apply_text(r, rows, (850, 1000))
    assert (r.blind, r.pot, r.to_call, seats[2].stack) == (0.02, 0.13, 0.03, 0.98)
    r = vision.Reading()
    table_text.apply_text(r, rows + [item(550, 815, "Call Any")], (850, 1000))
    assert r.to_call is None and not r.actions
    table_text.apply_text(r, [item(500, 350, "Pot 12,5 BB")], (850, 1000))
    assert r.pot == 12.5 and r.blind == 1


@pytest.mark.parametrize(
    "data",
    [
        {"hero": ["As", "as"]},
        {"board": ["2c"]},
        {"pot": 3, "to_call": 4},
        {"hero": ["10s", "Ac"], "board": ["Ts", "3h", "4d"]},
        {"stack": -1},
        {"blind": 0},
        {"hero_pos": "BB", "villain_pos": "BB"},
        {"stack": "abc"},
        {"pot": float("nan")},
    ],
)
def test_invalid_vision_fields(data):
    with pytest.raises(ValueError):
        vision_remote.Estimate(**data)


def test_opt_in_and_mock_response(monkeypatch):
    monkeypatch.setenv("POKER_VISION_URL", "http://example.org/v1/chat/completions")
    monkeypatch.setenv("POKER_VISION_MODEL", "test")
    with pytest.raises(ValueError):
        vision_remote.endpoint()
    monkeypatch.setenv("POKER_VISION_URL", "http://localhost:9000/v1/chat/completions")

    class Mock:
        def open(self, req, timeout):
            assert b"data:image/png;base64" in req.data
            return io.BytesIO(
                json.dumps({"choices": [{"message": {"content": '{"hero":["10D","As"]}'}}]}).encode()
            )

    monkeypatch.setattr(vision_remote, "build_opener", lambda *a: Mock())
    assert vision_remote.inspect_png(b"sample").hero == ["Td", "As"]


def test_image_worker_and_transfer(monkeypatch):
    form = ui.TrainerTab()
    reading = vision.Reading(
        hero=["As", "Th"],
        stack=0.98,
        pot=0.13,
        to_call=0.03,
        blind=0.02,
        seats=[Seat(120, 85, 0.98, 0.02, True, False, "BB", True)],
        actions={"call": 0.03},
        hero_pos="BB",
        villain_pos="SB",
    )
    monkeypatch.setattr(vision, "read", lambda a: reading)
    img = QImage(250, 160, QImage.Format.Format_RGB888)
    img.fill(0)
    assert ui.image_task(form, "Test", lambda: 7) == 7
    form.load_screenshot(img, ask=False)
    assert form.blind.value() == 0.02
    assert (form.hero_pos.currentText(), form.vil_pos.currentText()) == ("BB", "SB")
    assert form.state().pot == pytest.approx(6.5)
    assert form.state().stack == pytest.approx(49)
    assert "Call" in form.last_dialog.details.text()
    assert table_net.weights("table_yolo") and table_net.weights("table_glyphs")


def test_seat_selection_uses_contributions():
    from poker_coach.table_reader import select_hand

    seats = [
        Seat(100, 160, 98, 2, True, False, "BB"),
        Seat(500, 300, 95, 5, True, False, "SB"),
        Seat(340, 50, 100, None, True, True, "BTN"),
    ]
    hits = [
        vision.CardHit(c, 1, (x, 65, 16, 20), i, 50, (x, 65, 60, 50))
        for i, (x, c) in enumerate([(40, "As"), (100, "5d")])
    ]
    r = vision.Reading(cards=hits, seats=seats, to_call=3)
    select_hand(r, ["As", "5d"])
    assert (r.hero_pos, r.villain_pos, r.stack) == ("BB", "SB", 98)
    seats[2].bet = 5
    select_hand(r, ["As", "5d"])
    assert r.villain_pos == ""


def test_split_amount_and_abbreviations():
    def item(x, y, text):
        return ([[x, y]] * 4, text, .98)

    r = vision.Reading(seats=[Seat(500, 700)])
    rows = [item(850, 410, "Общий банк:"), item(985, 410, "12,5 ББ"),
            item(500, 723, "1.25K"), item(1100, 900, "Колл 2,5 ББ")]
    table_text.apply_text(r, rows, (1080, 1920))
    assert (r.blind, r.pot, r.to_call, r.seats[0].stack) == (1, 12.5, 2.5, 1250)
    assert number("1.2M") == 1200000
    assert number("12KK") is None


def test_unknown_layout_uses_separate_nickname_and_stack_rows():
    def item(x, y, text):
        return ([[x, y]] * 4, text, .98)

    hand = ["As", "Kd"]
    hits = [vision.CardHit(card, .95, (x, 240, 16, 20), 0, 70, (x, 240, 52, 70))
            for card, x in zip(hand, (70, 125))]
    r = vision.Reading(hero=hand, pairs=[hand], cards=hits)
    rows = [item(110, 340, "River42"), item(110, 360, "81 BB"),
            item(890, 340, "Lime"), item(890, 360, "52,5 BB"),
            item(800, 700, "Call"), item(800, 720, "4 BB")]
    table_text.apply_text(r, rows, (800, 1000))
    vision.table_reader.select_hand(r, hand)
    assert [(s.nickname, s.stack, s.hero) for s in r.seats] == [
        ("River42", 81, True), ("Lime", 52.5, False)]
    assert r.stack == 81 and r.notes
    # A single plausible label is not sufficient to rebuild the table.
    ambiguous = vision.Reading(hero=hand, pairs=[hand], cards=hits)
    table_text.apply_text(ambiguous, rows[:2], (800, 1000))
    assert ambiguous.seats == []
