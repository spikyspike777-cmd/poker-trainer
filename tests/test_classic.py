"""Regression tests that don't distribute third-party screenshots."""

import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QComboBox

from poker_coach import classic, table_net, table_reader, table_text, ui, vision

app = QApplication.instance() or QApplication([])


def hit(card, x, y, height):
    return vision.CardHit(card, 0.98, (x, y, 20, 20), 0, height, (x, y, 73, height))


def test_observer_requires_selection_even_for_single_pair(monkeypatch):
    hits = [hit("Ad", 571, 72, 57), hit("Qs", 649, 72, 57)]
    hits.extend(hit(c, 453 + i * 81, 349, 103) for i, c in enumerate(["2h", "8h", "3c"]))
    seats = [table_reader.Seat(651, 168, 2.4, position="CO"), table_reader.Seat(173, 553, 1.1, position="BB")]
    monkeypatch.setattr(table_reader, "analyze_table", lambda rgb: None)
    monkeypatch.setattr(classic, "analyze", lambda rgb: ([], seats, hits, 0.35, None))
    img = QImage(1303, 931, QImage.Format.Format_RGB888)
    img.fill(0)
    r = vision.read(vision.qimage_to_array(img), ocr=False)
    assert r.observer and not r.hero and r.stack is None
    assert r.pairs == [["Ad", "Qs"]] and r.board == ["2h", "8h", "3c"]
    dialog = ui.ScreenshotDialog(img, r)
    combo = next(c for c in dialog.findChildren(QComboBox) if "Выберите руку" in c.itemText(0))
    combo.setCurrentIndex(1)
    assert r.hero == ["Ad", "Qs"] and r.stack == 2.4 and r.hero_pos == "CO"
    combo.setCurrentIndex(0)
    assert not r.hero and not r.stack


def test_limit_not_confused_with_no_limit():
    for name, limit in [("Limit", True), ("No Limit", False), ("Pot Limit", False), ("No-Limit", False)]:
        r = vision.Reading()
        table_text.apply_text(r, [([[11, 11]] * 4, f"Table $0.02/$0.04 - {name} Hold'em", 0.98)], (931, 1303))
        assert r.fixed_limit == limit
        assert r.blind == 0.04


def test_packaged_models():
    assert set(table_net.weights("classic_cards")["deck"]) == {
        r + s for r in vision.RANKS for s in vision.SUITS
    }
    assert set(table_net.weights("classic_pot")["labels"]) == set("0123456789")
    assert table_net.weights("classic_detector")["w5"].shape[0] == 5 * len(table_net.CLASSES)
    assert classic.amount(np.zeros((40, 160, 3), np.uint8)) is None
    assert classic.analyze(np.zeros((480, 640, 3), np.uint8)) is None


def test_reject_foreign_layout():
    pot = table_net.Box("pot", 652, 317, 135, 28, 0.99)
    players = [table_net.Box("seat", x, y, 251, 75, 0.99) for x, y in ((1136, 274), (173, 553), (651, 168))]
    assert classic.layout_scale(players, pot) == 1
    assert classic.layout_scale(players, pot._replace(x=450)) is None
    assert classic.layout_scale([players[0], players[0], players[1]], pot) is None


def test_source_table_split():
    from pathlib import Path

    from tools.prepare_classic import split

    def group(name):
        return split(Path(f"Screenshot.20170319144644.708000.{name}.Table.jpg"))

    assert group("Arlon") == "train"
    assert group("Mrkos III") == "test"
    assert group("Gersuind") == group("Nihal II") == "validation"
