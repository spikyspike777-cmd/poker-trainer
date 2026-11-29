import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import vision_bench as vb  # noqa: E402
from poker_coach import vision  # noqa: E402
from poker_coach.engine import Game  # noqa: E402


def test_synthetic_tables():
    """Синтетические столы со шрифтами, которых нет среди шаблонов."""
    rng = random.Random(42)
    ok = cards = cards_ok = pot_n = pot_wrong = 0
    for _ in range(24):
        img, hero, board, pot, _style = vb.make_table(rng, vb.UNSEEN_FONTS)
        r = vision.read(vision.qimage_to_array(img))
        ok += sorted(r.hero) == sorted(hero) and r.board == board
        truth = set(hero) | set(board)
        cards += len(truth)
        cards_ok += len(truth & (set(r.hero) | set(r.board)))
        if board:
            pot_n += 1
            pot_wrong += r.pot is not None and abs(r.pot - pot) > 1e-6
    assert ok >= 16, ok                   # на 300 столах — около 86% полностью верно
    assert cards_ok >= 0.85 * cards
    assert pot_wrong <= 2                 # банк лучше не заполнить, чем заполнить неверно


def test_own_table_render():
    """Скриншот нашего собственного стола читается полностью."""
    from poker_coach.ui_widgets import TableView
    g = Game(n_players=6, rng=random.Random(3))
    for _ in range(40):                   # раздача, дошедшая до флопа
        g.new_hand()
        while not g.finished and len(g.board) < 3:
            opts = g.options()
            g.hero_act(next((o for o in opts if o.kind in ("call", "check")), opts[0]))
        if len(g.board) >= 3 and not g.finished:
            break
    view = TableView()
    view.resize(900, 560)
    view.set_game(g, False)
    r = vision.read(vision.qimage_to_array(view.grab().toImage()))
    assert sorted(r.hero) == sorted(g.players[0].cards)
    assert r.board == g.board
    assert r.pot == pytest.approx(g.pot)


def test_empty_picture():
    img = vb.QImage(400, 300, vb.QImage.Format.Format_RGB888)
    img.fill(vb.QColor("#1E6B45"))
    r = vision.read(vision.qimage_to_array(img))
    assert not r.hero and not r.board and r.notes
