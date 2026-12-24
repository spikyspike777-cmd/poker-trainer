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


def test_any_seat_and_ambiguous_pairs():
    def hit(card, x, y, height=80):
        return vision.CardHit(card, .95, (x, y, 15, 20), x, height, (x,y,55,height))
    board = [hit(c, 300+i*65, 230) for i,c in enumerate(["Qs","8d","9c"])]
    for x,y in [(30,230), (600,230), (320,20), (330,450)]:
        hand = [hit("Th",x,y), hit("Js",x+50,y)]
        assert vision.assign(board+hand)[:2] == (["Th","Js"], ["Qs","8d","9c"])
    pairs = []
    *_, notes = vision.assign(board+hand+[hit("Kh",40,50),hit("Ac",100,50)], pairs)
    assert len(pairs) == 2 and notes


def test_stack_and_controls():
    img = vb.QImage(800,600,vb.QImage.Format.Format_RGB888)
    img.fill(vb.QColor("#145634"))
    p = vb.QPainter(img)
    f = vb.QFont("DejaVu Sans")
    f.setPixelSize(18)
    p.setFont(f)
    p.setPen(vb.QColor("#ffffff"))
    for x,y,t in [(50,180,"1550 BB"),(370,300,"Pot 250"),(500,540,"Call 50")]:
        p.drawText(x,y,t)
    p.end()
    a = vision.qimage_to_array(img)
    hits = [vision.CardHit(c,1,(x,30,20,20),0,100,(x,30,70,100)) for c,x in [('Th',25),('As',100)]]
    assert vision.read_stack(a,hits,['Th','As']) == 1550
    assert vision.read_controls(a,hits,[]) == (50,250)


def test_no_stack_from_mixed_alphabet_pot(monkeypatch):
    import numpy as np
    hits = [vision.CardHit(card, .95, (x, 60, 16, 20), 0, 50, (x, 60, 35, 50))
            for card, x in zip(["As", "Kh"], (50, 90))]
    monkeypatch.setattr(vision, "_numbers", lambda *args: [(80, .96, 85, 55, "рot.80")])
    assert vision.read_stack(np.zeros((200, 200, 3)), hits, ["As", "Kh"]) is None


def test_suit_network_cannot_override_clear_template(monkeypatch):
    import numpy as np
    monkeypatch.setattr(vision, "_best", lambda *args, **kw: ("c", .92, .13))
    monkeypatch.setattr(vision.table_net, "classify", lambda gray: ("s", .99))
    assert vision.classify_suit(np.zeros((20, 20)), np.array([10, 10, 10]))[0] == "c"
