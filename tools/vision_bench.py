"""Проверка распознавания скриншотов на синтетических столах.

Столы рисуются с разными шрифтами (в том числе теми, которых нет среди шаблонов распознавателя),
двух- и четырёхцветной колодой, «10» или «T», наложенными картами героя, разным сукном и размером,
подписью банка в разных форматах, табличками соперников и JPEG-сжатием.

    python tools/vision_bench.py --n 300
    python tools/vision_bench.py --n 20 --save out_dir      # сохранить картинки для просмотра
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPen, QRadialGradient  # noqa: E402

app = QGuiApplication.instance() or QGuiApplication(sys.argv)

from poker_coach import vision  # noqa: E402
from poker_coach.ui_widgets import _SUITS  # noqa: E402

SEEN_FONTS = ["DejaVu Sans", "FreeSans", "Inter"]                 # есть среди шаблонов
UNSEEN_FONTS = ["Carlito", "Caladea", "Bitstream Charter"]         # нет среди шаблонов
SYM = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
TWO = {"s": "#111111", "c": "#111111", "h": "#D0021B", "d": "#D0021B"}
FOUR = {"s": "#111111", "h": "#D0021B", "d": "#1565C0", "c": "#2E7D32"}


def draw_suit(p: QPainter, suit: str, r: QRectF, col: QColor, vector: bool, family: str) -> None:
    if vector:
        p.save()
        p.translate(r.topLeft())
        p.scale(r.width(), r.height())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(col)
        p.drawPath(_SUITS[suit])
        p.restore()
    else:
        f = QFont(family)
        f.setPixelSize(max(6, int(r.height() * 1.15)))
        p.setFont(f)
        p.setPen(col)
        p.drawText(r.adjusted(-r.width(), -r.height() * 0.4, r.width(), r.height() * 0.4),
                   Qt.AlignmentFlag.AlignCenter, SYM[suit])


def draw_card(p: QPainter, r: QRectF, card: str, style: dict) -> None:
    rank, suit = card[0], card[1]
    col = QColor(style["colors"][suit])
    rad = r.width() * 0.1
    p.setPen(QPen(QColor(0, 0, 0, 90), 1))
    p.setBrush(QColor(style["face"]))
    p.drawRoundedRect(r, rad, rad)
    h = r.height()
    f = QFont(style["font"])
    f.setPixelSize(max(7, int(h * style["rank_size"])))
    f.setBold(style["bold"])
    p.setFont(f)
    p.setPen(col)
    text = "10" if rank == "T" and style["ten"] else rank
    tr = QRectF(r.left() + r.width() * 0.07, r.top() + h * 0.03, r.width() * 0.9, h * style["rank_size"] * 1.25)
    p.drawText(tr, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, text)
    s = h * style["suit_size"]
    if style["layout"] == "below":
        sr = QRectF(r.left() + r.width() * 0.08, r.top() + h * (style["rank_size"] * 1.18 + 0.03), s * 0.9, s)
    else:                                              # масть справа от ранга
        fm = p.fontMetrics()
        sr = QRectF(r.left() + r.width() * 0.09 + fm.horizontalAdvance(text) + h * 0.03, r.top() + h * 0.07, s * 0.9, s)
    draw_suit(p, suit, sr, col, style["vector"], style["font"])
    if style["big_suit"]:
        b = h * 0.38
        draw_suit(p, suit, QRectF(r.center().x() - b * 0.45 + r.width() * 0.08, r.bottom() - b - h * 0.08, b * 0.9, b),
                  col, style["vector"], style["font"])


def draw_back(p: QPainter, r: QRectF) -> None:
    p.setPen(QPen(QColor(0, 0, 0, 120), 1))
    p.setBrush(QColor("#8B1E2D"))
    p.drawRoundedRect(r, r.width() * 0.1, r.width() * 0.1)


def make_table(rng: random.Random, fonts: list[str]):
    W, Hh = rng.choice([(1280, 800), (1024, 720), (1600, 1000), (800, 560)])
    img = QImage(W, Hh, QImage.Format.Format_RGB888)
    img.fill(QColor(rng.choice(["#101418", "#1B1F24", "#2A2D34", "#0E2233"])))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    felt = QRectF(W * 0.1, Hh * 0.15, W * 0.8, Hh * 0.62)
    g = QRadialGradient(felt.center(), felt.width() * 0.6)
    base = QColor(rng.choice(["#1E6B45", "#235E8C", "#6B1E2A", "#3A3F47", "#2B7A55"]))
    g.setColorAt(0, base.lighter(115))
    g.setColorAt(1, base.darker(130))
    p.setPen(QPen(QColor("#4A3B2A"), max(4, W // 120)))
    p.setBrush(g)
    p.drawRoundedRect(felt, felt.height() / 2, felt.height() / 2)
    deck = [r + s for r in vision.RANKS for s in "shdc"]
    rng.shuffle(deck)
    n_board = rng.choice([0, 3, 3, 4, 5])
    board, hero = deck[:n_board], deck[5:7]
    style = dict(font=rng.choice(fonts), bold=rng.random() < 0.6, ten=rng.random() < 0.6,
                 colors=rng.choice([TWO, FOUR]), face=rng.choice(["#FFFFFF", "#FAFAFA", "#F4F4F0"]),
                 rank_size=rng.uniform(0.26, 0.36), suit_size=rng.uniform(0.16, 0.24), vector=rng.random() < 0.5,
                 layout="below" if rng.random() < 0.8 else "right", big_suit=rng.random() < 0.7)
    ch = Hh * rng.uniform(0.075, 0.15)
    cw = ch * rng.uniform(0.68, 0.74)
    gap = cw * rng.uniform(0.08, 0.25)
    cx, cy = felt.center().x(), felt.center().y()
    total = n_board * cw + max(0, n_board - 1) * gap
    for i, c in enumerate(board):
        draw_card(p, QRectF(cx - total / 2 + i * (cw + gap), cy - ch / 2, cw, ch), c, style)
    # банк
    pot = rng.choice([round(rng.uniform(1.5, 300), 1), float(rng.randint(2, 900))])
    pot_text = rng.choice(["Pot: {}", "Банк {} bb", "Total pot {}", "{}", "Pot {} BB"]).format(f"{pot:g}")
    pf = QFont(rng.choice(fonts))
    pf.setPixelSize(max(9, int(ch * rng.uniform(0.17, 0.28))))
    pf.setBold(rng.random() < 0.5)
    p.setFont(pf)
    p.setPen(QColor(rng.choice(["#FFFFFF", "#F5F5DC", "#FFE08A"])))
    above = rng.random() < 0.6
    py = cy - ch / 2 - ch * 0.45 if above else cy + ch / 2 + ch * 0.12
    p.drawText(QRectF(cx - 300, py, 600, ch * 0.35), Qt.AlignmentFlag.AlignCenter, pot_text)
    # соперники
    seats = [(0.5, 0.08), (0.12, 0.3), (0.88, 0.3), (0.12, 0.68), (0.88, 0.68)]
    for sx, sy in rng.sample(seats, rng.randint(2, 5)):
        box = QRectF(W * sx - 70, Hh * sy, 140, 46)
        p.setPen(QPen(QColor("#555"), 1))
        p.setBrush(QColor(rng.choice(["#22262B", "#30343A", "#1A1A1A"])))
        p.drawRoundedRect(box, 10, 10)
        p.setPen(QColor("#EEE"))
        f = QFont(rng.choice(fonts))
        f.setPixelSize(13)
        p.setFont(f)
        p.drawText(box.adjusted(8, 4, -8, -24), Qt.AlignmentFlag.AlignLeft, f"Player{rng.randint(1, 99)}")
        p.drawText(box.adjusted(8, 24, -8, -4), Qt.AlignmentFlag.AlignLeft, f"{rng.uniform(20, 250):.1f}")
        if rng.random() < 0.6:
            for k in range(2):
                draw_back(p, QRectF(box.center().x() - 24 + k * 16, box.top() - 34, 26, 36))
    # рука героя: снизу, карты могут перекрываться
    hx, hy = cx, felt.bottom() - ch * 0.75
    off = cw * rng.uniform(0.45, 1.1)
    for k, c in enumerate(hero):
        draw_card(p, QRectF(hx - (off + cw) / 2 + k * off, hy - ch / 2, cw, ch), c, style)
    p.end()
    # JPEG-сжатие
    if rng.random() < 0.7:
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        img.save(buf, "JPG", rng.randint(60, 95))
        img = QImage.fromData(ba, "JPG")
    return img, hero, board, pot, style


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save")
    ap.add_argument("--no-ocr", action="store_true", help="Пропустить уточнение чисел через PP-OCR")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    stats = defaultdict(Counter)
    errors = Counter()
    pot_errors = []
    t0 = time.time()
    for i in range(a.n):
        group = "шрифты из шаблонов" if i % 2 == 0 else "новые шрифты"
        img, hero, board, pot, style = make_table(rng, SEEN_FONTS if i % 2 == 0 else UNSEEN_FONTS)
        r = vision.read(vision.qimage_to_array(img), ocr=not a.no_ocr)
        st = stats[group]
        st["n"] += 1
        st["hero_ok"] += sorted(r.hero) == sorted(hero)
        st["board_ok"] += r.board == board
        st["all_ok"] += sorted(r.hero) == sorted(hero) and r.board == board
        truth = set(hero) | set(board)
        found = set(r.hero) | set(r.board)
        st["cards"] += len(truth)
        st["cards_ok"] += len(truth & found)
        st["wrong"] += len(found - truth)
        if board and r.pot is not None and abs(r.pot - pot) > 1e-6 and len(pot_errors) < 12:
            pot_errors.append((group, pot, r.pot, style["font"]))
        if board:
            st["pot_n"] += 1
            st["pot_ok"] += r.pot is not None and abs(r.pot - pot) < 1e-6
            st["pot_none"] += r.pot is None
        if sorted(r.hero) != sorted(hero) or r.board != board:
            errors[(style["layout"], "10" if style["ten"] else "T", "вектор" if style["vector"] else "шрифт")] += 1
        if a.save and i < 40:
            os.makedirs(a.save, exist_ok=True)
            img.save(f"{a.save}/t{i:03d}.png")
            with open(f"{a.save}/t{i:03d}.txt", "w") as f:
                f.write(f"правда: рука {hero} борд {board} банк {pot}\\nпрочитано: рука {r.hero} борд {r.board} "
                        f"банк {r.pot}\\nстиль: {style['font']} {'жирный' if style['bold'] else ''} {style['layout']}\\n")
    print(f"столов: {a.n}, {1000 * (time.time() - t0) / a.n:.0f} мс на стол")
    for g, st in stats.items():
        print(f"{g}: столов {st['n']}; рука верно {100 * st['hero_ok'] / st['n']:.0f}%, борд верно "
              f"{100 * st['board_ok'] / st['n']:.0f}%, всё верно {100 * st['all_ok'] / st['n']:.0f}%; "
              f"карт найдено {100 * st['cards_ok'] / st['cards']:.1f}%, лишних или неверных {st['wrong']}; "
              f"банк: верно {100 * st['pot_ok'] / max(st['pot_n'], 1):.0f}%, не заполнен {st['pot_none']}, "
              f"неверно {st['pot_n'] - st['pot_ok'] - st['pot_none']} из {st['pot_n']}")
    print("примеры ошибок банка (группа, правда, прочитано, шрифт):", pot_errors[:8])
    print("ошибки по стилю (раскладка индекса, «10»/«T», масти):", errors.most_common(8))


if __name__ == "__main__":
    if "--manifest" in sys.argv:
        from frame_audit import main as frame_main
        sys.exit(frame_main())
    main()
