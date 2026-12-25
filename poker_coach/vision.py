"""Распознавание карт и банка на сохранённом скриншоте стола — без языковой модели.

Сначала применяется обученный детектор стола и CNN индексов. Числа уточняет PP-OCRv4.
Резервный алгоритм для других тем оформления:
1. Белые области картинки — кандидаты в карты (лицевая сторона карты почти у всех клиентов белая).
   Значки внутри заливаются; наложенные друг на друга карты дают одну область. Каждая область
   увеличивается до одной высоты, чтобы мелкие карты читались так же, как крупные.
2. Внутри области ищется «индекс» карты: знак ранга у верхнего края и рядом с ним значок масти
   (под рангом или справа). У наложенной карты виден только левый край — её тоже читаем по индексу.
3. Ранг и масть определяются сравнением в оттенках серого с шаблонами, нарисованными несколькими
   шрифтами; масть уточняется по цвету (в четырёхцветной колоде бубны синие, трефы зелёные).
4. Карты делятся на борд (ряд в центре) и руку героя (компактная пара).
5. Банк — число из светлых цифр рядом с бордом; буквы («Pot», «Банк», «bb») распознаются как «не цифра».

Это разбор уже сохранённой картинки: модуль не снимает экран и не следит за окнами других программ.
Результат нужно проверить глазами — уверенность распознавания возвращается вместе с ответом.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from . import classic, table_net, table_reader, table_text

import numpy as np
from scipy import ndimage

RANKS = "AKQJT98765432"
SUITS = "shdc"
SYMBOLS = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
TEMPLATE_FONTS = ["DejaVu Sans", "FreeSans", "Inter", "DejaVu Serif", "FreeSerif"]
CARD_H = 120                 # до такой высоты увеличивается каждая карта перед чтением
SHAPE = (30, 22)             # размер, к которому приводится знак при сравнении
POT_MIN = 0.6                # банк с меньшей уверенностью не заполняем
LETTERS = ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZабвгдеёжзийклмнопрстуфхцчшщъыьэюя"
           "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЭЮЯ$€:")


# ---------- картинка ----------

def _ensure_app():
    from PySide6.QtGui import QGuiApplication
    return QGuiApplication.instance() or QGuiApplication([])


def qimage_to_array(img) -> np.ndarray:
    """QImage -> массив RGB (h, w, 3) uint8."""
    from PySide6.QtGui import QImage
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    buf = np.frombuffer(img.constBits(), dtype=np.uint8, count=h * bpl).reshape(h, bpl)
    return buf[:, :w * 3].reshape(h, w, 3).copy()


def load_image(path: str) -> np.ndarray:
    _ensure_app()
    from PySide6.QtGui import QImage
    img = QImage(path)
    if img.isNull():
        raise ValueError(f"Не удалось открыть картинку: {path}")
    return qimage_to_array(img)


def _components(mask: np.ndarray):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    return lab, ndimage.find_objects(lab), n


# ---------- шаблоны в оттенках серого ----------

def glyph_vector(gray: np.ndarray, shape=SHAPE) -> tuple[np.ndarray, float]:
    """Знак (1 — чернила, 0 — фон) -> нормированный вектор фиксированного размера и отношение сторон."""
    ys, xs = np.nonzero(gray > 0.3)
    if len(ys) == 0:
        return np.zeros(shape[0] * shape[1], np.float32), 1.0
    g = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    aspect = g.shape[1] / g.shape[0]
    z = ndimage.zoom(g, (shape[0] / g.shape[0], shape[1] / g.shape[1]), order=1)
    out = np.zeros(shape, np.float32)
    out[:min(z.shape[0], shape[0]), :min(z.shape[1], shape[1])] = z[:shape[0], :shape[1]]
    v = out.ravel() - out.mean()
    n = np.linalg.norm(v)
    return (v / n if n else v), aspect


def _render(draw) -> np.ndarray:
    """Нарисовать белым на чёрном холсте 128×128 и вернуть яркость 0..1."""
    _ensure_app()
    from PySide6.QtGui import QColor, QImage, QPainter
    img = QImage(128, 128, QImage.Format.Format_RGB888)
    img.fill(QColor("black"))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    draw(p)
    p.end()
    return qimage_to_array(img)[:, :, 0] / 255.0


def _text(text: str, family: str, bold: bool, px: int = 64):
    def draw(p):
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor, QFont
        f = QFont(family)
        f.setPixelSize(px)
        f.setBold(bold)
        p.setFont(f)
        p.setPen(QColor("white"))
        p.drawText(QRectF(0, 0, 128, 128), Qt.AlignmentFlag.AlignCenter, text)
    return draw


def _bank(items: list[tuple[str, np.ndarray]], shape=SHAPE):
    labels, vecs, aspects = [], [], []
    for label, gray in items:
        v, a = glyph_vector(gray, shape)
        labels.append(label)
        vecs.append(v)
        aspects.append(a)
    return labels, np.array(vecs), np.array(aspects)


@lru_cache(maxsize=1)
def rank_bank():
    items = []
    for family in TEMPLATE_FONTS:
        for bold in (False, True):
            for r in RANKS:
                items.append((r, _render(_text(r, family, bold))))
            items.append(("T", _render(_text("10", family, bold))))
    return _bank(items)


@lru_cache(maxsize=1)
def suit_bank():
    from .ui_widgets import _SUITS
    items = []
    for s in SUITS:
        def vec(p, s=s):
            from PySide6.QtCore import QPointF, Qt
            from PySide6.QtGui import QColor
            p.save()
            p.translate(QPointF(32, 32))
            p.scale(64, 64)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("white"))
            p.drawPath(_SUITS[s])
            p.restore()
        items.append((s, _render(vec)))
        for family in ("DejaVu Sans", "FreeSerif", "FreeSans", "DejaVu Serif"):
            for px in (*range(8, 26), 80):
                glyph = _render(_text(SYMBOLS[s], family, False, px))
                if px < 30:
                    glyph = ndimage.zoom(glyph[40:88, 40:88], 2, order=1)
                items.append((s, glyph))
    return _bank(items, (24, 24))


@lru_cache(maxsize=1)
def char_bank():
    items = []
    for family in TEMPLATE_FONTS:
        for bold in (False, True):
            for ch in "0123456789" + LETTERS:
                items.append((ch, _render(_text(ch, family, bold))))
    return _bank(items)


def _best(bank, gray, shape=SHAPE, aspect_weight=0.3, allowed=None):
    labels, vecs, aspects = bank
    v, a = glyph_vector(gray, shape)
    score = vecs @ v - aspect_weight * np.abs(np.log((a + 0.05) / (aspects + 0.05)))
    per: dict[str, float] = {}
    for lab, s in zip(labels, score):
        if (allowed is None or lab in allowed) and s > per.get(lab, -9):
            per[lab] = float(s)
    ranked = sorted(per.items(), key=lambda kv: -kv[1])
    return ranked[0][0], ranked[0][1], ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0)


def classify_rank(gray: np.ndarray) -> tuple[str, float, float]:
    """-> (ранг, сходство, отрыв от второго варианта)."""
    return _best(rank_bank(), gray)


def _hue(rgb: np.ndarray) -> str:
    r, g, b = (float(x) for x in rgb)
    if max(r, g, b) < 115 and max(r, g, b) - min(r, g, b) < 60:
        return "dark"
    if r > g + 45 and r > b + 35:
        return "red"
    if b > r + 35 and b >= g - 10:
        return "blue"
    if g > r + 25 and g > b - 5:
        return "green"
    return "dark" if max(r, g, b) < 150 else "other"


def classify_suit(gray: np.ndarray, color: np.ndarray) -> tuple[str, float]:
    """Масть по форме значка, уточнённая по цвету. -> (масть, сходство формы)."""
    allowed = {"red": "hd", "blue": "d", "green": "c", "dark": "sc"}.get(_hue(color), SUITS)
    suit, score, margin = _best(suit_bank(), gray, (24, 24), allowed=allowed)
    neural, confidence = table_net.classify(gray)
    if neural in allowed and confidence > .95 and (score < .7 or margin < .05):
        return neural, max(score, .8)
    return suit, score


LOOKALIKE = {"O": "0", "o": "0", "О": "0", "о": "0", "D": "0", "l": "1", "I": "1", "i": "1", "|": "1", "J": "1",
             "З": "3", "з": "3", "S": "5", "s": "5", "B": "8", "В": "8", "б": "6", "b": "6", "g": "9", "q": "9", "Z": "2"}


def classify_char(gray: np.ndarray) -> tuple[str, float, str, float]:
    """-> (лучший знак, его сходство, лучшая цифра, её сходство)."""
    labels, vecs, aspects = char_bank()
    v, a = glyph_vector(gray)
    score = vecs @ v - 0.25 * np.abs(np.log((a + 0.05) / (aspects + 0.05)))
    i = int(score.argmax())
    digit = max((s, lab) for lab, s in zip(labels, score) if lab.isdigit())
    return labels[i], float(score[i]), digit[1], float(digit[0])


# ---------- поиск карт ----------

@dataclass
class CardHit:
    card: str
    score: float                         # уверенность: от 0 до 1
    box: tuple[int, int, int, int]       # рамка индекса карты на исходной картинке (x, y, ширина, высота)
    blob: int                            # номер белой области
    height: int                          # высота карты на исходной картинке
    blob_box: tuple[int, int, int, int]  # рамка белой области (карты или пачки наложенных карт)


@dataclass
class Reading:
    hero: list[str] = field(default_factory=list)
    board: list[str] = field(default_factory=list)
    others: list[str] = field(default_factory=list)
    pot: float | None = None
    stack: float | None = None
    to_call: float | None = None
    pairs: list[list[str]] = field(default_factory=list)
    observer: bool = False
    fixed_limit: bool = False
    tournament: bool = False
    ante: float | None = None
    blind: float | None = None
    hero_pos: str = ""
    villain_pos: str = ""
    seats: list[table_reader.Seat] = field(default_factory=list)
    boxes: list[table_net.Box] = field(default_factory=list)
    actions: dict[str, float | None] = field(default_factory=dict)
    unit: str | None = None
    small_blind: float | None = None
    raw_blind: float | None = None
    pot_includes_bets: bool | None = None
    controls_seen: bool | None = None
    field_evidence: dict = field(default_factory=dict)
    pot_score: float = 0.0
    cards: list[CardHit] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    scale: float = 1.0                   # во сколько раз картинка уменьшалась перед разбором

    @property
    def confident(self) -> bool:
        return bool(self.cards) and min(c.score for c in self.cards) >= 0.6 and not self.notes


def _white(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.int16)
    mn, mx = arr.min(axis=2), arr.max(axis=2)
    return (mn >= 196) & (mx - mn <= 48)


def find_cards(rgb: np.ndarray) -> list[CardHit]:
    white = ndimage.binary_opening(_white(rgb), iterations=1)
    hits = _scan(rgb, white, 0)
    if hits:
        # второй проход: карты, разрезанные крупным значком или наложенные так, что белое поле распалось,
        # склеиваем по высоте уже найденных карт и читаем только непрочитанные места
        hc = float(np.median([h.height for h in hits]))
        rest = white.copy()
        for h in hits:
            x, y, w, hh = h.blob_box
            rest[y:y + hh, x:x + w] = False
        k = max(2, int(hc * 0.08))
        joined = ndimage.binary_closing(np.pad(rest, k), structure=np.ones((3, 3)), iterations=k)[k:-k, k:-k] & ~(
            white & ~rest)
        more = _scan(rgb, joined, 10_000, min_h=0.8 * hc, max_h=1.25 * hc)
        have = {h.card for h in hits}
        hits += [h for h in more if h.card not in have]
    return hits


def _scan(rgb: np.ndarray, white: np.ndarray, id_base: int, min_h: float = 20, max_h: float | None = None):
    lab, objs, _n = _components(white)
    hits: list[CardHit] = []
    H_img = white.shape[0]
    for bi, sl in enumerate(objs, 1):
        if sl is None:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        h, w = y1 - y0, x1 - x0
        # фон страницы и большие панели — не карты; дыры заливаем только внутри областей размером с карту
        if h < max(20, min_h) or w < 13 or w < 0.42 * h or w > 4.2 * h or h > (max_h or 0.6 * H_img):
            continue
        blob = _solid(lab[sl] == bi, h)
        if blob.sum() < 0.72 * h * w:                # карта — почти сплошной прямоугольник
            core = _card_core(blob)
            if core is None:
                continue
            ys, xs = np.nonzero(core)
            yb, xb = ys.min(), xs.min()
            blob = core[yb:ys.max() + 1, xb:xs.max() + 1]
            y0, x0 = y0 + yb, x0 + xb
            h, w = blob.shape
        f = max(1.0, CARD_H / h)                     # мелкие карты увеличиваем
        crop = rgb[y0:y0 + h, x0:x0 + w].astype(np.float32)
        if f > 1.0:
            crop = ndimage.zoom(crop, (f, f, 1), order=1)
            blob = ndimage.zoom(blob.astype(np.float32), f, order=0) > 0.5
            n0, n1 = min(crop.shape[0], blob.shape[0]), min(crop.shape[1], blob.shape[1])
            crop, blob = crop[:n0, :n1], blob[:n0, :n1]
        Hs = blob.shape[0]
        crop8 = crop.clip(0, 255).astype(np.uint8)
        inner = ndimage.binary_erosion(blob, iterations=max(1, Hs // 40))
        strength = 1.0 - crop8.min(axis=2) / 255.0      # 0 — белое поле карты, 1 — насыщенный значок
        ink = inner & (strength > 0.36)
        indices = _read_blob(crop8, ink, strength, Hs)
        if not indices:
            # При сжатии хвост Q может соединиться со знаком масти.
            indices = _read_blob(crop8, inner & (strength > 0.55), strength, Hs)
        for (bx, by, bw, bh), card, score in indices:
            hits.append(CardHit(card, score, (int(x0 + bx / f), int(y0 + by / f), int(bw / f), int(bh / f)),
                                id_base + bi, h, (x0, y0, w, h)))
    return hits


def _solid(mask: np.ndarray, h: int) -> np.ndarray:
    """Белая область карты без вырезов: знаки у самого края карты касаются его и не являются «дырами»,
    поэтому сначала закрываем вырезы шириной до крупного знака, затем заливаем дыры."""
    k = max(2, int(h * 0.12))
    padded = np.pad(mask, k)
    closed = ndimage.binary_closing(padded, structure=np.ones((3, 3)), iterations=k)[k:-k, k:-k]
    return ndimage.binary_fill_holes(closed | mask)


def _card_core(blob: np.ndarray) -> np.ndarray | None:
    """Если к картам прилипла соседняя белая плашка (табличка игрока), оставить прямоугольную часть:
    самый высокий блок строк, где белая область занимает почти одинаковую ширину."""
    widths = blob.sum(axis=1)
    best, start = None, 0
    for y in range(1, len(widths) + 1):
        if y == len(widths) or abs(int(widths[y]) - int(widths[start])) > 0.12 * max(widths[start], 1):
            if best is None or y - start > best[1] - best[0]:
                best = (start, y)
            start = y
    if best is None:
        return None
    y0, y1 = best
    h = y1 - y0
    core = np.zeros_like(blob)
    core[y0:y1] = blob[y0:y1]
    ys, xs = np.nonzero(core)
    if len(ys) == 0:
        return None
    w = xs.max() - xs.min() + 1
    if h < 20 or w < 0.42 * h or w > 4.2 * h or core.sum() < 0.8 * h * w:
        return None
    return core


def _merge(a: dict, b: dict) -> dict:
    y0, y1 = min(a["y0"], b["y0"]), max(a["y1"], b["y1"])
    x0, x1 = min(a["x0"], b["x0"]), max(a["x1"], b["x1"])
    g = np.zeros((y1 - y0, x1 - x0), np.float32)
    for c in (a, b):
        sub = g[c["y0"] - y0:c["y1"] - y0, c["x0"] - x0:c["x1"] - x0]
        g[c["y0"] - y0:c["y1"] - y0, c["x0"] - x0:c["x1"] - x0] = np.maximum(sub, c["gray"])
    return dict(y0=y0, y1=y1, x0=x0, x1=x1, h=y1 - y0, w=x1 - x0, mask=g > 0.3, gray=g, color=a["color"])


def _split_index(c, height):
    """Отделяем масть, коснувшуюся нижнего края буквы, только при двух уверенных совпадениях."""
    if not (c["y0"] < .28 * height and .42 * height < c["h"] <= .71 * height
            and .08 * height < c["w"] < .38 * height):
        return [c]
    g = c["gray"]
    best, parts = .0, [c]
    for cut in range(int(.42 * len(g)), int(.72 * len(g)), 2):
        if cut > .42 * height or len(g) - cut > .32 * height:
            continue
        if c["mask"][cut].sum() > .54 * c["w"]:
            continue
        split = []
        for start, end in ((0, cut), (cut, len(g))):
            mask = c["mask"][start:end]
            xs = np.flatnonzero(mask.any(axis=0))
            if not len(xs):
                break
            left, right = xs[0], xs[-1] + 1
            split.append(dict(c, gray=g[start:end, left:right], mask=mask[:, left:right],
                              y0=c["y0"] + start, y1=c["y0"] + end, h=end-start,
                              x0=c["x0"] + left, x1=c["x0"] + right, w=right-left))
        if len(split) == 2:
            _, rank, margin = classify_rank(split[0]["gray"])
            _, suit = classify_suit(split[1]["gray"], c["color"])
            score = rank + suit + min(margin, .1)
            if min(rank, suit) > .67 and score > best:
                best, parts = score, split
    return parts


def _read_blob(rgb, ink, strength, H):
    """-> [(рамка индекса на увеличенной карте, карта, уверенность)]."""
    lab, objs, _n = _components(ink)
    comps = []
    for ci, sl in enumerate(objs, 1):
        if sl is None:
            continue
        m = lab[sl] == ci
        if m.sum() < 12:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        dil = ndimage.binary_dilation(m, iterations=1)
        comps.append(dict(y0=y0, y1=y1, x0=x0, x1=x1, h=y1 - y0, w=x1 - x0, mask=m,
                          gray=np.where(dil, strength[sl], 0.0), color=np.median(rgb[sl][m], axis=0)))
    comps = [part for c in comps for part in _split_index(c, H)]
    comps.sort(key=lambda c: c["x0"])
    # «1» и «0» в «10» — два знака рядом: объединяем
    merged, used = [], set()
    for i, a in enumerate(comps):
        if i in used:
            continue
        for j in range(i + 1, len(comps)):
            b = comps[j]
            if j in used or b["x0"] - a["x1"] > 0.08 * H:
                continue
            if (abs(a["y0"] - b["y0"]) < 0.05 * H and abs(a["h"] - b["h"]) < 0.2 * max(a["h"], b["h"])
                    and a["w"] < 0.75 * a["h"] and 0.12 * H < a["h"] < 0.42 * H and a["y0"] < 0.3 * H):
                # Не склеиваем ранг с мастью справа. Проверяем форму обеих цифр.
                if b["x0"] < a["x1"] - 2 or not (0.38 < b["w"] / b["h"] < 1):
                    continue
                joined = _merge(a, b)
                rank, score, _ = classify_rank(joined["gray"])
                if rank != "T" or score < 0.58:
                    continue
                a = joined
                a["pair"] = True
                used.add(j)
                break
        merged.append(a)
    out, taken = [], set()
    for i, r in enumerate(merged):
        # знак ранга: у верхнего края карты, высотой 12–42% карты
        wide = 1.95            # «10» шире своей высоты, жирное «A» — почти квадрат
        if i in taken or not (r["y0"] < 0.28 * H and 0.12 * H <= r["h"] <= 0.42 * H and r["w"] <= wide * r["h"] + 2):
            continue
        rank, rscore, margin = classify_rank(r["gray"])
        if rscore < 0.5:
            continue
        # значок масти: под рангом, справа от него или (крупный) ниже в той же карте
        cands = []
        for j, c in enumerate(merged):
            if j == i or j in taken or c["h"] < 0.06 * H or c["h"] > 0.32 * H:
                continue
            below = (r["y1"] - 0.035 * H <= c["y0"] <= r["y1"] + 0.2 * H and c["x0"] < r["x1"] + 0.06 * H
                     and c["x1"] > r["x0"] - 0.06 * H)
            right = (0 <= c["x0"] - r["x1"] <= 0.12 * H
                     and abs((c["y0"] + c["y1"]) / 2 - (r["y0"] + r["y1"]) / 2) < 0.16 * H)
            if below or right:
                cands.append((j, c))
        if not cands:                                  # маленькой масти нет — берём крупную в теле карты
            body = [(j, c) for j, c in enumerate(merged) if j != i and j not in taken
                    and c["y0"] > r["y0"] and r["x0"] - 0.05 * H <= c["x0"] < r["x0"] + 0.75 * H
                    and 0.14 * H <= c["h"] <= 0.55 * H]
            body.sort(key=lambda jc: -jc[1]["mask"].sum())
            cands = body[:1]
        best = None
        for j, c in cands:
            suit, sscore = classify_suit(c["gray"], c["color"])
            if _hue(r["color"]) != _hue(c["color"]):
                sscore *= 0.78
            if c["x0"] > r["x1"]:
                sscore -= 0.6 * (c["x0"] - r["x1"]) / H
            if best is None or sscore > best[2]:
                best = (j, suit, sscore)
        if best is None or best[2] < 0.45:
            continue
        taken.update((i, best[0]))
        score = round(float(min(1.0, 0.45 * rscore + 0.45 * best[2] + min(margin, 0.15))), 3)
        out.append(((r["x0"], r["y0"], r["w"], r["h"]), rank + best[1], score))
    return out


# ---------- борд и рука ----------

def assign(hits: list[CardHit], candidates=None, *, cropped_hands=False) -> tuple[list[str], list[str], list[str], list[str]]:
    """-> (рука героя, борд, остальные карты, замечания)."""
    notes = []
    seen: dict[str, CardHit] = {}
    for h in sorted(hits, key=lambda h: -h.score):
        if h.card in seen:
            notes.append(f"Карта {h.card} найдена дважды — проверьте")
            continue
        seen[h.card] = h
    hits = list(seen.values())
    if not hits:
        return [], [], [], ["Карты на картинке не найдены"]
    rows: list[list[CardHit]] = []
    for h in sorted(hits, key=lambda h: h.box[1]):
        for row in rows:
            ref = row[0]
            if abs(h.box[1] - ref.box[1]) < 0.25 * ref.height and abs(h.height - ref.height) < 0.25 * ref.height:
                row.append(h)
                break
        else:
            rows.append([h])
    for row in rows:
        row.sort(key=lambda h: h.box[0])
    # Сиденья на одном уровне с бордом или друг с другом — разные группы.
    groups = []
    for row in rows:
        for i, hit in enumerate(row):
            if not i or hit.box[0] - row[i-1].box[0] > (1.75 if cropped_hands else 1.25) * hit.height:
                groups.append([])
            groups[-1].append(hit)
    pairs = [r for r in groups if len(r) == 2 and (not cropped_hands or r[0].height < r[0].blob_box[2])]
    pairs.sort(key=lambda r: (r[0].height, sum(h.score for h in r)), reverse=True)
    if candidates is not None:
        candidates.extend([[h.card for h in r] for r in pairs])
    if len(pairs) > 1:
        notes.append("Несколько открытых рук — выберите свою")
    hero = pairs[0] if pairs else []
    rest = [r for r in groups if r is not hero]
    board = max((r for r in rest if 3 <= len(r) <= 5), key=len, default=[])
    if not board and rest:
        notes.append("Борд не определён — проверьте улицу")
    if not hero:
        notes.append("Не нашёл двух карт героя")
    if board and len(board) not in (3, 4, 5):
        notes.append(f"На борде прочитано {len(board)} карт — проверьте")
    others = [h.card for r in rest if r is not board for h in r]
    return [h.card for h in hero], [h.card for h in board], others, notes


# ---------- банк ----------

def read_pot(rgb: np.ndarray, hits: list[CardHit], board: list[str]) -> tuple[float | None, float]:
    """Число из светлых цифр рядом с бордом. -> (банк, уверенность)."""
    bh = [h for h in hits if h.card in board]
    if not bh:
        return None, 0.0
    H = int(np.median([h.height for h in bh]))
    bx0 = min(h.blob_box[0] for h in bh)
    bx1 = max(h.blob_box[0] + h.blob_box[2] for h in bh)
    by0 = min(h.blob_box[1] for h in bh)
    by1 = max(h.blob_box[1] + h.blob_box[3] for h in bh)
    y_lo, y_hi = max(0, int(by0 - 1.6 * H)), min(rgb.shape[0], int(by1 + 1.6 * H))
    x_lo, x_hi = max(0, int(bx0 - 1.5 * H)), min(rgb.shape[1], int(bx1 + 1.5 * H))
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    best_key, best_val, best_conf = None, None, 0.0
    region = (x_lo, y_lo, x_hi, y_hi)
    for value, score, cxx, cyy, raw in _numbers(rgb, hits, H, region):
        if _is_call(raw):
            continue
        outside = not (bx0 - 0.3 * H <= cxx <= bx1 + 0.3 * H)
        key = (outside, round(abs(cyy - cy) / (0.5 * H)), -len(str(value)), abs(cxx - cx))
        if best_key is None or key < best_key:
            best_key, best_val, best_conf = key, value, score
    if best_conf < POT_MIN:
        return None, round(best_conf, 3)               # неуверенно — пусть игрок введёт сам
    return best_val, round(best_conf, 3)


def _numbers(rgb, hits, H, region):
    x_lo, y_lo, x_hi, y_hi = region
    region = rgb[y_lo:y_hi, x_lo:x_hi].astype(np.float32)
    if not region.size:
        return
    lum = (0.299 * region[:, :, 0] + 0.587 * region[:, :, 1] + 0.114 * region[:, :, 2]) / 255.0
    for h in hits:                                      # сами карты не читаем
        x, y, w, hh = h.blob_box
        lum[max(0, y - y_lo):max(0, y - y_lo + hh), max(0, x - x_lo):max(0, x - x_lo + w)] = 0
    up = max(2.0, 72.0 / max(H, 1))                   # мелкий текст читается лучше после увеличения
    gray = ndimage.zoom(lum, up, order=1)
    lab, objs, _n = _components(gray > 0.6)
    chars = []
    for ci, sl in enumerate(objs, 1):
        if sl is None:
            continue
        hgt, wid = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 2 <= hgt <= 0.07 * H * up and 0.5 <= wid / hgt <= 2:
            chars.append(dict(ch=".", score=1.0, x0=sl[1].start, x1=sl[1].stop, y0=sl[0].start, y1=sl[0].stop))
            continue
        if not (0.09 * H * up <= hgt <= 0.5 * H * up) or wid > 4.5 * hgt:
            continue
        g = np.where(lab[sl] == ci, gray[sl], 0.0)
        for x0, x1 in _split_touching(g, hgt):          # слипшиеся цифры режем по самым тонким местам
            piece = g[:, x0:x1]
            ys = np.nonzero(piece.max(axis=1) > 0.3)[0]
            if len(ys) == 0:
                continue
            ch, score, dch, dscore = classify_char(piece)
            chars.append(dict(ch=ch, score=score, dch=dch, dscore=dscore, x0=sl[1].start + x0, x1=sl[1].start + x1,
                              y0=sl[0].start + ys.min(), y1=sl[0].start + ys.max() + 1))
    chars.sort(key=lambda c: c["x0"])
    lines: list[list[dict]] = []
    for c in chars:
        for line in lines:
            last = line[-1]
            if -2 <= c["x0"] - last["x1"] < 0.3 * H * up and abs(c["y1"] - last["y1"]) < 0.1 * H * up:
                line.append(c)
                break
        else:
            lines.append([c])
    for line in lines:
        raw = "".join(c["ch"] for c in line).lower()
        # слова: знаки, разделённые пробелом шире трети высоты знака
        words, cur = [], [line[0]]
        for c in line[1:]:
            if c["x0"] - cur[-1]["x1"] > 0.35 * max(c["y1"] - c["y0"], cur[-1]["y1"] - cur[-1]["y0"]):
                words.append(cur)
                cur = []
            cur.append(c)
        words.append(cur)
        for word in words:
            if len(word) > 2 and "".join(c["ch"] for c in word[-2:]).lower() in ("bb", "вв"):
                word = word[:-2]
            strict = [c for c in word if c["ch"].isdigit()]
            if not strict:
                continue                               # в слове нет ни одной уверенной цифры — это подпись
            text, scores, ok = "", [], True
            for c in word:
                if c["ch"] == ".":
                    text += "."
                elif c["ch"].isdigit():
                    text += c["ch"]
                    scores.append(c["score"])
                elif c["ch"] in LOOKALIKE and LOOKALIKE[c["ch"]] == c["dch"] and c["dscore"] >= c["score"] - 0.12:
                    text += c["dch"]                   # похожая буква внутри числа: О → 0, З → 3, l → 1
                    scores.append(c["dscore"])
                elif c["ch"] in "$€":
                    continue
                else:
                    ok = False                         # слово вроде «bb3» — не число
                    break
            text = text.strip(".")
            if not ok or not text or text.count(".") > 1:
                continue
            cxx = np.mean([x["x0"] + x["x1"] for x in word]) / 2 / up + x_lo
            cyy = np.mean([x["y0"] + x["y1"] for x in word]) / 2 / up + y_lo
            yield float(text), float(min(scores)), cxx, cyy, raw


def _is_call(raw):
    return any(token in raw.translate(str.maketrans("саоі", "caoi")) for token in ("call", "кoлл", "ca11", "caii"))


def _is_pot(raw):
    # Кириллические буквы часто совпадают с латиницей в банке шаблонов.
    normalized = raw.lower().translate(str.maketrans("рот", "pot"))
    return "pot" in normalized or "банк" in raw.lower()


def read_stack(rgb, hits, hero):
    hand = [h for h in hits if h.card in hero]
    if len(hand) != 2:
        return None
    H = int(np.mean([h.height for h in hand]))
    cx = int(np.mean([h.blob_box[0] + h.blob_box[2]/2 for h in hand]))
    top = min(h.blob_box[1] for h in hand)
    bottom = max(h.blob_box[1] + h.blob_box[3] for h in hand)
    candidates = []
    for y0, y1 in [(top-H, top), (bottom, bottom+H)]:
        region = (max(0, cx-H), max(0, y0), cx+H, max(0, y1))
        for value, score, x, y, raw in _numbers(rgb, hits, H, region):
            if score >= 0.7 and value and not _is_call(raw) and not _is_pot(raw):
                candidates.append(("bb" not in raw, abs(cx-x) + min(abs(top-y), abs(bottom-y)), value))
    return min(candidates)[2] if candidates else None


def read_controls(rgb, hits, board):
    if not hits:
        return None, None
    H = int(np.median([h.height for h in hits]))
    h, w = rgb.shape[:2]
    call = pot = None
    regions = [(0, int(h*.72), w, h)]
    if not board:
        regions.append((w//4, h//4, 3*w//4, int(h*.72)))
    for region in regions:
        for value, score, x, y, raw in _numbers(rgb, hits, H, region):
            if score >= POT_MIN:
                if _is_call(raw):
                    call = value
                elif _is_pot(raw):
                    pot = value
    return call, pot


def _split_touching(g: np.ndarray, hgt: int) -> list[tuple[int, int]]:
    """Широкий знак — скорее всего несколько слипшихся цифр: режем на части по минимумам вертикальной проекции."""
    wid = g.shape[1]
    if wid <= 0.95 * hgt:
        return [(0, wid)]
    k = max(2, int(round(wid / (0.62 * hgt))))
    col = (g > 0.3).sum(axis=0).astype(np.float32)
    cuts = []
    for n in range(1, k):
        guess = int(n * wid / k)
        lo, hi = max(1, guess - int(0.18 * hgt)), min(wid - 1, guess + int(0.18 * hgt))
        if hi <= lo:
            continue
        cuts.append(lo + int(np.argmin(col[lo:hi])))
    bounds = [0] + sorted(set(cuts)) + [wid]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b - a >= 0.2 * hgt]


# ---------- всё вместе ----------

def read(rgb: np.ndarray, *, ocr: bool = True) -> Reading:
    scale = 1.0
    if max(rgb.shape[:2]) > 2400:                     # очень большие скриншоты уменьшаем
        scale = 2400 / max(rgb.shape[:2])
        rgb = ndimage.zoom(rgb.astype(np.float32), (scale, scale, 1), order=1).clip(0, 255).astype(np.uint8)
    table = table_reader.analyze_table(rgb)
    observer = False
    if not table:
        try:
            table = classic.analyze(rgb)
        except ImportError:
            table = None
        observer = bool(table)
    if table:
        boxes, seats, hits, pot, call = table
        hero, board, others, notes = assign(hits, pairs := [], cropped_hands=True)
        if observer:
            # Observer tables show opponents' hands at showdown. Never infer ownership.
            hero = []
            others = [c.card for c in hits if c.card not in board]
            notes = [n for n in notes if "найдена дважды" in n]
            notes.append("Стол наблюдателя. Выберите открытую руку или введите свои карты.")
            if not board and any(c.height >= c.blob_box[2] for c in hits):
                notes.append("Борд прочитан частично. Проверьте улицу.")
        reading = Reading(hero=hero, board=board, others=others, pot=pot, to_call=call, pairs=pairs,
                          observer=observer,
                          cards=hits, notes=notes, scale=scale, boxes=boxes, seats=seats)
    else:
        hits = find_cards(rgb)
        hero, board, others, notes = assign(hits, pairs := [])
        stack = read_stack(rgb, hits, hero)
        call, labeled_pot = read_controls(rgb, hits, board)
        pot, pscore = read_pot(rgb, hits, board) if board else (None, 0.0)
        reading = Reading(hero=hero, board=board, others=others, pot=pot or labeled_pot,
                          stack=stack, to_call=call, pairs=pairs, pot_score=pscore, cards=hits, notes=notes,
                          scale=scale)
    from . import vision_fields
    vision_fields.detector(reading, "классическая тема" if observer else "локальный детектор" if table else "шаблоны карт")
    if ocr and (table or hits):
        try:
            rows = table_text.scan(rgb)
        except Exception as exc:
            reading.notes.append(f"PP-OCR недоступен ({type(exc).__name__}). Проверьте числа")
        else:
            table_text.apply_text(reading, rows, rgb.shape)
    if reading.observer or len(reading.pairs)>1:hero=[]  # ambiguous public hands do not determine the hero
    table_reader.select_hand(reading, hero)
    if reading.to_call and reading.pot and reading.to_call > reading.pot:
        reading.notes.append("Колл больше банка — проверьте суммы")
        reading.to_call = None
    vision_fields.detector(reading,"объединённое наблюдение")
    if reading.seats and sum(s.active for s in reading.seats) > 2:
        reading.notes.append("Несколько соперников. Проверьте активные места, стеки и ставки перед расчётом")
    return reading


def read_file(path: str) -> Reading:
    return read(load_image(path))
