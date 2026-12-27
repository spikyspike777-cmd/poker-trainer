"""Окно приложения. Запуск: python -m poker_coach.ui"""
from __future__ import annotations

import re

import sys
from html import escape
from pathlib import Path

from pydantic import ValidationError
from PySide6.QtCore import QSettings, QLocale, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QDoubleValidator, QFont, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QMessageBox, QProgressDialog, QAbstractButton, QApplication, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QStackedWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from . import charts, ranges, theory, analysis_ui
from .bots import STYLES
from .context import with_context
from .calculation import Calculation, PROFILES
from .coach import ACTION_RU, Analysis, intermediate, analyze
from .engine import STREET_RU, Game, H
from .hh import review_session
from .scenarios import random_state
from .state import LINE_LABELS, POSITIONS, PREFLOP_DECISIONS, GameState, PreflopLine
from .ui_theme import SUIT_COLORS, color, current, font, theme
from .ui_widgets import (
    CardRow, EquityBar, MixBar, Pill, RangeMatrix, Segmented, Switch, TableView, advice_html, label, paint_suit,
    panel, summary_html,
)

RANKS_DESC = "AKQJT98765432"


# ---------- ввод линии ставок ----------

_ACTION_WORDS = {"x": "check", "ч": "check", "чек": "check", "c": "call", "к": "call", "колл": "call"}


def parse_actions(text: str, board_cards: int, hero_ip: bool):
    """'x b3 c | x b6 c | x b9' -> (history, суммы, сколько герой вложил на текущей улице).

    Улицы разделяются «|», на каждой первым ходит игрок без позиции.
    """
    streets = ["flop", "turn", "river"][:max(board_cards - 2, 0)]
    parts = [p.strip() for p in text.replace(";", "|").split("|")]
    if len(parts) != len(streets):
        raise ValueError(f"Борд открыт до улицы «{streets[-1] if streets else 'префлоп'}»: нужно описать "
                         f"улиц — {len(streets)}, а в строке ставок их {len(parts)}")
    history, amounts, hero_inv = [], [], 0.0
    oop, ip = ("villain", "hero") if hero_ip else ("hero", "villain")
    for street, part in zip(streets, parts):
        inv = {"hero": 0.0, "villain": 0.0}
        for i, tok in enumerate(part.replace("/", " ").replace(",", " ").lower().split()):
            actor = oop if i % 2 == 0 else ip
            if tok in _ACTION_WORDS:
                kind, amount = _ACTION_WORDS[tok], 0.0
                if kind == "call":
                    inv[actor] = max(inv.values())
            elif tok[0] in "brбр" and tok[1:].replace(".", "", 1).isdigit():
                kind = "bet" if tok[0] in "bб" else "raise"
                amount = inv[actor] = float(tok[1:])
            else:
                raise ValueError(f"Не понимаю действие «{tok}». Примеры: x, c, b3, r9")
            history.append((street, actor, kind))
            amounts.append(amount)
        hero_inv = inv["hero"]
    return history, amounts, hero_inv


# ---------- общие части страниц ----------

def page_header(title: str, subtitle: str = "") -> tuple[QHBoxLayout, QLabel]:
    row = QHBoxLayout()
    row.setSpacing(12)
    col = QVBoxLayout()
    col.setSpacing(2)
    col.addWidget(label(title, "title"))
    sub = label(subtitle, "subtitle")
    col.addWidget(sub)
    row.addLayout(col, 1)
    return row, sub


def page(widget: QWidget) -> QVBoxLayout:
    widget.setObjectName("page")
    lay = QVBoxLayout(widget)
    lay.setContentsMargins(28, 22, 28, 22)
    lay.setSpacing(16)
    return lay


def text_view() -> QTextBrowser:
    t = QTextBrowser()
    t.setOpenExternalLinks(False)
    t.document().setDocumentMargin(0)
    t.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    return t


def dot_icon(col: str) -> QIcon:
    pm = QPixmap(QSize(20, 20))
    pm.setDevicePixelRatio(2)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(col))
    p.drawEllipse(QRectF(2, 2, 6, 6))
    p.end()
    return QIcon(pm)


class _Job(QThread):
    """Тяжёлый расчёт в фоновом потоке."""

    preview = Signal(object)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        from .requests import Request
        self.fn, self.result = fn, None
        self.request=Request()
    def cancel(self):self.request.cancel()
    def run(self) -> None:
        try:
            with self.request.bind():self.result=self.fn();self.request.check()
        except Exception as error:self.result=str(error)


class NumberField(QLineEdit):
    """Поле для суммы в bb: принимает число с точкой или запятой; value() и setValue() как у спинбокса."""

    def __init__(self, value: float = 0.0, maximum: float = 1000.0):
        super().__init__()
        self.maximum = maximum
        val = QDoubleValidator(0.0, maximum, 4, self)
        val.setNotation(QDoubleValidator.Notation.StandardNotation)
        val.setLocale(QLocale.c())
        self.setValidator(val)
        self.textEdited.connect(lambda t: self.setText(t.replace(",", ".")) if "," in t else None)
        self.setValue(value)

    def value(self) -> float:
        try:
            return min(self.maximum, max(0.0, float(self.text().replace(",", ".") or 0)))
        except ValueError:
            return 0.0

    def setValue(self, v: float) -> None:  # noqa: N802 — как у QDoubleSpinBox
        self.setText(f"{v:g}")


# ---------- выбор карт ----------

class CardChip(QAbstractButton):
    """Карта в сетке выбора: ранг и масть; выбранная в руку — синяя, на борд — тёмная."""

    def __init__(self, card: str, parent=None):
        super().__init__(parent)
        self.card = card
        self.state = ""                  # "", "hero", "board"
        self.setFixedSize(30, 36)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, _e) -> None:
        pal = current()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        if self.state == "hero":
            bg, fg = QColor(pal.accent), QColor("#FFFFFF")
        elif self.state == "board":
            bg, fg = QColor(pal.text), QColor(pal.panel)
        else:
            bg, fg = QColor(pal.panel), QColor(SUIT_COLORS[self.card[1]])
            if pal.dark and self.card[1] == "s":
                fg = QColor(pal.text)
        p.setBrush(bg)
        p.setPen(Qt.PenStyle.NoPen if self.state else color(pal.tertiary if self.underMouse() else pal.separator))
        p.drawRoundedRect(r, 6, 6)
        p.setPen(fg)
        p.setFont(font(12, QFont.Weight.DemiBold))
        p.drawText(QRectF(0, 3, self.width(), 16), Qt.AlignmentFlag.AlignCenter, "10" if self.card[0] == "T" else self.card[0])
        paint_suit(p, self.card[1], QRectF(self.width() / 2 - 5, 20, 10, 11), fg)
        p.end()

    def enterEvent(self, e) -> None:
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:
        self.update()
        super().leaveEvent(e)


class CardPicker(QWidget):
    """Сетка из 52 карт. Клик добавляет карту в руку или на борд, повторный — убирает."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("transparent")
        self.hero: list[str] = []
        self.board: list[str] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        top = QHBoxLayout()
        self.target = Segmented(["Моя рука", "Борд"])
        top.addWidget(self.target)
        top.addStretch()
        lay.addLayout(top)
        grid = QGridLayout()
        grid.setSpacing(4)
        self.chips: dict[str, CardChip] = {}
        for r, suit in enumerate("shdc"):
            for c, rank in enumerate(RANKS_DESC):
                chip = CardChip(rank + suit)
                chip.clicked.connect(lambda _=False, card=rank + suit: self.toggle(card))
                self.chips[rank + suit] = chip
                grid.addWidget(chip, r, c)
        lay.addLayout(grid)
        rows = QHBoxLayout()
        rows.setSpacing(20)
        for title, attr, slots in (("Рука", "hero_row", 2), ("Борд", "board_row", 5)):
            col = QVBoxLayout()
            col.setSpacing(6)
            col.addWidget(label(title, "fieldLabel"))
            row = CardRow(52, slots)
            setattr(self, attr, row)
            col.addWidget(row)
            rows.addLayout(col)
        rows.addStretch()
        lay.addLayout(rows)
        self.refresh()

    def toggle(self, card: str) -> None:
        for lst in (self.hero, self.board):
            if card in lst:
                lst.remove(card)
                break
        else:
            if self.target.index() == 0 and len(self.hero) < 2:
                self.hero.append(card)
                if len(self.hero) == 2:
                    self.target.set_index(1)
            elif self.target.index() == 1 and len(self.board) < 5:
                self.board.append(card)
        self.refresh()
        self.changed.emit()

    def set_cards(self, hero: list[str], board: list[str]) -> None:
        self.hero, self.board = list(hero), list(board)
        self.refresh()

    def refresh(self) -> None:
        for card, chip in self.chips.items():
            chip.state = "hero" if card in self.hero else "board" if card in self.board else ""
            chip.update()
        self.hero_row.set_cards(self.hero)
        self.board_row.set_cards(self.board)


# ---------- разбор ситуации ----------

class CoachPanel(QFrame):
    """Правая колонка: вердикт, совет, эквити, смешанная стратегия и объяснение."""

    def __init__(self, title: str = "Тренер", placeholder: str = ""):
        super().__init__()
        self.setObjectName("panel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)
        head = QHBoxLayout()
        head.addWidget(label(title, "section"))
        head.addStretch()
        self.pill = Pill()
        head.addWidget(self.pill)
        lay.addLayout(head)
        self.headline = label(placeholder, "headline", wrap=True)
        lay.addWidget(self.headline)
        self.bar = EquityBar()
        lay.addWidget(self.bar)
        self.mix = MixBar()
        lay.addWidget(self.mix)
        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setObjectName("separator")
        lay.addWidget(sep)
        self.sep = sep
        self.text = text_view()
        lay.addWidget(self.text, 1)
        self.details = QPushButton("Диапазоны и EV")
        self.details.setObjectName("tinted")
        self.details.hide()
        self.details.clicked.connect(lambda: analysis_ui.inspect(self, self.analysis,state=self.analysis_state))
        self.analysis_state=None
        lay.addWidget(self.details)
        self.analysis: Analysis | None = None
        self.extra = ""
        self.placeholder = placeholder
        theme.changed.connect(self.rerender)
        self.rerender()

    def show_analysis(self, a: Analysis | None, headline: str | None = None, extra: str = "", state=None) -> None:
        self.analysis_state=state
        self.details.setVisible(bool(a and (a.villain or a.all_actions)))
        self.details.setEnabled(bool(a))
        self.analysis, self.extra = a, extra
        if a is None:
            self.headline.setText(headline or self.placeholder)
            self.bar.set_values(None, 0)
            self.mix.set_mix([])
        else:
            self.headline.setText(headline or a.headline)
            self.bar.set_values(a.equity, a.required)
            self.mix.set_mix(a.mix)
        self.rerender()

    def show_message(self, headline: str, text: str = "") -> None:
        self.details.hide()
        self.analysis, self.extra = None, ""
        self.headline.setText(headline)
        self.bar.set_values(None, 0)
        self.mix.set_mix([])
        self.text.setHtml(f'<p style="color:{current().secondary};">{escape(text)}</p>')

    def add_extra(self, html: str) -> None:
        self.extra += html
        self.rerender()

    def rerender(self) -> None:
        pal = current()
        self.sep.setStyleSheet(f"background:{pal.separator};")
        self.pill.restyle()
        if self.analysis is not None:
            self.text.setHtml(advice_html(self.analysis, self.extra))
        elif self.extra:
            self.text.setHtml(self.extra)
        else:
            self.text.setHtml("")


class ImageJob(QThread):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.error = self.result = None

    def run(self):
        try:
            self.result = self.task()
        except Exception as exc:
            self.error = type(exc).__name__


def image_task(parent, title, task):
    progress = QProgressDialog(title, "", 0, 0, parent)
    progress.setCancelButton(None)
    progress.setWindowTitle("Разбор скриншота")
    progress.setMinimumDuration(0)
    job = ImageJob(task)
    job.finished.connect(progress.accept)
    job.start()
    progress.exec()
    job.wait()
    progress.deleteLater()
    if job.error:
        QMessageBox.warning(parent, "Распознавание", f"Не удалось прочитать изображение ({job.error})")
    return job.result


class ScreenshotDialog(QDialog):
    """Что распознано на скриншоте: картинка с рамками вокруг карт, рука, борд и банк; всё можно поправить."""

    def __init__(self, image: QImage, reading, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Распознано на скриншоте")
        self.reading = reading
        self.image = image
        outer = QHBoxLayout(self)
        lay, side = QVBoxLayout(), QVBoxLayout()
        outer.addLayout(lay)
        outer.addLayout(side)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(9)
        lay.addWidget(label("Проверьте, что распознано", "section"))
        lay.addWidget(label("Для сумм в BB оставьте блайнд 1. Неизвестный стек и цена колла остаются пустыми. Для подтверждённого чека укажите 0.",
                            "caption", wrap=True))
        side.addWidget(label("Стол", "section"))
        self.details = label("", "caption", wrap=True)
        self.details.setFixedWidth(245)
        self.details.setTextFormat(Qt.TextFormat.RichText)
        side.addWidget(self.details)
        self.hero_pos, self.vil_pos = QComboBox(), QComboBox()
        for title, combo, value, attr in (
            ("Моя позиция", self.hero_pos, reading.hero_pos, "hero_pos"),
            ("Оппонент", self.vil_pos, reading.villain_pos, "vil_pos"),
        ):
            combo.addItem("Уточните позицию");combo.addItems(POSITIONS)
            if value:combo.setCurrentText(self.position(value))
            side.addWidget(label(title, "fieldLabel"))
            side.addWidget(combo)
        side.addWidget(label("Укажите неизвестные позиции явно. Для расчёта UTG+1, UTG+2 и LJ "
                             "приближены к UTG. Разбор учитывает одного оппонента.", "caption", wrap=True))
        side.addStretch()
        self.show_table()
        self.preview = preview = QLabel()
        preview.setPixmap(self._annotated(image))
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(preview)
        row = QHBoxLayout()
        row.setSpacing(24)
        for title, cards, slots in (("Рука", reading.hero, 2), ("Борд", reading.board, 5)):
            col = QVBoxLayout()
            col.setSpacing(6)
            col.addWidget(label(title, "fieldLabel"))
            r = CardRow(52, slots)
            if slots == 2:
                self.hand_row = r
            else:
                self.board_row = r
            r.set_cards(cards)
            col.addWidget(r)
            row.addLayout(col)
        col = QVBoxLayout()
        col.setSpacing(6)
        col.addWidget(label("Банк", "fieldLabel"))
        self.pot = NumberField(reading.pot or 0.0, maximum=1e9)
        if reading.pot is None:
            self.pot.clear()
            self.pot.setPlaceholderText("не прочитан")
        self.pot.setFixedWidth(120)
        col.addWidget(self.pot)
        col.addStretch()
        row.addLayout(col)
        row.addStretch()
        lay.addLayout(row)
        fields = QHBoxLayout()
        self.stack, self.call, self.blind = NumberField(maximum=1e9), NumberField(maximum=1e9), NumberField(1, 1e9)
        for title, field, value in (("Стек", self.stack, reading.stack), ("Колл", self.call, reading.to_call),
                                    ("1 BB", self.blind, reading.raw_blind or reading.blind)):
            field.setText("" if value is None else f"{value:g}")
            fields.addWidget(label(title, "fieldLabel"))
            fields.addWidget(field)
        lay.addLayout(fields)
        self.units=QComboBox();self.units.addItem("Уточните единицы",None)
        for k in ("BB","chips","play_money_chips","USD","EUR","GBP","RUB"):self.units.addItem({"chips":"Фишки","play_money_chips":"Игровые фишки"}.get(k,k),k)
        self.units.setCurrentIndex(max(0,self.units.findData(reading.unit)));side.addWidget(self.units)
        self.pot_mode=QComboBox();self.pot_mode.addItem("Уточните, входят ли ставки в банк",None);self.pot_mode.addItem("Банк уже включает ставки",True);self.pot_mode.addItem("Только собранная часть банка",False)
        self.pot_mode.setCurrentIndex(0 if reading.pot_includes_bets is None else 1 if reading.pot_includes_bets else 2);side.addWidget(self.pot_mode)
        self.corrected=False
        if len(reading.pairs) > 1 or (reading.observer and reading.pairs):
            choice = QComboBox()
            if reading.observer or len(reading.pairs)>1:
                reading.hero=[];self.hand_row.set_cards([])
                choice.addItem("Выберите руку для разбора")
            choice.addItems(["Моя рука · " + " ".join(cards) for cards in reading.pairs])
            def select_hand(index):
                from . import vision
                from .table_reader import select_hand as choose
                index -= 1
                choose(reading, reading.pairs[index] if index >= 0 else [])
                self.show_table()
                if reading.hero_pos:
                    self.hero_pos.setCurrentText(self.position(reading.hero_pos))
                if reading.villain_pos:
                    self.vil_pos.setCurrentText(self.position(reading.villain_pos))
                self.hand_row.set_cards(reading.hero)
                preview.setPixmap(self._annotated(image))
                stack = reading.stack
                if not reading.seats and reading.scale == 1:
                    stack = vision.read_stack(vision.qimage_to_array(image), reading.cards, reading.hero)
                self.stack.setText("" if stack is None else f"{stack:g}")
            choice.currentIndexChanged.connect(select_hand)
            def clicked(event):
                from .vision_fields import nearest_pair
                pm=preview.pixmap()
                if not pm:return
                pos=event.position();x=(pos.x()-(preview.width()-pm.width())/2)*image.width()/pm.width()*reading.scale
                y=(pos.y()-(preview.height()-pm.height())/2)*image.height()/pm.height()*reading.scale
                pair=nearest_pair(reading,x,y)
                if pair:choice.setCurrentIndex(1+reading.pairs.index(pair))
            preview.mousePressEvent=clicked;preview.setToolTip("Нажмите на две открытые карты героя")
            lay.addWidget(choice)
        if reading.field_evidence:
            evidence_box=QComboBox()
            evidence_box.addItem("Проверить источник поля",None)
            for name in sorted(reading.field_evidence):evidence_box.addItem(name,name)
            self.field_fragment=QLabel();self.field_fragment.setWordWrap(True)
            self.crop_fragment=QLabel()
            def show_source():
                key=evidence_box.currentData();entries=reading.field_evidence.get(key,[])
                self.field_fragment.setText("\n".join(f"{e['source']}: {e['raw'] or e['value']}"+(f" · оценка {e['score']:.2f}" if e['score'] is not None else "") for e in entries[:5]))
                self.crop_fragment.clear()
                area=next((e["box"] for e in entries if e.get("box")),None)
                if area:
                    x,y,w,h=[int(v/reading.scale) for v in area];self.crop_fragment.setPixmap(QPixmap.fromImage(image.copy(max(0,x-3),max(0,y-3),max(10,w+6),max(10,h+6))).scaled(215,75,Qt.AspectRatioMode.KeepAspectRatio))
            evidence_box.currentIndexChanged.connect(show_source);side.addWidget(evidence_box);side.addWidget(self.field_fragment);side.addWidget(self.crop_fragment)
        from .vision_fields import conflicts
        from PySide6.QtWidgets import QCheckBox
        self.resolve_conflicts=QCheckBox("Сверил конфликтующие кандидаты с исходным снимком")
        self.resolve_conflicts.setVisible(bool(conflicts(reading)));side.addWidget(self.resolve_conflicts)
        notes = list(reading.notes)
        if reading.cards and min(c.score for c in reading.cards) < 0.6:
            low = ", ".join(c.card for c in reading.cards if c.score < 0.6)
            notes.append(f"Неуверенно распознаны: {low}")
        if reading.others and not reading.observer:
            notes.append(f"Другие открытые карты на столе (не учитываются): {' '.join(reading.others)}")
        if reading.pot is None and reading.board:
            notes.append("Банк прочитать не удалось — впишите его сами")
        if notes:
            lay.addWidget(label("\n".join(notes), "caption", wrap=True))
        buttons = QHBoxLayout()
        edit = QPushButton("Исправить карты")
        edit.clicked.connect(self.edit_cards)
        buttons.addWidget(edit)
        from . import vision_remote
        try:
            vision_remote.endpoint()
        except ValueError:
            pass
        else:
            remote = QPushButton("Сверить с Vision…")
            remote.clicked.connect(self.second_opinion)
            buttons.addWidget(remote)
        buttons.addStretch()
        cancel = QPushButton("Отмена")
        apply = QPushButton("Разобрать")
        apply.setObjectName("primary")
        cancel.clicked.connect(self.reject)
        apply.clicked.connect(self.confirm)
        buttons.addWidget(cancel)
        buttons.addWidget(apply)
        lay.addLayout(buttons)

    @staticmethod
    def position(name):
        return name if name in POSITIONS else "UTG"

    def show_table(self):
        import math
        r = self.reading
        def money(n):
            return "—" if n is None else f"{n:g}"
        html = ""
        if r.seats:
            cx = sum(s.x for s in r.seats)/len(r.seats)
            cy = sum(s.y for s in r.seats)/len(r.seats)
            display_seats=sorted(r.seats,key=lambda s: math.atan2(s.y-cy, s.x-cx))
            html = "<table width='100%'><tr><th>№</th><th>Поз.</th><th>Стек</th><th>Ставка</th></tr>"
            for seat in display_seats:
                i=r.seats.index(seat)+1
                name = ("Я " if seat.hero else "● " if seat.active else "") + (seat.position or "—")
                html += (f"<tr><td>{i}</td><td>{name}</td><td>{money(seat.stack)}</td>"
                         f"<td>{money(seat.bet)}</td></tr>")
            html += "</table>● Видны карты · BTN дилер<br>"
        if r.seats and not r.villain_pos:
            html += "<br>Уточните оппонента"
        if r.actions:
            html += "<br>" + " · ".join(escape(k.title()) + (" " + money(v) if v is not None else "")
                                        for k, v in r.actions.items())
        self.details.setText(html or "Рассадку и кнопки определить не удалось.")

    def update_cards(self, hero, board):
        self.corrected=True
        self.reading.hero, self.reading.board = list(hero), list(board)
        self.hand_row.set_cards(hero)
        self.board_row.set_cards(board)
        self.preview.setPixmap(self._annotated(self.image))

    def edit_cards(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Исправить карты")
        lay = QVBoxLayout(dlg)
        picker = CardPicker()
        picker.set_cards(self.reading.hero, self.reading.board)
        lay.addWidget(picker)
        done = QPushButton("Готово")
        done.clicked.connect(dlg.accept)
        lay.addWidget(done)
        if dlg.exec():
            self.update_cards(picker.hero, picker.board)

    def confirm(self):
        from .vision_fields import problems
        r=self.reading;r.unit=self.units.currentData();r.pot_includes_bets=self.pot_mode.currentData()
        r.conflicts_confirmed=self.resolve_conflicts.isChecked()
        r.raw_blind=self.blind.value() if self.blind.text().strip() else None
        r.blind=1 if r.unit=="BB" else r.raw_blind
        r.stack=self.stack.value() if self.stack.text().strip() else None
        r.to_call=self.call.value() if self.call.text().strip() else None
        r.pot=self.pot.value() if self.pot.text().strip() else None
        includes=r.pot_includes_bets
        if includes is False and r.pot is not None:r.pot+=sum(p.bet or 0 for p in r.seats)
        errors=problems(r)
        if any("дважды" in s for s in r.notes) and not self.corrected:errors.append("Исправьте или подтвердите конфликтующую карту через «Исправить карты».")
        if errors:
            QMessageBox.warning(self,"Требуется уточнение","\n".join(errors));return
        if (r.unit!="BB" and not self.blind.value()) or self.call.value() > r.pot:
            QMessageBox.warning(self, "Проверьте суммы", "Нужен положительный блайнд. Колл не может превышать банк.")
            return
        if len(self.reading.board) not in (0, 3, 4, 5) or len(self.reading.hero) != 2:
            QMessageBox.warning(self, "Проверьте карты", "Выберите две карты руки и 0, 3, 4 или 5 карт борда.")
            return
        if self.hero_pos.currentText() not in POSITIONS or self.vil_pos.currentText() not in POSITIONS or self.hero_pos.currentText() == self.vil_pos.currentText():
            QMessageBox.warning(self, "Проверьте позиции", "Выберите разные позиции.")
            return
        r.hero_pos=self.hero_pos.currentText();r.villain_pos=self.vil_pos.currentText()
        if includes is False:
            # Commit the conversion only after all checks pass. A second
            # attempt following a position error must not add wagers twice.
            r.pot_includes_bets = True
            self.pot_mode.setCurrentIndex(self.pot_mode.findData(True))
            self.pot.setValue(r.pot)
        self.accept()

    def second_opinion(self):
        from . import vision_remote
        from PySide6.QtCore import QBuffer, QIODevice
        from urllib.parse import urlsplit
        host = urlsplit(vision_remote.endpoint()).netloc
        if QMessageBox.question(self, "Сверить с Vision",
                f"Отправить весь снимок, включая имена и чат, на {host}? "
                "Прочитанные поля заменят текущие значения перед проверкой.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        self.image.save(buf, "PNG")
        png = bytes(buf.data())
        est = image_task(self, "Проверка через Vision…", lambda: vision_remote.inspect_png(png))
        if est is None:
            return
        r = self.reading
        hero = est.hero if est.hero is not None else r.hero
        board = est.board if est.board is not None else r.board
        if len(set(hero + board)) != len(hero + board):
            QMessageBox.warning(self, "Конфликт карт", "В руке и на борде есть одинаковые карты.")
            return
        self.update_cards(hero, board)
        for field, value in ((self.pot, est.pot), (self.call, est.to_call), (self.stack, est.stack),
                             (self.blind, est.blind)):
            if value is not None:
                field.setValue(value)
        if est.hero_pos:
            self.hero_pos.setCurrentText(est.hero_pos)
        if est.villain_pos:
            self.vil_pos.setCurrentText(est.villain_pos)

    def _annotated(self, image: QImage) -> QPixmap:
        pal = current()
        pm = QPixmap.fromImage(image)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i, seat in enumerate(self.reading.seats, 1):
            size = max(16, image.width() / 40)
            rect = QRectF(seat.x / self.reading.scale - 3*size, seat.y / self.reading.scale - size/2, size, size)
            p.setBrush(QColor(pal.accent if seat.hero else "#333841"))
            p.setPen(QColor("#FFFFFF"))
            p.drawEllipse(rect)
            p.setFont(font(int(size*.56), QFont.Weight.Bold))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(i))
        hero, board = set(self.reading.hero), set(self.reading.board)
        for c in self.reading.cards:
            col = QColor(pal.accent) if c.card in hero else QColor("#FF9F0A") if c.card in board else QColor("#8E8E93")
            x, y, _w, _h = c.box
            k = 1 / self.reading.scale
            if self.reading.seats:
                rect = QRectF(*(v * k for v in c.blob_box))
            else:
                rect = QRectF(x * k - 0.08 * c.height * k, y * k - 0.06 * c.height * k,
                              0.72 * c.height * k, c.height * k)
            p.setPen(QPen(col, max(2.0, image.width() / 500)))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect, 4, 4)
            p.setFont(font(max(12, int(image.width() / 70)), QFont.Weight.Bold))
            tag = c.card.replace("T", "10")
            tw = p.fontMetrics().horizontalAdvance(tag) + 10
            tag_rect = QRectF(rect.left(), rect.top() - p.fontMetrics().height() - 4, tw, p.fontMetrics().height() + 2)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(tag_rect, 4, 4)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag)
        p.end()
        return pm.scaled(QSize(720, 310), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


class AnalysisJob(QThread):
    ready = Signal(int, object, object, object, bool)

    def __init__(self, revision, state, answer, quick, parent):
        super().__init__(parent)
        from .requests import Request
        self.request=Request(state)
        self.args = revision, state, answer
        self.quick = quick

    def cancel(self):self.request.cancel()
    def run(self):
        try:
            with self.request.bind():self._evaluate()
        except Exception as exc:
            if not self.request.stopped:self.ready.emit(*self.args,exc,False)
    def _evaluate(self):
        _, state, _ = self.args
        try:
            if self.quick and state.board:
                self.ready.emit(*self.args, analyze(state, heuristic=True), True)
            self.request.check()
            early = intermediate(state)
            if early:
                self.ready.emit(*self.args, early, True)
            result = analyze(state)
        except Exception as error:
            result = error
        if not self.request.stopped:self.ready.emit(*self.args, result, False)


class TrainerTab(QWidget):
    def __init__(self):
        super().__init__()
        self.analysis: Analysis | None = None
        self.calculation = Calculation()
        self.revision = 0
        self.worker = None
        self.overlay = None
        self.pending = None
        self.interpret = self._interpret_description
        self._note_choice=None
        root = page(self)
        head, _sub = page_header("Разбор ситуации", "Выберите карты или вставьте снимок · Ctrl+V")
        self.btn_random = QPushButton("Случайная раздача")
        self.btn_clear = QPushButton("Сбросить")
        self.btn_shot = QPushButton("Из скриншота…")
        self.btn_shot.setToolTip("Распознать карты и банк на сохранённом скриншоте стола. "
                                 "Картинку можно также вставить через Ctrl+V или перетащить в окно.")
        self.btn_overlay = QPushButton("Оверлей")
        head.addWidget(self.btn_overlay, 0, Qt.AlignmentFlag.AlignBottom)
        head.addWidget(self.btn_shot, 0, Qt.AlignmentFlag.AlignBottom)
        head.addWidget(self.btn_clear, 0, Qt.AlignmentFlag.AlignBottom)
        head.addWidget(self.btn_random, 0, Qt.AlignmentFlag.AlignBottom)
        root.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(16)
        root.addLayout(body, 1)

        # --- ввод: колонка с прокруткой ---
        left = QWidget()
        left.setObjectName("scrollBody")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 6, 0)
        ll.setSpacing(16)
        self.sections = Segmented(["Карты", "Ситуация", "История"])
        self.inputs = QStackedWidget()
        self.sections.changed.connect(self.inputs.setCurrentIndex)
        ll.addWidget(self.inputs)
        box, bl = panel("Карты", margins=13, spacing=7)
        self.picker = CardPicker()
        bl.addWidget(self.picker)
        next_button = QPushButton("Указать банк и позиции →")
        next_button.setObjectName("tinted")
        next_button.clicked.connect(self.sections.buttons[1].click)
        bl.addWidget(next_button)
        self.inputs.addWidget(box)

        box, bl = panel("Ситуация", margins=13, spacing=7)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(7)
        self.line = QComboBox()
        self.line.addItem("Без истории · определить по борду и ставке", None)
        for ln, text in LINE_LABELS.items():
            self.line.addItem(("Префлоп: " if ln in PREFLOP_DECISIONS else "Постфлоп: ") + text, ln)
        self.hero_pos, self.vil_pos = QComboBox(), QComboBox()
        self.hero_pos.addItems(POSITIONS)
        self.vil_pos.addItems(POSITIONS)
        self.hero_pos.setCurrentText("BTN")
        self.vil_pos.setCurrentText("BB")
        self.pot, self.to_call, self.stack = (self._spin(v) for v in (1.5, 0, 100))
        self.blind = NumberField(1, 1e9)
        self.source_units=QComboBox();self.source_units.addItem("Фишки / валюта","chips");self.source_units.addItem("Уже в BB","BB");self.source_units.addItem("Неизвестны, уточните",None)
        self.description = QLineEdit()
        self.description.setPlaceholderText("Например: VPIP 36% за 100 рук; FOLD 55% за 40 рук")
        self.actions_edit = QLineEdit()
        self.actions_edit.setPlaceholderText("Можно оставить пустым")
        fields = [("Что было на префлопе", self.line, 0, 0, 2), ("Моя позиция", self.hero_pos, 1, 0, 1),
                  ("Позиция оппонента", self.vil_pos, 1, 1, 1), ("Банк со ставками", self.pot, 2, 0, 1),
                  ("Нужно доставить", self.to_call, 2, 1, 1), ("Эффективный стек", self.stack, 3, 0, 1),
                  ("Размер BB", self.blind, 3, 1, 1),("Единицы сумм",self.source_units,4,0,2)]
        for text, w, r, c, span in fields:
            cell = QVBoxLayout()
            cell.setSpacing(4)
            cell.addWidget(label(text, "fieldLabel"))
            cell.addWidget(w)
            grid.addLayout(cell, r, c, 1, span)
        bl.addLayout(grid)
        self.contest = None
        self.pending_table = None
        self.table_setup = QPushButton("Мультивей и турниры")
        self.table_setup.setObjectName("tinted")
        self.table_setup.clicked.connect(lambda: analysis_ui.edit_table(self))
        bl.addWidget(self.table_setup)
        for title, field, amounts in (("Банк", self.pot, (1.5, 5, 10, 20, 50)),
                                      ("Колл", self.to_call, (0, 1, 2, 5, 10)),
                                      ("Стек", self.stack, (10, 25, 50, 100, 200))):
            row = QHBoxLayout()
            row.addWidget(label(title, "fieldLabel"))
            for amount in amounts:
                button = QPushButton(f"{amount:g}")
                button.setObjectName("preset")
                button.setToolTip(f"{title} · {amount:g} BB")
                button.clicked.connect(lambda _, f=field, v=amount: f.setValue(v * self.display_bb()))
                row.addWidget(button, 1)
            bl.addLayout(row)
        bl.addWidget(label("Кнопки задают сумму в BB. Ответ всегда в BB.", "caption", wrap=True))
        self.inputs.addWidget(box)

        box, bl = panel("История ставок · необязательно", margins=13, spacing=7)
        bl.addWidget(label("Начните с флопа. Первым ходит игрок без позиции. "
                           "Суммы указывайте в единицах банка.", "caption", wrap=True))
        self.amount = NumberField(3, 1e9)
        row = QHBoxLayout()
        row.addWidget(label("Ставка или рейз до", "fieldLabel"))
        row.addWidget(self.amount)
        bl.addLayout(row)
        presets = QHBoxLayout()
        for v in (1, 2.5, 3, 6, 9, 12):
            button = QPushButton(f"{v:g} BB")
            button.setObjectName("preset")
            button.clicked.connect(lambda _, n=v: self.amount.setValue(n * self.display_bb()))
            presets.addWidget(button)
        bl.addLayout(presets)
        actions = QGridLayout()
        self.history_buttons = {}
        for i, (token, title) in enumerate((("x", "Чек"), ("c", "Колл"), ("b", "Бет"), ("r", "Рейз"),
                                            ("|", "Дальше →"), ("undo", "Отменить"))):
            button = QPushButton(title)
            self.history_buttons[token] = button
            button.clicked.connect(lambda _, t=token: self.add_action(t))
            actions.addWidget(button, i // 3, i % 3)
        bl.addLayout(actions)
        self.history_label = label("", "caption", wrap=True)
        self.actions_edit.textChanged.connect(self.describe_history)
        self.describe_history()
        bl.addWidget(self.history_label)
        bl.addWidget(self.actions_edit)
        self.scenario_button=QPushButton("Уточнить пропущенную историю…")
        self.scenario_button.clicked.connect(self.choose_scenario)
        bl.addWidget(self.scenario_button)
        bl.addWidget(label("Контекст для будущей модели", "fieldLabel"))
        bl.addWidget(self.description)
        bl.addStretch()
        self.inputs.addWidget(box)

        box, bl = panel("Самопроверка", margins=13, spacing=7)
        self.quick = Switch("Сначала эвристика")
        self.quick.setToolTip("Показать предварительную оценку, пока работает солвер")
        self.quick.setChecked(True)
        self.quiz_mode = Switch("Сначала отвечаю сам, потом смотрю разбор")
        self.quiz_mode.setChecked(False)
        bl.addWidget(self.quiz_mode)
        self.sizing = QWidget()
        sizes = QVBoxLayout(self.sizing)
        sizes.setContentsMargins(0, 0, 0, 0)
        sizes.setSpacing(6)
        line = QHBoxLayout()
        self.size_caption = label("", "caption", wrap=True)
        self.raise_amount = self._spin(0)
        self.raise_amount.setFixedWidth(100)
        self.raise_slider = QSlider(Qt.Orientation.Horizontal)
        self.raise_slider.setRange(0, 1000)
        self.raise_slider.setAccessibleName("Размер ставки или рейза до")
        self.raise_slider.setMinimumHeight(20)
        line.addWidget(self.size_caption, 1)
        line.addWidget(self.raise_amount)
        sizes.addLayout(line)
        sizes.addWidget(self.raise_slider)
        line = QHBoxLayout()
        for text, value in (("Мин.", 0), ("33%", .33), ("50%", .5), ("75%", .75),
                            ("100%", 1), ("125%", 1.25), ("Олл-ин", None)):
            b = QPushButton(text)
            b.setObjectName("plain")
            b.clicked.connect(lambda _, v=value: self._preset(v))
            line.addWidget(b)
        sizes.addLayout(line)
        bl.addWidget(self.sizing)
        self._limits = None
        self.raise_slider.valueChanged.connect(self._slide)
        self.raise_amount.textChanged.connect(self._track_amount)
        self.raise_amount.editingFinished.connect(lambda: self._set_amount(self.raise_amount.value()))
        row = QHBoxLayout()
        row.setSpacing(8)
        self.answer_btns = {}
        for key, text in (("fold", "Фолд"), ("passive", "Чек или колл"), ("aggressive", "Бет или рейз")):
            b = QPushButton(text)
            b.setObjectName("tinted" if key == "aggressive" else "")
            b.clicked.connect(lambda _=False, k=key: self.run(k))
            self.answer_btns[key] = b
            row.addWidget(b)
        bl.addLayout(row)
        self.btn_analyze = QPushButton("Показать разбор")
        self.btn_analyze.setObjectName("primary")
        ll.addWidget(box)
        ll.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(500)
        column = QVBoxLayout()
        column.addWidget(self.sections)
        column.addWidget(scroll, 1)
        self.sections.changed.connect(lambda _index: scroll.verticalScrollBar().setValue(0))
        self.summary = label("", "fieldLabel", wrap=True)
        column.addWidget(self.summary)
        controls = QHBoxLayout()
        controls.addWidget(self.quick)
        controls.addWidget(self.btn_analyze, 1)
        column.addLayout(controls)
        body.addLayout(column)

        # --- разбор ---
        right = QVBoxLayout()
        right.setSpacing(16)
        self.coach = CoachPanel("Разбор тренера", "Выставьте раздачу или нажмите «Случайная раздача»")
        right.addWidget(self.coach, 1)
        rbox, rl = panel("Диапазон оппонента")
        mrow = QHBoxLayout()
        self.matrix = RangeMatrix(21)
        self.matrix.selected.connect(lambda key: analysis_ui.inspect(self, self.analysis, key,self.coach.analysis_state) if self.analysis else None)
        mrow.addWidget(self.matrix)
        self.range_label = label("Появится после расчёта.", "caption", wrap=True)
        self.range_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        mrow.addSpacing(8)
        mrow.addWidget(self.range_label, 1)
        rl.addLayout(mrow)
        right.addWidget(rbox, 0)
        body.addLayout(right, 1)

        self.btn_analyze.clicked.connect(lambda: self.run(None))
        self.btn_random.clicked.connect(self.load_random)
        self.btn_clear.clicked.connect(self.clear)
        self.btn_shot.clicked.connect(self.open_screenshot)
        QShortcut(QKeySequence.StandardKey.Paste, self, self.paste_screenshot,
                  context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.setAcceptDrops(True)
        self.line.currentIndexChanged.connect(self._sync)
        self.picker.changed.connect(self.reset_result)
        self.quiz_mode.toggled.connect(self._sync)
        self.quiz_mode.toggled.connect(
            lambda on: QTimer.singleShot(0, self, lambda: scroll.ensureWidgetVisible(box, 0, 6)) if on else None
        )
        self.source_units.currentIndexChanged.connect(self.reset_result)
        for field in (self.actions_edit, self.blind, self.stack, self.pot, self.to_call, self.description):
            field.textChanged.connect(self.reset_result)
        for combo in (self.line, self.hero_pos, self.vil_pos):
            combo.currentIndexChanged.connect(self.reset_result)
        self._sync()
        self.update_summary()

    def update_summary(self):
        board = self.picker.board
        street = {0: "Префлоп", 3: "Флоп", 4: "Тёрн", 5: "Ривер"}.get(len(board), "Неполный борд")
        cards = " ".join(self.picker.hero + board).replace("T", "10")
        bb = self.display_bb()
        call = self.to_call.value()
        try:
            spot = self.state()
        except ValueError:
            spot = None
        if spot is not None:
            call = spot.to_call * bb
            money = f"банк {spot.pot:g} · колл {spot.to_call:g} · стек {spot.stack:g} BB"
            if spot.stack * bb < self.stack.value() - 1e-6:
                money = money.replace("стек", "эффективный стек")
        elif bb and self.stack.text() and self.to_call.text() and self.pot.text():
            money = f"банк {self.pot.value()/bb:g} · колл {call/bb:g} · стек {self.stack.value()/bb:g} BB"
        else:
            money = "Уточните суммы и единицы"
        self._sync_size(call, bb)
        self.summary.setText(f"{street}   {cards}    ·    {money}")

    def add_action(self, token):
        tokens = self.actions_edit.text().split()
        if token == "undo":
            tokens = tokens[:-1]
        elif token == "|":
            if tokens.count("|") >= max(0, len(self.picker.board)-3):
                self.history_label.setText("Для следующей улицы добавьте карту на борд")
                return
            tokens.append(token)
        elif token in ("b", "r"):
            if not self.amount.value():
                self.history_label.setText("Укажите положительную сумму")
                return
            tokens.append(f"{token}{self.amount.value():g}")
        else:
            tokens.append(token)
        self.actions_edit.setText(" ".join(tokens))

    def describe_history(self):
        names = {"x": "чек", "c": "колл", "b": "бет ", "r": "рейз до "}
        lines = []
        for street, part in zip(("Флоп", "Тёрн", "Ривер"), self.actions_edit.text().split("|")):
            actions = [names.get(t[0], t[0])+t[1:] for t in part.split()]
            lines.append(street + " · " + (" → ".join(actions) or "нет действий"))
        self.history_label.setTextFormat(Qt.TextFormat.PlainText)
        self.history_label.setText("\n".join(lines))

    @staticmethod
    def _spin(value: float) -> "NumberField":
        return NumberField(value, 1e9)

    def _sync(self) -> None:
        self.vil_pos.setEnabled(self.line.currentData() != PreflopLine.UNOPENED)
        self.sizing.setVisible(self.quiz_mode.isChecked())
        for b in self.answer_btns.values():
            b.setVisible(self.quiz_mode.isChecked())

    def _sync_size(self, call, bb):
        # Суммы в единицах ввода, рейз всегда «до», стек — за спиной.
        paid = 0
        pre = not self.picker.board
        if pre:
            paid = {"SB": .5, "BB": 1}.get(self.hero_pos.currentText(), 0) * bb
            if self.line.currentData() == PreflopLine.VS_3BET:
                paid = charts.OPEN_SIZE.get(self.hero_pos.currentText(), 2.5) * bb
            call = max(call, bb - paid)
        elif self.actions_edit.text():
            try:
                paid = self.state().hero_invested * bb
            except ValueError:
                pass
        if self.contest:
            paid = self.contest.players[0].bet * bb
            call = self.to_call.value()
        top = paid + call
        # Complete positions use the same rules as advice and the journal.
        from .betting import Bounds, from_state
        b = Bounds(paid, self.stack.value(), top, max(bb, top), complete=False)
        if bb > 0:
            try:
                b = from_state(self.state())
            except ValueError:
                pass
            else:
                b = Bounds(b.paid * bb, b.stack * bb, b.high * bb, b.increment * bb,
                           b.reopened, b.opponent, b.complete)
        top, lo, hi = b.high, b.minimum, b.maximum
        limits = lo, hi, top, self.pot.value() + call, bb
        flags = b.can_raise, b.complete
        if limits == self._limits and flags == getattr(self, '_limit_flags', None):
            return
        self._limits, self._limit_flags = limits, flags
        enabled = b.can_raise and bb > 0
        self.sizing.setEnabled(enabled)
        self.raise_slider.setEnabled(enabled and hi > lo)
        button = self.answer_btns["aggressive"]
        button.setEnabled(enabled)
        button.setText("Олл-ин" if lo == hi else "Рейз" if top else "Бет")
        unit = "BB" if bb == 1 else "фишек"
        prefix = "Рейз до" if top else "Ставка"
        note = "" if b.complete else " · история неполная"
        self.size_caption.setText(f"{prefix} · {lo:g} – {hi:g} {unit}{note}" if enabled else "Повышение недоступно")
        self._preset(.5)

    def _set_amount(self, amount):
        lo, hi, *_ = self._limits
        text = f"{min(hi, max(lo, amount)):.6f}".rstrip("0").rstrip(".")
        if self.raise_amount.text() != text:
            self.raise_amount.setText(text)
        elif not self.raise_amount.signalsBlocked():
            self._track_amount()

    def _preset(self, fraction):
        _, hi, top, pot, _ = self._limits
        self._set_amount(hi if fraction is None else top + fraction * pot)

    def _slide(self, value):
        lo, hi, _, _, bb = self._limits
        # Более мелкий шаг у минимума даже при глубоких стеках.
        amount = lo + (hi - lo) * (value / 1000) ** 2
        if bb and 0 < value < 1000:
            amount = round(amount * 10 / bb) * bb / 10
        self.raise_amount.blockSignals(True)
        self._set_amount(amount)
        self.raise_amount.blockSignals(False)

    def _track_amount(self):
        lo, hi, *_ = self._limits
        amount = min(hi, max(lo, self.raise_amount.value()))
        self.raise_slider.blockSignals(True)
        self.raise_slider.setValue(round(1000 * ((amount - lo) / (hi - lo)) ** .5) if hi > lo else 0)
        self.raise_slider.blockSignals(False)

    def set_contest(self, obj):
        self._ledger_input_unit=None
        self.pending_table = None
        self.contest = obj
        if obj:
            name = "ICM" if obj.payouts else "Турнир" if obj.tournament else "Мультивей"
            self.table_setup.setText(f"{name} · {sum(p.active for p in obj.players)} в игре · изменить")
        else:
            self.table_setup.setText("Мультивей и турниры")
        self.reset_result()

    def display_bb(self):
        return 1. if self.source_units.currentData()=="BB" else self.blind.value()

    def _input_signature(self):
        # UI fields cannot encode partial actors, folded seats' history or all
        # original numeric precision. Retain the imported state until an edit.
        return (
            tuple(self.picker.hero), tuple(self.picker.board),
            self.hero_pos.currentText(), self.vil_pos.currentText(), self.line.currentIndex(),
            self.source_units.currentIndex(), self.blind.value(), self.stack.value(),
            self.pot.value(), self.to_call.value(), self.actions_edit.text().strip(),
            self.contest.model_dump() if self.contest else None,
        )

    def _snapshot_limits(self, state, bb):
        """One active opponent in a cash screenshot still supplies a stack and bet."""
        reading = getattr(self, "_raw_reading", None)
        if not reading or state.contest:
            return state
        seats = [p for p in reading.seats if p.hero]
        others = [p for p in reading.seats if p.active and not p.hero]
        if len(others) != 1 or len(seats) != 1:
            return state
        hero, other = seats[0], others[0]
        if reading.hero != state.hero_cards or reading.board != state.board:
            return state
        # Explicitly entered actions supersede inferred street contributions.
        explicit = any(street == state.street for street, _, _ in state.history)
        paid = state.hero_invested if explicit else (hero.bet or 0.) / bb
        due = state.to_call
        if not state.board:
            if other.stack is None or other.bet is None or hero.bet is None:
                return state
            from .state import Contest, TablePlayer
            price = max(0., other.bet / bb - paid)
            if abs(min(price, state.stack) - min(due, state.stack)) > 1e-6:
                raise ValueError("Цена колла не совпадает с префлоп-ставками на снимке.")
            if other.stack == 0 and not price:
                raise ValueError("Соперник в олл-ине, решений больше нет")
            if paid + other.bet / bb > state.pot + 1e-6:
                raise ValueError("Включите префлоп-ставки в сумму банка.")
            villain_pos = state.villain_pos or self.vil_pos.currentText()
            ledger = Contest(players=[
                TablePlayer(name=hero.nickname or state.hero_pos, pos=state.hero_pos,
                            stack=state.stack, bet=paid),
                TablePlayer(name=other.nickname or villain_pos, pos=villain_pos,
                            stack=other.stack / bb, bet=other.bet / bb),
            ])
            return state.model_copy(update=dict(preflop_table=ledger, hero_invested=paid,
                                                to_call=min(price, state.stack)))
        if not explicit and other.bet is not None:
            price = max(0., other.bet / bb - paid)
            if abs(due - min(price, state.stack)) < 1e-6:
                due = price  # The displayed call may already be capped by the stack.
            elif abs(due - price) > 1e-6:
                raise ValueError("Цена колла не совпадает со ставками на снимке. Проверьте вклады или укажите историю.")
        if other.stack == 0 and due == 0:
            raise ValueError("Соперник в олл-ине, решений больше нет")
        effective = state.stack if other.stack is None else min(state.stack, other.stack / bb + due)
        if state.pot <= due + 2 * paid:
            raise ValueError("Проверьте банк и текущие ставки обоих игроков на снимке")
        from .betting import effective_hu
        return effective_hu(state.model_copy(update=dict(stack=effective, hero_invested=paid, to_call=due)))

    def state(self) -> GameState:
        if self.pending_table:
            raise ValueError(
                "На снимке не все места читаются. Уточните состав, стеки и ставки в «Мультивей и турниры»."
            )
        if self.source_units.currentData() is None:raise ValueError("Уточните единицы: суммы в BB или фишках.")
        if not self.stack.text().strip():raise ValueError("Стек неизвестен. Укажите остаток героя.")
        if not self.to_call.text().strip() and not self.actions_edit.text().strip():raise ValueError("Цена колла неизвестна. При доступном чеке укажите 0.")
        line = self.line.currentData()
        bb = 1. if self.source_units.currentData()=="BB" else self.blind.value()
        if not bb:
            raise ValueError("Размер большого блайнда должен быть больше нуля")
        if line is None:
            if self.picker.board:
                line = PreflopLine.HERO_OPEN_VILLAIN_CALL if self.hero_pos.currentIndex() < self.vil_pos.currentIndex() else PreflopLine.VILLAIN_OPEN_HERO_CALL
            elif self.to_call.value() > bb or self.hero_pos.currentText() == "BB":
                line = PreflopLine.VS_OPEN
            else:
                line = PreflopLine.UNOPENED
        def field_bb(attr,widget):
            reading=getattr(self,"_raw_reading",None)
            if reading and self.source_units.currentData()=="BB":
                key=attr
                if attr=="hero_stack":
                    ix=next((i for i,p in enumerate(reading.seats) if p.hero),None)
                    if ix is not None:key=f"seat.{ix}.stack"
                original={"pot":reading.pot,"call":reading.to_call,"hero_stack":reading.stack}[attr]
                if original is not None and abs(original-widget.value())<1e-8:
                    from .vision_fields import amount_bb
                    for e in reversed(reading.field_evidence.get(key,[])):
                        if e.get("source")=="локальный OCR" and e.get("unit") not in (None,"BB") and e.get("raw"):
                            n=amount_bb(e["raw"],self.blind.value(),e["unit"])
                            if n is not None:return n
            return widget.value()/bb
        base = dict(
            calculation=self.calculation, infer_line=self.line.currentData() is None,
            hero_cards=self.picker.hero, board=self.picker.board, hero_pos=self.hero_pos.currentText(),
            villain_pos=None if line == PreflopLine.UNOPENED else self.vil_pos.currentText(),
            preflop_line=line, pot=field_bb("pot",self.pot), to_call=field_bb("call",self.to_call), stack=field_bb("hero_stack",self.stack))
        text = self.actions_edit.text().strip()
        original = getattr(self, "_imported_state", None)
        if original is not None and self._input_signature() == self._imported_signature:
            return original.model_copy(deep=True, update={"calculation": self.calculation})
        if original and original.hero_pos == base["hero_pos"] and original.villain_pos == base["villain_pos"]:
            base["in_position_override"] = original.in_position_override
        if self.contest:
            if text:
                raise ValueError("Для разбора нескольких игроков с историей используйте игровую сессию")
            table = self.contest.model_copy(deep=True)
            players = table.players
            if getattr(self,"_ledger_input_unit",None):
                ratio=self._ledger_input_unit/bb
                for p in players:
                    p.stack*=ratio;p.bet*=ratio;p.prior*=ratio;p.ante_paid*=ratio
                table.ante*=ratio
            players[0].stack = base["stack"]
            for p, pos in zip(players[:2], [base["hero_pos"], self.vil_pos.currentText()]):
                if ScreenshotDialog.position(p.pos) != pos:
                    p.pos = pos
            if base["hero_pos"] == base["villain_pos"] and players[0].pos != players[1].pos:
                base["in_position_override"] = False
            if len({p.pos for p in players}) != len(players):
                raise ValueError("Проверьте позиции в составе банка")
            extras = [(p.pos, PreflopLine.HERO_OPEN_VILLAIN_CALL) for p in players[2:] if p.active]
            base.update(contest=table, extra_villains=extras, hero_invested=players[0].bet)
        if text and not self.picker.board and not self.contest and "/" in text:
            from .state import classify_preflop
            from .betting import from_state
            tokens = text.split("/")
            if len(tokens) % 2 or any(p not in POSITIONS for p in tokens[::2]) or any(
                k not in ("fold", "call", "check", "allin") and not re.fullmatch(r"[0-9]+(?:[.][0-9]+)?bb", k)
                for k in tokens[1::2]
            ):
                raise ValueError("Проверьте запись префлопа: SB/call/BB/5.0bb")
            line, vpos = classify_preflop(text, base["hero_pos"])
            base.update(preflop_actions=text, preflop_line=line, villain_pos=vpos or self.vil_pos.currentText())
            if tokens[-2] == base["hero_pos"]:
                raise ValueError("Последнее действие совершил герой. Укажите ответ соперника")
            if "allin" in tokens[1::2]:
                raise ValueError("Для олл-ина укажите итоговый вклад в BB вместо allin")
            st = GameState(**base)
            paid = from_state(st).paid
            high = max([1., *(float(k[:-2]) for k in tokens[1::2] if k.endswith("bb"))])
            due = min(st.stack, max(0., high - paid))
            if st.to_call and abs(st.to_call - due) > 1e-6:
                raise ValueError(f"По истории нужно доплатить {due:g} BB. Проверьте сумму колла")
            base.update(hero_invested=paid, to_call=due)
            return GameState(**base)
        if not text:
            return self._snapshot_limits(GameState(**base), bb)
        state = GameState(**base)
        history, amounts, hero_inv = parse_actions(text, len(self.picker.board), state.in_position)
        if history and history[-1][0] == state.street:
            _, actor, kind = history[-1]
            if actor == "hero" or kind == "call":
                raise ValueError("Закончите историю перед своим ходом")
            due = max(0, amounts[-1] - hero_inv)
            if self.to_call.value() and abs(self.to_call.value() - due) > 1e-6:
                raise ValueError(f"По истории нужно доставить {due:g}. Проверьте сумму колла")
            base["to_call"] = due / bb
        if base["pot"] <= base["to_call"] + 2 * hero_inv / bb:
            raise ValueError("Включите ставки обоих игроков в банк")
        parsed = GameState(**base, history=history, history_amounts=[v / bb for v in amounts],
                           hero_invested=hero_inv / bb)
        return self._snapshot_limits(parsed, bb)

    def choose_scenario(self):
        from PySide6.QtWidgets import QInputDialog
        from .solver import scenarios
        try:s=self.state()
        except ValueError as exc:
            self._error(str(exc));return
        if not scenarios.needed(s):
            self._error("Нет пропущенных улиц для восстановления.");return
        info=scenarios.reconstruct(s)
        rows=[r for r in info["scenarios"] if not r["approximate_range"]]
        if not rows:
            self._error("Нет совместимых сценариев с отдельным диапазоном для подтверждения. Проверьте банк и вложения.");return
        choices=[f"{i+1}. {r['label']} ({r['weight']:.0%})" for i,r in enumerate(rows)]
        label,ok=QInputDialog.getItem(self,"Уточнить историю","Выберите только известную вам линию:",choices,0,False)
        if ok:self.set_state(scenarios.apply(s,rows[choices.index(label)]))

    def set_state(self, s: GameState) -> None:
        self._imported_state = self._raw_reading = None
        self.set_contest(s.contest.model_copy(deep=True) if s.contest else None)
        self.source_units.setCurrentIndex(0)
        self.blind.setValue(1)
        self.sections.buttons[0].click()
        self.picker.set_cards(s.hero_cards, s.board)
        self.line.setCurrentIndex(0 if s.infer_line else self.line.findData(s.preflop_line))
        self.hero_pos.setCurrentText(s.hero_pos)
        if s.villain_pos:
            self.vil_pos.setCurrentText(s.villain_pos)
        self.pot.setValue(s.pot)
        self.to_call.setValue(s.to_call)
        self.stack.setValue(s.stack)
        text=s.preflop_actions or "" if not s.board else ""
        if s.board and s.history:
            lookup={"check":"x","call":"c","bet":"b","raise":"r"}
            parts=[]
            for street in ("flop","turn","river")[:len(s.board)-2]:
                parts.append(" ".join(lookup[k]+(f"{s.history_amounts[i]:g}" if k in ("bet","raise") and i<len(s.history_amounts) else "")
                                      for i,(st,_,k) in enumerate(s.history) if st==street and k in lookup))
            text=" | ".join(parts)
        self.actions_edit.setText(text)
        self._imported_signature = self._input_signature()
        self._imported_state = s.model_copy(deep=True)
        self.reset_result()

    # ---------- скриншот ----------

    def open_screenshot(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Скриншот стола", "", "Картинки (*.png *.jpg *.jpeg *.bmp *.webp)")
        if path:
            self.load_screenshot(QImage(path))

    def paste_screenshot(self) -> None:
        img = QApplication.clipboard().image()
        if not img.isNull():
            self.load_screenshot(img)
        elif QApplication.focusWidget() is self.actions_edit:
            self.actions_edit.paste()
        elif isinstance(QApplication.focusWidget(), QLineEdit):
            QApplication.focusWidget().paste()

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasImage() or e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        md = e.mimeData()
        img = md.imageData() if md.hasImage() else QImage(md.urls()[0].toLocalFile()) if md.hasUrls() else QImage()
        if isinstance(img, QImage) and not img.isNull():
            self.load_screenshot(img)

    def load_screenshot(self, image: QImage, ask: bool = True):
        """Распознать скриншот и, после проверки в окне, перенести карты и банк в форму."""
        from . import vision
        if image.isNull():
            self._error("Не удалось открыть картинку")
            return None
        def recognize():
            return vision.read(vision.qimage_to_array(image))
        reading = image_task(self, "Распознаю карты, позиции и суммы…", recognize) if ask else recognize()
        if reading is None:
            return None
        dialog = ScreenshotDialog(image, reading, self)
        if not reading.blind:dialog.blind.clear()
        self.last_dialog = dialog
        if ask and dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        reading.stack = dialog.stack.value() if dialog.stack.text() else None
        reading.to_call = dialog.call.value() if dialog.call.text() else None
        self.blind.setText(dialog.blind.text())
        self.hero_pos.setCurrentText(dialog.hero_pos.currentText())
        self.vil_pos.setCurrentText(dialog.vil_pos.currentText())
        self.apply_reading(reading, dialog.pot.value() if dialog.pot.text() else None)
        from .vision_fields import problems
        if ask and not problems(reading) and len(reading.hero) == 2 and self.pot.value():
            self.run(None)
        return reading

    def apply_reading(self, reading, pot: float | None) -> None:
        self._imported_state = None
        self.set_contest(None)
        self._raw_reading = reading
        if reading.hero_pos:
            self.hero_pos.setCurrentText(ScreenshotDialog.position(reading.hero_pos))
        if reading.villain_pos:
            self.vil_pos.setCurrentText(ScreenshotDialog.position(reading.villain_pos))
        stack = reading.stack
        if stack is None:
            known = [p.stack for p in reading.seats if p.hero and p.stack is not None]
            if len(known) == 1:
                stack = known[0]
        self.picker.set_cards(reading.hero, reading.board)
        self.picker.target.set_index(int(len(reading.hero) == 2))
        self.sections.buttons[1 if reading.hero else 0].click()
        self.line.setCurrentIndex(0)
        if reading.unit or reading.field_evidence:self.source_units.setCurrentIndex(1 if reading.unit=="BB" else 0 if reading.unit else 2)
        self.to_call.setText("" if reading.to_call is None else f"{reading.to_call:g}")
        self.stack.setText("" if stack is None else f"{stack:g}")
        self.pot.setText(f"{pot:g}" if pot else "")
        active = [p for p in reading.seats if p.active and not p.hero]
        if len(active) > 1 or reading.tournament:
            from .state import Contest, TablePlayer

            first = next((p for p in reading.seats if p.hero), None)
            active.sort(key=lambda p: (p.position != reading.villain_pos, -(p.bet or 0)))
            folded = [p for p in reading.seats if not p.active and not p.hero and p.stack is not None]
            unit = 1. if self.source_units.currentData()=="BB" else self.blind.value() or 1.0
            seats = [first, *active, *folded]
            if (
                first
                and active
                and len(seats) <= 9
                and (reading.stack if reading.stack is not None else first.stack or 0) > 0
                and first.position
                and all(p.position and p.stack is not None for p in seats[1:])
                and len({p.position for p in seats}) == len(seats)
            ):
                players = [
                    TablePlayer(
                        name=p.nickname or p.position,
                        pos=p.position,
                        stack=(reading.stack if p.hero and reading.stack is not None else p.stack) / unit,
                        bet=(p.bet or 0) / unit,
                        active=p.active or p.hero,
                    )
                    for p in seats
                ]
                self.vil_pos.setCurrentText(ScreenshotDialog.position(players[1].pos))
                self.set_contest(
                    Contest(players=players, tournament=reading.tournament, ante=(reading.ante or 0) / unit)
                )
                self._ledger_input_unit=unit
            else:
                self.pending_table = (
                    min(9, max(2, len(reading.seats))),
                    reading.tournament,
                    (reading.ante or 0) / unit,
                )
                self.table_setup.setText("Мультивей и турниры · уточнить места")
        self.actions_edit.clear()
        self.reset_result()
        self.coach.show_message("Уточните карты и банк", "Заполните пропуски и нажмите «Показать разбор».")
        if self.overlay and self.overlay.review:
            self.overlay.show_text("Уточните карты и банк в разборе ситуации")

    def load_random(self) -> None:
        self.set_state(random_state())

    def clear(self) -> None:
        self.actions_edit.clear()
        self._imported_state = self._raw_reading = None
        self.description.clear()
        self.source_units.setCurrentIndex(0)
        self.set_contest(None)
        self.line.setCurrentIndex(0)
        self.pot.setValue(1.5 * self.blind.value())
        self.stack.setValue(100 * self.blind.value())
        self.to_call.setValue(0)
        self.picker.set_cards([], [])
        self.picker.target.set_index(0)
        self.sections.buttons[0].click()
        self.reset_result()

    def reset_result(self) -> None:
        self.update_summary()
        self.revision += 1
        if self.worker:self.worker.cancel()
        self.pending = None
        if self.overlay and self.overlay.review:
            self.overlay.show_text("Данные изменились · нужен разбор")
        self.analysis = None
        self.coach.pill.show_status("")
        self.coach.show_analysis(None, "Ваш ход. Что будете делать?")
        self.matrix.set_data({}, None)
        self.range_label.setText("Появится после расчёта.")

    # для совместимости со скриптами проверки
    @property
    def headline(self) -> QLabel:
        return self.coach.headline

    @property
    def text(self) -> QTextBrowser:
        return self.coach.text

    def _interpret_description(self,text,state):
        from .notes_ui import choose
        from .opponent_notes import as_adjust
        player=state.villain_pos or 'Соперник';key=(text,player)
        if self._note_choice is None or self._note_choice[0]!=key:self._note_choice=(key,choose(self,text,player))
        return as_adjust(self._note_choice[1],state)

    def run(self, answer: str | None) -> None:
        try:
            st = with_context(self.state(), self.description.text(), self.interpret)
        except ValidationError as e:
            self._error("; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors()))
            return
        except ValueError as e:
            self._error(str(e))
            return
        self.reset_result()
        if answer == "aggressive":
            self._set_amount(self.raise_amount.value())
            answer = (answer, self.raise_amount.value() / self.display_bb())
            if st.board or st.contest:
                st = st.model_copy(update={"requested_size": answer[1]})
        self.pending = (self.revision, st, answer, self.quick.isChecked())
        self.coach.show_message("Считаю…")
        if self.overlay and self.overlay.review:
            self.overlay.show_text("Считаю…")
        self._start_next()

    def _start_next(self):
        if (self.worker and not self.worker.request.stopped) or not self.pending:
            return
        rev, st, answer, quick = self.pending
        self.pending = None
        if rev != self.revision:
            return
        self.worker = AnalysisJob(rev, st, answer, quick, self)
        self.worker.ready.connect(self._receive)
        job=self.worker
        self.worker.finished.connect(lambda:self._finished(job))
        self.worker.start()

    def _finished(self,job):
        job.deleteLater()
        if self.worker is not job:return
        self.worker = None
        self._start_next()

    def _receive(self, revision, st, answer, a, preliminary):
        if revision != self.revision:
            return
        if isinstance(a, Exception):
            self._error(str(a))
            return
        self.analysis = a
        note = ""
        if a.modeled:
            note = f"<p>{len(a.opponents) + 1} в игре · {escape(a.source)}</p>"
        elif st.infer_line and st.board and not st.history and a.all_actions:
            note = f"<p>Позиции · {st.hero_pos} / {st.villain_pos} · префлоп оценён по банку</p>"
        elif self.line.currentIndex() == 0:
            note = f"<p>Допущение · {LINE_LABELS.get(st.preflop_line, 'нестандартная линия')} ({st.hero_pos} / {st.villain_pos or '—'})</p>"
        if a.history_scenarios:
            ss=a.history_scenarios
            note+="<p>"+escape(ss["status"])+"</p>"
            if ss["scenarios"]:
                note+="<p>"+"<br>".join(f"{r['weight']:.0%} · {escape(r['label'])}" for r in ss["scenarios"])+f"<br>Остальные: {ss['other']:.0%}</p>"
        headline = a.headline
        if self.display_bb() != 1 and a.action in ("bet", "raise", "call", "allin"):
            amount = st.stack + st.hero_invested if a.action == "allin" else a.amount
            if amount is not None:
                headline += f" · {amount * self.display_bb():g} фишек"
        if isinstance(answer, tuple):
            answer, size = answer
            note += f"<p>Ваш выбор · {'рейз до' if st.to_call or not st.board else 'бет'} {size:g} BB"
            if not preliminary:
                target = self._limits[1] / self.display_bb() if a.action == "allin" else a.amount
                if a.action in ("bet", "raise", "allin") and target is not None and abs(target-size) > 1e-5:
                    answer = "different_size"
                if a.all_actions:
                    for move, amount, freq, ev in a.all_actions:
                        if move in ("bet", "raise", "allin") and amount is not None and abs(amount-size) < 1e-5:
                            if a.has_frequencies:
                                note += f" · частота {freq:.1%}"
                            note += f" · EV {ev:+.2f} {a.unit}"
                            break
                    else:
                        note += " · этот размер отдельно не рассчитывался"
            note += "</p>"
        self.coach.show_analysis(a, headline, extra=note, state=st)
        status = "Эвристика · считаю…" if preliminary else "Солвер" if a.all_actions else "Эвристика" if st.board else "Префлоп"
        style = "accent"
        if a.modeled:
            status = "ICM" if a.unit != "BB" else "Модель EV"
        if preliminary and a.all_actions:
            status = "Уточняю EV…"
        if not preliminary and a.converged is False:
            status,style="Лимит итераций","warn"
        if self.overlay and self.overlay.review:
            self.overlay.show_advice(headline, a, status, style)
        self.matrix.set_data(ranges.matrix(a.villain), charts.hand_key(st.hero_cards))
        if a.villain:
            self.range_label.setText(f"{a.villain.label[:1].upper()}{a.villain.label[1:]}.\n\n"
                                     f"Комбинаций: {len(a.villain.combos)}.\nОранжевая рамка — ваша рука.")
        else:
            self.range_label.setText("До вас все сбросили — оппонента пока нет.")
        if answer is None or preliminary:
            self.coach.pill.show_status(status, style)
            return
        kind = {"fold": "fold", "check": "passive", "call": "passive"}.get(a.action, "aggressive")
        if answer == "different_size":
            self.coach.pill.show_status("Действие совпало, размер другой", "neutral")
            return
        ok = kind == answer
        self.coach.pill.show_status("Совпало с тренером" if ok else "Тренер сыграл бы иначе", "good" if ok else "bad")

    def _error(self, msg: str) -> None:
        self.reset_result()
        self.coach.pill.show_status("Проверьте ввод", "warn")
        self.coach.show_message("Не получается посчитать", msg)
        if self.overlay and self.overlay.review:
            self.overlay.show_text(msg)


# ---------- игра ----------

class GameTab(QWidget):
    """Стол на 2–9 игроков: решение на каждой улице и комментарий тренера."""

    def __init__(self):
        super().__init__()
        self.game = Game(n_players=6, styles="random")
        self.hands = 0
        self.total = 0.0
        self.counted = False
        self.revealed = False
        self.sync = False          # True — считать прямо в потоке окна (для скриптов и тестов)
        self.busy = False
        self._job = None
        self._hint = None          # совет тренера на текущий ход (считается один раз)
        root = page(self)
        head, self.score = page_header("Игра", "")
        self.count = QComboBox()
        for n in range(2, 10):
            self.count.addItem(f"{n} игроков" if n > 4 else f"{n} игрока", n)
        self.count.setCurrentIndex(4)
        self.style = QComboBox()
        self.style.addItem("Случайные характеры", "random")
        for st in STYLES.values():
            self.style.addItem(f"Все: {st.name.lower()}", st.key)
        self.btn_reveal = QPushButton("Показать характеры")
        self.btn_reveal.setObjectName("plain")
        for w in (self.btn_reveal, self.count, self.style):
            head.addWidget(w, 0, Qt.AlignmentFlag.AlignBottom)
        root.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(16)
        root.addLayout(body, 1)
        left = QVBoxLayout()
        left.setSpacing(14)
        body.addLayout(left, 1)
        self.table = TableView()
        left.addStretch(1)
        left.addWidget(self.table)
        self.actions = QGridLayout()
        self.actions.setSpacing(8)
        actions_row = QHBoxLayout()
        actions_row.addStretch()
        actions_row.addLayout(self.actions)
        actions_row.addStretch()
        left.addLayout(actions_row)
        self.waiting = label("", "caption")
        self.waiting.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left.addWidget(self.waiting)
        left.addStretch(1)
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        bottom.addStretch()
        self.btn_overlay = QPushButton("Оверлей")
        self.btn_overlay.setToolTip("Компактное окно тренера поверх остальных окон")
        self.btn_hint = QPushButton("Подсказка")
        self.btn_new = QPushButton("Новая раздача")
        self.btn_new.setObjectName("primary")
        for b in (self.btn_overlay, self.btn_hint, self.btn_new):
            bottom.addWidget(b)
        left.addLayout(bottom)
        self.overlay = Overlay()
        self.btn_overlay.clicked.connect(self.toggle_overlay)

        right_w = QWidget()
        right_w.setFixedWidth(360)
        right = QVBoxLayout(right_w)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(16)
        self.coach = CoachPanel("Тренер", "Сделайте ход — тренер прокомментирует решение")
        right.addWidget(self.coach, 3)
        pbox, pl = panel("Соперники")
        self.use_profile = Switch("Тренер учитывает их профили")
        self.use_profile.setChecked(True)
        self.adaptive = Switch("Боты подстраиваются под меня")
        pl.addWidget(self.use_profile)
        pl.addWidget(self.adaptive)
        self.profile = text_view()
        self.profile.setFixedHeight(120)
        pl.addWidget(self.profile)
        right.addWidget(pbox, 0)
        lbox, lbl = panel("Ход раздачи")
        self.log = text_view()
        self.log.setFixedHeight(104)
        lbl.addWidget(self.log)
        right.addWidget(lbox, 0)
        body.addWidget(right_w)

        self.btn_new.clicked.connect(self.new_hand)
        self.btn_hint.clicked.connect(self.hint)

        self.count.currentIndexChanged.connect(self.reseat)
        self.style.currentIndexChanged.connect(self.reseat)
        self.use_profile.toggled.connect(lambda on: setattr(self.game, "use_profile", on))
        self.adaptive.toggled.connect(lambda on: setattr(self.game, "adaptive", on))
        self.btn_reveal.clicked.connect(self.reveal)
        self.overlay.live.toggled.connect(lambda _on: self.update_overlay())
        theme.changed.connect(self.refresh)
        self.refresh()

    # для совместимости со скриптами проверки
    @property
    def verdict(self) -> QLabel:
        return self.coach.headline

    def _run(self, fn, done, wait_text: str) -> None:
        """Выполнить fn в фоне и затем done(результат); пока считается — кнопки выключены."""
        if self.busy:
            return
        if self.sync:
            done(fn())
            return
        self.busy = True
        self.waiting.setText(wait_text)
        self._set_enabled(False)
        job = _Job(fn, self)

        def finish() -> None:
            self.busy = False
            self.waiting.setText("")
            self._set_enabled(True)
            done(job.result)

        job.finished.connect(finish)
        self._job = job
        job.start()

    def _set_enabled(self, on: bool) -> None:
        for w in (self.btn_new, self.btn_hint, self.count, self.style, self.use_profile, self.adaptive):
            w.setEnabled(on)
        for i in range(self.actions.count()):
            w = self.actions.itemAt(i).widget()
            if w:
                w.setEnabled(on)

    def reseat(self) -> None:
        """Сменить число игроков или характеры: профили и счёт начинаются заново."""
        self.revealed = False
        n, style = self.count.currentData(), self.style.currentData()

        def done(_r) -> None:
            self.hands, self.total = 0, 0.0
            self.new_hand_ui()

        self._run(lambda: self.game.setup(n, style), done, "Рассаживаю игроков…")

    def reveal(self) -> None:
        self.revealed = True
        self.refresh()

    def toggle_overlay(self) -> None:
        if self.overlay.isVisible() and self.overlay.mode == "game":
            self.overlay.hide()
            return
        self.overlay.mode = "game"
        self.overlay.show()
        self.overlay.raise_()
        self.update_overlay()

    def update_overlay(self) -> None:
        """Оверлей показывает оценку последнего решения, а при включённом переключателе — совет на текущий ход."""
        if not self.overlay.isVisible() or self.overlay.mode != "game":
            return
        g = self.game
        if not g.finished and self.overlay.live.isChecked():
            if self._hint is None:
                self.overlay.show_text("Считаю…")
                self.hint()                      # посчитается в фоне и вернётся сюда
                return
            self.overlay.show_advice(self._hint.headline, self._hint, "Совет", "accent")
        elif g.last is not None:
            d = g.last
            self.overlay.show_advice(d.advice.headline, d.advice, "Верно" if d.matched else f"Вы: {d.chosen}",
                                     "good" if d.matched else "bad")
        else:
            self.overlay.show_text("Ваш ход" if not g.finished else g.result)

    def new_hand(self) -> None:
        self._run(self.game.new_hand, lambda _r: self.new_hand_ui(), "Соперники думают…")

    def new_hand_ui(self) -> None:
        self.counted = False
        self._hint = None
        self.coach.pill.show_status("")
        self.coach.show_analysis(None)
        self.refresh()

    def hint(self) -> None:
        if self.game.finished:
            return

        def done(a) -> None:
            self._hint = a
            self.coach.pill.show_status("Подсказка", "accent")
            self.coach.show_analysis(a, state=self.game.state(H))
            self.update_overlay()

        if self._hint is not None:
            done(self._hint)
        else:
            self._run(lambda: self.game.advice(H), done, "Тренер считает…")

    def act(self, opt) -> None:
        g = self.game
        before = g.state(H)

        def done(_r) -> None:
            self._hint = None
            d = g.last
            street = STREET_RU[d.street]
            if d.matched:
                self.coach.pill.show_status(f"{street}: верно", "good")
                self.coach.show_analysis(d.advice, f"{d.chosen} — как у тренера", state=before)
            else:
                self.coach.pill.show_status(f"{street}: вы — {d.chosen}", "bad")
                self.coach.show_analysis(d.advice, f"Тренер: {d.advice.headline}", state=before)
            self.refresh()

        self._run(lambda: g.hero_act(opt), done, "Соперники думают…")

    def refresh(self) -> None:
        g = self.game
        pal = current()
        while self.actions.count():
            w = self.actions.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        options = g.options()
        cols = (len(options) + 1) // 2 if len(options) > 6 else 6
        for index, opt in enumerate(options):
            words = opt.label.split()
            is_size = opt.kind == "raise" and words[0] == "Бет" and len(words) == 3
            if is_size:
                text = f"Бет {words[1]}\n{words[2]} bb"
            elif opt.kind in ("raise",) and words[-1].replace(".", "", 1).isdigit():
                text = f"{' '.join(words[:-1])}\n{words[-1]} bb"
            else:
                text = opt.label
            b = QPushButton(text)
            b.setObjectName("tinted" if opt.kind == "raise" else "")
            b.setMinimumHeight(46)
            b.setMinimumWidth(64 if is_size else 84)
            b.setStyleSheet("padding: 5px 12px; border-radius: 10px; font-size: 13px;")
            b.setEnabled(not self.busy)
            b.clicked.connect(lambda _=False, o=opt: self.act(o))
            self.actions.addWidget(b, index // cols, index % cols)
        if not self.busy:
            self.waiting.setText(g.result if g.finished else "")
        self.btn_hint.setEnabled(not g.finished and not self.busy)
        hidden = self.style.currentData() == "random" and not self.revealed
        self.btn_reveal.setVisible(hidden)
        self.table.set_game(g, not hidden)
        lines = []
        for entry in g.log:
            muted = entry.startswith(("Префлоп", "Флоп", "Тёрн", "Ривер")) and "Вы" not in entry
            lines.append(f'<p style="margin:0 0 3px 0; color:{pal.secondary if muted else pal.text};">{escape(entry)}</p>')
        self.log.setHtml("".join(lines))
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
        if g.finished and not self.counted:
            self.counted = True
            self.hands += 1
            self.total += g.net
            if g.decisions:
                ok = sum(d.matched for d in g.decisions)
                items = [(d.matched, f"{STREET_RU[d.street]}: вы — {d.chosen}; тренер — {d.advice.headline}")
                         for d in g.decisions]
                self.coach.add_extra(summary_html(items, f"Итог раздачи: по совету {ok} из {len(g.decisions)}", g.result))
        self.score.setText(f"Сыграно раздач: {self.hands} · итог {self.total:+g} bb" if self.hands
                           else "Тренер оценивает каждое ваше решение")
        notes = []
        for i, p in enumerate(g.players):
            if i == H:
                continue
            tag = p.stats.adjust().label
            tag_html = (f'<span style="color:{pal.accent}; font-weight:600;">{escape(tag)}</span>' if tag
                        else f'<span style="color:{pal.tertiary};">пока без выводов</span>')
            notes.append(f'<p style="margin:0 0 7px 0;"><span style="font-weight:600;">{escape(p.name)}</span> · '
                         f'{tag_html}<br><span style="color:{pal.secondary}; font-size:12px;">'
                         f'{escape(p.stats.summary())}</span></p>')
        self.profile.setHtml("".join(notes))
        self.update_overlay()


class Overlay(QWidget):
    """Компактное окно тренера поверх остальных окон. Разбор своего стола или сохранённого снимка."""

    dropped = Signal(QImage)
    editRequested=Signal()
    sources = ("session", "trainer", "game")

    def __init__(self):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAcceptDrops(True)
        self.setMinimumWidth(295);self.setMaximumWidth(590);self.resize(390,260)
        self.geometry_store=QSettings('PokerTrainer','Overlay');self.first_show=True
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(label("⠿  Тренер", "caption"))
        self.pill = Pill()
        head.addWidget(self.pill)
        head.addStretch()
        close = QPushButton("Закрыть")
        close.setObjectName("plain")
        close.clicked.connect(self.hide)
        head.addWidget(close)
        lay.addLayout(head)
        self.source = Segmented(["Сессия", "Разбор", "Игра"])
        lay.addWidget(self.source)
        self.headline = label("—", "section", wrap=True)
        self.headline.setStyleSheet("font-size:17px;")
        self.bar = EquityBar()
        self.body = label("", "caption", wrap=True)
        self.live = Switch("Подсказывать до хода")
        lay.addWidget(self.headline)
        lay.addWidget(self.bar)
        lay.addWidget(self.body)
        lay.addWidget(self.live)
        row = QHBoxLayout()
        self.shot = QPushButton("Скриншот…")
        self.paste = QPushButton("Вставить")
        self.calculate = QPushButton("Рассчитать")
        self.calculate.setObjectName("primary")
        self.paste.setToolTip("Вставить скриншот из буфера · Ctrl+V")
        self.shot.setToolTip("Откройте файл или перетащите снимок в оверлей")
        QShortcut(QKeySequence.StandardKey.Paste, self, self.paste.click)
        QShortcut(QKeySequence.StandardKey.Close, self, self.hide)
        for button in (self.shot, self.paste, self.calculate):
            row.addWidget(button)
        lay.addLayout(row)
        self.context_line=label("","caption",wrap=True);lay.addWidget(self.context_line)
        self.alternatives = label("", "caption", wrap=True)
        self.alternatives.hide()
        for field in (self.headline, self.body, self.alternatives, self.context_line):
            field.setTextFormat(Qt.TextFormat.PlainText)
        self.toggle_ev=QPushButton("Альтернативы и EV");self.toggle_ev.setCheckable(True)
        self.toggle_ev.toggled.connect(lambda on:(self.alternatives.setVisible(on),self._fit()))
        self.edit_source=QPushButton("Исправить ввод");self.edit_source.clicked.connect(self.editRequested)
        sub=QHBoxLayout();sub.addWidget(self.edit_source);sub.addWidget(self.toggle_ev);lay.addLayout(sub);lay.addWidget(self.alternatives)
        self._drag = None
        self.mode = "game"
        theme.changed.connect(self.update)

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, name):
        self._mode = name
        self.source.set_index(self.sources.index(name))
        self.live.setVisible(name == 'game');self.edit_source.setVisible(name!='game')
        self.calculate.setVisible(name != "game")
        self.calculate.setEnabled(True)
        self.shot.setEnabled(True)
        self.paste.setEnabled(True)

    @property
    def review(self):
        return self.mode == "trainer"

    @review.setter
    def review(self, value):
        self.mode = "trainer" if value else "game"

    def dragEnterEvent(self, e):
        md = e.mimeData()
        if self.shot.isEnabled() and (md.hasImage() or any(u.isLocalFile() for u in md.urls())):
            e.acceptProposedAction()

    def dropEvent(self, e):
        md = e.mimeData()
        image = md.imageData() if md.hasImage() else None
        if isinstance(image, QPixmap):
            image = image.toImage()
        if not isinstance(image, QImage):
            image = QImage(next((u.toLocalFile() for u in md.urls() if u.isLocalFile()), ""))
        if self.shot.isEnabled() and not image.isNull():
            e.acceptProposedAction()
            self.dropped.emit(image)
        else:
            self.show_text("Не удалось открыть снимок")

    def paintEvent(self, _e) -> None:
        pal = current()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(color(pal.separator))
        p.setBrush(QColor(pal.panel))
        p.drawRoundedRect(r, 14, 14)
        p.end()

    def show_advice(self, title: str, a: Analysis, status: str = "", kind: str = "neutral") -> None:
        self.headline.setText(title)
        self.pill.show_status(status, kind)
        self.bar.set_values(a.equity, a.required)
        # Legacy journal entries have street totals but no incremental call amount.
        values = a.action_values or [
            dict(kind=kind, total=amount, ev=ev) for kind, amount, _, ev in a.all_actions
        ]
        lines = []
        for row in sorted(values, key=lambda x: -x["ev"]):
            kind = row["kind"]
            move = ACTION_RU.get(kind, kind)
            if kind in ("bet", "call") and row.get("paid_now") is not None:
                move += f" {row['paid_now']:g} BB"
            elif kind in ("bet", "raise", "allin") and row.get("total") is not None:
                move += f" до {row['total']:g} BB"
            lines.append(f"{move} · EV {row['ev']:+.3f} {a.unit}")
        self.alternatives.setText("\n".join(lines) or "Нет сопоставимых EV в одном дереве.")
        details = [a.diagnostics] if a.diagnostics else []
        self.body.setText("\n\n".join(details + a.reasons[:2]))
        self._fit()

    def show_text(self, title: str) -> None:
        self.headline.setText(title)
        self.pill.show_status("")
        self.bar.set_values(None, 0)
        self.body.setText('');self.alternatives.setText('Итогового расчёта для этих данных нет.')
        self._fit()

    def _keep_visible(self):
        screens=QApplication.screens()
        if not screens:return
        target=next((s for s in screens if s.availableGeometry().intersects(self.frameGeometry())),None) or QApplication.primaryScreen()
        a=target.availableGeometry()
        self.move(max(a.left(),min(self.x(),a.right()+1-self.width())),max(a.top(),min(self.y(),a.bottom()+1-self.height())))
    def showEvent(self,event):
        super().showEvent(event)
        if self.first_show:
            self.first_show=False
            geo=self.geometry_store.value("geometry")
            if geo:self.restoreGeometry(geo)
            QApplication.instance().screenRemoved.connect(lambda *_:self._keep_visible())
        self._keep_visible()
    def hideEvent(self,event):
        self.geometry_store.setValue("geometry",self.saveGeometry())
        if self.screen():self.geometry_store.setValue("screen",self.screen().name())
        super().hideEvent(event)
    def _fit(self) -> None:
        """Высота окна под текст: перенос строк зависит от ширины, поэтому считаем по ней."""
        lay = self.layout()
        lay.activate()
        height = lay.totalHeightForWidth(self.width())
        self.resize(self.width(), height if height > 0 else lay.sizeHint().height())
        if self.isVisible():
            area = self.screen().availableGeometry()
            self.move(max(area.left(), min(self.x(), area.right() + 1 - self.width())),
                      max(area.top(), min(self.y(), area.bottom() + 1 - self.height())))

    def mousePressEvent(self, e) -> None:
        self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e) -> None:
        if self._drag is not None:
            self.move(e.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, _e) -> None:
        self._drag = None


# ---------- разбор сессии ----------

class SessionTab(QWidget):
    """Разбор сыгранной сессии по hand history (формат PokerStars)."""

    SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "pokerstars_sample.txt"

    def __init__(self):
        super().__init__()
        self.calculation = Calculation()
        self.items: list = []
        self.hands: list = []
        from .hh import ReviewImport
        self.archive = ReviewImport()
        self.worker = None
        self.import_buttons = []
        self.analyzed_settings = None
        self.loaded = False
        root = page(self)
        head, self.summary = page_header("Разбор сессии", "Загрузите hand history PokerStars — файл или текст из буфера")
        for text, fn, name in (("Упражнения",self.exercises,"plain"),("Пример", self.load_sample, "plain"), ("Вставить", self.paste, ""),
                               ("Открыть файл…", self.open_file, "primary")):
            b = QPushButton(text)
            b.setObjectName(name)
            b.clicked.connect(fn)
            head.addWidget(b, 0, Qt.AlignmentFlag.AlignBottom)
            self.import_buttons.append(b)
        root.addLayout(head)
        actions = QHBoxLayout()
        self.import_status = label("", "caption", wrap=True)
        self.import_status.setTextFormat(Qt.TextFormat.PlainText)
        self.import_status.hide()
        actions.addWidget(self.import_status, 1)
        self.cancel_button = QPushButton("Отменить разбор")
        self.cancel_button.clicked.connect(self.cancel_import)
        self.recalculate = QPushButton("Пересчитать")
        self.recalculate.clicked.connect(lambda: self.load_text(""))
        for button in (self.cancel_button, self.recalculate):
            button.hide()
            actions.addWidget(button)
        root.addLayout(actions)
        body = QHBoxLayout()
        body.setSpacing(16)
        root.addLayout(body, 1)

        lbox, ll = panel("Решения")
        self.only_errors = Switch("Только расхождения с тренером")
        ll.addWidget(self.only_errors)
        self.list = QListWidget()
        self.list.setIconSize(QSize(10, 10))
        self.list.setWordWrap(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        ll.addWidget(self.list, 1)
        lbox.setFixedWidth(420)
        body.addWidget(lbox)

        right = QVBoxLayout()
        right.setSpacing(16)
        cbox, cl = panel()
        crow = QHBoxLayout()
        crow.setSpacing(24)
        for title, attr, slots in (("Рука", "hero_row", 2), ("Борд", "board_row", 5)):
            col = QVBoxLayout()
            col.setSpacing(6)
            col.addWidget(label(title, "fieldLabel"))
            row = CardRow(52, slots)
            setattr(self, attr, row)
            col.addWidget(row)
            crow.addLayout(col)
        crow.addStretch()
        self.result = label("", "caption")
        crow.addWidget(self.result, 0, Qt.AlignmentFlag.AlignBottom)
        cl.addLayout(crow)
        right.addWidget(cbox)
        mid = QHBoxLayout()
        mid.setSpacing(16)
        self.coach = CoachPanel("Разбор тренера", "Выберите решение в списке")
        mid.addWidget(self.coach, 1)
        rbox, rl = panel("Диапазон оппонента")
        self.matrix = RangeMatrix(22)
        rl.addWidget(self.matrix)
        rl.addStretch()
        mid.addWidget(rbox, 0)
        right.addLayout(mid, 1)
        body.addLayout(right, 1)
        self.list.currentRowChanged.connect(self.show_item)
        self.only_errors.toggled.connect(self.fill)
        theme.changed.connect(self.fill)
        self._import_controls()

    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Hand history", "", "Текст (*.txt);;Все файлы (*)")
        if path:
            self.load_text(Path(path))

    def paste(self) -> None:
        self.load_text(QApplication.clipboard().text())

    def load_sample(self) -> None:
        self.load_text(self.SAMPLE)

    def set_calculation(self, settings):
        if self.calculation != settings:
            self.calculation = settings
            if self.worker:
                self.cancel_import()
            elif self.hands:
                self._import_controls()

    def _import_controls(self, message=""):
        busy = self.worker is not None
        stale = bool(self.hands) and self.calculation != self.analyzed_settings
        for button in self.import_buttons:
            button.setEnabled(not busy)
        self.import_buttons[0].setEnabled(bool(self.hands) and not busy and not stale)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy and not self.worker.request.stopped)
        self.recalculate.setVisible(stale and not busy)
        if stale and not busy:
            message = (message + " Показан предыдущий расчёт. Настройки изменились.").strip()
        self.import_status.setText(message)
        self.import_status.setVisible(bool(message))

    def cancel_import(self):
        if self.worker:
            self.worker.cancel()
            self._import_controls("Отменяю разбор…")

    def load_text(self, text: str | Path) -> None:
        if self.worker:
            return
        archive, settings = self.archive, self.calculation

        def compute():
            raw = text.read_text(encoding="utf-8-sig", errors="replace") if isinstance(text, Path) else text
            return archive.updated(raw, settings, progress=job.preview.emit)

        job = self.worker = _Job(compute, self)
        job.preview.connect(self._progress)
        job.finished.connect(self._import_finished)
        self._import_controls("Проверяю историю раздач…")
        job.start()

    def _progress(self, count):
        if self.worker and not self.worker.request.stopped:
            self.import_status.setText(f"Разбираю раздачу {count[0]} из {count[1]}…")

    def _import_finished(self):
        job, self.worker = self.worker, None
        job.fn = None
        job.deleteLater()
        if job.request.stopped:
            self._import_controls("Разбор отменён. История сохранена без изменений.")
            return
        if isinstance(job.result, str):
            self._import_controls("Не удалось разобрать историю. " + job.result)
            return
        self.archive = job.result
        self.hands = self.archive.hands
        self.analyzed_settings = self.calculation
        self.loaded = True
        self.fill()
        issues = self.archive.issues
        notices = [f"№{i or '?'} · {why}" for i, why in issues[:3]]
        if len(issues) > 3:
            notices.append(f"Ещё замечаний — {len(issues) - 3}")
        if self.archive.duplicates:
            notices.append(f"Уже импортировано — {self.archive.duplicates}")
        self._import_controls("\n".join(notices))

    def exercises(self):
        from .training_review import imported
        from .training_ui import Report
        def visit(r):
            self.only_errors.setChecked(False)
            for i,(h,d) in enumerate(self.items):
                if h.hand_id==r.hand_id and h.decisions[r.step] is d:self.list.setCurrentRow(i);break
        Report(self,imported(self.hands),visit,source='PokerStars').exec()

    def fill(self) -> None:
        pal = current()
        keep = self.list.currentRow()
        self.list.clear()
        self.items = []
        self.hero_row.set_cards([])
        self.board_row.set_cards([])
        self.result.clear()
        self.coach.pill.show_status("")
        self.coach.show_analysis(None)
        self.matrix.set_data({}, None)
        if not self.hands:
            if self.loaded:
                self.summary.setText("Раздач не найдено. Нужен текст hand history PokerStars (Hold'em No Limit).")
            return
        rated = [d for h in self.hands for d in h.decisions if d.matched is not None]
        ok = sum(d.matched for d in rated)
        decisions = [d for h in self.hands for d in h.decisions]
        priced = sum(d.ev_loss is not None for d in decisions)
        net = sum(h.net_bb for h in self.hands)
        self.summary.setText(f"Раздач: {len(self.hands)} · итог {net:+g} bb · по совету тренера {ok} из {len(rated)}"
                             f" ({100 * ok / max(len(rated), 1):.0f}%) · покрытие EV: {priced}/{len(decisions)}")
        icons = {True: dot_icon(pal.green), False: dot_icon(pal.red), None: dot_icon(pal.tertiary)}
        for n, h in enumerate(self.hands, 1):
            for d in h.decisions:
                if self.only_errors.isChecked() and d.matched is not False:
                    continue
                tail = f"тренер: {d.advice.headline}" if d.advice else "без оценки"
                tail += (f" · потеря EV {d.ev_loss:.3g} {d.ev_unit}" if d.ev_loss is not None else
                         " · без EV: " + (d.loss_reason or d.note or "нет расчёта"))
                cards = " ".join(c[0].replace("T", "10") + {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}[c[1]]
                                 for c in h.hero_cards)
                item = QListWidgetItem(icons[d.matched], f"{STREET_RU[d.street]}: {d.actual}\n"
                                                         f"№{n} · {cards} · {h.hero_pos} · {tail}")
                self.list.addItem(item)
                self.items.append((h, d))
        if self.items:
            self.list.setCurrentRow(min(max(keep, 0), len(self.items) - 1))

    def show_item(self, row: int) -> None:
        if not 0 <= row < len(self.items):
            return
        h, d = self.items[row]
        self.hero_row.set_cards(h.hero_cards)
        self.board_row.set_cards(d.state.board if d.state else [])
        self.result.setText(f"Итог раздачи {h.net_bb:+g} bb")
        if d.advice is None:
            self.coach.pill.show_status("Без оценки")
            self.coach.show_message("Тренер не оценивает это решение", d.note)
            self.matrix.set_data({}, None)
            return
        street = STREET_RU[d.street]
        if d.matched:
            self.coach.pill.show_status(f"{street}: верно", "good")
            self.coach.show_analysis(d.advice, f"{d.actual[:1].upper()}{d.actual[1:]} — как у тренера",state=d.state)
        else:
            self.coach.pill.show_status(f"{street}: вы — {d.actual}", "bad")
            self.coach.show_analysis(d.advice, f"Тренер: {d.advice.headline}",state=getattr(d,"state",None))
        self.matrix.set_data(ranges.matrix(d.advice.villain), charts.hand_key(h.hero_cards))


# ---------- обучение ----------

class LearnTab(QWidget):
    """Учебник: список глав слева, текст справа."""

    def __init__(self):
        super().__init__()
        root = page(self)
        head, _sub = page_header("Обучение", "Теория покера от правил до устройства солвера")
        root.addLayout(head)
        body = QHBoxLayout()
        body.setSpacing(16)
        root.addLayout(body, 1)
        cbox, cl = panel(margins=8)
        self.chapters = QListWidget()
        for title, _html in theory.CHAPTERS:
            self.chapters.addItem(title)
        self.chapters.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chapters.setWordWrap(True)
        cl.addWidget(self.chapters)
        cbox.setFixedWidth(300)
        body.addWidget(cbox)
        tbox, tl = panel(margins=28)
        self.text = text_view()
        tl.addWidget(self.text)
        body.addWidget(tbox, 1)
        self.chapters.currentRowChanged.connect(self.render)
        theme.changed.connect(lambda: self.render(self.chapters.currentRow()))
        self.chapters.setCurrentRow(0)

    def render(self, i: int) -> None:
        if i >= 0:
            self.text.setHtml(theory.html(i, current()))


# ---------- окно ----------

class Nav(QStackedWidget):
    """Страницы приложения; setCurrentIndex синхронизирован с боковой панелью."""

    def __init__(self, sidebar: QListWidget):
        super().__init__()
        self.sidebar = sidebar
        sidebar.currentRowChanged.connect(super().setCurrentIndex)

    def setCurrentIndex(self, i: int) -> None:  # noqa: N802 — имя из Qt
        self.sidebar.setCurrentRow(i)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Покерный тренер")
        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        side = self.sidebar=QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(216)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(12, 22, 12, 16)
        sl.setSpacing(14)
        sl.addWidget(label("Покерный тренер", "appTitle"))
        self.nav = QListWidget()
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.nav.setObjectName("nav")
        sl.addWidget(self.nav, 1)
        sl.addWidget(label("Расчёт солвера", "sidebarFooter"))
        self.preferences = QSettings("PokerTrainer", "Calculation")
        try:
            self.calculation = Calculation.model_validate_json(self.preferences.value("settings", "{}"))
        except (ValueError, TypeError):
            self.calculation = Calculation()
        self.solve_mode = QComboBox()
        for key, profile in PROFILES.items():
            self.solve_mode.addItem(profile.title, key)
            flop, turn, river = profile.iterations
            hint = f"Цель ≤ {profile.tolerance:.1%} банка · до {flop} / {turn} / {river} итераций"
            if key in ("accurate", "maximum"):
                hint += f" · до {2 * turn} на тёрне при ререйзах с перебором риверов"
            self.solve_mode.setItemData(self.solve_mode.count() - 1, hint, Qt.ItemDataRole.ToolTipRole)
        self.solve_mode.setCurrentIndex(self.solve_mode.findData(self.calculation.mode))
        sl.addWidget(self.solve_mode)
        self.extended = Switch("Лимит ×2")
        self.extended.setToolTip(
            "Удвоить предел итераций или число симуляций. Досрочная остановка сохраняется."
        )
        self.extended.setChecked(self.calculation.extended)
        sl.addWidget(self.extended)
        self.rake_button = QPushButton()
        self.rake_button.setObjectName("tinted")
        self.rake_button.clicked.connect(self.edit_rake)
        sl.addWidget(self.rake_button)
        sl.addWidget(label("Оформление", "sidebarFooter"))
        self.appearance = Segmented(["Авто", "Светлое", "Тёмное"], small=True)
        self.appearance.changed.connect(lambda i: theme.apply(["auto", "light", "dark"][i]))
        sl.addWidget(self.appearance)
        sl.addWidget(label("Безлимитный холдем", "sidebarFooter", wrap=True))
        lay.addWidget(side)

        self.tabs = Nav(self.nav)
        self.tabs.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored)
        self.game_tab = GameTab()
        self.trainer = TrainerTab()
        self.session = SessionTab()
        self.learn = LearnTab()
        from .session_ui import LiveSession
        self.live_session = LiveSession()
        for name, widget in (("Игровая сессия", self.live_session), ("Разбор ситуации", self.trainer),
                             ("Игра", self.game_tab), ("Разбор сессии", self.session), ("Обучение", self.learn)):
            self.tabs.addWidget(widget)
            self.nav.addItem(name)
        self.overlay = self.game_tab.overlay
        self.trainer.overlay = self.live_session.overlay = self.overlay
        self.sources = {"session": self.live_session, "trainer": self.trainer, "game": self.game_tab}
        self.trainer.btn_overlay.clicked.connect(lambda: self.toggle_overlay("trainer"))
        self.live_session.btn_overlay.clicked.connect(lambda: self.toggle_overlay("session"))
        self.overlay.shot.clicked.connect(lambda: self.review_shot(False))
        self.overlay.paste.clicked.connect(lambda: self.review_shot(True))
        self.overlay.dropped.connect(lambda image: self.review_shot(False, image))
        self.overlay.source.changed.connect(lambda i: self.select_source(self.overlay.sources[i]))
        self.overlay.calculate.clicked.connect(self.calculate)
        self.overlay.editRequested.connect(self.fix_overlay)
        page_col=QVBoxLayout();page_col.setContentsMargins(0,0,0,0);page_col.setSpacing(0)
        self.mini_nav=QComboBox()
        self.mini_nav.addItems([self.nav.item(i).text() for i in range(self.nav.count())])
        self.mini_nav.currentIndexChanged.connect(self.nav.setCurrentRow)
        self.nav.currentRowChanged.connect(self.mini_nav.setCurrentIndex)
        page_col.addWidget(self.mini_nav);page_col.addWidget(self.tabs,1)
        lay.addLayout(page_col,1)
        self.setCentralWidget(central)
        self.apply_calculation(self.calculation, initial=True)
        self.solve_mode.currentIndexChanged.connect(self.change_mode)
        self.extended.toggled.connect(self.change_mode)
        self.nav.setCurrentRow(0)
        self.resize(1360, 860)
        self.setMinimumSize(620,380)
        self._adapt()

    def _adapt(self):
        narrow=self.width()<1120 or self.height()<650
        self.sidebar.setVisible(not narrow);self.mini_nav.setVisible(narrow)
        self.live_session.compact(narrow)
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'mini_nav'):self._adapt()

    def change_mode(self):
        self.apply_calculation(self.calculation.model_copy(update={"mode": self.solve_mode.currentData(), "extended": self.extended.isChecked()}))

    def apply_calculation(self, settings, initial=False):
        if not initial and self.game_tab.busy:
            self.solve_mode.blockSignals(True)
            self.solve_mode.setCurrentIndex(self.solve_mode.findData(self.calculation.mode))
            self.solve_mode.blockSignals(False)
            self.extended.blockSignals(True)
            self.extended.setChecked(self.calculation.extended)
            self.extended.blockSignals(False)
            QMessageBox.information(self, "Расчёт", "Дождитесь завершения хода за игровым столом.")
            return
        self.calculation = settings
        self.rake_button.setText(
            f"Настройки · рейк {settings.rake_pct:g}%" if settings.rake_pct else "Настройки и рейк"
        )
        self.rake_button.setToolTip(settings.rake_label + " · настройки солвера и покер-рума")
        self.trainer.calculation = self.live_session.calculation = settings
        self.game_tab.game.calculation = settings
        self.session.set_calculation(settings)
        if initial:
            return
        self.preferences.setValue("settings", settings.model_dump_json())
        self.trainer.reset_result()
        self.live_session.clear()
        if self.game_tab._hint is not None:
            self.game_tab._hint = None
            self.game_tab.coach.show_analysis(None)
        self.game_tab.refresh()

    def edit_rake(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Настройки солвера")
        screen = dialog.screen().availableGeometry()
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(14)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        content.setObjectName("scrollBody")
        panels = QHBoxLayout(content)
        panels.setContentsMargins(0, 0, 0, 0)
        panels.setSpacing(22)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        left, right = QVBoxLayout(), QVBoxLayout()
        for col in (left, right):
            panels.addLayout(col, 1)
            col.setSpacing(7)
        left.addWidget(label("Стратегия один на один", "section"))
        algorithm = QComboBox()
        for value, text in (("auto", "Авто · по улице"), ("plus", "CFR+"), ("dcfr", "DCFR")):
            algorithm.addItem(text, value)
        algorithm.setCurrentIndex(algorithm.findData(self.calculation.algorithm))
        left.addWidget(algorithm)
        left.addWidget(label("Авто выбирает CFR+ на флопе и DCFR на тёрне и ривере.", "caption", wrap=True))
        right.addWidget(label("Проверка решения", "section"))
        controls = {}
        for column, key, title, note in (
            (
                left,
                "adaptive",
                "Адаптивный лимит",
                "Если порог ещё не достигнут, продолжать расчёт до удвоенного лимита, пока ошибка снижается.",
            ),
            (
                left,
                "refine",
                "Уточнять размеры ставок",
                "На каждой улице добавить до двух легальных размеров в часто достижимом узле и пересчитать все альтернативы.",
            ),
            (
                left,
                "flop_texture",
                "Экспериментальная выборка на флопе",
                "Группирует продолжения по изменению доски и проверяет вывод независимыми повторами. Может считать заметно дольше.",
            ),
            (
                left,
                "warm_start",
                "Стартовая сеть на ривере",
                "Начальные частоты чека и ставки без рейка. Дальше стратегию уточняет солвер.",
            ),
            (
                left,
                "turn_net",
                "Нейросеть на тёрне",
                "Без рейка. Заменяет перебор риверов и отключает проверку сходимости.",
            ),
            (
                left,
                "gpu",
                "Вычисления на GPU",
                "Точный расчёт вскрытия с флопа через PyTorch с CUDA. При отсутствии поддержки используется CPU.",
            ),
            (
                right,
                "progressive",
                "Показывать промежуточный EV",
                "Сначала быстрый расчёт, затем результат выбранного режима. В журнал попадёт только итог.",
            ),
            (
                right,
                "sensitivity",
                "Чувствительность ±10%",
                "До шести пересчётов при изменении банка, стека и колла. Сравнение в «Диапазоны и EV».",
            ),
            (
                right,
                "range_sensitivity",
                "Устойчивость к диапазонам",
                "Два пересчёта с более сильными и более слабыми руками соперников.",
            ),
            (
                right,
                "multiway_refine",
                "Мультивей: уточнить группы",
                "Эксперимент: разделить неоднородные группы и сравнить два независимых обучения; расчёт дольше.",
            ),
            (
                right,
                "multiway_cfr",
                "MCCFR+ во всех режимах",
                "Постфлоп с несколькими игроками или ICM. В точном и максимальном режимах включён автоматически.",
            ),
            (
                right,
                "disk_cache",
                "Сохранять расчёты на диске",
                "До 64 МиБ в локальном кэше. Расчёты и карты хранятся без шифрования.",
            ),
        ):
            toggle = Switch(title)
            toggle.setChecked(getattr(self.calculation, key))
            controls[key] = toggle
            column.addWidget(toggle)
            column.addWidget(label(note, "caption", wrap=True))
            column.addSpacing(4)
        left.addStretch()
        right.addWidget(label("Рейк покер-рума", "section"))
        form = QGridLayout()
        rate, cap = QDoubleSpinBox(), QDoubleSpinBox()
        for box, limit, value, unit in ((rate, 99.99, self.calculation.rake_pct, " %"),
                                        (cap, 1e6, self.calculation.cap_bb or 0, " BB")):
            box.setRange(0, limit)
            box.setDecimals(2)
            box.setSingleStep(.25)
            box.setSuffix(unit)
            box.setValue(value)
        rate.setSpecialValueText("Без рейка")
        cap.setSpecialValueText("Без лимита")
        for i, (title, box) in enumerate((("Процент банка", rate), ("Лимит за раздачу", cap))):
            form.addWidget(label(title, "caption"), 0, i)
            form.addWidget(box, 1, i)
            form.setColumnStretch(i, 1)
        right.addLayout(form)
        right.addWidget(
            label(
                "Укажите банк до вычета рейка. В турнирах комиссия за раздачу не взимается.",
                "caption",
                wrap=True,
            )
        )
        right.addStretch()
        row = QHBoxLayout()
        cancel, apply = QPushButton("Отмена"), QPushButton("Применить")
        apply.setObjectName("primary")
        cancel.clicked.connect(dialog.reject)
        apply.clicked.connect(dialog.accept)
        row.addWidget(cancel)
        row.addWidget(apply)
        layout.addLayout(row)
        width = min(852, screen.width() - 32)
        dialog.ensurePolished()
        content.setMinimumHeight(panels.heightForWidth(width - 62))
        dialog.resize(width, min(content.minimumHeight() + 94, screen.height() - 80))
        if dialog.exec():
            self.apply_calculation(
                Calculation(
                    mode=self.calculation.mode,
                    extended=self.calculation.extended,
                    algorithm=algorithm.currentData(),
                    rake_pct=rate.value(),
                    cap_bb=cap.value() or None,
                    **{k: b.isChecked() for k, b in controls.items()},
                )
            )
        dialog.deleteLater()

    def toggle_overlay(self, source):
        if self.overlay.isVisible() and self.overlay.mode == source:
            self.overlay.hide()
            return
        self.select_source(source)

    def select_source(self, source):
        overlay = self.overlay
        if overlay.mode!=source:
            if overlay.mode=='session':self.live_session.cancel_request()
            if overlay.mode=='trainer' and self.trainer.worker:self.trainer.reset_result()
        page = self.sources[source]
        self.tabs.setCurrentIndex(self.tabs.indexOf(page))
        overlay.mode = source
        if source=='trainer':overlay.context_line.setText('Ручной разбор · позиция '+self.trainer.hero_pos.currentText())
        elif source=='game':overlay.context_line.setText('Тренировочная игра · позиции игрового стола')
        overlay.show()
        overlay.raise_()
        if source == "game":
            self.game_tab.update_overlay()
        elif source == "session":
            self.live_session.sync_overlay()
        elif page.analysis:
            overlay.show_advice(page.headline.text(), page.analysis, page.coach.pill.text(), "accent")
        else:
            overlay.show_text(page.headline.text() or "Откройте снимок или вставьте его из буфера")

    def fix_overlay(self):
        if self.overlay.mode=='session':return self.live_session.amounts()
        from .session_ui import dialog,number,accept
        d,l=dialog(self.overlay,"Быстрая правка")
        widgets=[]
        for name,src in (("Банк",self.trainer.pot),("Доплатить",self.trainer.to_call),("Остаток",self.trainer.stack)):
            l.addWidget(QLabel(name+" · в выбранных единицах"));v=number(src.value() if src.text().strip() else -1,-1);v.setSpecialValueText('Неизвестно · уточнить');l.addWidget(v);widgets.append((src,v))
        if accept(d,l):
            for src,v in widgets:
                if v.value()<0:src.clear()
                else:src.setValue(v.value())
            self.trainer.reset_result()
    def calculate(self):
        if self.overlay.review:
            self.trainer.run(None)
        elif self.overlay.mode == "session":
            self.live_session.solve()

    def review_shot(self, paste, image=None):
        from .session_ui import choose
        if image is None:
            image = choose(self.overlay, paste)
        if image is None:
            return
        source = self.overlay.mode
        self.overlay.hide()
        try:
            if source == "session":
                if self.live_session.load(image=image) and self.live_session.can_solve():
                    self.live_session.solve()
            elif self.trainer.load_screenshot(image) is not None:
                source = "trainer"
        finally:
            self.select_source(source)

    def resume_table(self):
        self.select_source("game")

    def closeEvent(self, event):
        active=[j for j in self.findChildren(QThread) if j.isRunning()]
        if active:
            for j in active:
                if hasattr(j,'cancel'):j.cancel()
            event.ignore();QTimer.singleShot(60,self.close);return
        self.game_tab.overlay.close()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("Покерный тренер")
    icon = Path(__file__).resolve().parent / "data" / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    theme.apply("auto")
    try:
        app.styleHints().colorSchemeChanged.connect(lambda _s: theme.apply() if theme.mode == "auto" else None)
    except AttributeError:
        pass
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
