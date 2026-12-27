"""Interactive session editor. Screenshots are explicitly imported by the user."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from html import escape
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QBuffer, QIODevice, QStandardPaths, Qt
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,QSlider,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from . import analysis_ui, table_text, vision
from . import session as model
from . import session_profile as profile
from .coach import analyze, intermediate
from .calculation import Calculation
from .state import GameState, LINE_LABELS, PREFLOP_DECISIONS
from .ui import CardPicker, CoachPanel, NumberField, _Job, image_task, page, page_header
from .ui_widgets import label, panel, Switch, TableView

CENTER = Qt.AlignmentFlag.AlignCenter
STREET = {"preflop": "Префлоп", "flop": "Флоп", "turn": "Тёрн", "river": "Ривер"}


def button(text, fn, style=""):
    b = QPushButton(text)
    b.setObjectName(style)
    b.clicked.connect(lambda: fn())
    return b


def number(value, minimum=0):
    box = QDoubleSpinBox()
    box.setDecimals(5)
    box.setRange(minimum, 1e9)
    box.setValue(value)
    box.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
    return box


def combo(items, index=0):
    w = QComboBox()
    w.addItems(items)
    w.setCurrentIndex(index)
    w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    w.setMinimumContentsLength(4)
    return w


def dialog(parent, title):
    d = QDialog(parent)
    d.setWindowTitle(title)
    d.finished.connect(d.deleteLater)
    lay = QVBoxLayout(d)
    lay.setSpacing(10)
    return d, lay


def accept(d, lay, text="Сохранить"):
    ok = QDialogButtonBox.StandardButton.Ok
    buttons = QDialogButtonBox(ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.button(ok).setText(text)
    buttons.button(ok).setObjectName("primary")
    buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
    buttons.accepted.connect(d.accept)
    buttons.rejected.connect(d.reject)
    lay.addWidget(buttons)
    return d.exec()


def choose(parent, paste=False):
    if paste:
        image = QApplication.clipboard().image()
    else:
        path, _ = QFileDialog.getOpenFileName(
            parent, "Открыть снимок", "", "Изображения (*.jpg *.png *.jpeg *.bmp *.webp)"
        )
        if not path:
            return None
        image = QImage(path)
    if image.isNull():
        QMessageBox.warning(parent, "Снимок", "Изображение не найдено")
        return None
    return image


def preview(image, w=750, h=265):
    pic = QLabel()
    pic.setAlignment(CENTER)
    pic.setPixmap(
        QPixmap.fromImage(image).scaled(
            w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
    )
    return pic


class Felt(TableView):
    """Project the current hand onto the same table as the practice game."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setMinimumSize(520, 360)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.order = []

    def sync(self):
        t = self.owner.t
        n = len(t["seats"])
        self.order = [(t["hero"] + i) % n for i in range(n)]
        players = []
        for i in self.order:
            s = t["seats"][i]
            tag = self.owner.tags.get(s["name"], 0)
            marker = ["", "#40ce8b", "#ffb14d", "#ff695f", "#699cff"][tag]
            if not marker and i == t["villain"]:
                marker = "#F2A93B"
            players.append(
                SimpleNamespace(
                    name=model.title(t, i),
                    hero_name=s["name"] or "Вы",
                    label=s["pos"],
                    pos=s["pos"],
                    stack=s["stack"],
                    inv=s["bet"],
                    folded=not s["active"],
                    cards=(t["cards"] or [None, None])
                    if i == t["hero"]
                    else ([None, None] if n <= 6 else []),
                    marker=marker,
                )
            )
        self.set_game(
            SimpleNamespace(
                players=players,
                editable=True,
                to_act=0,
                finished=False,
                shown=set(),
                pot=t["pot"],
                board=t["board"],
                call_text=f"   ·   Колл {t['call']:g}" if t["call"] else "",
            ),
            False,
        )

    def mousePressEvent(self, event):
        point = event.position()
        for index, box in self.seat_boxes.items():
            if box.contains(point):
                self.owner.seat(self.order[index])
                return
        if self.pot_box.contains(point):
            self.owner.amounts()
        elif self.board_box.contains(point) or any(r.contains(point) for r in self.hand_boxes):
            self.owner.cards()


class LiveSession(QWidget):
    def __init__(self, path=None):
        super().__init__()
        if path is None:
            folder = Path(
                QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
            )
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "sessions.sqlite3"
        self.calculation = Calculation()
        self.store = model.Journal(path)
        self.job = None
        self.tags = {}
        self.t = model.fresh()
        layout = page(self)
        head, self.subtitle = page_header("Игровая сессия", "")
        self.games = combo([])
        self.hands = combo([])
        for selector in (self.games, self.hands):
            selector.setFixedWidth(144)
        for w in (
            button("Итоги", self.summary, "plain"),
            self.games,
            self.hands,
            button("Новая сессия", self.new_game),
        ):
            head.addWidget(w, 0, Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(head)
        body = self.body_layout = QHBoxLayout()
        body.setSpacing(16)
        layout.addLayout(body, 1)
        mid = self.table_layout = QVBoxLayout()
        mid.setSpacing(13)
        body.addLayout(mid, 1)
        self.edit = []

        def tool(row, caption, fn, style=""):
            b = button(caption, fn, style)
            row.addWidget(b)
            self.edit.append(b)

        row = QHBoxLayout()
        mid.addLayout(row)
        tool(row, "Открыть снимок", self.load, "tinted")
        tool(row, "Вставить  Ctrl+V", lambda: self.load(True))
        row.addStretch()
        self.btn_overlay = QPushButton("Оверлей")
        self.btn_overlay.setObjectName("plain")
        row.addWidget(self.btn_overlay)
        mid.addStretch(1)
        self.felt = Felt(self)
        mid.addWidget(self.felt,3)
        mid.addStretch(1)
        row = QHBoxLayout()
        row.addStretch()
        tool(row, "Карты", self.cards)
        tool(row, "Банк и турнир", self.amounts)
        tool(row, "+ Действие", self.move, "tinted")
        row.addStretch()
        mid.addLayout(row)
        self.tip = label("", "caption", wrap=True)
        self.tip.setAlignment(CENTER)
        mid.addWidget(self.tip)
        mid.addStretch(1)
        bottom = QHBoxLayout()
        self.panel_button=button('Совет и история',self.open_side,'tinted')
        bottom.addWidget(self.panel_button);self.panel_button.hide()
        self.undo = button("Отменить ход", self.undo_step)
        bottom.addWidget(self.undo)
        bottom.addStretch()
        tool(bottom, "Новая раздача", self.next_hand)
        self.run = button("Рассчитать ход", self.solve, "primary")
        bottom.addWidget(self.run)
        mid.addLayout(bottom)
        right = self.detail_panel=QWidget()
        right.setFixedWidth(348)
        body.addWidget(right)
        side = QVBoxLayout(right)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(14)
        self.coach = CoachPanel("Разбор", "Выберите карты или вставьте снимок")
        side.addWidget(self.coach, 3)
        self.range_btn = self.coach.details
        box, bl = panel("Стратегия", spacing=8)
        side.addWidget(box)
        self.mode = combo(["Базовая стратегия", "Адаптивный диапазон", "Эксплойт · CFR+"])
        bl.addWidget(self.mode)
        self.options = []
        for caption, default in [
            ("Учитывать действия раздачи", True),
            ("Предыдущие раздачи", True),
            ("Статистика HUD", True),
            ("Модель фолда от 100 решений", False),
            ("Сравнить с базой", True),
        ]:
            check = Switch(caption)
            check.setChecked(default)
            self.options.append(check)
            bl.addWidget(check)
        box, bl = panel(spacing=6)
        side.addWidget(box, 2)
        row = QHBoxLayout()
        row.addWidget(label("Ход раздачи", "section"))
        row.addStretch()
        self.shot_view = button("Оригинал", self.view, "plain")
        row.addWidget(self.shot_view)
        row.addWidget(button('Правка',self.correct_event,'plain'))
        row.addWidget(button('Версия ↶',self.restore_version,'plain'))
        row.addWidget(button("Повторить", self.fork, "plain"))
        bl.addLayout(row)
        self.steps = QListWidget()
        self.steps.setWordWrap(True)
        self.steps.setMinimumHeight(60)
        self.steps.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        bl.addWidget(self.steps, 1)
        self.overlay = None
        self.games.currentIndexChanged.connect(self.open_game)
        self.hands.currentIndexChanged.connect(self.open_hand)
        self.steps.currentRowChanged.connect(self.show_frame)
        self.mode.currentIndexChanged.connect(self.clear)
        self.mode.currentIndexChanged.connect(self.settings)
        self.settings()
        for check in self.options:
            check.toggled.connect(self.clear)
        self.shortcut = QShortcut(QKeySequence.StandardKey.Paste, self)
        self.shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.shortcut.activated.connect(lambda: self.load(True))
        self.refresh()

    def compact(self,narrow):
        self.detail_panel.setVisible(not narrow);self.panel_button.setVisible(narrow)
        self.tip.setVisible(not narrow)
        self.layout().setContentsMargins(*( (8,4,8,4) if narrow else (20,12,20,12) ))
        self.layout().setSpacing(3 if narrow else 8)
        self.table_layout.setSpacing(2 if narrow else 8)
        self.felt.setMinimumSize(360 if narrow else 470,190 if narrow else 265)
        for w in (self.games,self.hands):w.setFixedWidth(95 if narrow else 144)
    def open_side(self):
        d,l=dialog(self,'Совет и история')
        self.body_layout.removeWidget(self.detail_panel);l.addWidget(self.detail_panel);self.detail_panel.show()
        d.resize(405,min(600,self.window().height()));d.exec()
        l.removeWidget(self.detail_panel);self.detail_panel.setParent(self);self.body_layout.addWidget(self.detail_panel)
        self.detail_panel.setVisible(not self.panel_button.isVisible())
    def settings(self):
        for j, w in enumerate(self.options):
            w.setVisible(j == 0 or self.mode.currentIndex() > 0 and (j != 3 or self.mode.currentIndex() == 2))

    def refresh(self):
        self.games.blockSignals(True)
        self.games.clear()
        for row in self.store.games():
            self.games.addItem(f"Сессия №{row['id']}", row["id"])
        self.games.blockSignals(False)
        self.open_game()

    def open_game(self):
        self.gid = self.games.currentData()
        self.hands.blockSignals(True)
        self.hands.clear()
        for j, row in enumerate(self.store.hands(self.gid)):
            self.hands.addItem(f"Раздача №{j + 1}", row["id"])
        self.hands.setCurrentIndex(self.hands.count() - 1)
        self.hands.blockSignals(False)
        self.open_hand()

    def open_hand(self):
        self.hid = self.hands.currentData()
        self.rows = self.store.frames(self.hid)
        self.steps.blockSignals(True)
        self.steps.clear()
        for j, row in enumerate(self.rows):
            self.steps.addItem(f"{j + 1}   {row['caption']}")
        self.steps.blockSignals(False)
        self.steps.setCurrentRow(len(self.rows) - 1)
        self.steps.scrollToBottom()

    def can_solve(self):
        return self.run.isEnabled() and len(self.t["cards"]) == 2 and self.t["pot"] > 0

    def sync_overlay(self):
        o = self.overlay
        if not o or o.mode != "session":
            return
        o.context_line.setText(f"Раздача №{self.hid} · {self.t['seats'][self.t['hero']]['pos']} · "+('снимок / ручные правки' if self.t.get('seen') else 'ручная рассадка'))
        o.calculate.setEnabled(self.can_solve())
        o.shot.setEnabled(self.live and self.run.isEnabled())
        o.paste.setEnabled(o.shot.isEnabled())
        title = self.coach.headline.text()
        if self.t["cards"] and not self.t["pot"]:
            title = "Уточните банк в игровой сессии"
        if self.coach.analysis:
            o.show_advice(title, self.coach.analysis, self.mode.currentText(), "accent")
        else:
            o.show_text(title)

    def cancel_request(self):
        if self.job:
            self.job.cancel();self.job=None
            self.run.setEnabled(True)
    def clear(self):
        self.coach.show_analysis(
            None, "Выберите карты или вставьте снимок" if not self.t["cards"] else "Как сыграть эту руку?"
        )
        self.range_btn.setEnabled(False)
        self.sync_overlay()

    def show_frame(self, j):
        if j < 0:
            return
        if getattr(self,'fid',None)!=self.rows[j]['id'] or (self.job and self.store.get(self.rows[j]['id'])!=self.t):self.cancel_request()
        self.fid = self.rows[j]["id"]
        self.t = self.store.get(self.fid)
        self.live = j == len(self.rows) - 1 and self.hands.currentIndex() == self.hands.count() - 1
        self.clear()
        self.shortcut.setEnabled(self.live)
        for b in self.edit:
            b.setEnabled(self.live)
        self.undo.setEnabled(self.live and j > 0)
        self.shot_view.setEnabled(
            bool(
                self.store.db.execute(
                    "SELECT 1 FROM frames WHERE id=? AND png IS NOT NULL", (self.fid,)
                ).fetchone()
            )
        )
        self.tags = {
            s["name"]: self.store.profile(s['name'],player_id=s.get('player_id'),at_frame=self.fid).get('tag',0) for s in self.t["seats"] if s["name"]
        }
        self.felt.sync()
        t = self.t
        self.subtitle.setText(
            f"{STREET[model.STREETS[len(t['board'])]]}   ·   {len(t['seats'])} мест   ·   BB = {t['blind']:g}   ·   "
            + ("ICM · " if t.get("payouts") else "Турнир · " if t.get("tournament") else "")
            + ("Запись" if self.live else "Просмотр")
        )
        tip = "Нажмите на игрока, карты или банк для правки. Золотая точка отмечает соперника."
        if t["board"] and not t["line"] and not any(e["street"] == "preflop" for e in t["events"]):
            tip = "Префлоп неизвестен. Проверьте предполагаемую линию в «Банк и турнир»."
        missing = model.review_fields(t)
        if missing:
            tip = "До разбора проверьте " + ", ".join(missing) + "."
        if not self.live:
            tip = "Просмотр истории. Для изменений повторите с этого шага или выберите последний шаг последней раздачи."
        self.tip.setText(tip)
        if self.rows[j]["report"]:
            report = json.loads(self.rows[j]["report"])
            tag = ["База", "Адаптивный", "Эксплойт"][report["options"][0]]
            if len(report["options"]) > 6:
                previous = Calculation(**report["options"][6])
                tag += f" · {previous.profile.title} · " + (
                    "Турнир" if t.get("tournament") else previous.rake_label
                )
            if "analysis" in report:
                details = ["Сохранённый расчёт · " + tag, *report.get("info", [])]
                try:
                    snapshot=GameState.model_validate(report['solve_state']) if report.get('solve_state') else None
                except (ValueError,TypeError):
                    snapshot=None
                self.coach.show_analysis(
                    model.restore_analysis(report), extra="<br>".join(map(escape, details)),state=snapshot
                )
            else:
                self.coach.show_message(
                    report["headline"], "Сохранённый расчёт · " + tag + "\n" + report["text"]
                )

        self.sync_overlay()

    def warn(self, message):
        QMessageBox.warning(self, "Проверьте данные", str(message)[:500])

    def save(self, t, caption, png=None):
        if not self.live:
            return False
        try:
            self.store.save(self.hid, t, caption, png)
        except ValueError as exc:
            self.warn(exc)
            return False
        self.open_hand()
        return True

    def new_game(self):
        n, ok = QInputDialog.getInt(self, "Новая сессия", "Количество мест", 6, 2, 9)
        if ok:
            room,confirmed=QInputDialog.getText(self,'Источник профилей','Комната / серия (пусто: только эта сессия)')
            if not confirmed:return
            self.store.new_game(n,room)
            self.refresh()

    def next_hand(self):
        d, l = dialog(self, "Завершить раздачу")
        result = QLineEdit()
        result.setPlaceholderText("Результат в BB, например +5 или −3")
        l.addWidget(result)
        l.addWidget(
            label(
                "Стеки сохранятся, дилер сместится. При необходимости исправьте стеки после выплаты банка.",
                "subtitle",
                wrap=True,
            )
        )
        if self.t.get("tournament"):
            level = number(self.t["blind"], 0.00001)
            row = QFormLayout()
            row.addRow("BB следующей раздачи в фишках", level)
            l.addLayout(row)
            l.addWidget(
                label("При повышении блайнда стеки пересчитываются в новых BB.", "caption", wrap=True)
            )
        d.resize(410, 160)
        if accept(d, l, "Новая раздача"):
            try:
                value = (
                    float(result.text().replace(",", ".").replace("−", "-"))
                    if result.text().strip()
                    else None
                )
                if value is not None and not math.isfinite(value):
                    raise ValueError
            except ValueError:
                return self.warn("Введите число или оставьте поле пустым")
            new = model.fresh(len(self.t["seats"]), self.t)
            if new["tournament"]:
                model.change_level(new, level.value())
            self.store.new_hand(self.gid, new, value)
            self.open_game()

    def fork(self):
        gid = self.store.new_game(len(self.t["seats"]))
        self.store.save(self.store.hands(gid)[0]["id"], dict(self.t, replay=True), "Повтор позиции")
        self.refresh()

    def correct_event(self):
        amount,ok=QInputDialog.getDouble(self,"Пересчитать раздачу","Исправленный общий размер ставки, BB",1,0,1e8,4)
        if not ok:return
        try:self.store.correct_event(self.hid,self.fid,amount)
        except ValueError as exc:return self.warn(exc)
        self.open_hand();self.tip.setText("Создана новая версия. Зависящие от ставки советы сняты; можно пересчитать.")

    def restore_version(self):
        try:self.store.rollback_revision(self.hid)
        except ValueError as exc:return self.warn(exc)
        self.open_hand();self.tip.setText("Восстановлены предыдущие события и советы.")

    def undo_step(self):
        if self.live:
            try:self.store.undo(self.hid)
            except ValueError as exc:return self.warn(exc)
            self.open_hand()

    def cards(self):
        if not self.live:
            return
        d, l = dialog(self, "Карты стола")
        picker = CardPicker()
        picker.set_cards(self.t["cards"], self.t["board"])
        if picker.hero:
            picker.target.set_index(1)
        l.addWidget(picker)
        if accept(d, l):
            t = deepcopy(self.t)
            try:
                model.change_cards(t, picker.hero, picker.board)
            except ValueError as exc:
                return self.warn(exc)
            for k in ("cards", "board"):
                if self.t[k] != t[k]:
                    t["pins"].append(k)
            self.save(t, STREET[model.STREETS[len(t["board"])]] + " · карты")

    def amounts(self):
        if not self.live:
            return
        d, l = dialog(self, "Банк, позиции и турнир")
        t = deepcopy(self.t)
        f = QFormLayout()
        l.addLayout(f)
        boxes = {}
        for k, name in [
            ("pot", "Банк с учётом ставок, BB"),
            ("call", "Доставить, BB"),
            ("blind", "Размер BB на снимке"),
        ]:
            boxes[k] = number(t[k], 0.00001 if k == "blind" else 0)
            f.addRow(name, boxes[k])
        names = [model.title(t, i) for i in range(len(t["seats"]))]
        for k, name in [("hero", "Моя рука"), ("villain", "Соперник")]:
            boxes[k] = combo(names, t[k])
            f.addRow(name, boxes[k])
        dealer = combo(names, next((i for i, s in enumerate(t["seats"]) if s["pos"] == "BTN"), 0))
        f.addRow("Дилер", dealer)
        lines = [""] + [k.value for k in LINE_LABELS if k not in PREFLOP_DECISIONS]
        line = combo(
            ["Авто по действиям и позициям"] + [LINE_LABELS[k] for k in lines[1:]], lines.index(t["line"])
        )
        f.addRow("Линия для постфлопа", line)
        hu = QCheckBox("Оставить в раздаче только героя и соперника")
        f.addRow(hu)
        fields = analysis_ui.TournamentFields(
            t.get("tournament", False),
            t.get("ante", 0.0),
            t.get("payouts", []),
            not t['pot'] and not t['board'] and not t['events'],config=t,
        )
        l.addWidget(fields)
        d.resize(525, 400)
        if accept(d, l):
            for k, w in boxes.items():
                v = w.currentIndex() if isinstance(w, QComboBox) else w.value()
                if v != t[k] or k in t.get('ocr_unresolved',()):
                    t["pins"].append(k)
                t[k] = v
            if t["hero"] == t["villain"]:
                return self.warn("Выберите разных игроков")
            if 'dealer' in t.get('ocr_unresolved',()):t['pins'].append('dealer')
            if t["seats"][dealer.currentIndex()]["pos"] != "BTN":
                model.rotate(t, dealer.currentIndex())
                t["pins"] += [f"{i}.pos" for i in range(len(names))]
            if hu.isChecked():
                for j, player in enumerate(t["seats"]):
                    player["active"] = j in (t["hero"], t["villain"])
                    t["pins"].append(f"{j}.active")
            t["line"] = lines[line.currentIndex()]
            try:
                t.update(fields.values(len(names)))
                if t["tournament"] and fields.post.isChecked() and fields.post.isVisibleTo(d):
                    model.post_blinds(t)
            except ValueError as exc:
                return self.warn(exc)
            self.save(t, "Банк и турнир" if t["tournament"] else "Банк и позиции")

    def seat(self, i):
        t = deepcopy(self.t)
        s = t["seats"][i]
        d, l = dialog(self, f"Место {i + 1} · {s['pos']}")
        d.resize(615, 540)
        f = QFormLayout()
        l.addLayout(f)
        nick = QLineEdit(s["name"])
        nick.setMaxLength(48)
        nick.setPlaceholderText("Укажите ник для сохранения профиля")
        f.addRow('Имя игрока',nick)
        account=QLineEdit(s.get('player_id',''));account.setPlaceholderText('Необязательно: точный ID, иначе ник в этой комнате');f.addRow('Устойчивый ID',account)
        row = QHBoxLayout()
        stack, bet = number(s["stack"]), number(s["bet"])
        row.addWidget(stack)
        row.addWidget(QLabel("Вклад на улице, BB"))
        row.addWidget(bet)
        f.addRow("Стек, BB", row)
        bounty = number(s.get("bounty", 0.0))
        if t.get("payouts"):
            f.addRow("Баунти PKO, в единицах выплат", bounty)
        else:
            bounty.hide()
        role = combo(
            ["Игрок", "Моя рука", "Главный соперник"], 1 if i == t["hero"] else 2 if i == t["villain"] else 0
        )
        active = QCheckBox("В раздаче")
        active.setChecked(s["active"])
        show = combo(["Без данных", "Выиграл", "Проиграл"], ["", "won", "lost"].index(s.get("show", "")))
        row = QHBoxLayout()
        for w in [role, active, QLabel("Вскрытие"), show]:
            row.addWidget(w)
        l.addLayout(row)
        stat = label("", "subtitle", wrap=True)
        stat.setTextFormat(Qt.TextFormat.PlainText)
        l.addWidget(stat)
        grid = QGridLayout()
        l.addLayout(grid)
        fields = {}
        for j, (k, txt) in enumerate({**profile.FIELDS, "HANDS": "Рук"}.items()):
            field = QLineEdit()
            fields[k] = field
            field.setPlaceholderText("—" if k == "HANDS" else "%")
            grid.addWidget(QLabel(txt), j // 3, 2 * (j % 3))
            grid.addWidget(field, j // 3, 2 * (j % 3) + 1)
        notes = QPlainTextEdit()
        notes.setPlaceholderText("Заметки об игроке · цветовая метка и статистика сохраняются по нику")
        notes.setMaximumHeight(80)
        l.addWidget(notes)
        tags = combo(["Без метки", "Зелёный", "Оранжевый", "Красный", "Синий"])
        past = combo([]);sample_by_stat={}
        def legacy():
            sample_by_stat.clear()
            old=self.store.legacy_profile(nick.text().strip())
            if not old:return self.warn('В старом локальном профиле данных нет.')
            for k,field in fields.items():field.setText(str(old.get(k,'')))
            notes.setPlainText(old.get('notes',''));tags.setCurrentIndex(int(old.get('tag',0)))
            stat.setText('Старые сведения без комнаты и даты. Проверьте и сохраните как новые данные, не как прошлые наблюдения.')
        if self.store.legacy_profile(s['name']):l.addWidget(button('Открыть старый локальный профиль для сверки',legacy,'plain'))
        def fill():
            name = nick.text().strip()
            data=self.store.profile(name,player_id=account.text().strip() or None,at_frame=self.fid)
            sample_by_stat.clear();sample_by_stat.update(data.get('sample_by_stat',{}))
            previous=self.store.previous(name,self.hid,player_id=account.text().strip() or None,at_frame=self.fid)
            _, counts, _ = profile.observations(previous)
            stat.setText(
                f"Прошлых раздач {len(previous)}   ·   "
                + ("   ".join(f"{k} {a / n:.0%} ({n})" for k, (a, n) in counts.items()) or "Нет наблюдений")
            )
            for k, field in fields.items():
                field.setText(str(data.get(k, "")));field.setToolTip(('Собственная выборка: '+str(sample_by_stat[k]) if sample_by_stat[k] is not None else 'Собственная выборка неизвестна') if k in sample_by_stat else '')
            notes.setPlainText(data.get("notes", ""))
            tags.setCurrentIndex(data.get("tag", 0))
            past.clear()
            for h, _, _ in reversed(previous):
                past.addItem(f"Раздача #{h}", h)

        fill()
        for k,w in fields.items():w.textEdited.connect(lambda _text,k=k:sample_by_stat.pop(k,None))
        loaded = account.text().strip() or nick.text().strip()

        def fill_changed():
            nonlocal loaded
            name, player_id = nick.text().strip(), account.text().strip()
            identity = player_id or name
            if identity != loaded:
                if loaded or self.store.profile(name, player_id=player_id, at_frame=self.fid):
                    fill()
                loaded = identity

        nick.editingFinished.connect(fill_changed)
        account.editingFinished.connect(fill_changed)

        def scan():
            img = choose(d)
            if img is None:
                return
            rows = image_task(d, "Распознаю HUD…", lambda: table_text.scan(vision.qimage_to_array(img)))
            values = profile.hud(rows or [])
            if not values:
                return self.warn("Нет подписанных значений HUD. Введите их вручную")
            for k, v in values.items():
                sample_by_stat.pop(k,None);fields[k].setText(f"{v:g}")
                fields[k].setStyleSheet("border: 2px solid #d59a32")

        def interpret():
            from .notes_ui import choose as choose_notes
            selected=choose_notes(d,notes.toPlainText(),nick.text().strip() or 'Соперник')
            for fact in selected:
                if fact.stat in fields:
                    sample_by_stat[fact.stat]=fact.sample;fields[fact.stat].setToolTip(f'Собственная выборка: {fact.sample}' if fact.sample else 'Собственная выборка неизвестна');fields[fact.stat].setText(f"{fact.percent:g}");fields[fact.stat].setStyleSheet("border: 2px solid #d59a32")
            # Число рук чужой статистики не перезаписывается.

        def jump():
            hid = past.currentData()
            if hid:
                gid = self.store.db.execute("SELECT game FROM hands WHERE id=?", (hid,)).fetchone()[0]
                d.reject()
                self.games.setCurrentIndex(self.games.findData(gid))
                self.hands.setCurrentIndex(self.hands.findData(hid))

        row = QHBoxLayout()
        for w in [
            tags,
            button("Снимок HUD", scan),
            button("Заметки · LLM", interpret),
            past,
            button("Открыть", jump),
        ]:
            row.addWidget(w)
        l.addLayout(row)
        if not self.live:
            for w in [nick, account, stack, bet, bounty, active, show, role, notes, tags, *fields.values()]:
                w.setEnabled(False)
            d.exec()
            return
        if accept(d, l):
            fill_changed()
            name = nick.text().strip()
            s["player_id"] = account.text().strip()
            try:
                data = {
                    k: float(w.text().replace(",", ".").strip().rstrip("%"))
                    for k, w in fields.items()
                    if w.text().strip()
                }
                if any(not 0 <= v <= (1e9 if k == "HANDS" else 100) for k, v in data.items()):
                    raise ValueError
            except ValueError:
                return self.warn("Проверьте проценты HUD от 0 до 100")
            if not name and (data or notes.toPlainText() or tags.currentIndex()):
                return self.warn("Укажите ник для профиля")
            if sample_by_stat:data['sample_by_stat']={k:n for k,n in sample_by_stat.items() if k in data}
            data.update(notes=notes.toPlainText(), tag=tags.currentIndex())
            for k, val in dict(
                name=name, stack=stack.value(), bet=bet.value(), active=active.isChecked()
            ).items():
                if s[k] != val or f'{i}.{k}' in t.get('ocr_unresolved',()):
                    t["pins"].append(f"{i}.{k}")
                s[k] = val
            if t.get("payouts"):
                s["bounty"] = bounty.value()
            s["show"] = ["", "won", "lost"][show.currentIndex()]
            if role.currentIndex():
                key = "hero" if role.currentIndex() == 1 else "villain"
                other = "villain" if key == "hero" else "hero"
                if t[other] == i:
                    t[other] = t[key]
                if t[key] != i or key in t.get('ocr_unresolved',()):
                    t["pins"].append(key)
                t[key] = i
            if t["hero"] != self.t["hero"] or s["bet"] != self.t["seats"][i]["bet"]:
                model.recalc(t)
            if self.save(t, "Место · " + model.title(t, i)) and name:
                self.store.set_profile(name,data,player_id=s.get('player_id'),at_frame=self.fid)
                self.tags[name] = data["tag"]
                self.felt.sync()

    def move(self):
        t = deepcopy(self.t)
        d, l = dialog(self, "Действие игрока")
        who = combo([model.title(t, i) for i in range(len(t["seats"]))], t["hero"])
        l.addWidget(who)
        missed = QCheckBox("Ставки уже учтены на снимке · только история")
        l.addWidget(missed)
        streets = list(STREET)[: list(STREET).index(model.STREETS[len(t["board"])]) + 1]
        street = combo([STREET[k] for k in streets], len(streets) - 1)
        street.setEnabled(False)
        missed.toggled.connect(street.setEnabled)
        l.addWidget(street)
        value = number(max(s["bet"] for s in t["seats"]) * 3 or round(0.5 * t["pot"], 2))
        l.addWidget(QLabel("Блайнд, ставка или рейз до суммы в BB"))
        l.addWidget(value)
        sizing_label=QLabel();l.addWidget(sizing_label)
        slider=QSlider(Qt.Orientation.Horizontal);slider.setRange(0,1000);l.addWidget(slider)
        presets=QHBoxLayout();l.addLayout(presets)
        def limits():return model.betting.from_session(t,who.currentIndex())
        def refresh_size():
            b=limits();allowed=b.can_raise and not missed.isChecked()
            slider.setEnabled(allowed)
            sizing_label.setText(f"Доплатить: {b.due:g} BB · Рейз до: {b.minimum:g}–{b.maximum:g} BB" if allowed else f"Доплатить: {b.due:g} BB · Повышение недоступно (нет ответа, права рейза или введена прошлая улица)")
            for j in range(presets.count()):presets.itemAt(j).widget().setEnabled(allowed)
            if allowed and b.maximum>b.minimum:
                slider.blockSignals(True);slider.setValue(round(1000*(value.value()-b.minimum)/(b.maximum-b.minimum)));slider.blockSignals(False)
        def choose(f):
            b=limits();value.setValue(b.maximum if f is None else min(b.maximum,max(b.minimum,b.high+f*(t['pot']+b.due))))
        for cap,f in [('⅓',1/3),('½',.5),('¾',.75),('Банк',1),('Олл-ин',None)]:
            presets.addWidget(button(cap,lambda f=f:choose(f)))
        slider.valueChanged.connect(lambda pos:value.setValue(round(limits().minimum+(limits().maximum-limits().minimum)*pos/1000,3)))
        value.valueChanged.connect(refresh_size);who.currentIndexChanged.connect(refresh_size);missed.toggled.connect(refresh_size);refresh_size()
        grid = QGridLayout()
        l.addLayout(grid)

        def play(kind):
            i = who.currentIndex()
            try:
                if missed.isChecked():
                    model.backfill(t, i, streets[street.currentIndex()], kind, value.value())
                    self.save(
                        t,
                        "История · "
                        + street.currentText()
                        + " · "
                        + model.title(t, i)
                        + " "
                        + model.MOVES[kind],
                    )
                    d.accept()
                    return
                model.action(t, i, kind, value.value())
            except ValueError as exc:
                return self.warn(exc)
            e = t["events"][-1]
            self.save(t, model.action_caption(t, e))
            d.accept()

        for j, k in enumerate(["fold", "check", "call", "blind", "bet", "raise"]):
            grid.addWidget(button(model.MOVES[k], lambda kind=k: play(kind), "tinted"), j // 3, j % 3)
        l.addWidget(
            button(
                "Весь стек",
                lambda: value.setValue(sum(t["seats"][who.currentIndex()][k] for k in ("bet", "stack"))),
            )
        )
        d.exec()

    def load(self, paste=False, image=None):
        if not self.live:
            return
        if image is None:
            image = choose(self, paste)
        if image is None:
            return
        r = image_task(self, "Читаю стол…", lambda: vision.read(vision.qimage_to_array(image)))
        if not r:
            return
        from .session_gap import new_hand_signals
        signs=new_hand_signals(self.t,r)
        new_hand=len(signs)>=2
        source_table=self.t
        if new_hand:
            message="Похоже на новую раздачу: "+", ".join(signs)+". Начать новую раздачу и применить снимок?"
            if QMessageBox.question(self,"Смена раздачи",message)!=QMessageBox.StandardButton.Yes:return
            source_table=model.fresh(len(self.t['seats']),self.t)
        d, l = dialog(self, "Проверка обновления")
        l.addWidget(preview(image, 760, 220))
        row = QHBoxLayout()
        row.addWidget(QLabel("Один BB на снимке"))
        # A table displaying amounts in BB may still have a real chip level.
        chip_blind = r.raw_blind or (r.blind if r.unit != "BB" else None) or self.t["blind"]
        blind = number(chip_blind, 0.00001)
        row.addWidget(blind)
        units=combo(["Единицы не подтверждены","Фишки / валюта","BB"],2 if r.unit=="BB" else 1 if r.unit else 0)
        row.addWidget(units)
        pot_kind=combo(["Состав банка неизвестен","Включая текущие ставки","Только собранная часть"],{None:0,True:1,False:2}[r.pot_includes_bets])
        row.addWidget(pot_kind)
        unpin = QCheckBox("Заменить ручные правки")
        row.addWidget(unpin)

        def correct():
            edit, layout = dialog(d, "Исправить снимок")
            picker = CardPicker()
            picker.set_cards(r.hero, r.board)
            picker.target.set_index(int(len(r.hero) == 2))
            layout.addWidget(picker)
            layout.addWidget(label("Суммы в единицах снимка. Оставьте неизвестные поля пустыми.", "caption"))
            fields = {}
            form = QFormLayout()
            for key, name in (("pot", "Банк"), ("to_call", "Доставить"), ("stack", "Мой стек")):
                field = NumberField(0, 1e9)
                value = getattr(r, key)
                field.setText("" if value is None else str(value))
                form.addRow(name, field)
                fields[key] = field
            layout.addLayout(form)
            if not accept(edit, layout, "Проверить изменения"):
                return
            try:
                model.change_cards(model.fresh(), picker.hero, picker.board)
            except ValueError as exc:
                return self.warn(exc)
            r.hero, r.board = picker.hero, picker.board
            for key, field in fields.items():
                setattr(r, key, field.value() if field.text() else None)
            update()

        row.addWidget(button("Исправить карты и суммы", correct, "tinted"))
        l.addLayout(row)
        if r.pairs and (r.observer or len(r.pairs) > 1):
            pairs = combo(["Выберите свою руку"] + [" ".join(pair) for pair in r.pairs])
            if r.hero in r.pairs:
                pairs.setCurrentIndex(1 + r.pairs.index(r.hero))

            def choose_hand(index):
                vision.table_reader.select_hand(r, r.pairs[index - 1] if index else [])
                update()

            pairs.currentIndexChanged.connect(choose_hand)
            l.addWidget(pairs)
        from .vision_fields import conflicts
        conflicting=conflicts(r)
        verify=QCheckBox("Я сверил исходный фрагмент и подтвердил выбранные суммы / место")
        if conflicting:
            candidates=[" · ".join(str(v.get("raw") or v['value']) for v in r.field_evidence.get(k,[])) for k in conflicting]
            l.addWidget(label("Расходятся источники: "+ "; ".join(k+": "+v for k,v in zip(conflicting,candidates)),"caption"))
            l.addWidget(verify)
        info = QTextBrowser()
        info.setMinimumSize(720, 190)
        l.addWidget(info)
        infer = QCheckBox()
        l.addWidget(infer)
        alternatives=QComboBox()
        l.addWidget(alternatives)
        archive = QCheckBox("Сохранить оригинал локально вместе с историей")
        archive.setChecked(True)
        l.addWidget(archive)

        def update():
            infer.setChecked(False)
            infer.hide();alternatives.clear();alternatives.hide()
            try:
                t, notes, event = model.merge(source_table, r, blind.value(), unpin=unpin.isChecked())
            except ValueError as exc:
                info.setPlainText(str(exc))
                return
            unresolved=set(t.get("ocr_unresolved",()))-set(t.get("pins",()))
            def shown(k,v):return "?" if k in unresolved else f"{v:g}"
            text = [
                f"Рука {' '.join(t['cards']) or '—'}    Борд {' '.join(t['board']) or '—'}    Банк {shown('pot',t['pot'])} BB    Колл {shown('call',t['call'])} BB"
            ]
            for i, s in enumerate(t["seats"]):
                text.append(
                    f"{i + 1}. {s['pos']}   {model.title(t, i)}   ·   {shown(str(i)+'.stack',s['stack'])} BB   ·   вклад {s['bet']:g}   "
                    + ("вне игры" if not s["active"] else "")
                )
            if not r.confident:
                notes.insert(0, "Проверьте карты, ники и суммы. Пропущенные значения сохранены со стола")
            info.setHtml(
                '<div style="color:#ce9329">'
                + escape(" · ".join(notes))
                + "</div><br>"
                + "<br>".join(map(escape, text))
            )
            if event and event.get("ambiguous"):
                info.append("Различия между вариантами (ограниченный поиск):")
                alternatives.addItem("Неизвестно · не добавлять события",None)
                for seq in event['alternatives']:
                    name=" → ".join(f"{model.title(t,e['i'])}: {model.MOVES[e['kind']]} {e['to']:g}" for e in seq)
                    alternatives.addItem(name,seq);info.append(escape(name))
                alternatives.show()
            elif event:
                proposed = model.proposal_events(event)
                infer.setText(f"Добавить в историю · {len(proposed)} действий")
                for e in proposed:
                    info.append(
                        escape(
                            f"{STREET[e['street']]} · {model.title(t, e['i'])} · {model.MOVES[e['kind']]} до {e['to']:g} BB"
                        )
                    )
                infer.show()

        def unit_change(idx):
            r.unit=[None,"chips","BB"][idx]
            update()
        def pot_change(idx):
            r.pot_includes_bets=[None,True,False][idx]
            update()
        units.currentIndexChanged.connect(unit_change)
        pot_kind.currentIndexChanged.connect(pot_change)
        blind.valueChanged.connect(update)
        unpin.toggled.connect(update)
        update()
        if accept(d, l, "Обновить стол"):
            if conflicting and not verify.isChecked():return self.warn('Сверьте противоречивые данные снимка, при необходимости исправьте суммы и подтвердите выбор.')
            if not units.currentIndex():
                return self.warn("Единицы чисел неизвестны. Выберите фишки/валюту или BB перед импортом.")
            if not pot_kind.currentIndex() and any((s.bet or 0)>0 for s in r.seats):
                return self.warn("Уточните, включены ли ставки в показанный банк.")
            try:
                t, _, event = model.merge(source_table, r, blind.value(), unpin=unpin.isChecked())
            except ValueError as exc:
                return self.warn(exc)
            caption = "Снимок · " + STREET[model.STREETS[len(t["board"])]]
            if t==self.t:return
            proposed=alternatives.currentData() if event and event.get('ambiguous') else model.proposal_events(event) if infer.isChecked() else []
            if proposed:
                for e in proposed:e.update(source="подтверждено по снимку",observation=t['observation']['id'])
                t["events"].extend(proposed)
                for e in proposed:
                    if e['kind']=='fold':t['pins'].append(f"{e['i']}.active")
                caption += " · " + ", ".join(
                    model.title(t, e["i"]) + " " + model.MOVES[e["kind"]] for e in proposed
                )
            png = None
            if archive.isChecked():
                buf = QBuffer()
                buf.open(QIODevice.OpenModeFlag.WriteOnly)
                image.save(buf, "PNG")
                png = bytes(buf.data())
            if new_hand:
                self.store.new_hand(self.gid, source_table)
                self.open_game()  # refresh() would select the newest game, possibly a different session.
            return self.save(t, caption, png)

    def view(self):
        data = self.store.db.execute("SELECT png FROM frames WHERE id=?", (self.fid,)).fetchone()[0]
        if data:
            d, l = dialog(self, "Исходный снимок")
            l.addWidget(preview(QImage.fromData(data), 1050, 650))
            d.exec()

    def solve(self):
        if not self.run.isEnabled():
            return
        history, use_past, use_hud, neural, compare = [w.isChecked() for w in self.options]
        mode = self.mode.currentIndex()
        t = self.t
        try:
            base = model.state(t, history).model_copy(update={"calculation": self.calculation})
        except ValueError as exc:
            return self.warn(exc)
        s = t["seats"][t["villain"]]
        previous = self.store.previous(s['name'],self.hid,player_id=s.get('player_id'),at_frame=self.fid) if use_past and mode else []
        manual = self.store.profile(s['name'],player_id=s.get('player_id'),at_frame=self.fid) if use_hud and mode else {}
        adj, bias, learned = profile.adjustment(
            previous, manual, base.street, 0.75 * base.pot, base.pot, s["pos"], neural and mode == 2
        )
        info = []
        if mode and not previous and not any(k in manual for k in ("FOLD", "VPIP", "AGG", "3BET")):
            info.append("Нет данных по нику. Базовые параметры.")
        if mode and not base.board and not base.contest:
            info.append("Префлоп · таблица и правила, без ограничения ответов.")
        if mode:
            info.extend(adj.notes)
            _,counts,_=profile.observations(previous)
            info.append('Диапазон учитывает VPIP/PFR; частота ответа оценивается отдельно. Возможности: '+', '.join(f'{k} {counts[k][0]}/{counts[k][1]}' for k in ('VPIP','PFR','3BET','CBET','FOLD','XR') if k in counts))
        if mode and base.contest:
            info.append("Диапазоны соперников рассчитаны отдельно.")
            updates = []
            names = {seat["pos"]: seat["name"] for seat in t["seats"]}
            for player in base.contest.players[1:]:
                if not player.active:
                    updates.append(player)
                    continue
                name = names[player.pos]
                pid=next((x.get('player_id') for x in t['seats'] if x['pos']==player.pos),None)
                history_rows=self.store.previous(name,self.hid,player_id=pid,at_frame=self.fid) if name and use_past else []
                hud=self.store.profile(name,player_id=pid,at_frame=self.fid) if name and use_hud else {}
                other, _, _ = profile.adjustment(
                    history_rows,
                    hud,
                    base.street,
                    0.75 * base.pot,
                    base.pot,
                    player.pos,
                    neural and mode == 2,
                )
                if mode == 1:
                    other.fold_to_bet = None
                updates.append(player.model_copy(update={"adjustment": other}))
            table = base.contest.model_copy(update={"players": [base.contest.players[0], *updates]})
        if mode:
            info.append(f"Раздач {len(previous)} · ширина диапазона ×{adj.range_scale:g}.")
            if adj.three_bet is not None:
                info.append(f"Оценка 3-бета {adj.three_bet:.1%}.")
            if learned is not None:
                info.append(f"Оценка фолда сети на ¾ банка {learned:.0%}.")
            elif neural and mode == 2:
                info.append("Сеть не применена. Используется статистика.")
        if t["board"] and t["seats"][t["hero"]]["bet"] and not any(e[0] == base.street for e in base.history):
            info.append("История текущей улицы неполная. Проверьте допущения по вкладам.")
        if mode == 2 and not bias:
            info.append("Нет отклонения частоты фолда или мало данных для ограничения.")
        from .coach import with_opponent_evidence
        target=with_opponent_evidence(base,mode,adj,bias,table if base.contest and mode else None)
        fid = self.fid
        revision_input=json.dumps(self.t,sort_keys=True,ensure_ascii=False)
        opts = [mode, history, use_past, use_hud, neural, compare, self.calculation.model_dump()]

        def work():
            try:
                early = intermediate(target)
                if early:
                    job.preview.emit(early)
                a = analyze(target)
                ref = analyze(base) if compare and mode and target != base else None
                return a, ref
            except Exception as exc:
                return str(exc)

        self.range_btn.setEnabled(False)
        from .requests import Request
        job = self.job = _Job(work, self)
        job.request=Request(base)

        def preview_result(report):
            if (
                self.job is not job
                or self.run.isEnabled()
                or fid != self.fid
                or opts
                != [
                    self.mode.currentIndex(),
                    *[w.isChecked() for w in self.options],
                    self.calculation.model_dump(),
                ]
            ):
                return
            self.coach.show_analysis(report,state=target)
            self.coach.pill.show_status("Уточняю EV…", "accent")
            self.sync_overlay()

        job.preview.connect(preview_result)
        self.run.setEnabled(False)
        self.coach.show_message("Считаю…", "Можно продолжить просмотр раздачи.")
        self.sync_overlay()

        def done():
            if self.job is not job:return
            self.run.setEnabled(True)
            result = job.result
            if self.job is not job or fid != self.fid or json.dumps(self.store.get(fid),sort_keys=True,ensure_ascii=False)!=revision_input or opts != [
                self.mode.currentIndex(), *[w.isChecked() for w in self.options], self.calculation.model_dump()
            ]:
                return
            if isinstance(result, str):
                self.coach.show_message("Ошибка расчёта", result)
                return
            a, ref = result
            if mode == 2 and bias and not base.contest:
                info.append(
                    f"Резерв на {'фолд' if bias > 0 else 'колл'} {abs(bias):.0%}."
                    if "ограничение" in a.source
                    else "Ограничение ответов недоступно в этом расчёте."
                )
            if ref:
                info.append("База · " + ref.headline)

                def ev(k, amt):
                    return next(
                        (
                            v
                            for kind, size, _, v in a.all_actions
                            if kind == k and (k not in ("bet", "raise") or abs(size - amt) < 0.001)
                        ),
                        None,
                    )

                x, y = ev(a.action, a.amount), ev(ref.action, ref.amount)
                if x is not None and y is not None:
                    info.append(f"Разница EV выбранных действий против модели {x - y:+.2f} {a.unit}.")
            self.coach.show_analysis(a, extra="<br>".join(map(escape, info)),state=target)
            self.range_btn.setEnabled(bool(a.villain))
            report = dict(
                headline=a.headline,
                text="\n".join(info + a.reasons + [a.source]),
                actions=a.all_actions,
                unit=a.unit,
                options=opts,
                solve_state=target.model_dump(mode="json"),
                analysis=model.pack_analysis(a),
                info=info,
            )
            payload = json.dumps(report, ensure_ascii=False)
            with self.store.db:
                self.store.db.execute("UPDATE frames SET report=? WHERE id=?", (payload, fid))
            self.rows = self.store.frames(self.hid)

        self.job.finished.connect(done)
        self.job.finished.connect(self.sync_overlay)
        self.job.finished.connect(self.job.deleteLater)
        self.job.start()

    def matrix(self):
        analysis_ui.inspect(self, self.coach.analysis,state=self.coach.analysis_state)

    def batch(self, pending):
        """Fill only missing reports. SQLite stays on the GUI thread."""
        settings = self.calculation
        progress = QProgressDialog("Базовый разбор…", "Остановить после решения", 0, len(pending), self)
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)
        progress.show()
        errors = []
        self.run.setEnabled(False)

        def advance(j):
            if progress.wasCanceled() or j == len(pending):
                progress.close()
                progress.deleteLater()
                self.run.setEnabled(True)
                self.rows = self.store.frames(self.hid)
                self.show_frame(self.steps.currentRow())
                if errors:
                    self.warn("Пропущено решений · " + str(len(errors)) + "\n" + errors[0])
                self.summary()
                return
            entry = pending[j]
            fid, move = entry if isinstance(entry, tuple) else (entry, None)
            t = self.store.get(fid)
            old = self.store.db.execute("SELECT report FROM frames WHERE id=?", (fid,)).fetchone()[0]
            previous = json.loads(old or "{}")
            progress.setLabelText(f"Базовый разбор · {j + 1} из {len(pending)}")

            def work():
                try:
                    if previous:
                        if not move or not previous.get("solve_state"):
                            return old
                        target = GameState.model_validate(previous["solve_state"])
                        a = model.restore_analysis(previous)
                    else:
                        target = model.state(t).model_copy(update={"calculation": settings})
                        a = analyze(target)
                    reason = ""
                    if move:
                        a, _, reason = profile.assess_move(target, move, a, analyze)
                    rec = dict(previous)
                    if not previous or not reason:
                        rec.update(headline=a.headline, text="\n".join(a.reasons + [a.source]),
                                   actions=a.all_actions, unit=a.unit, analysis=model.pack_analysis(a),
                                   solve_state=target.model_dump(mode="json"))
                        rec.setdefault("options", [0, True, False, False, False, False, settings.model_dump()])
                    if move:
                        rec["ev_review"] = {"kind": move["kind"], "to": move.get("to"), "reason": reason}
                    return json.dumps(rec, ensure_ascii=False)
                except Exception as exc:
                    return exc

            job = _Job(work, self)

            def done():
                if isinstance(job.result, Exception):
                    errors.append(str(job.result))
                else:
                    with self.store.db:
                        self.store.db.execute(
                            "UPDATE frames SET report=? WHERE id=? AND report IS ?", (job.result, fid, old)
                        )
                progress.setValue(j + 1)
                advance(j + 1)

            job.finished.connect(done)
            job.finished.connect(job.deleteLater)
            job.start()

        advance(0)

    def summary(self):
        d, l = dialog(self, "Итоги сессии")
        d.resize(750, 530)
        report = QTextBrowser()
        l.addWidget(report)
        def exercises():
            from .training_review import journal
            from .training_ui import Report
            def jump(r):
                d.accept();j,step=r.locator;self.hands.setCurrentIndex(j);self.steps.setCurrentRow(step)
            Report(d,journal(self.store,self.gid),jump,source='Журнал').exec()
        l.addWidget(button('Фильтры и личные упражнения',exercises,'plain'))
        pending = []
        report.setOpenLinks(False)

        def visit(url):
            hand, step = map(int, url.toString().split("-"))
            d.accept()
            self.hands.setCurrentIndex(hand)
            self.steps.setCurrentRow(step)

        report.anchorClicked.connect(visit)
        lines = []
        net = 0
        points = [0.0]
        losses = []
        measured = total = 0
        errors = {}
        for j, hand in enumerate(self.store.hands(self.gid)):
            if hand["result"] is not None:
                net += hand["result"]
                points.append(net)
            lines.append(
                f"<h3>Раздача {j + 1} · "
                + (f"{hand['result']:+g} BB" if hand["result"] is not None else "без результата")
                + "</h3>"
            )
            rows = self.store.frames(hand["id"])
            for step, (before, after) in enumerate(zip(rows, rows[1:])):
                t = self.store.get(after["id"])
                if len(t["events"]) != 1 + len(self.store.get(before["id"])["events"]):
                    continue
                e = t["events"][-1]
                if (
                    e["i"] != t["hero"]
                    or e.get("backfill")
                    or e["kind"] in ("blind", "refund")
                    or after["caption"].startswith("История ·")
                ):
                    continue
                rec = json.loads(before["report"] or "{}")
                total += 1
                loss = profile.loss(rec.get("actions", []), e)
                measured += loss is not None
                attempt = rec.get("ev_review", {})
                repeat = attempt.get("kind") == e["kind"] and attempt.get("to") == e.get("to")
                off_tree = bool(rec.get("actions")) and e["kind"] in profile.AGGRESSIVE
                if not rec or (loss is None and off_tree and rec.get("solve_state") and not repeat):
                    pending.append((before["id"], e))
                reason = (attempt.get("reason") if repeat else "") or (
                    "нет расчёта" if not rec else "нет EV у источника" if not rec.get("actions")
                    else "для старого отчёта настройки неизвестны" if not rec.get("solve_state")
                    else "размер отсутствует в дереве")
                if loss is not None and rec.get("unit","BB")=="BB":
                    losses.append(loss)
                    if loss > 0.01:
                        key = STREET[e["street"]] + " · " + model.MOVES[e["kind"]]
                        errors[key] = errors.get(key, 0) + 1
                lines.append(
                    f"<p><a href='{j}-{step}'>{STREET[e['street']]} · {model.MOVES[e['kind']]}</a> · совет {escape(rec.get('headline', '—'))} · потеря EV "
                    + (f"{loss:.2f} {rec.get('unit','BB')}" if loss is not None else "пропуск: " + escape(reason))
                    + "</p>"
                )
        if pending and self.run.isEnabled():

            def launch():
                d.accept()
                self.batch(pending)

            l.addWidget(button(f"Базовый разбор пропущенных решений · {len(pending)}", launch, "primary"))
        if len(points) > 1:
            pic = QPixmap(680, 98)
            pic.fill(QColor("#122735"))
            p = QPainter(pic)
            p.setPen(QPen(QColor("#58d6af"), 2))
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            low, high = min(points), max(points)

            def y(v):
                return 85 - int(70 * (v - low) / (high - low or 1))

            for i in range(1, len(points)):
                p.drawLine(
                    10 + 660 * (i - 1) // (len(points) - 1),
                    y(points[i - 1]),
                    10 + 660 * i // (len(points) - 1),
                    y(points[i]),
                )
            p.end()
            graph = QLabel()
            graph.setPixmap(pic)
            l.insertWidget(0, graph)
        repeated = ", ".join(f"{key} ×{count}" for key, count in errors.items() if count > 1)
        if repeated:
            lines.insert(0, "<p>Повторные потери EV · " + repeated + "</p>")
        report.setHtml(
            f"<h2>Итог {net:+g} BB · {len(points) - 1} раздач с результатом</h2><p>Покрытие EV: {measured}/{total}. Потеря EV по {len(losses)} сопоставимым решениям · {sum(losses):.2f} BB</p><p>Для оценки выберите шаг перед действием героя и нажмите «Рассчитать ход». Неизвестный размер не считается нулевой потерей.</p>"
            + "".join(lines)
        )
        d.exec()
