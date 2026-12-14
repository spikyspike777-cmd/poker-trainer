"""Interactive session editor. Screenshots are explicitly imported by the user."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from html import escape
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QRectF, QStandardPaths, Qt
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QLinearGradient,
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
    QProgressDialog,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from . import ranges, table_text, vision
from . import session as model
from . import session_profile as profile
from .coach import analyze
from .state import LINE_LABELS, PREFLOP_DECISIONS
from .ui import CardPicker, CoachPanel, _Job, image_task, page, page_header
from .ui_theme import font
from .ui_widgets import RangeMatrix, label, paint_card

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


class Felt(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setMinimumSize(416, 350)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hits = []

    def paintEvent(self, _):
        t = self.owner.t
        w, h = self.width(), self.height()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.hits = []

        def rect(r, fill, edge, radius=10):
            p.setBrush(QColor(fill))
            p.setPen(QPen(QColor(edge), 1.5))
            p.drawRoundedRect(r, radius, radius)

        def txt(r, text, size=12, color="#ffffff"):
            p.setPen(QColor(color))
            p.setFont(font(size))
            p.drawText(
                r, CENTER, p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(r.width() - 4))
            )

        rect(QRectF(0, 0, w, h), "#101f2a", "#203341", 18)
        g = QLinearGradient(0, 0, w, h)
        g.setColorAt(0, QColor("#17645e"))
        g.setColorAt(1, QColor("#0c363a"))
        p.setPen(QPen(QColor("#326968"), 5))
        p.setBrush(g)
        p.drawRoundedRect(QRectF(35, 42, w - 70, h - 84), min(145, w / 3), min(145, h / 3))
        n = len(t["seats"])
        sw = min(132, w * 0.237)
        for i, s in enumerate(t["seats"]):
            a = 2 * math.pi * (i - t["hero"]) / n
            x = w / 2 - (w / 2 - sw / 2 - 5) * math.sin(a)
            y = h / 2 + (h / 2 - 42) * math.cos(a)
            r = QRectF(x - sw / 2, y - 35, sw, 70)
            self.hits.append((r, i))
            edge = "#59debb" if i == t["hero"] else "#ffc470" if i == t["villain"] else "#465466"
            rect(r, "#192e40" if s["active"] else "#222932", edge)
            txt(
                QRectF(r.x(), y - 33, sw, 20),
                s["pos"] + " · " + model.title(t, i),
                12,
                edge if i in (t["hero"], t["villain"]) else "#d2e3ec",
            )
            tag = self.owner.tags.get(s["name"], 0)
            if tag:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(["", "#40ce8b", "#ffb14d", "#ff695f", "#699cff"][tag]))
                p.drawEllipse(QRectF(r.right() - 8, r.top() - 3, 10, 10))
            txt(QRectF(r.x(), y - 12, sw, 23), f"{s['stack']:g} BB", 15)
            last = next(
                (
                    model.MOVES[e["kind"]]
                    for e in reversed(t["events"])
                    if e["i"] == i and e["street"] == model.STREETS[len(t["board"])]
                ),
                "",
            )
            desc = (
                "Вне игры"
                if not s["active"]
                else (last or "Вклад") + f" {s['bet']:g}"
                if s["bet"]
                else last or ("Моя рука" if i == t["hero"] else "В игре")
            )
            txt(QRectF(r.x(), y + 10, sw, 21), desc, 11, "#b8ccda")
        unit = min(38, (w - 2 * sw - 14) / 5)
        for cards, num, dy in [(t["board"], 5, -24), (t["cards"], 2, 34)]:
            for j in range(num):
                r = QRectF(w / 2 + (j - num / 2) * unit + 2, h / 2 + dy, unit - 4, (unit - 4) * 1.4)
                if j < len(cards):
                    paint_card(p, r, cards[j])
                else:
                    rect(r, "#164343", "#5a8685", 5)
        self.amount = QRectF(w / 2 - 96, h / 2 - 78, 192, 50)
        txt(QRectF(w / 2 - 96, h / 2 - 78, 192, 24), f"Банк  {t['pot']:g} BB", 17)
        txt(QRectF(w / 2 - 96, h / 2 - 55, 192, 22), f"Колл  {t['call']:g} BB", 12, "#d1e8dd")
        p.end()

    def mousePressEvent(self, event):
        for r, i in self.hits:
            if r.contains(event.position()):
                self.owner.seat(i)
                return
        if self.amount.contains(event.position()):
            self.owner.amounts()
        else:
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
        self.store = model.Journal(path)
        self.job = None
        self.tags = {}
        self.t = model.fresh()
        layout = page(self)
        layout.setContentsMargins(18, 16, 18, 16)
        head, self.subtitle = page_header("Игровая сессия", "")
        self.games = combo([])
        self.games.setFixedWidth(150)
        head.addWidget(self.games)
        head.addWidget(button("Новая сессия", self.new_game))
        head.addWidget(button("Итоги", self.summary, "tinted"))
        layout.addLayout(head)
        body = QHBoxLayout()
        body.setSpacing(12)
        layout.addLayout(body, 1)
        left = QWidget()
        left.setFixedWidth(171)
        l = QVBoxLayout(left)
        l.setContentsMargins(0, 0, 0, 0)
        self.hands = combo([])
        l.addWidget(self.hands)
        self.steps = QListWidget()
        self.steps.setWordWrap(True)
        self.steps.setSpacing(3)
        self.steps.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        l.addWidget(self.steps, 1)
        self.shot_view = button("Исходный снимок", self.view)
        l.addWidget(self.shot_view)
        l.addWidget(button("Повторить отсюда", self.fork))
        self.undo = button("Отменить ход", self.undo_step)
        l.addWidget(self.undo)
        body.addWidget(left)
        mid = QVBoxLayout()
        body.addLayout(mid, 1)
        self.edit = []

        def tool(row, caption, fn, style=""):
            b = button(caption, fn, style)
            row.addWidget(b)
            self.edit.append(b)

        row = QHBoxLayout()
        mid.addLayout(row)
        tool(row, "Снимок", self.load, "tinted")
        tool(row, "Вставить  Ctrl+V", lambda: self.load(True))
        tool(row, "Новая раздача", self.next_hand, "primary")
        self.felt = Felt(self)
        mid.addWidget(self.felt, 1)
        self.tip = label("", "subtitle", wrap=True)
        mid.addWidget(self.tip)
        row = QHBoxLayout()
        mid.addLayout(row)
        tool(row, "Карты", self.cards)
        tool(row, "Банк и позиции", self.amounts)
        tool(row, "+ Действие", self.move, "primary")
        right = QWidget()
        right.setFixedWidth(290)
        body.addWidget(right)
        side = QVBoxLayout(right)
        side.setContentsMargins(0, 0, 0, 0)
        self.mode = combo(["Базовая стратегия", "Адаптивный диапазон", "Эксплойт · CFR+"])
        side.addWidget(self.mode)
        self.options = []
        for caption, default in [
            ("Действия этой раздачи", True),
            ("Предыдущие раздачи", True),
            ("Статистика HUD", True),
            ("Модель фолда от 100 решений", False),
            ("Сравнить с базой", True),
        ]:
            check = QCheckBox(caption)
            check.setChecked(default)
            self.options.append(check)
            side.addWidget(check)
        self.run = button("Рассчитать ход", self.solve, "primary")
        side.addWidget(self.run)
        self.coach = CoachPanel("Разбор", "Выберите карты")
        side.addWidget(self.coach, 1)
        self.range_btn = button("Диапазон соперника", self.matrix)
        side.addWidget(self.range_btn)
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

    def settings(self):
        for j, w in enumerate(self.options):
            w.setEnabled(j == 0 or self.mode.currentIndex() > 0 and (j != 3 or self.mode.currentIndex() == 2))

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

    def clear(self):
        self.coach.show_analysis(None, "Расчёт по текущим данным")
        self.range_btn.setEnabled(False)

    def show_frame(self, j):
        if j < 0:
            return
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
            s["name"]: self.store.profile(s["name"]).get("tag", 0) for s in self.t["seats"] if s["name"]
        }
        self.felt.update()
        t = self.t
        self.subtitle.setText(
            f"{STREET[model.STREETS[len(t['board'])]]}   ·   {len(t['seats'])} мест   ·   BB = {t['blind']:g}   ·   "
            + ("Запись" if self.live else "Просмотр")
        )
        tip = "Нажмите на место, чтобы изменить игрока. Зелёный — герой, золотой — соперник."
        if t["board"] and not t["line"] and not any(e["street"] == "preflop" for e in t["events"]):
            tip = "Префлоп неизвестен. Проверьте предполагаемую линию в «Банк и позиции»."
        if not self.live:
            tip = "Просмотр истории. Для изменений повторите с этого шага или выберите последний шаг последней раздачи."
        self.tip.setText(tip)
        if self.rows[j]["report"]:
            report = json.loads(self.rows[j]["report"])
            tag = ["База", "Адаптивный", "Эксплойт"][report["options"][0]]
            self.coach.show_message(report["headline"], "Сохранённый расчёт · " + tag + "\n" + report["text"])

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
            self.store.new_game(n)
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
            self.store.new_hand(self.gid, model.fresh(len(self.t["seats"]), self.t), value)
            self.open_game()

    def fork(self):
        gid = self.store.new_game(len(self.t["seats"]))
        self.store.save(self.store.hands(gid)[0]["id"], dict(self.t, replay=True), "Повтор позиции")
        self.refresh()

    def undo_step(self):
        if self.live:
            self.store.undo(self.hid)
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
        d, l = dialog(self, "Банк и позиции")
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
        d.resize(525, 330)
        if accept(d, l):
            for k, w in boxes.items():
                v = w.currentIndex() if isinstance(w, QComboBox) else w.value()
                if v != t[k]:
                    t["pins"].append(k)
                t[k] = v
            if t["hero"] == t["villain"]:
                return self.warn("Выберите разных игроков")
            if t["seats"][dealer.currentIndex()]["pos"] != "BTN":
                model.rotate(t, dealer.currentIndex())
                t["pins"] += [f"{i}.pos" for i in range(len(names))]
            if hu.isChecked():
                for j, player in enumerate(t["seats"]):
                    player["active"] = j in (t["hero"], t["villain"])
                    t["pins"].append(f"{j}.active")
            t["line"] = lines[line.currentIndex()]
            self.save(t, "Банк и позиции")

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
        f.addRow("Имя игрока", nick)
        row = QHBoxLayout()
        stack, bet = number(s["stack"]), number(s["bet"])
        row.addWidget(stack)
        row.addWidget(QLabel("Вклад на улице, BB"))
        row.addWidget(bet)
        f.addRow("Стек, BB", row)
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
        past = combo([])

        def fill():
            name = nick.text().strip()
            data = self.store.profile(name)
            previous = self.store.previous(name, self.hid)
            _, counts, _ = profile.observations(previous)
            stat.setText(
                f"Прошлых раздач {len(previous)}   ·   "
                + ("   ".join(f"{k} {a / n:.0%} ({n})" for k, (a, n) in counts.items()) or "Нет наблюдений")
            )
            for k, field in fields.items():
                field.setText(str(data.get(k, "")))
            notes.setPlainText(data.get("notes", ""))
            tags.setCurrentIndex(data.get("tag", 0))
            past.clear()
            for h, _, _ in reversed(previous):
                past.addItem(f"Раздача #{h}", h)

        fill()
        loaded = [nick.text().strip()]

        def fill_changed():
            value = nick.text().strip()
            if loaded[0] != value:
                if loaded[0] or self.store.profile(value):
                    fill()
                loaded[0] = value

        nick.editingFinished.connect(fill_changed)

        def scan():
            img = choose(d)
            if img is None:
                return
            rows = image_task(d, "Распознаю HUD…", lambda: table_text.scan(vision.qimage_to_array(img)))
            values = profile.hud(rows or [])
            if not values:
                return self.warn("Нет подписанных значений HUD. Введите их вручную")
            for k, v in values.items():
                fields[k].setText(f"{v:g}")
                fields[k].setStyleSheet("border: 2px solid #d59a32")

        def interpret():
            from urllib.parse import urlsplit
            from . import vision_remote

            try:
                host = urlsplit(vision_remote.endpoint()).netloc
            except ValueError:
                return self.warn("Задайте POKER_VISION_URL и POKER_VISION_MODEL для разбора заметок")
            text = notes.toPlainText().strip()
            if not text:
                return self.warn("Сначала запишите наблюдения")
            if (
                QMessageBox.question(
                    d,
                    "Разбор заметок",
                    f"Отправить текст заметок на {host}? Предложенные оценки можно исправить перед сохранением.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
            values = image_task(d, "Анализирую заметки…", lambda: vision_remote.inspect_notes(text))
            if not values:
                return
            for k, v in values.items():
                fields[k].setText(f"{v:g}")
                fields[k].setStyleSheet("border: 2px solid #d59a32")
            QMessageBox.information(
                d,
                "Оценки модели",
                "Проверьте выделенные поля. Это предположения по заметкам, они заменят соответствующие проценты HUD при сохранении.",
            )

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
            for w in [nick, stack, bet, active, show, role, notes, tags, *fields.values()]:
                w.setEnabled(False)
            d.exec()
            return
        if accept(d, l):
            name = nick.text().strip()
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
            data.update(notes=notes.toPlainText(), tag=tags.currentIndex())
            for k, val in dict(
                name=name, stack=stack.value(), bet=bet.value(), active=active.isChecked()
            ).items():
                if s[k] != val:
                    t["pins"].append(f"{i}.{k}")
                s[k] = val
            s["show"] = ["", "won", "lost"][show.currentIndex()]
            if role.currentIndex():
                key = "hero" if role.currentIndex() == 1 else "villain"
                other = "villain" if key == "hero" else "hero"
                if t[other] == i:
                    t[other] = t[key]
                if t[key] != i:
                    t["pins"].append(key)
                t[key] = i
            if t["hero"] != self.t["hero"] or s["bet"] != self.t["seats"][i]["bet"]:
                model.recalc(t)
            if self.save(t, "Место · " + model.title(t, i)) and name:
                self.store.set_profile(name, data)
                self.tags[name] = data["tag"]
                self.felt.update()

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
            self.save(
                t, model.title(t, i) + " · " + model.MOVES[kind] + (f" {e['to']:g}" if e["paid"] else "")
            )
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

    def load(self, paste=False):
        if not self.live:
            return
        image = choose(self, paste)
        if image is None:
            return
        r = image_task(self, "Читаю стол…", lambda: vision.read(vision.qimage_to_array(image)))
        if not r:
            return
        d, l = dialog(self, "Проверка обновления")
        l.addWidget(preview(image, 760, 220))
        row = QHBoxLayout()
        row.addWidget(QLabel("Один BB на снимке"))
        blind = number(r.blind or self.t["blind"], 0.00001)
        row.addWidget(blind)
        unpin = QCheckBox("Заменить ручные правки")
        row.addWidget(unpin)
        l.addLayout(row)
        info = QTextBrowser()
        info.setMinimumSize(720, 190)
        l.addWidget(info)
        infer = QCheckBox()
        l.addWidget(infer)
        archive = QCheckBox("Сохранить оригинал локально вместе с историей")
        archive.setChecked(True)
        l.addWidget(archive)

        def update():
            infer.setChecked(False)
            infer.hide()
            try:
                t, notes, event = model.merge(self.t, r, blind.value(), unpin=unpin.isChecked())
            except ValueError as exc:
                info.setPlainText(str(exc))
                return
            text = [
                f"Рука {' '.join(t['cards']) or '—'}    Борд {' '.join(t['board']) or '—'}    Банк {t['pot']:g} BB    Колл {t['call']:g} BB"
            ]
            for i, s in enumerate(t["seats"]):
                text.append(
                    f"{i + 1}. {s['pos']}   {model.title(t, i)}   ·   {s['stack']:g} BB   ·   вклад {s['bet']:g}   "
                    + ("вне игры" if not s["active"] else "")
                )
            if not r.confident:
                notes.insert(0, "Проверьте карты, ники и суммы. Пропущенные значения сохранены со стола")
            info.setHtml(
                '<div style="color:#ce9329">'
                + escape(" · ".join(notes))
                + "</div>"
                + "<br>".join(map(escape, text))
            )
            if event:
                infer.setText(
                    f"Добавить ход · {model.title(t, event['i'])} · {model.MOVES[event['kind']]} до {event['to']:g} BB"
                )
                infer.show()

        blind.valueChanged.connect(update)
        unpin.toggled.connect(update)
        update()
        if accept(d, l, "Обновить стол"):
            try:
                t, _, event = model.merge(self.t, r, blind.value(), unpin=unpin.isChecked())
            except ValueError as exc:
                return self.warn(exc)
            caption = "Снимок · " + STREET[model.STREETS[len(t["board"])]]
            if event and infer.isChecked():
                t["events"].append(event)
                caption += " · " + model.title(t, event["i"]) + " " + model.MOVES[event["kind"]]
            png = None
            if archive.isChecked():
                buf = QBuffer()
                buf.open(QIODevice.OpenModeFlag.WriteOnly)
                image.save(buf, "PNG")
                png = bytes(buf.data())
            self.save(t, caption, png)

    def view(self):
        data = self.store.db.execute("SELECT png FROM frames WHERE id=?", (self.fid,)).fetchone()[0]
        if data:
            d, l = dialog(self, "Исходный снимок")
            l.addWidget(preview(QImage.fromData(data), 1050, 650))
            d.exec()

    def solve(self):
        history, use_past, use_hud, neural, compare = [w.isChecked() for w in self.options]
        mode = self.mode.currentIndex()
        t = self.t
        try:
            base = model.state(t, history)
        except ValueError as exc:
            return self.warn(exc)
        s = t["seats"][t["villain"]]
        previous = self.store.previous(s["name"], self.hid) if use_past and mode else []
        manual = self.store.profile(s["name"]) if use_hud and mode else {}
        adj, bias, learned = profile.adjustment(
            previous, manual, base.street, 0.75 * base.pot, base.pot, s["pos"], neural and mode == 2
        )
        info = []
        if mode and not previous and not any(k in manual for k in ("FOLD", "VPIP", "AGG")):
            info.append("Нет данных по нику. Базовые параметры.")
        if mode and not base.board:
            info.append("Префлоп · таблица и правила, без ограничения ответов.")
        if mode and base.extra_villains:
            info.append("Мультивей · эвристика, без ограничений CFR+.")
        if mode:
            info.append(f"Раздач {len(previous)} · ширина диапазона ×{adj.range_scale:g}.")
            if learned is not None:
                info.append(f"Оценка фолда сети на ¾ банка {learned:.0%}.")
            elif neural and mode == 2:
                info.append("Сеть не применена. Используется статистика.")
        if t["board"] and t["seats"][t["hero"]]["bet"] and not any(e[0] == base.street for e in base.history):
            info.append("Неизвестны действия героя на улице. Используется эвристика.")
        if mode == 2 and not bias:
            info.append("Нет отклонения частоты фолда или мало данных для ограничения.")
        target = base.model_copy(
            update={
                "villain_adj": adj if mode else None,
                "response_bias": bias if mode == 2 and not base.extra_villains else 0,
            }
        )
        fid = self.fid
        opts = [mode, history, use_past, use_hud, neural, compare]

        def work():
            try:
                a = analyze(target)
                ref = analyze(base) if compare and mode and target != base else None
                return a, ref
            except Exception as exc:
                return str(exc)

        self.range_btn.setEnabled(False)
        self.job = _Job(work, self)
        self.run.setEnabled(False)
        self.coach.show_message("Считаю…", "Можно продолжить просмотр раздачи.")

        def done():
            self.run.setEnabled(True)
            result = self.job.result
            if fid != self.fid or opts != [self.mode.currentIndex(), *[w.isChecked() for w in self.options]]:
                return
            if isinstance(result, str):
                self.coach.show_message("Ошибка расчёта", result)
                return
            a, ref = result
            if mode == 2 and bias:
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
                    info.append(f"Разница EV выбранных действий против модели {x - y:+.2f} BB.")
            self.coach.show_analysis(a, extra="<br>".join(map(escape, info)))
            self.range_btn.setEnabled(bool(a.villain))
            report = dict(
                headline=a.headline,
                text="\n".join(info + a.reasons + [a.source]),
                actions=a.all_actions,
                options=opts,
            )
            payload = json.dumps(report, ensure_ascii=False)
            with self.store.db:
                self.store.db.execute("UPDATE frames SET report=? WHERE id=?", (payload, fid))
            self.rows = self.store.frames(self.hid)

        self.job.finished.connect(done)
        self.job.finished.connect(self.job.deleteLater)
        self.job.start()

    def matrix(self):
        d, l = dialog(self, "Диапазон соперника")
        m = RangeMatrix(32)
        m.set_data(ranges.matrix(self.coach.analysis.villain), None)
        l.addWidget(m)
        d.exec()

    def batch(self, pending):
        """Fill only missing reports. SQLite stays on the GUI thread."""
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
            fid = pending[j]
            t = self.store.get(fid)
            progress.setLabelText(f"Базовый разбор · {j + 1} из {len(pending)}")

            def work():
                try:
                    a = analyze(model.state(t))
                    return json.dumps(
                        dict(
                            headline=a.headline,
                            text="\n".join(a.reasons + [a.source]),
                            actions=a.all_actions,
                            options=[0, True, False, False, False, False],
                        ),
                        ensure_ascii=False,
                    )
                except Exception as exc:
                    return exc

            job = _Job(work, self)

            def done():
                if isinstance(job.result, Exception):
                    errors.append(str(job.result))
                else:
                    with self.store.db:
                        self.store.db.execute(
                            "UPDATE frames SET report=? WHERE id=? AND report IS NULL", (job.result, fid)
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
                if len(t["events"]) <= len(self.store.get(before["id"])["events"]):
                    continue
                e = t["events"][-1]
                if (
                    e["i"] != t["hero"]
                    or e.get("backfill")
                    or e["kind"] == "blind"
                    or after["caption"].startswith("История ·")
                ):
                    continue
                rec = json.loads(before["report"] or "{}")
                if not rec:
                    pending.append(before["id"])
                loss = profile.loss(rec.get("actions", []), e)
                if loss is not None:
                    losses.append(loss)
                    if loss > 0.01:
                        key = STREET[e["street"]] + " · " + model.MOVES[e["kind"]]
                        errors[key] = errors.get(key, 0) + 1
                lines.append(
                    f"<p><a href='{j}-{step}'>{STREET[e['street']]} · {model.MOVES[e['kind']]}</a> · совет {escape(rec.get('headline', '—'))} · потеря EV "
                    + (f"{loss:.2f} BB" if loss is not None else "—")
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
            f"<h2>Итог {net:+g} BB · {len(points) - 1} раздач с результатом</h2><p>Потеря EV по {len(losses)} сопоставимым решениям · {sum(losses):.2f} BB</p><p>Для оценки выберите шаг перед действием героя и нажмите «Рассчитать ход». Несовпадающие размеры ставок исключены.</p>"
            + "".join(lines)
        )
        d.exec()
