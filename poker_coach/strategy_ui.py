"""Read-only comparison of choices, observed play and saved strategies."""

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .action_prices import matches
from .coach import ACTION_RU
from .engine import STREET_RU
from .strategy_review import (
    MIN_ERROR_HANDS,
    MIN_RATED_HANDS,
    actions,
    answer_key,
    cells,
    comparisons,
    leaks,
    played,
)
from .training_review import aggregate_unit
from .training_series import ERROR
from .ui_theme import current
from .ui_widgets import CardRow, MixBar, label


def fmt(x):
    return "—" if x is None else f"{x:.8f}".rstrip("0").rstrip(".").replace(".", ",")


def metric(x):
    if x is None:
        return "—"
    if 0 < abs(x) < 0.0005:
        return "<0,001" if x > 0 else ">−0,001"
    return f"{x:.3f}".rstrip("0").rstrip(".").replace(".", ",")


def percent(x):
    return f"{100 * x:.1f}".removesuffix(".0").replace(".", ",") + "%"


def name(k):
    return ACTION_RU.get(k, k)


def move(kind, total):
    if kind in ("fold", "check") or total is None:
        return name(kind)
    return f"{name(kind)} до {fmt(total)} BB"


def style_table(table):
    p = current()
    table.setStyleSheet(f"""
        QTableWidget {{background:{p.panel}; color:{p.text}; gridline-color:{p.separator};
            selection-background-color:{p.selection}; selection-color:{p.text};}}
        QHeaderView::section,QTableCornerButton::section {{background:{p.field};color:{p.text};
            padding:4px; border:1px solid {p.separator};}}
    """)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.verticalHeader().setDefaultSectionSize(32)


class SelectableBar(MixBar):
    """Use the same geometry for coloured segments, their labels and hit testing."""

    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.selected_segment = -1

    def segments(self):
        scale = sum(row[2] for row in self.mix)
        start = 0.0
        for i, (kind, total, f, _) in enumerate(self.mix):
            if f <= 0:
                continue
            end = start + f * self.width() / scale
            title = move(kind, total) if kind in ("bet", "raise", "allin") else name(kind)
            yield i, QRectF(start, 0, end - start, self.height()), title, f
            start = end

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            for i, rect, _, _ in self.segments():
                if rect.left() <= event.position().x() < rect.right():
                    self.picked.emit(i)
                    return

    def mouseMoveEvent(self, event):
        for _, rect, title, f in self.segments():
            if rect.contains(event.position()):
                self.setToolTip(f"{title} · {percent(f)}")
                break

    def choose(self, i):
        self.selected_segment = i
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        pal = current()
        aggressive = 0
        selected = None
        for i, rect, title, f in self.segments():
            kind = self.mix[i][0]
            col = self._color(kind, aggressive)
            if kind in ("raise", "bet", "allin"):
                aggressive += 1
            base = QColor(pal.panel)
            alpha = col.alphaF()
            bg = QColor(
                *(round(c * alpha + (1 - alpha) * b) for c, b in zip(col.getRgb()[:3], base.getRgb()[:3]))
            )
            painter.fillRect(rect, bg)
            brightness = 0.2126 * bg.red() + 0.7152 * bg.green() + 0.0722 * bg.blue()
            painter.setPen(QColor("#111318" if brightness > 145 else "#ffffff"))
            for txt in (f"{title}  {percent(f)}", percent(f)):
                if painter.fontMetrics().horizontalAdvance(txt) + 10 < rect.width():
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, txt)
                    break
            if i == self.selected_segment:
                selected = rect
        if selected and selected.width() >= 4:
            painter.setPen(QPen(QColor(pal.text), 2))
            painter.drawRect(selected.adjusted(1, 1, -1, -1))
        painter.end()


def history_text(prompt):
    parts = []
    tokens = (prompt["preflop"] or "").split("/")
    if len(tokens) > 1:
        parts.append(
            " → ".join(
                f"{seat} {name(action).replace('bb', ' BB')}"
                for seat, action in zip(tokens[::2], tokens[1::2])
            )
        )
    elif tokens[0]:
        parts.append(tokens[0])
    for i, (street, actor, action) in enumerate(prompt["history"]):
        total = prompt["amounts"][i] if i < len(prompt["amounts"]) else None
        who = {"hero": "Я", "villain": "Соперник"}.get(actor, actor)
        parts.append(f"{STREET_RU.get(street, street)} · {who} · {move(action, total)}")
    return "\n".join(parts) or "Нет записи"


class CompareActions(QWidget):
    def __init__(self, r, attempt=None, parent=None, paid_now=None, hand=None):
        super().__init__(parent)
        self.r = r
        self.rows = actions(r)
        self.unit = aggregate_unit(r)
        original_key = played(r)
        answer_target = answer_key(r, attempt)
        answers = [x for x in self.rows if matches(x, answer_target)]
        answer = answers[0] if len(answers) == 1 else None
        originals = [x for x in self.rows if matches(x, original_key)]
        self.original = originals[0] if len(originals) == 1 else None
        v = QVBoxLayout(self)
        v.setContentsMargins(2, 2, 2, 2)
        v.setSpacing(8)

        def line(text, style="caption"):
            w = label(text, style, wrap=True)
            w.setTextFormat(Qt.TextFormat.PlainText)
            v.addWidget(w)
            return w

        if r.state:
            s = r.prompt()
            header = QHBoxLayout()
            for group in ("hero", "board"):
                if not s[group]:
                    continue
                cards = CardRow(48)
                cards.set_cards(s[group])
                cards.setAccessibleName(" ".join(s[group]))
                header.addWidget(cards)
                header.addSpacing(6)
            header.addStretch()
            toggle = QPushButton("История до хода")
            toggle.setCheckable(True)
            toggle.setAutoDefault(False)
            header.addWidget(toggle)
            v.addLayout(header)
            street = STREET_RU.get(s["street"], s["street"])
            line(
                f"{s['position']} · {street}   /   Банк {fmt(s['pot'])} BB   ·   Стек {fmt(s['stack'])} BB   ·   Доплатить {fmt(s['to_call'])} BB",
                "section",
            )
            history = line(history_text(s))
            history.hide()
            toggle.toggled.connect(history.setVisible)
        elif hand:
            line("Действия исходной руки · " + hand)

        freq = bool(self.rows and self.rows[0].frequency is not None)
        scope = (
            ("Частоты группы похожих рук" if r.frequency_scope == "abstract" else "Частоты для этой руки")
            if freq
            else "Нет подтверждённых частот"
        )
        source = line(f"EV в {self.unit} · {r.origin}   /   {scope}")
        if r.valuation_source:
            source.setToolTip(r.valuation_source)
            source.setText(
                source.text() + "\n" + r.valuation_source.split(" · диапазоны — ")[0].split(" · ")[0]
            )
        if r.kind:
            original = "Сыграно · " + move(r.kind, r.total)
            if r.effective_total is not None:
                original += f"   /   Уравниваемая часть до {fmt(r.effective_total)} BB"
            if self.original is None:
                original += "   /   EV не измерено"
            line(original, "section")
        if attempt:
            line(
                "Ваш ответ · "
                + move(attempt.kind, attempt.to)
                + ("   /   EV не измерено" if attempt.loss is None else ""),
                "section",
            )
        if not self.rows:
            line(r.reason or "Для этого решения нет оценок EV.")
            return

        peak = max(x.ev for x in self.rows)
        maxf = max(x.frequency for x in self.rows) if freq else None

        def leaders(field, value):
            return ", ".join(move(x.kind, x.total) for x in self.rows if getattr(x, field) == value)

        line(
            "Лучший по EV — "
            + leaders("ev", peak)
            + ("   /   Чаще всего — " + leaders("frequency", maxf) if freq else ""),
            "section",
        )
        self.bar = SelectableBar()
        if freq:
            self.bar.set_mix([(x.kind, x.total, x.frequency, x.ev) for x in self.rows])
            self.bar.setMouseTracking(True)
        v.addWidget(self.bar)
        table = self.table = QTableWidget(len(self.rows), 7)
        style_table(table)
        table.setHorizontalHeaderLabels(
            ["Ход", "Добавить, BB", "Итог, BB", "EV", "Потеря EV", "Частота", "Метки"]
        )
        table.setColumnHidden(5, not freq)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.verticalHeader().hide()
        table.setFixedHeight(36 + 32 * min(5, len(self.rows)) + 16)
        table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        costs = {}
        for i, x in enumerate(self.rows):
            marks = []
            if self.original == x:
                marks.append("Сыграно")
            if x == answer:
                marks.append("Ваш ответ")
            if x.ev == peak:
                marks.append("Максимум EV")
            if freq and x.frequency == maxf:
                marks.append("Чаще всего")
            costs[i] = x.added if x.added is not None else (paid_now or {}).get((x.kind, x.total))
            values = (
                name(x.kind),
                fmt(costs[i]),
                fmt(x.total),
                metric(x.ev),
                metric(peak - x.ev),
                percent(x.frequency) if freq else "",
                " · ".join(marks),
            )
            for j, text in enumerate(values):
                cell = QTableWidgetItem(text)
                cell.setToolTip(fmt(x.ev if j == 3 else peak - x.ev) if j in (3, 4) else text)
                if 1 <= j <= 5:
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(i, j, cell)
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(table)
        self.detail = line("", "section")

        def picked(i, *_):
            if i < 0:
                return
            x = self.rows[i]
            self.bar.choose(i)
            parts = [move(x.kind, x.total)]
            if costs[i] is not None:
                parts.append(f"добавить {fmt(costs[i])} BB")
            parts.append(f"потеря EV {metric(peak - x.ev)} {self.unit}")
            if self.original and self.original != x:
                diff = x.ev - self.original.ev
                parts.append(f"к сыгранному {('+' if diff > 0 else '')}{metric(diff)} {self.unit}")
            self.detail.setText("   ·   ".join(parts))

        table.currentCellChanged.connect(picked)
        self.bar.picked.connect(table.selectRow)
        target = answer or self.original
        table.selectRow(
            self.rows.index(target) if target else next(i for i, x in enumerate(self.rows) if x.ev == peak)
        )


def show_compare(parent, r, attempt=None):
    if not r:
        return
    dialog = QDialog(parent)
    dialog.setWindowTitle("Сравнить действия")
    v = QVBoxLayout(dialog)
    scroll = QScrollArea()
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setWidgetResizable(True)
    compare = CompareActions(r, attempt)
    compare.setObjectName("scrollBody")
    scroll.setWidget(compare)
    v.addWidget(scroll)
    close = QPushButton("Вернуться")
    v.addWidget(close)
    close.clicked.connect(dialog.accept)
    dialog.resize(780, 545)
    dialog.exec()


def _celltext(c, average, unit):
    if not c:
        return "—"
    value = c.value(average)
    txt = metric(value) + " " + unit if value is not None else "без общей шкалы" if c.rated else "нет оценки"
    return f"{txt} · {c.rated}/{len(c.rows)}"


class LossMap(QWidget):
    """Report-mode child; membership is kept as decision objects, never parsed from labels."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        line = QHBoxLayout()
        v.addLayout(line)
        line.addWidget(QLabel("Единица:"))
        self.unit = QComboBox()
        line.addWidget(self.unit)
        self.legend = QLabel()
        self.legend.setWordWrap(True)
        line.addWidget(self.legend, 1)
        self.legend.setToolTip(
            f"Повтор: ≥{MIN_RATED_HANDS} разных оценённых раздач и одно действие с потерей > {ERROR:g} в ≥{MIN_ERROR_HANDS} раздачах. Это критерий показа, а не статистическая значимость."
        )
        self.table = QTableWidget()
        style_table(self.table)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(76)
        self.table.setMaximumHeight(165)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.cellClicked.connect(self.pick_cell)
        self.table.cellActivated.connect(self.pick_cell)
        v.addWidget(self.table)
        self.choices = QComboBox()
        self.choices.setMinimumContentsLength(25)
        self.choices.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        bar = QHBoxLayout()
        v.addLayout(bar)
        bar.addWidget(self.choices, 1)
        self.open = QPushButton("Разобрать")
        bar.addWidget(self.open)
        self.open.clicked.connect(self.pick_choice)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        v.addWidget(self.summary)
        self.choices.currentIndexChanged.connect(self.update_preview)
        self.path = []
        self.unit.currentIndexChanged.connect(self.reset_path)

    def update_preview(self, *_):
        description = self.choices.currentData(Qt.ItemDataRole.ToolTipRole) or ""
        self.summary.setText(description)
        self.summary.setVisible(bool(description))
        self.choices.setToolTip(description)

    def reset_path(self, *_):
        self.path = []
        self.changed.emit()

    def back(self):
        if self.path:
            self.path.pop()
        self.changed.emit()

    def pick_cell(self, i, j):
        cell = self.grid.get((self.unit.currentText(), self.pos[i], self.streets[j]))
        if cell:
            self.path = [
                (
                    "cell",
                    self.pos[i] + " · " + STREET_RU.get(self.streets[j], self.streets[j]),
                    frozenset(r.key for r in cell.rows),
                )
            ]
            self.changed.emit()

    def pick_choice(self):
        data = self.choices.currentData()
        if data:
            self.path.append((data[0], data[1], frozenset(data[2])))
            self.changed.emit()

    def render(self, rows, average, restricted):
        units = sorted({aggregate_unit(r) for r in rows})
        old = self.unit.currentText()
        self.unit.blockSignals(True)
        self.unit.clear()
        self.unit.addItems(units)
        if old in units:
            self.unit.setCurrentText(old)
        self.unit.blockSignals(False)
        unit = self.unit.currentText()
        source = [r for r in rows if aggregate_unit(r) == unit]
        self.grid = cells(source)
        self.pos = sorted({p for u, p, st in self.grid})
        self.streets = list(STREET_RU)
        metric_name = "Средняя потеря" if average else "Сумма потерь"
        self.legend.setText(
            metric_name
            + " · насыщенность растёт с потерей EV. Оценено / всего.  —  Нет решений."
            + (" Ограниченная выборка. Поиск повторов отключён." if restricted else "")
        )
        self.table.setRowCount(len(self.pos))
        self.table.setColumnCount(len(self.streets))
        self.table.setHorizontalHeaderLabels([STREET_RU[x] for x in self.streets])
        self.table.setVerticalHeaderLabels(self.pos)
        self.table.setFixedHeight(34 + 32 * min(4, max(1, len(self.pos))))
        selected = self.path[-1][2] if self.path else frozenset()
        self.table.setCurrentCell(-1, -1)
        peak = max((c.value(average) or 0 for c in self.grid.values()), default=0)
        for i, p in enumerate(self.pos):
            for j, st in enumerate(self.streets):
                c = self.grid.get((unit, p, st))
                text = _celltext(c, average, unit)
                active = c and any(r.key in selected for r in c.rows)
                item = QTableWidgetItem(("✓  " if active else "") + text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(p + " · " + STREET_RU[st] + " · " + (text if c else "нет решений"))
                if not c:
                    item.setFlags(Qt.ItemFlag.NoItemFlags)
                    item.setForeground(QColor(current().tertiary))
                if active:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                    self.table.setCurrentCell(i, j)
                if c and c.value(average) is not None:
                    color = QColor(current().accent)
                    color.setAlphaF(0.05 + 0.35 * (c.value(average) / peak if peak else 0))
                    item.setBackground(color)
                self.table.setItem(i, j, item)
        visible = source
        for level, title, keys in self.path:
            visible = [r for r in visible if r.key in keys]
        self.comparison_rows = visible
        if self.path and self.path[-1][0] == "action":
            self.comparison_rows = [
                r for r in source if all(r.key in keys for level, title, keys in self.path[:-1])
            ]
        previous = self.choices.currentData()
        self.choices.blockSignals(True)
        self.choices.clear()
        if not self.path:
            found = [
                p
                for p in leaks(visible, average, restricted)
                if p.cell.total is not None and p.cell.total > ERROR
            ][:3]
        else:
            found = leaks(visible, average, restricted)

        def offer(title, detail, level, target, decisions):
            data = (level, target, [r.key for r in decisions])
            self.choices.addItem(title, data)
            index = self.choices.count() - 1
            self.choices.setItemData(index, detail, Qt.ItemDataRole.ToolTipRole)
            if previous and previous[0] == level and set(previous[2]) == set(data[2]):
                self.choices.setCurrentIndex(index)

        for pattern in found:
            p, st, sit, _ = pattern.key
            if self.path and self.path[-1][0] == "action":
                break
            if self.path and self.path[-1][0] == "group":
                for kind, c, nloss in pattern.actions:
                    title = f"{name(kind)}   ·   {_celltext(c, average, unit)}"
                    detail = f"{name(kind)}   ·   решений {len(c.rows)}   ·   раздач с потерями {nloss}"
                    if kind in pattern.repeat:
                        detail += (
                            f"   /   Потеря повторяется в {nloss} из {pattern.rated_hands} оценённых раздач"
                        )
                    offer(title, detail, "action", name(kind), c.rows)
                continue
            title = f"{p} · {STREET_RU.get(st, st)} · {sit}"
            losing_hands = len(
                {
                    (r.source, r.hand_id)
                    for r in pattern.cell.rows
                    if r.measured is not None and r.measured > ERROR
                }
            )
            if restricted:
                status = "Ограниченная выборка"
            elif pattern.repeat:
                status = "Повторяется потеря · " + ", ".join(map(name, pattern.repeat))
            elif not pattern.cell.rated:
                status = "Нет оценок"
            elif not losing_hands:
                status = "Нет измеренных потерь"
            elif losing_hands == 1:
                status = "Одна раздача с потерей"
            else:
                status = "Повтор не подтверждён"
            detail = f"{status}   /   Оценённых раздач {pattern.rated_hands}   ·   с потерями {losing_hands}"
            offer(
                f"{title}   ·   {_celltext(pattern.cell, average, unit)}",
                detail,
                "group",
                title,
                pattern.cell.rows,
            )
        self.choices.blockSignals(False)
        self.update_preview()
        self.choices.setVisible(bool(self.choices.count()))
        self.open.setVisible(bool(self.choices.count()))
        self.open.setEnabled(bool(self.choices.count()))
        self.open.setText("Показать ходы" if self.path and self.path[-1][0] == "group" else "Разобрать")
        return visible


class StrategyDialog(QDialog):
    def __init__(self, parent, rows, restricted=False):
        super().__init__(parent)
        self.setWindowTitle("Мои действия / Стратегия")
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(9)
        self.cohorts, self.reasons = (
            comparisons(rows)
            if not restricted
            else ([], {"выборка только ошибок или ручная очередь": len(rows)})
        )
        self.which = QComboBox()
        for c in self.cohorts:
            _, unit, p, st, sit, families, short = c.signature
            self.which.addItem(
                f"{p} · {STREET_RU.get(st, st)} · {sit} · {unit} · "
                + ", ".join(map(name, families))
                + (" · колл олл-ин" if short else "")
            )
        v.addWidget(self.which)
        self.coverage = label("", "section", wrap=True)
        v.addWidget(self.coverage)
        self.bars = []
        if self.cohorts:
            for title in ("Мои действия", "Стратегия"):
                line = QHBoxLayout()
                v.addLayout(line)
                caption = label(title, "section")
                caption.setFixedWidth(116)
                line.addWidget(caption)
                bar = SelectableBar()
                bar.setAccessibleName(title)
                bar.setMouseTracking(True)
                line.addWidget(bar, 1)
                bar.picked.connect(self.pick)
                self.bars.append(bar)
            self.table = QTableWidget(0, 4)
            style_table(self.table)
            self.table.setHorizontalHeaderLabels(["Действие", "Моя доля", "Доля модели", "Разница, п.п."])
            self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            self.table.verticalHeader().hide()
            self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            self.table.currentCellChanged.connect(self.pick)
            v.addWidget(self.table)
            line = QHBoxLayout()
            v.addLayout(line)
            self.caption = label("", "section")
            line.addWidget(self.caption, 1)
            self.open_example = QPushButton("Разобрать решение")
            self.open_example.setObjectName("tinted")
            self.open_example.clicked.connect(self.open_selected)
            line.addWidget(self.open_example)
            self.examples = QListWidget()
            self.examples.itemDoubleClicked.connect(self.open_selected)
            v.addWidget(self.examples, 1)
            v.addWidget(
                label(
                    "Доли рассчитаны на одной выборке. Разница показывает частоту выбора, а не потерю EV.",
                    "caption",
                    wrap=True,
                )
            )
            self.which.currentIndexChanged.connect(self.render)
            self.render(0)
            self.resize(710, 540)
        else:
            self.which.hide()
            v.addWidget(
                label(
                    "Для сравнения нужны сохранённые частоты действий для конкретной руки. Доступные оценки EV можно открыть в разборе решения.",
                    "caption",
                    wrap=True,
                )
            )
            reasons = " · ".join(f"{k} — {n}" for k, n in self.reasons.items()) or "нет наблюдений"
            self.coverage.setText(f"Сопоставимо 0/{len(rows)}. {reasons}.")
            self.resize(510, 180)
        close = QPushButton("Вернуться к потерям EV")
        close.clicked.connect(self.accept)
        v.addWidget(close)

    def render(self, index):
        c = self.cohorts[index]
        self.coverage.setText(
            f"Сопоставимо {len(c.members)}/{c.total}   ·   "
            + (" · ".join(f"{k} — {n}" for k, n in c.reasons.items()) or "Все решения сопоставимы")
        )
        self.families = list(c.model)
        for bar, values in zip(self.bars, [c.player, c.model]):
            bar.set_mix([(k, None, values[k], 0) for k in self.families])
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.families))
        self.table.setFixedHeight(34 + 32 * len(self.families))
        for i, k in enumerate(self.families):
            delta = 100 * (c.player[k] - c.model[k])
            signed = f"{delta:+.1f}".replace(".", ",") if abs(delta) >= 0.05 else "0,0"
            for j, text in enumerate((name(k), percent(c.player[k]), percent(c.model[k]), signed)):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, item)
        self.table.blockSignals(False)
        self.pick(next(i for i, k in enumerate(self.families) if c.examples[k]))

    def pick(self, i, *_):
        if not self.cohorts or not 0 <= i < len(self.families):
            return
        c = self.cohorts[self.which.currentIndex()]
        if self.table.currentRow() != i:
            self.table.selectRow(i)
            return
        for bar in self.bars:
            bar.choose(i)
        self.examples.clear()
        family = self.families[i]
        self.example_rows = c.examples[family]
        self.caption.setText(f"{name(family)}   ·   {len(self.example_rows)} из {len(c.members)} решений")
        self.open_example.setEnabled(bool(self.example_rows))
        for r in self.example_rows:
            cards = " ".join(r.state.hero_cards)
            desc = move(r.kind, r.total)
            loss = (
                f"потеря EV {metric(r.measured)} {aggregate_unit(r)}"
                if r.measured is not None
                else "нет оценки EV"
            )
            self.examples.addItem(f"№{r.hand_id}   ·   {cards}   ·   {desc}   ·   {loss}")
        if self.example_rows:
            self.examples.setCurrentRow(0)
        else:
            self.examples.addItem("Так не сыграно ни в одном сопоставимом решении.")

    def open_selected(self, *_):
        index = self.examples.currentRow()
        if 0 <= index < len(self.example_rows):
            show_compare(self, self.example_rows[index])
