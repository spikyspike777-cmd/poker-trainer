"""Отчёт, решение вслепую и локальная очередь повторов. Исходная сессия только читается."""
import json

from PySide6.QtCore import QEvent, QLocale, QSettings, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QComboBox, QDialog, QDoubleSpinBox, QGridLayout,
    QHBoxLayout, QHeaderView, QLabel, QListWidget, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QStyledItemDelegate, QTableWidget, QTableWidgetItem, QTextBrowser,
    QVBoxLayout, QWidget,
)

from .strategy_ui import show_compare, LossMap, StrategyDialog, move as describe_move
from .betting import from_state
from .coach import ACTION_RU
from .engine import STREET_RU
from .training_progress import Progress, progress_stats
from .training_review import Decision, aggregate_unit, loss_groups, missing_reasons, reconcile, select
from .training_series import ERROR, Series, build_queue, legal_kinds, rated_actions
from .ui_theme import current
from .ui_widgets import CardRow, label, panel


class Later:
    def __init__(self, settings=None):
        self.s = settings or QSettings('PokerCoach', 'DecisionPractice')

    def items(self):
        try:
            raw = json.loads(self.s.value('v1', '[]'))
        except (ValueError, TypeError):
            return []
        rows = []
        if not isinstance(raw, list):
            return rows
        for record in raw[-250:]:
            if not isinstance(record, dict):
                continue
            try:
                r = Decision.unpack(record)
            except (ValueError, TypeError, KeyError):
                continue
            if (isinstance(r.step, int) and isinstance(r.alternatives, (list, tuple))
                    and all(isinstance(s, str) for s in (r.source, r.hand_id, r.kind, r.street, r.unit, r.reason))):
                rows.append(reconcile(r))
        return rows

    def put(self, r, remove=False):
        rows = {x.key: x for x in self.items()}
        rows.pop(r.key, None)
        if not remove:
            rows[r.key] = r
        self.s.setValue('v1', json.dumps([x.packed() for x in list(rows.values())[-250:]], ensure_ascii=False))
        self.s.sync()


def bb(value):
    """Match the precision of the manual target field; never alias nearby sizes."""
    return f'{value:.8f}'.rstrip('0').rstrip('.').replace('.', ',')


class TargetAmount(QDoubleSpinBox):
    """Keep up to eight significant decimal places without padding whole BB."""
    def __init__(self):
        super().__init__()
        self.setLocale(QLocale(QLocale.Language.Russian))
        self.setDecimals(8)
        self.setPrefix('до ')
        self.setSuffix(' BB')

    def textFromValue(self, value):
        return bb(value)

    def validate(self, text, pos):
        return super().validate(text.replace('.', ','), pos)

    def valueFromText(self, text):
        return super().valueFromText(text.replace('.', ','))


class BlindCover(QWidget):
    def __init__(self, target):
        super().__init__(target)
        self.setObjectName('blindPracticeCover')
        self.setStyleSheet('QWidget#blindPracticeCover {background:' + current().bg + ';}')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setGeometry(target.rect())
        target.installEventFilter(self)
        self.show()
        self.raise_()

    def eventFilter(self, target, event):
        if event.type() == QEvent.Type.Resize:
            self.setGeometry(target.rect())
        return False

class Exercise(QDialog):
    def __init__(self, parent, r, later, on_attempt=None):
        super().__init__(parent)
        self.setWindowTitle('Тренировка вслепую')
        self.series = Series([r] if isinstance(r, Decision) else r)
        self.later, self.on_attempt = later, on_attempt
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        outer.addWidget(self.scroll)
        self.page = None
        self.resize(710, 540)
        self.question_page()

    def new_page(self):
        if self.page is not None:
            self.page.hide()
            self.scroll.takeWidget()
            self.page.deleteLater()
        self.page = QWidget()
        self.page.setObjectName('scrollBody')
        layout = QVBoxLayout(self.page)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        self.scroll.setWidget(self.page)
        self.scroll.verticalScrollBar().setValue(0)
        return layout

    def question_page(self):
        self.r = r = self.series.current
        p = r.prompt()
        b = from_state(r.state)
        v = self.new_page()
        top = QHBoxLayout()
        v.addLayout(top)
        street = STREET_RU.get(p['street'], p['street'])
        self.question = label(f"{street} · {p['position']}", 'headline')
        self.question.setTextFormat(Qt.TextFormat.PlainText)
        top.addWidget(self.question)
        top.addWidget(label(f'Задача {self.series.index + 1} из {len(self.series.rows)}', 'caption'), 1)
        self.skip_button = button(top, 'Пропустить', self.skip)
        button(top, 'Завершить', self.finish)
        frame, table = panel(margins=13, spacing=8)
        v.addWidget(frame)
        cards = QHBoxLayout()
        table.addLayout(cards)
        for title, key, slots in [('Ваша рука', 'hero', 2), ('Борд', 'board', 5)]:
            column = QVBoxLayout()
            column.addWidget(label(title, 'caption'))
            row = CardRow(64, slots)
            row.set_cards(p[key])
            row.setAccessibleName(title + ' ' + ' '.join(p[key]))
            column.addWidget(row)
            cards.addLayout(column)
            cards.addSpacing(14)
        cards.addStretch()
        amounts = QGridLayout()
        cards.addLayout(amounts)
        for i, (name, value) in enumerate([('Банк', p['pot']), ('Стек', p['stack']), ('Доплатить', p['to_call'])]):
            amounts.addWidget(label(name, 'caption'), i, 0)
            amounts.addWidget(label(f'{bb(value)} BB', 'section'), i, 1, Qt.AlignmentFlag.AlignRight)
        hist = []
        if p['preflop']:
            tokens = p['preflop'].split('/')
            if not len(tokens) % 2:
                moves = [f'{seat} {ACTION_RU.get(move, move.replace("bb", " BB"))}'
                         for seat, move in zip(tokens[::2], tokens[1::2])]
                hist.append('Префлоп · ' + ' → '.join(moves))
            else:
                hist.append(p['preflop'])
        for i, (st, actor, action) in enumerate(p['history']):
            amount = p['amounts'][i] if i < len(p['amounts']) else None
            size = f' {bb(amount)} BB' if amount else (' (размер неизвестен)' if amount is None and action in ('bet', 'raise', 'allin') else '')
            role = {'hero':'герой', 'villain':'соперник'}.get(actor, actor)
            hist.append(f'{STREET_RU.get(st, st)}: {role} {ACTION_RU.get(action, action)}{size}')
        line = label(' · '.join(x for x in hist if x) or 'История до хода не записана', 'caption', wrap=True)
        line.setTextFormat(Qt.TextFormat.PlainText)
        table.addWidget(line)
        self.actions = QHBoxLayout()
        v.addLayout(self.actions)
        self.action_group = QButtonGroup(self.page)
        self.action_buttons = {}
        available = legal_kinds(r)
        self.kind = available[0]
        for kind in available:
            w = button(self.actions, ACTION_RU[kind], lambda checked, k=kind: self.choose(k))
            w.setCheckable(True)
            pal = current()
            w.setStyleSheet(f'QPushButton:checked {{border:2px solid {pal.accent}; background:{pal.accent_tint};}}')
            self.action_group.addButton(w)
            self.action_buttons[kind] = w
        self.action_buttons[self.kind].setChecked(True)
        self.selection = QLabel()
        v.addWidget(self.selection)
        self.sizes = QWidget()
        sizes = QVBoxLayout(self.sizes)
        sizes.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.sizes)
        quick = QHBoxLayout()
        sizes.addLayout(quick)
        self.amount = TargetAmount()
        self.amount.setRange(b.minimum, b.maximum)
        self.delta = label('', 'section')
        self.exact_target = None
        def manual(val):
            self.exact_target = None
            self.delta.setText(f'Добавить {bb(val-b.paid)} BB')
        self.amount.valueChanged.connect(manual)
        self.amount.lineEdit().textEdited.connect(lambda _: setattr(self, 'exact_target', None))
        manual(self.amount.value())
        edits = QHBoxLayout()
        edits.addWidget(self.amount, 1)
        edits.addWidget(self.delta, 1)
        sizes.addLayout(edits)
        targets = sorted({t for k,t,ev in rated_actions(r) if k in ('bet','raise')})
        # Wrapping grid avoids an arbitrarily wide dialog for a many-size tree.
        grid = QGridLayout()
        quick.addLayout(grid)
        def set_target(value):
            self.amount.setValue(value)
            # QDoubleSpinBox rounds to its displayed precision. A button refers
            # to the exact saved price, even for recurring fractions of a BB.
            self.exact_target = value
        for i, t in enumerate(targets):
            w = QPushButton(f'до {bb(t)} BB')
            w.setObjectName('preset')
            w.setAutoDefault(False)
            w.clicked.connect(lambda _, val=t: set_target(val))
            grid.addWidget(w, i//4, i%4)
        self.choose(self.kind)
        self.result_panel, result = panel(margins=12, spacing=6)
        self.result_panel.hide()
        v.addWidget(self.result_panel)
        self.feedback = label('', 'section', wrap=True)
        self.feedback.setTextFormat(Qt.TextFormat.PlainText)
        result.addWidget(self.feedback)
        self.compare_answer=button(result,'Сравнить действия',lambda: show_compare(self,self.r,self.series.attempts[self.series.index]))
        self.compare_answer.hide()
        v.addStretch()
        bottom = QHBoxLayout()
        v.addLayout(bottom)
        self.save = button(bottom, 'На потом', self.defer)
        bottom.addStretch()
        self.submit = button(bottom, 'Ответить', self.answer)
        self.submit.setMinimumWidth(170)
        self.submit.setObjectName('primary')
        self.theory = button(bottom, 'Освежить тему', self.open_theory)
        self.theory.hide()
        last = self.series.index == len(self.series.rows) - 1
        self.next_button = button(bottom, 'К итогам' if last else 'Дальше', self.advance)
        self.next_button.setObjectName('primary')
        self.next_button.hide()

    def choose(self, kind):
        self.kind = kind
        self.selection.setText('Ваш выбор: ' + ACTION_RU[kind])
        self.sizes.setVisible(kind in ('bet','raise'))

    def defer(self):
        self.later.put(self.r)
        self.save.setText('Сохранено в «На потом»')
        self.save.setEnabled(False)

    def answer(self):
        if self.series.index in self.series.attempts:
            return
        try:
            target = self.exact_target if self.exact_target is not None else self.amount.value()
            a = self.series.answer(self.kind, target)
        except ValueError as exc:
            self.result_panel.show()
            self.feedback.setText(str(exc))
            return
        if self.on_attempt: self.on_attempt(a)
        def move(kind, to):
            return ACTION_RU.get(kind, kind) + (f' до {bb(to)} BB' if to is not None and kind in ('bet','raise','allin') else '')
        r = self.r
        xs = rated_actions(r)
        best = max(xs, key=lambda x:x[2]) if xs else None
        unit = aggregate_unit(r)
        original = move(r.kind, r.total)
        played = f'{bb(r.measured)} {unit}' if r.measured is not None else 'нет оценки'
        loss = f'Потеря EV {bb(a.loss)} {unit}' if a.loss is not None else 'EV выбранного хода не измерено.'
        prices = '   ·   '.join(f'{move(k, t)} {bb(ev)}' for k, t, ev in sorted(xs, key=lambda x: -x[2]))
        self.feedback.setText('\n'.join([
            f'Ваш ход — {move(a.kind, a.to)}   ·   {loss}',
            f'Раздача №{r.hand_id}   ·   исходный ход — {original}   ·   потеря EV {played}',
            'Лучший из оценённых — ' + (move(best[0], best[1]) if best else 'нет оценки'),
            f'EV в {unit}   ·   {prices}' if prices else (r.reason or 'Нет сохранённых альтернатив'),
        ]))
        self.result_panel.show()
        for w in self.action_buttons.values():
            w.hide()
        self.selection.hide()
        self.sizes.hide()
        self.submit.setEnabled(False)
        self.submit.hide()
        self.skip_button.setEnabled(False)
        self.skip_button.hide()
        self.compare_answer.show()
        self.theory.show()
        self.next_button.show()
        self.scroll.verticalScrollBar().setValue(0)

    def open_theory(self):
        from . import theory
        idx = 3 if from_state(self.r.state).due else 5
        d = QDialog(self)
        d.setWindowTitle(theory.CHAPTERS[idx][0])
        v = QVBoxLayout(d)
        page = QTextBrowser()
        page.setHtml(theory.html(idx, current()))
        v.addWidget(page)
        button(v, 'Вернуться к вопросу', d.accept)
        d.resize(580,420)
        d.exec()

    def skip(self):
        if self.series.index in self.series.attempts: return
        self.series.skip()
        if self.on_attempt: self.on_attempt(self.series.attempts[self.series.index])
        self.advance()

    def advance(self):
        if self.series.index not in self.series.attempts: return
        if self.series.index + 1 == len(self.series.rows):
            self.finish()
        else:
            self.series.index += 1
            self.question_page()

    def finish(self):
        v = self.new_page()
        answers, skips, rated, means = self.series.statistics()
        v.addWidget(label('Серия завершена', 'headline'))
        remaining = len(self.series.rows) - answers - skips
        v.addWidget(QLabel(f'Ответов {answers}   ·   оценено {rated}   ·   пропущено {skips}   ·   осталось {remaining}'))
        v.addWidget(QLabel('Средняя потеря: ' + (', '.join(f'{number(x)} {u}' for u,x in means.items()) or 'нет сопоставимых оценок')))
        errors = self.series.mistakes()
        def retry():
            self.series = Series(errors)
            self.question_page()
        w = button(v, f'Повторить ошибки серии ({len(errors)})', retry)
        w.setEnabled(bool(errors))
        button(v, 'Вернуться в отчёт', self.accept)


GROUPS = ('Позиция', 'Улица', 'Стек, BB', 'Банк, BB', 'Ситуация')


def button(layout, text, slot):
    w = QPushButton(text)
    w.setAutoDefault(False)
    layout.addWidget(w)
    w.clicked.connect(slot)
    return w


def number(value):
    if value is None:
        return 'нет оценки'
    if 0 < value < .0005:
        return '<0,001'
    return f'{value:.3f}'.rstrip('0').rstrip('.').replace('.', ',')


class LossBar(QStyledItemDelegate):
    """Paint a comparable strip under the numeric value; no per-row child widgets."""
    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        percent = index.data(Qt.ItemDataRole.UserRole)
        if percent is None:
            return
        pal = current()
        track = option.rect.adjusted(5, option.rect.height()-5, -5, -2)
        painter.fillRect(track, QColor(pal.separator))
        track.setWidth(round(track.width() * percent / 100))
        painter.fillRect(track, QColor(pal.accent))


class Report(QDialog):
    def __init__(self, parent, rows, visit=None, later=None, source=None):
        super().__init__(parent)
        self.setWindowTitle('Решения и упражнения')
        self.rows = select(rows)
        self.source = source or ', '.join(sorted({r.source for r in self.rows})) or 'нет данных'
        self.sources = {source} if source else {r.source for r in self.rows}
        self.visit, self.later = visit, later or Later()
        self.progress = Progress(self.later.s)
        self.drill = None
        self.v = v = QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(9)
        heading = QHBoxLayout()
        v.addLayout(heading)
        self.source_label = label('', 'headline')
        heading.addWidget(self.source_label, 1)
        self.strategy_button = button(heading,'Мои действия / Стратегия',self.compare_strategy)
        self.progress_button = button(heading, '', self.show_progress)
        self.refresh_progress()
        bar = QHBoxLayout()
        v.addLayout(bar)
        self.controls = []
        for name in GROUPS:
            box = QComboBox()
            box.setAccessibleName(name)
            box.addItem(name, None)
            bar.addWidget(box)
            self.controls.append(box)
        self.mode = QComboBox()
        self.mode.addItems(['Все решения', 'Потери в 2+ раздачах', 'На потом'])
        self.mode.setItemData(1, 'Одинаковое действие с потерей EV в двух или более разных раздачах в отборе.', Qt.ItemDataRole.ToolTipRole)
        bar.addWidget(self.mode)
        for control in self.controls:
            control.currentIndexChanged.connect(self.change_filters)
        self.mode.currentIndexChanged.connect(self.reload_pool)
        stats, summary_layout = panel(margins=10, spacing=4)
        self.stat = label('', 'section', wrap=True)
        self.stat.setTextFormat(Qt.TextFormat.PlainText)
        summary_layout.addWidget(self.stat)
        v.addWidget(stats)
        line = QHBoxLayout()
        v.addLayout(line)
        self.map_mode=QComboBox()
        self.map_mode.addItems(['Группы','Карта потерь'])
        line.addWidget(self.map_mode)
        self.coverage = button(line, '', self.show_reasons)
        self.group_label = QLabel('Группировать')
        line.addWidget(self.group_label)
        self.dimension = QComboBox()
        self.dimension.addItems(GROUPS)
        line.addWidget(self.dimension)
        self.sort = QComboBox()
        self.sort.addItems(['По сумме потерь', 'По средней потере'])
        line.addWidget(self.sort)
        self.dimension.currentIndexChanged.connect(self.change_filters)
        self.sort.currentIndexChanged.connect(self.fill)
        self.groups = QTableWidget(0, 6)
        self.groups.setHorizontalHeaderLabels(['Группа', 'Единица', 'Оценено', 'Сумма', 'Среднее', 'К максимуму'])
        self.groups.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        pal = current()
        self.groups.setStyleSheet(f'QTableWidget {{ background:{pal.panel}; color:{pal.text}; gridline-color:{pal.separator}; selection-background-color:{pal.selection}; selection-color:{pal.text}; }} QHeaderView::section {{background:{pal.field}; color:{pal.text}; padding:3px; border:1px solid {pal.separator};}}')
        self.groups.setItemDelegateForColumn(5, LossBar(self.groups))
        self.groups.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.groups.setShowGrid(False)
        self.groups.verticalHeader().setDefaultSectionSize(32)
        self.groups.verticalHeader().hide()
        self.groups.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.groups.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.groups.cellClicked.connect(self.pick)
        self.groups.cellActivated.connect(self.pick)
        v.addWidget(self.groups)
        self.map=LossMap();v.addWidget(self.map)
        self.map.changed.connect(self.fill)
        self.map_mode.currentIndexChanged.connect(self.change_filters)
        l = QHBoxLayout()
        v.addLayout(l)
        self.breadcrumb = QLabel()
        self.breadcrumb.setWordWrap(True)
        l.addWidget(self.breadcrumb, 1)
        self.back = button(l, 'Назад к группам', self.back_level)
        button(l, 'Сбросить фильтры', self.reset)
        self.list = QListWidget()
        v.addWidget(self.list)
        buttons = QHBoxLayout()
        v.addLayout(buttons)
        self.compare_button = button(buttons,'Сравнить действия',lambda: show_compare(self,self.selected()))
        self.open_button = button(buttons, 'Открыть момент', self.locate)
        self.practice_button = button(buttons, 'Повторить вслепую', self.practice)
        self.remove_button = button(buttons, 'Убрать из «На потом»', self.remove)
        buttons.addStretch()
        self.train_button = button(buttons, 'Тренировать выборку', self.train_selection)
        self.errors_button=button(buttons,'Только ошибки',lambda:self.train_selection(errors=True))
        self.train_button.setObjectName('primary')
        self.list.currentRowChanged.connect(self.update_buttons)
        self.buttons = buttons
        self.list.itemDoubleClicked.connect(lambda _: self.practice())
        v.addWidget(label('Потеря EV сравнивает оценённые ходы одного расчёта. Это не фактический проигрыш. Малые выборки не описывают стиль игры.', 'caption', wrap=True))
        self.resize(950, 640)
        self.reload_pool()

    def reload_pool(self, *_):
        # The saved queue can contain streets/positions absent from this import.
        self.pool = ([r for r in self.later.items() if r.source in self.sources]
                     if self.mode.currentIndex() == 2 else self.rows)
        choices = [set() for _ in GROUPS]
        for r in self.pool:
            for values, value in zip(choices, r.filters()):
                values.add(value)
        for box, name, values in zip(self.controls, GROUPS, choices):
            selected = box.currentData()
            previous = box.blockSignals(True)
            box.clear()
            box.addItem(name, None)
            for x in sorted(values):
                box.addItem(STREET_RU.get(x, x), x)
            if selected in values:
                box.setCurrentIndex(box.findData(selected))
            box.blockSignals(previous)
        self.change_filters()

    def update_buttons(self, *_):
        r = self.selected()
        self.compare_button.setEnabled(r is not None)
        self.practice_button.setEnabled(bool(r and r.state))
        self.practice_button.setToolTip('' if not r or r.state else r.reason or 'Нет состояния до хода')
        self.remove_button.setEnabled(bool(r and self.mode.currentIndex() == 2))
        self.open_button.setEnabled(bool(self.visit and r and (
            r.locator or any(x.key == r.key and x.locator for x in self.rows))))

    def back_level(self):
        if self.map_mode.currentIndex(): self.map.back()
        else: self.change_filters()

    def change_filters(self, *args):
        self.map.path=[]
        self.drill = None
        self.fill()

    def reset(self):
        for box in [*self.controls, self.mode]:
            box.blockSignals(True)
            box.setCurrentIndex(0)
            box.blockSignals(False)
        self.reload_pool()

    def pick(self, row, column):
        if 0 <= row < len(self.group_rows):
            g = self.group_rows[row]
            self.drill = (g.name, g.unit)
            self.fill()

    def fill(self, *args):
        saved = self.selected() if hasattr(self, 'visible') else None
        mode = self.mode.currentIndex()
        self.remove_button.setVisible(mode == 2)
        self.source_label.setText(('На потом' if mode == 2 else 'Разбор решений') + ' · ' + self.source)
        self.filtered = select(self.pool, [b.currentData() for b in self.controls], mode == 1)
        by_average = bool(self.sort.currentIndex())
        mapping = bool(self.map_mode.currentIndex())
        self.groups.setVisible(not mapping)
        self.map.setVisible(mapping)
        self.dimension.setVisible(not mapping)
        self.group_label.setVisible(not mapping)
        self.errors_button.setVisible(mapping)
        self.train_button.setText('Тренировать группу' if mapping else 'Тренировать выборку')
        if mapping:
            self.visible=self.map.render(self.filtered,by_average,mode!=0)
            trail = []
            for level,title,_ in self.map.path:
                if trail and level == 'group':
                    trail.pop()  # The group name already includes position and street.
                trail.append(title)
            self.breadcrumb.setText(' → '.join(trail) if trail else 'Все решения · ' + self.map.unit.currentText())
            self.back.setText('Назад');self.back.setVisible(bool(self.map.path))
        else:
            self.back.setText('Назад к группам')
            self.render_groups(by_average)
        self.list.clear()
        totals = loss_groups(self.visible)
        n, rated = len(self.visible), sum(g.rated for g in totals)
        coverage = f'Оценено во всех группах {rated}/{n}\n' if len(totals) > 1 else ''
        self.stat.setText(coverage + ('\n'.join(
            f'{g.unit}   ·   оценено {g.rated}/{len(g.decisions)}   ·   ' +
            (f'потеря EV {number(g.loss)}   ·   в среднем {number(g.average)} за решение'
             if g.loss is not None else ('индивидуальные оценки без общей шкалы' if g.rated else 'нет оценки'))
            for g in totals) or 'Нет решений в выбранной группе'))
        self.coverage.setText(f'Оценено {rated} из {n}')
        self.coverage.setToolTip('Почему для части решений нет оценки EV' if rated < n else 'Все решения оценены' if n else '')
        self.coverage.setEnabled(rated < n)
        self.train_button.setEnabled(bool(n))
        self.errors_button.setEnabled(any(r.measured is not None and r.measured > ERROR for r in self.visible))
        self.strategy_button.setEnabled(bool(n))
        self.train_button.setToolTip(f'По текущему отбору · решений {n}')
        for r in self.visible:
            # Journal keys use a database frame id, not a local move number.
            moment = f'момент {r.step+1}'
            if r.source == 'Журнал':
                moment = f'шаг {r.locator[1]+1}' if r.locator else f'кадр №{r.step}'
            context = f'{STREET_RU.get(r.street,r.street)} · {r.filters()[0]}'
            cards = ' '.join(r.state.hero_cards) if r.state else ''
            price = (f'{number(r.measured)} {aggregate_unit(r)}' if r.measured is not None
                     else 'пропуск · ' + (r.reason or 'нет EV'))
            parts = (f'№{r.hand_id}', moment, context, cards, describe_move(r.kind,r.total), price)
            self.list.addItem('   ·   '.join(x for x in parts if x))
        if self.visible:
            self.list.setCurrentRow(next((i for i, r in enumerate(self.visible) if saved and r.key == saved.key), 0))
        else:
            self.breadcrumb.setText('Сохраните упражнение кнопкой «На потом».' if mode == 2 and not self.pool
                                    else 'Нет решений для этих фильтров или режима. Сбросьте фильтры.')
        self.update_buttons()

    def render_groups(self, by_average):
        self.group_rows = loss_groups(self.filtered, self.dimension.currentIndex(), by_average)
        self.groups.clearSelection()
        self.groups.setCurrentCell(-1, -1)
        self.groups.setRowCount(len(self.group_rows))
        self.groups.horizontalHeaderItem(5).setText('К макс. средней' if by_average else 'К макс. сумме')
        self.groups.horizontalHeaderItem(5).setToolTip('Относительно максимума в тех же единицах')
        peaks = {}
        for group in self.group_rows:
            peaks[group.unit] = max(peaks.get(group.unit, 0), group.metric(by_average) or 0)
        self.visible = self.filtered
        active = None
        for i, g in enumerate(self.group_rows):
            cells = (STREET_RU.get(g.name, g.name), g.unit, f'{g.rated}/{len(g.decisions)}', number(g.loss), number(g.average))
            for j, txt in enumerate(cells):
                cell = QTableWidgetItem(txt)
                cell.setToolTip(txt)
                if j >= 2:
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.groups.setItem(i, j, cell)
            value = g.metric(by_average)
            pct = round(100 * (value or 0) / peaks[g.unit]) if peaks[g.unit] else 0
            indicator = QTableWidgetItem(f'{pct}%' if value is not None else '—')
            indicator.setToolTip('Доля от максимума среди групп в тех же единицах')
            if value is not None:
                indicator.setData(Qt.ItemDataRole.UserRole, pct)
            indicator.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.groups.setItem(i, 5, indicator)
            if self.drill == (g.name, g.unit):
                self.visible = list(g.decisions)
                self.groups.selectRow(i)
                active = self.drill
        self.drill = active
        self.back.setVisible(self.drill is not None)
        self.breadcrumb.setText('Выбрано: ' + ' · '.join(STREET_RU.get(x,x) for x in self.drill) if self.drill else 'Все группы текущего отбора')

    def show_reasons(self):
        reasons = missing_reasons(self.visible)
        QMessageBox.information(self, 'Покрытие EV', '\n'.join(f'{why}: {n}' for why,n in reasons.items()) or 'Пропусков нет.')

    def selected(self):
        i = self.list.currentRow()
        return self.visible[i] if 0 <= i < len(self.visible) else None

    def locate(self):
        r = self.selected()
        if r and not r.locator:
            r = next((x for x in self.rows if x.key == r.key), r)
        if r and self.visit and r.locator:
            self.accept()
            self.visit(r)
        elif r:
            self.practice()

    def compare_strategy(self):
        rows=self.map.comparison_rows if self.map_mode.currentIndex() else self.visible
        StrategyDialog(self, rows, self.mode.currentIndex()!=0).exec()

    def practice(self):
        r = self.selected()
        if r and r.state: self.masked_exercise([r])
        elif r: self.stat.setText(r.reason or 'Отсутствует состояние до хода.')

    def record_attempt(self, attempt):
        self.progress.add(attempt)

    def refresh_progress(self):
        rows = [x for x in self.progress.items() if x['source'] in self.sources]
        tasks, count, pairs = progress_stats(rows)
        self.progress_button.setText(f'Мои повторы · задач {tasks}, попыток {count}')
        return tasks, count, pairs

    def show_progress(self):
        tasks, count, pairs = self.refresh_progress()
        d = QDialog(self)
        d.setWindowTitle('Мои повторы')
        v = QVBoxLayout(d)
        v.addWidget(label('Мои повторы', 'headline'))
        v.addWidget(label(f'{self.source}   ·   задач {tasks}   ·   попыток {count}', 'section'))
        if not pairs:
            v.addWidget(label('Для сравнения пройдите одну и ту же задачу дважды. Учитываются оценённые ответы в BB при неизменном расчёте.', 'caption', wrap=True))
        for unit, (n, first, last) in pairs.items():
            v.addWidget(label(f'Средняя потеря EV   ·   {unit}   ·   сопоставимых задач {n}', 'section'))
            for title, val in [('Первая попытка', first), ('Последняя попытка', last)]:
                bar = QProgressBar()
                bar.setRange(0,1000)
                peak = max(first,last)
                bar.setValue(round(val/peak*1000) if peak else 0)
                v.addWidget(QLabel(f'{title}: {number(val)} {unit}'))
                bar.setTextVisible(False)
                bar.setFixedHeight(8)
                pal = current()
                bar.setStyleSheet(f'QProgressBar {{background:{pal.fill}; border:0;}} QProgressBar::chunk {{background:{pal.accent};}}')
                v.addWidget(bar)
            delta = last - first
            change = 'Без изменений' if not delta else ('Потеря снизилась' if delta < 0 else 'Потеря выросла') + f' на {number(abs(delta))} {unit}'
            v.addWidget(label(change, 'section'))
        def clear():
            message = (f'Удалить попытки из источника «{self.source}»? '
                       'Раздачи, отложенные задачи и другие источники сохранятся.')
            if QMessageBox.question(d, 'Сброс прогресса', message,
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
                self.progress.clear(self.sources)
                self.refresh_progress()
                d.accept()
        bottom = QHBoxLayout()
        v.addLayout(bottom)
        button(bottom, 'Сбросить прогресс…', clear).setEnabled(bool(count))
        bottom.addStretch()
        button(bottom, 'Закрыть', d.accept).setObjectName('primary')
        d.resize(500, d.sizeHint().height())
        d.exec()

    def masked_exercise(self, rows):
        # Do not hide a modal QDialog itself: hide() ends its nested exec().
        # Cover the full client area of each ancestor, including import/session
        # windows behind the report. Restore only these temporary covers.
        covers = []
        ancestor = self
        while ancestor:
            window = ancestor.window()
            if window.isVisible():
                cover = BlindCover(window)
                covers.append(cover)
            ancestor = window.parentWidget()
        try:
            dialog = Exercise(self, rows, self.later, getattr(self, 'record_attempt', None))
            dialog.exec()
        finally:
            for cover in covers:
                cover.parentWidget().removeEventFilter(cover)
                cover.hide()
                cover.deleteLater()
        if hasattr(self, 'refresh_progress'):
            self.refresh_progress()

    def train_selection(self,*_,errors=False):
        d = QDialog(self)
        d.setWindowTitle('Тренировать выборку')
        v = QVBoxLayout(d)
        mode = QComboBox()
        mode.addItems(['Вся выборка', 'Только ошибки'])
        mode.setCurrentIndex(int(errors))
        v.addWidget(mode)
        length = QComboBox()
        length.addItems(['5', '10', '20'])
        v.addWidget(length)
        info = QLabel()
        info.setWordWrap(True)
        v.addWidget(info)
        go = button(v, 'Начать', d.accept)
        def preview(*_):
            qs, count, excluded = build_queue(self.visible, int(length.currentText()), bool(mode.currentIndex()), 0)
            info.setText(f'Подходящих раздач: {count}. В серии: {len(qs)}.\n' +
                         ('Исключены: ' + '; '.join(f'{k}: {n}' for k,n in excluded.items()) if excluded else 'Без повторов раздач.'))
            go.setEnabled(bool(qs))
            go.setText(f'Начать: {len(qs)} задач')
        mode.currentIndexChanged.connect(preview)
        length.currentIndexChanged.connect(preview)
        preview()
        button(v, 'Назад', d.reject)
        if d.exec():
            rows, _, _ = build_queue(self.visible, int(length.currentText()), bool(mode.currentIndex()))
            self.masked_exercise(rows)

    def remove(self):
        r = self.selected()
        if r and self.mode.currentIndex()==2:
            active = self.drill
            path = list(self.map.path)
            self.later.put(r, True)
            self.reload_pool()
            if path:
                remaining = {row.key for row in self.visible}
                self.map.path = [(kind, title, keys & remaining) for kind, title, keys in path if keys & remaining]
                self.fill()
            if active and any((g.name, g.unit) == active for g in self.group_rows):
                self.drill = active
                self.fill()
