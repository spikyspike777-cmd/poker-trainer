"""Отчёт, решение вслепую и локальная очередь повторов. Исходная сессия только читается."""
from PySide6.QtCore import QSettings,Qt
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QComboBox,QListWidget,QDoubleSpinBox,QCheckBox
from .training_review import Decision,select,summary
from .betting import from_state
from .coach import ACTION_RU
from .engine import STREET_RU
from PySide6.QtWidgets import QStyledItemDelegate, QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView, QProgressBar, QMessageBox
from .training_review import loss_groups, aggregate_unit, missing_reasons
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QGridLayout, QTextBrowser, QButtonGroup, QWidget
from .training_series import legal_kinds, rated_actions, build_queue, Series
from .training_progress import Progress, progress_stats
from PySide6.QtGui import QColor
from .ui_theme import current
from .ui_widgets import label
import json

class Later:
    def __init__(self,settings=None):self.s=settings or QSettings('PokerCoach','DecisionPractice')
    def items(self):
        try:return [Decision.unpack(d) for d in json.loads(self.s.value('v1','[]'))]
        except (ValueError,TypeError,KeyError):return []
    def put(self,r,remove=False):
        rows={x.key:x for x in self.items()}
        if remove:rows.pop(r.key,None)
        else:rows[r.key]=r
        self.s.setValue('v1',json.dumps([x.packed() for x in list(rows.values())[-250:]],ensure_ascii=False));self.s.sync()

def bb(value):
    """Match the precision of the manual target field; never alias nearby sizes."""
    return f'{value:.8f}'.rstrip('0').rstrip('.').replace('.', ',')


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
        self.outer = QVBoxLayout(self)
        self.page = None
        self.resize(690, 480)
        self.question_page()

    def new_page(self):
        if self.page is not None:
            self.outer.removeWidget(self.page)
            self.page.hide()
            self.page.deleteLater()
        self.page = QWidget()
        self.outer.addWidget(self.page)
        return QVBoxLayout(self.page)

    def question_page(self):
        self.r = r = self.series.current
        p = r.prompt()
        b = from_state(r.state)
        v = self.new_page()
        top = QHBoxLayout()
        v.addLayout(top)
        top.addWidget(label(f'{self.series.index+1} из {len(self.series.rows)}', 'headline'), 1)
        self.skip_button = button(top, 'Пропустить', self.skip)
        button(top, 'Завершить', self.finish)
        self.question = QLabel(f"№{p['hand']} · {p['position']} · {STREET_RU.get(p['street'], p['street'])}\nРука: {' '.join(p['hero'])}   Стол: {' '.join(p['board']) or 'до флопа'}\nБанк {p['pot']:g} BB · стек {p['stack']:g} BB · доплатить {p['to_call']:g} BB")
        self.question.setTextFormat(Qt.TextFormat.PlainText)
        v.addWidget(self.question)
        hist = [p['preflop']] if p['preflop'] else []
        for i, (st, actor, action) in enumerate(p['history']):
            amount = p['amounts'][i] if i < len(p['amounts']) else None
            size = f' {amount:g}' if amount else (' (размер неизвестен)' if amount is None and action in ('bet', 'raise', 'allin') else '')
            role = {'hero':'герой', 'villain':'соперник'}.get(actor, actor)
            hist.append(f'{STREET_RU.get(st, st)}: {role} {ACTION_RU.get(action, action)}{size}')
        line = QLabel('До хода: ' + (' · '.join(x for x in hist if x) or 'линия не записана'))
        line.setWordWrap(True)
        line.setTextFormat(Qt.TextFormat.PlainText)
        v.addWidget(line)
        self.actions = QHBoxLayout()
        v.addLayout(self.actions)
        self.action_group = QButtonGroup(self.page)
        self.action_buttons = {}
        self.kind = legal_kinds(r)[0]
        for kind in legal_kinds(r):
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
        v.addWidget(self.sizes)
        quick = QHBoxLayout()
        sizes.addLayout(quick)
        self.amount = QDoubleSpinBox()
        self.amount.setDecimals(8)
        self.amount.setRange(b.minimum, b.maximum)
        self.amount.setPrefix('до ')
        self.amount.setSuffix(' BB')
        self.delta = QLabel()
        self.amount.valueChanged.connect(lambda val: self.delta.setText(f'добавить {bb(val-b.paid)} BB'))
        sizes.addWidget(self.amount)
        sizes.addWidget(self.delta)
        self.delta.setText(f'добавить {bb(self.amount.value()-b.paid)} BB')
        targets = sorted({t for k,t,ev in rated_actions(r) if k in ('bet','raise')})
        # Wrapping grid avoids an arbitrarily wide dialog for a many-size tree.
        grid = QGridLayout()
        quick.addLayout(grid)
        for i, t in enumerate(targets):
            w = QPushButton(f'до {bb(t)} BB')
            w.clicked.connect(lambda _, val=t: self.amount.setValue(val))
            grid.addWidget(w, i//5, i%5)
        self.choose(self.kind)
        self.submit = button(v, 'Ответить', self.answer)
        self.feedback = QLabel('')
        self.feedback.setWordWrap(True)
        self.feedback.setTextFormat(Qt.TextFormat.PlainText)
        v.addWidget(self.feedback)
        bottom = QHBoxLayout()
        v.addLayout(bottom)
        self.save = button(bottom, 'На потом', self.defer)
        self.theory = button(bottom, 'Освежить тему', self.open_theory)
        self.theory.hide()
        self.next_button = button(bottom, 'Дальше', self.advance)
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
            a = self.series.answer(self.kind, self.amount.value())
        except ValueError as exc:
            self.feedback.setText(str(exc))
            return
        if self.on_attempt: self.on_attempt(a)
        def move(kind, to):
            return ACTION_RU.get(kind, kind) + (f' до {bb(to)} BB' if to is not None and kind in ('bet','raise','allin') else '')
        r = self.r
        xs = rated_actions(r)
        best = max(xs, key=lambda x:x[2]) if xs else None
        unit = aggregate_unit(r)
        self.feedback.setText('\n'.join([
            'Ваш ход: ' + move(a.kind, a.to) + ' · исходный ход: ' + move(r.kind, r.total),
            ('Потеря вашего решения: ' + f'{a.loss:g} {unit}') if a.loss is not None else 'EV выбранного хода не измерено.',
            'Лучший из оценённых: ' + (move(best[0],best[1]) if best else 'нет оценки'),
            ' · '.join(f'{move(k,t)}: {ev:+.3g} {unit}' for k,t,ev in xs)]))
        for w in self.action_buttons.values(): w.setEnabled(False)
        self.sizes.setEnabled(False)
        self.submit.setEnabled(False)
        self.skip_button.setEnabled(False)
        self.theory.show()
        self.next_button.show()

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
        v.addWidget(QLabel(f'Ответов: {answers} · пропусков: {skips} · оценено: {rated}'))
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
    layout.addWidget(w)
    w.clicked.connect(slot)
    return w


def number(value):
    return 'нет оценки' if value is None else f'{value:.3f}'.rstrip('0').rstrip('.').replace('.', ',')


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
        self.visit, self.later = visit, later or Later()
        self.progress = Progress(self.later.s)
        self.drill = None
        self.v = v = QVBoxLayout(self)
        self.source_label = label('', 'headline')
        v.addWidget(self.source_label)
        bar = QHBoxLayout()
        v.addLayout(bar)
        self.controls = []
        for i, name in enumerate(GROUPS):
            box = QComboBox()
            box.addItem(name, None)
            for x in sorted({r.filters()[i] for r in self.rows}):
                box.addItem(STREET_RU.get(x,x), x)
            bar.addWidget(box)
            self.controls.append(box)
        self.mode = QComboBox()
        self.mode.addItems(['Все решения', 'Повторяющиеся ошибки', 'На потом'])
        bar.addWidget(self.mode)
        for control in [*self.controls, self.mode]:
            control.currentIndexChanged.connect(self.change_filters)
        self.stat = QLabel()
        self.stat.setWordWrap(True)
        v.addWidget(self.stat)
        line = QHBoxLayout()
        v.addLayout(line)
        self.coverage = button(line, '', self.show_reasons)
        line.addWidget(QLabel('Группировать:'))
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
        self.groups.verticalHeader().hide()
        self.groups.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.groups.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.groups.cellClicked.connect(self.pick)
        self.groups.cellActivated.connect(self.pick)
        v.addWidget(self.groups)
        l = QHBoxLayout()
        v.addLayout(l)
        self.breadcrumb = QLabel()
        l.addWidget(self.breadcrumb, 1)
        self.back = button(l, 'Назад к группам', self.change_filters)
        button(l, 'Сбросить фильтры', self.reset)
        self.list = QListWidget()
        v.addWidget(self.list)
        buttons = QHBoxLayout()
        v.addLayout(buttons)
        button(buttons, 'Открыть момент', self.locate)
        button(buttons, 'Повторить вслепую', self.practice)
        self.remove_button = button(buttons, 'Убрать из «На потом»', self.remove)
        button(buttons, 'Тренировать выборку', self.train_selection)
        self.buttons = buttons
        self.list.itemDoubleClicked.connect(lambda _: self.practice())
        v.addWidget(label('Потеря EV сравнивает оценённые ходы одного расчёта. Это не фактический проигрыш. Малые выборки не описывают стиль игры.', 'caption', wrap=True))
        self.progress_button = button(v, '', self.show_progress)
        self.refresh_progress()
        self.resize(930, 620)
        self.fill()

    def change_filters(self, *args):
        self.drill = None
        self.fill()

    def reset(self):
        for box in [*self.controls, self.mode]:
            box.blockSignals(True)
            box.setCurrentIndex(0)
            box.blockSignals(False)
        self.change_filters()

    def pick(self, row, column):
        if 0 <= row < len(self.group_rows):
            g = self.group_rows[row]
            self.drill = (g.name, g.unit)
            self.fill()

    def fill(self, *args):
        saved = self.selected() if hasattr(self, 'visible') else None
        mode = self.mode.currentIndex()
        self.remove_button.setEnabled(mode == 2)
        pool = self.later.items() if mode == 2 else self.rows
        if mode == 2:
            pool = [r for r in pool if r.source in self.source.split(', ')]
        self.source_label.setText('Источник: ' + self.source + (' · На потом' if mode == 2 else ''))
        self.filtered = select(pool, [b.currentData() for b in self.controls], mode == 1)
        self.group_rows = loss_groups(self.filtered, self.dimension.currentIndex(), bool(self.sort.currentIndex()))
        self.groups.setRowCount(len(self.group_rows))
        peaks = {g.unit: max((x.loss or 0 for x in self.group_rows if x.unit == g.unit), default=0) for g in self.group_rows}
        self.visible = [] if self.drill else self.filtered
        for i, g in enumerate(self.group_rows):
            cells = (STREET_RU.get(g.name, g.name), g.unit, f'{g.rated}/{len(g.decisions)}', number(g.loss), number(g.average))
            for j, txt in enumerate(cells):
                cell = QTableWidgetItem(txt)
                if j >= 2:
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.groups.setItem(i, j, cell)
            pct = round(100 * (g.loss or 0) / peaks[g.unit]) if peaks[g.unit] else 0
            indicator = QTableWidgetItem(f'{pct}%' if g.loss is not None else '—')
            if g.loss is not None:
                indicator.setData(Qt.ItemDataRole.UserRole, pct)
            indicator.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.groups.setItem(i, 5, indicator)
            if self.drill == (g.name, g.unit):
                self.visible = list(g.decisions)
                self.groups.selectRow(i)
        self.back.setVisible(self.drill is not None)
        self.breadcrumb.setText('Выбрано: ' + ' · '.join(STREET_RU.get(x,x) for x in self.drill) if self.drill else 'Все группы текущего отбора')
        self.list.clear()
        totals = loss_groups(self.visible)
        n, rated = len(self.visible), sum(g.rated for g in totals)
        self.stat.setText(f'Уникальных решений: {n} · покрытие {rated}/{n}\n' + '\n'.join(
            f'{g.unit}: {g.rated}/{len(g.decisions)} · ' + (f'сумма {number(g.loss)}, среднее {number(g.average)}' if g.loss is not None else ('только индивидуальные значения: шкала не подтверждена' if g.rated else 'нет оценки')) for g in totals))
        self.coverage.setText(f'Оценено {rated} из {n}')
        for r in self.visible:
            self.list.addItem(f'№{r.hand_id} · момент {r.step+1} · {STREET_RU.get(r.street,r.street)} · {r.filters()[0]} · ' +
                              (f'{number(r.measured)} {aggregate_unit(r)}' if r.measured is not None else 'пропуск: ' + (r.reason or 'нет EV')))
        if self.visible:
            self.list.setCurrentRow(next((i for i, r in enumerate(self.visible) if saved and r.key == saved.key), 0))
        else:
            self.breadcrumb.setText('Нет решений для этих фильтров или режима. Сбросьте фильтры.')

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

    def practice(self):
        r = self.selected()
        if r and r.state: self.masked_exercise([r])
        elif r: self.stat.setText(r.reason or 'Отсутствует состояние до хода.')

    def record_attempt(self, attempt):
        self.progress.add(attempt)

    def refresh_progress(self):
        rows = [x for x in self.progress.items() if x['source'] in self.source.split(', ')]
        tasks, count, pairs = progress_stats(rows)
        self.progress_button.setText(f'Мои повторы · задач {tasks}, попыток {count}')
        return tasks, count, pairs

    def show_progress(self):
        tasks, count, pairs = self.refresh_progress()
        d = QDialog(self)
        d.setWindowTitle('Мои повторы')
        v = QVBoxLayout(d)
        v.addWidget(label(f'{self.source} · уникальных задач: {tasks} · попыток: {count}', 'headline'))
        if not pairs:
            v.addWidget(QLabel('Для сравнения нужны две оценённые попытки одной задачи с неизменной шкалой BB и оценкой.'))
        for unit, (n, first, last) in pairs.items():
            v.addWidget(QLabel(f'{unit} · одни и те же задачи: {n}'))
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
        def clear():
            if QMessageBox.question(d, 'Сброс прогресса', 'Удалить только историю тренировок для всех источников? Раздачи и «На потом» останутся.') == QMessageBox.StandardButton.Yes:
                self.progress.clear()
                self.refresh_progress()
                d.accept()
        button(v, 'Сбросить весь прогресс…', clear)
        button(v, 'Закрыть', d.accept)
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

    def train_selection(self):
        d = QDialog(self)
        d.setWindowTitle('Тренировать выборку')
        v = QVBoxLayout(d)
        mode = QComboBox()
        mode.addItems(['Вся выборка', 'Только ошибки'])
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
        if r:
            self.later.put(r, True)
            self.fill()
