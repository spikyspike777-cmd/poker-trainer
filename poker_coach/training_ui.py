"""Отчёт, решение вслепую и локальная очередь повторов. Исходная сессия только читается."""
from PySide6.QtCore import QSettings,Qt
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QComboBox,QListWidget,QDoubleSpinBox,QCheckBox
from .training_review import Decision,select,summary
from .betting import from_state
from .coach import ACTION_RU
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView, QProgressBar, QMessageBox
from .training_review import loss_groups, aggregate_unit, missing_reasons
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

class Exercise(QDialog):
    def __init__(self,parent,r,later):
        super().__init__(parent);self.setWindowTitle('Повторить · до решения');self.r=r;self.later=later
        p=r.prompt();v=QVBoxLayout(self);self.question=QLabel(f"№{p['hand']} · {p['position']} · {p['street']}\nРука: {' '.join(p['hero'])}   Стол: {' '.join(p['board']) or 'до флопа'}\nБанк {p['pot']:g} BB · стек {p['stack']:g} BB · доплатить {p['to_call']:g} BB")
        self.question.setTextFormat(Qt.TextFormat.PlainText);v.addWidget(self.question)
        hist=[str(p['preflop'] or '')]+[f'{st}: {actor} {action}'+(f' {x:g}' if x else '') for (st,actor,action),x in zip(p['history'],p['amounts'])]
        line=QLabel('До хода: '+(' · '.join(x for x in hist if x) or 'линия не записана'));line.setWordWrap(True);line.setTextFormat(Qt.TextFormat.PlainText);v.addWidget(line)
        b=from_state(r.state);self.choice=QComboBox()
        for k in (['fold','call'] if b.due else ['check'])+(['raise' if b.high else 'bet'] if b.can_raise else []):self.choice.addItem(ACTION_RU[k],k)
        v.addWidget(self.choice);self.amount=QDoubleSpinBox();self.amount.setDecimals(4);self.amount.setRange(b.minimum,b.maximum);self.amount.setSuffix(' BB всего');v.addWidget(self.amount)
        self.choice.currentIndexChanged.connect(lambda _:self.amount.setEnabled(self.choice.currentData() in ('bet','raise')));self.amount.setEnabled(False)
        self.submit=QPushButton('Ответить');self.submit.clicked.connect(self.answer);v.addWidget(self.submit);self.feedback=QLabel('');self.feedback.setWordWrap(True);self.feedback.setTextFormat(Qt.TextFormat.PlainText);v.addWidget(self.feedback)
        self.save=QPushButton('Повторить позже');self.save.clicked.connect(self.defer);v.addWidget(self.save);self.resize(510,330)
    def defer(self):
        self.later.put(self.r);self.save.setText('Сохранено в «На потом»');self.save.setEnabled(False)
    def answer(self):
        try:loss=self.r.grade(self.choice.currentData(),self.amount.value())
        except ValueError as e:self.feedback.setText(str(e));return
        xs=[f"{ACTION_RU.get(k,k)} {to:g}: {ev:+.3g} {self.r.unit}" for k,to,_,ev in self.r.alternatives]
        self.feedback.setText(('Потеря вашего решения: '+f'{loss:g} {self.r.unit}' if loss is not None else 'EV выбранного хода не измерено.')+'\n'+(' · '.join(xs) or self.r.reason or 'Нет измеренных альтернатив.'))
        self.submit.setEnabled(False);self.choice.setEnabled(False);self.amount.setEnabled(False)

GROUPS = ('Позиция', 'Улица', 'Стек, BB', 'Банк, BB', 'Ситуация')


def button(layout, text, slot):
    w = QPushButton(text)
    layout.addWidget(w)
    w.clicked.connect(slot)
    return w


def number(value):
    return 'нет оценки' if value is None else f'{value:.3f}'.rstrip('0').rstrip('.').replace('.', ',')


class Report(QDialog):
    def __init__(self, parent, rows, visit=None, later=None, source=None):
        super().__init__(parent)
        self.setWindowTitle('Решения и упражнения')
        self.rows = select(rows)
        self.source = source or ', '.join(sorted({r.source for r in self.rows})) or 'нет данных'
        self.visit, self.later = visit, later or Later()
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
                box.addItem(x, x)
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
        self.groups.setHorizontalHeaderLabels(['Группа', 'Единица', 'Оценено', 'Сумма', 'Среднее', 'Доля от максимума'])
        self.groups.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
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
        button(buttons, 'Убрать из «На потом»', self.remove)
        self.buttons = buttons
        self.list.itemDoubleClicked.connect(lambda _: self.practice())
        v.addWidget(label('Потеря EV сравнивает оценённые ходы одного расчёта. Это не фактический проигрыш. Малые выборки не описывают стиль игры.', 'caption', wrap=True))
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
            cells = (g.name, g.unit, f'{g.rated}/{len(g.decisions)}', number(g.loss), number(g.average))
            for j, txt in enumerate(cells):
                cell = QTableWidgetItem(txt)
                if j >= 2:
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.groups.setItem(i, j, cell)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(round(100 * (g.loss or 0) / peaks[g.unit]) if peaks[g.unit] else 0)
            if g.loss is None: bar.setFormat('—')
            self.groups.setCellWidget(i, 5, bar)
            if self.drill == (g.name, g.unit):
                self.visible = list(g.decisions)
                self.groups.selectRow(i)
        self.back.setVisible(self.drill is not None)
        self.breadcrumb.setText('Выбрано: ' + ' · '.join(self.drill) if self.drill else 'Все группы текущего отбора')
        self.list.clear()
        totals = loss_groups(self.visible)
        n, rated = len(self.visible), sum(g.rated for g in totals)
        self.stat.setText(f'Уникальных решений: {n} · покрытие {rated}/{n}\n' + '\n'.join(
            f'{g.unit}: {g.rated}/{len(g.decisions)} · ' + (f'сумма {number(g.loss)}, среднее {number(g.average)}' if g.loss is not None else ('только индивидуальные значения: шкала не подтверждена' if g.rated else 'нет оценки')) for g in totals))
        self.coverage.setText(f'Оценено {rated} из {n}')
        for r in self.visible:
            self.list.addItem(f'№{r.hand_id} · момент {r.step+1} · {r.street} · {r.filters()[0]} · ' +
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
        if r and self.visit and r.locator:
            self.accept()
            self.visit(r)
        elif r:
            self.practice()

    def practice(self):
        r = self.selected()
        if r and r.state: Exercise(self, r, self.later).exec()
        elif r: self.stat.setText(r.reason or 'Отсутствует состояние до хода.')

    def remove(self):
        r = self.selected()
        if r:
            self.later.put(r, True)
            self.fill()
