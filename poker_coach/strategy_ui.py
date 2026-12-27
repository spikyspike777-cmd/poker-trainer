"""Shared read-only widgets for comparison of saved alternatives."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHeaderView, QLabel,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from .coach import ACTION_RU
from .strategy_review import actions, answer_key, matches, played
from .training_review import aggregate_unit
from .ui_widgets import MixBar


def fmt(x):
    return '—' if x is None else f'{x:.12g}'.replace('.', ',')


def name(k):
    return ACTION_RU.get(k,k)


def style_table(table):
    p=current()
    table.setStyleSheet(f"QTableWidget {{background:{p.panel}; color:{p.text}; gridline-color:{p.separator}; selection-background-color:{p.selection}; selection-color:{p.text};}} QHeaderView::section,QTableCornerButton::section {{background:{p.field};color:{p.text};padding:3px;border:1px solid {p.separator};}}")


class SelectableBar(MixBar):
    picked=Signal(int)

    def mousePressEvent(self,event):
        fraction=event.position().x()/max(self.width(),1)
        end=0.
        for i,(_,_,f,_) in enumerate(self.mix):
            end+=f
            if fraction<end:
                self.picked.emit(i)
                break

    def choose(self,i):
        self.selected_segment=i
        self.update()

    def paintEvent(self,event):
        super().paintEvent(event)
        from PySide6.QtGui import QPainter,QPen,QColor
        from .ui_theme import current
        i=getattr(self,'selected_segment',-1)
        if 0<=i<len(self.mix) and self.mix[i][2]>0:
            x=self.width()*sum(t[2] for t in self.mix[:i])
            w=self.width()*self.mix[i][2]
            p=QPainter(self)
            p.setPen(QPen(QColor(current().text),2))
            p.drawRect(round(x)+1,1,max(1,round(w)-2),6)
            p.end()


class CompareActions(QWidget):
    def __init__(self,r,attempt=None,parent=None,paid_now=None,hand=None):
        super().__init__(parent)
        self.r=r
        self.rows=actions(r)
        self.unit=aggregate_unit(r)
        self.original=next((x for x in self.rows if matches(x,played(r))),None)
        v=QVBoxLayout(self)
        v.setContentsMargins(2,2,2,2)
        def label(text):
            w=QLabel(text);w.setTextFormat(Qt.TextFormat.PlainText);w.setWordWrap(True);v.addWidget(w)
            return w
        if r.state:
            s=r.prompt()
            label(f"{' '.join(s['hero'])}  ·  {' '.join(s['board']) or 'без борда'}  ·  {s['position']}  ·  {STREET_RU.get(s['street'],s['street'])}\nБанк {fmt(s['pot'])} BB · стек {fmt(s['stack'])} BB · колл {fmt(s['to_call'])} BB")
            toggle=QPushButton('История до хода')
            toggle.setCheckable(True);v.addWidget(toggle)
            history=label(' / '.join(filter(None,[s['preflop'],*[' '.join(map(str,h)) + (f' до {fmt(s["amounts"][i])}' if i<len(s['amounts']) and s['amounts'][i] is not None else '') for i,h in enumerate(s['history'])]])) or 'Нет записи')
            history.hide();toggle.toggled.connect(history.setVisible)
        elif hand:
            label('Действия исходной руки: '+hand)
        scope={'abstract':'частоты абстрактной группы, не точной руки','exact':'частоты расчёта руки'}.get(r.frequency_scope,'без подтверждённых частот')
        if not self.rows or self.rows[0].frequency is None:
            scope='без подтверждённого полного распределения'
        label(f'EV: {self.unit}, {r.origin}. Источник: {r.valuation_source or "не указан"} · {scope}.')
        if r.kind:
            label('Сыграно: '+name(r.kind)+(f' до {fmt(r.total)} BB' if r.total is not None else '')+
                  (f' · уравниваемая часть до {fmt(r.effective_total)} BB' if r.effective_total is not None else '')+
                  (' · EV не измерено' if self.original is None else ''))
        if attempt:
            label('Ваш ответ: '+name(attempt.kind)+(f' до {fmt(attempt.to)} BB' if attempt.to is not None else '')+
                  (' · EV не измерено' if attempt.loss is None else ''))
        if not self.rows:
            label('Для этого решения нет оценок EV.');return
        peak=max(x.ev for x in self.rows)
        freq=self.rows[0].frequency is not None
        maxf=max(x.frequency for x in self.rows) if freq else None
        label('Лучший по EV — '+', '.join(name(x.kind) for x in self.rows if x.ev==peak)+
              ('. Чаще всего — '+', '.join(name(x.kind) for x in self.rows if x.frequency==maxf) if freq else ''))
        self.bar=SelectableBar()
        if freq:self.bar.set_mix([(x.kind,x.total,x.frequency,x.ev) for x in self.rows])
        v.addWidget(self.bar)
        table=self.table=QTableWidget(len(self.rows),6)
        style_table(table)
        table.setHorizontalHeaderLabels(['Действие','Добавить, BB','Итог, BB','EV','От лучшего','Метки'])
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.verticalHeader().hide()
        table.setMinimumHeight(115);table.setMaximumHeight(240)
        table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        for i,x in enumerate(self.rows):
            marks=[]
            if self.original==x:marks.append('Сыграно')
            if matches(x,answer_key(r,attempt)):marks.append('Ваш ответ')
            if x.ev==peak:marks.append('Максимум EV')
            if freq and x.frequency==maxf:marks.append('Чаще всего')
            if freq:marks.append(f'{x.frequency:.1%}')
            added=x.added if x.added is not None else (paid_now or {}).get((x.kind,x.total))
            for j,text in enumerate((name(x.kind),fmt(added),fmt(x.total),fmt(x.ev),fmt(peak-x.ev),' · '.join(marks))):
                cell=QTableWidgetItem(text);cell.setToolTip(text);table.setItem(i,j,cell)
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(table);self.detail=label('')
        def picked(i,*_):
            if i<0:return
            x=self.rows[i]
            self.bar.choose(i)
            diff='; EV исходного хода не измерено' if self.original is None else f'; разница с исходным {fmt(x.ev-self.original.ev)} {self.unit}'
            amount=(f' до {fmt(x.total)} BB' if x.kind not in ('fold','check') else '')
            cost=f' · добавить {fmt(x.added)} BB' if x.added is not None else ''
            self.detail.setText(f'{name(x.kind)}{amount}{cost} · отставание от лучшего {fmt(peak-x.ev)} {self.unit}'+diff)
        table.currentCellChanged.connect(picked);self.bar.picked.connect(table.selectRow)
        table.selectRow(0)


def show_compare(parent,r,attempt=None):
    dialog=QDialog(parent);dialog.setWindowTitle('Сравнить действия')
    v=QVBoxLayout(dialog);v.addWidget(CompareActions(r,attempt,dialog))
    close=QPushButton('Вернуться');v.addWidget(close);close.clicked.connect(dialog.accept)
    dialog.resize(740,480);dialog.exec()

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QComboBox,QHBoxLayout
from .engine import STREET_RU
from .strategy_review import cells, leaks, MIN_RATED_HANDS, MIN_ERROR_HANDS
from .training_series import ERROR
from .ui_theme import current


def _celltext(c,average,unit):
    if not c:return 'нет решений'
    value=c.value(average)
    txt=(fmt(value)+' '+unit if value is not None else
         'без общей шкалы' if c.rated else 'нет оценки')
    return f'{txt} · {c.rated}/{len(c.rows)}'


class LossMap(QWidget):
    """Report-mode child; membership is kept as decision objects, never parsed from labels."""
    changed=Signal()

    def __init__(self,parent=None):
        super().__init__(parent)
        v=QVBoxLayout(self);v.setContentsMargins(0,0,0,0)
        line=QHBoxLayout();v.addLayout(line)
        line.addWidget(QLabel('Единица:'))
        self.unit=QComboBox();line.addWidget(self.unit)
        self.legend=QLabel();self.legend.setWordWrap(True);line.addWidget(self.legend,1)
        self.legend.setToolTip(f'Повтор: ≥{MIN_RATED_HANDS} разных оценённых раздач и одно действие с потерей > {ERROR:g} в ≥{MIN_ERROR_HANDS} раздачах. Это критерий показа, а не статистическая значимость.')
        self.table=QTableWidget()
        style_table(self.table)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(98);self.table.setMaximumHeight(165)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.cellClicked.connect(self.pick_cell)
        v.addWidget(self.table)
        self.choices=QComboBox();self.choices.setMinimumContentsLength(25)
        self.choices.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        bar=QHBoxLayout();v.addLayout(bar);bar.addWidget(self.choices,1)
        self.open=QPushButton('Разобрать');bar.addWidget(self.open)
        self.open.clicked.connect(self.pick_choice)
        self.summary=QLabel();self.summary.setTextFormat(Qt.TextFormat.PlainText);self.summary.setWordWrap(True)
        v.addWidget(self.summary)
        self.path=[]
        self.unit.currentIndexChanged.connect(self.reset_path)

    def reset_path(self,*_):
        self.path=[];self.changed.emit()

    def back(self):
        if self.path:self.path.pop()
        self.changed.emit()

    def pick_cell(self,i,j):
        cell=self.grid.get((self.unit.currentText(),self.pos[i],self.streets[j]))
        if cell:
            self.path=[('cell',self.pos[i]+' · '+STREET_RU.get(self.streets[j],self.streets[j]),frozenset(r.key for r in cell.rows))]
            self.changed.emit()

    def pick_choice(self):
        data=self.choices.currentData()
        if data:
            self.path.append((data[0],data[1],frozenset(data[2])))
            self.changed.emit()

    def render(self,rows,average,restricted):
        units=sorted({aggregate_unit(r) for r in rows})
        old=self.unit.currentText()
        self.unit.blockSignals(True);self.unit.clear();self.unit.addItems(units)
        if old in units:self.unit.setCurrentText(old)
        self.unit.blockSignals(False)
        unit=self.unit.currentText()
        source=[r for r in rows if aggregate_unit(r)==unit]
        self.grid=cells(source)
        self.pos=sorted({p for u,p,st in self.grid})
        self.streets=list(STREET_RU)
        self.legend.setText(('Цвет: средняя потеря' if average else 'Цвет: сумма потерь')+
                            ' · тем интенсивнее, чем больше. Числа: оценено/всего.'+
                            (' Ограниченная выборка: выводы о типичном поведении отключены.' if restricted else ''))
        self.table.setRowCount(len(self.pos));self.table.setColumnCount(len(self.streets))
        self.table.setHorizontalHeaderLabels([STREET_RU[x] for x in self.streets])
        self.table.setVerticalHeaderLabels(self.pos)
        peak=max((c.value(average) or 0 for c in self.grid.values()),default=0)
        for i,p in enumerate(self.pos):
            for j,st in enumerate(self.streets):
                c=self.grid.get((unit,p,st));text=_celltext(c,average,unit)
                item=QTableWidgetItem(text);item.setToolTip(p+' · '+STREET_RU[st]+': '+text)
                if c and c.value(average) is not None:
                    color=QColor(current().accent)
                    color.setAlphaF(.05+.35*(c.value(average)/peak if peak else 0))
                    item.setBackground(color)
                self.table.setItem(i,j,item)
        visible=source
        for level,title,keys in self.path:visible=[r for r in visible if r.key in keys]
        self.comparison_rows=visible
        if self.path and self.path[-1][0]=="action":
            self.comparison_rows=[r for r in source if all(r.key in keys for level,title,keys in self.path[:-1])]
        self.choices.clear()
        if not self.path:
            found=[p for p in leaks(visible,average,restricted) if p.cell.total is not None and p.cell.total>ERROR][:3]
        else:
            found=leaks(visible,average,restricted)
        for pattern in found:
            p,st,sit,_=pattern.key
            if self.path and self.path[-1][0] in ('group','action'):
                if self.path[-1][0]=='action':break
                for kind,c,nloss in pattern.actions:
                    self.choices.addItem(f'{name(kind)}: {_celltext(c,average,unit)} · ошибок в {nloss} разд.',('action',name(kind),[r.key for r in c.rows]))
                continue
            title=f'{p} · {STREET_RU.get(st,st)} · {sit}'
            status=('ограниченная выборка' if restricted else 'повтор: '+', '.join(map(name,pattern.repeat)) if pattern.repeat
                    else 'разовый случай' if len({(r.source,r.hand_id) for r in pattern.cell.rows if r.measured is not None and r.measured>ERROR})==1 else 'повтор не подтверждён')
            parts='; '.join(f'{name(k)}: {fmt(c.total)} {unit}, потери в {n} разд.' for k,c,n in pattern.actions if n and c.total is not None)
            text=f'{title} · {_celltext(pattern.cell,average,unit)} · {status}'+(' · '+parts if parts else '')
            # Directly selecting a recommendation is a single navigation level.
            self.choices.addItem(text,('group',title,[r.key for r in pattern.cell.rows]))
            self.choices.setItemData(self.choices.count()-1,text,Qt.ItemDataRole.ToolTipRole)
        if not self.path:
            self.summary.setText('Для разбора: '+('   |   '.join(f'{p.key[0]} · {STREET_RU.get(p.key[1],p.key[1])} · {p.key[2]}: {fmt(p.cell.value(average))} {unit}' for p in found) or 'нет сопоставимых потерь'))
        else:
            self.summary.setText(self.choices.currentText() or 'В списке ниже только решения этого отбора.')
        self.choices.setToolTip(self.choices.currentText() or 'Нет групп с измеренными потерями')
        self.open.setEnabled(self.choices.count()>0)
        return visible

from PySide6.QtWidgets import QListWidget
from .strategy_review import comparisons


class StrategyDialog(QDialog):
    def __init__(self,parent,rows,restricted=False):
        super().__init__(parent)
        self.setWindowTitle('Мои действия / Стратегия')
        v=QVBoxLayout(self)
        self.cohorts,self.reasons=comparisons(rows) if not restricted else ([],{'выборка только ошибок или ручная очередь':len(rows)})
        self.which=QComboBox()
        for c in self.cohorts:
            _,unit,p,st,sit,families,short=c.signature
            self.which.addItem(f'{p} · {STREET_RU.get(st,st)} · {sit} · {unit} · '+', '.join(map(name,families))+(' · колл олл-ин' if short else ''))
        v.addWidget(self.which)
        self.coverage=QLabel();self.coverage.setWordWrap(True);v.addWidget(self.coverage)
        self.bars=[]
        for title in ('Мои действия','Стратегия'):
            line=QHBoxLayout();v.addLayout(line)
            line.addWidget(QLabel(title))
            bar=SelectableBar();line.addWidget(bar,1)
            bar.picked.connect(self.pick);self.bars.append(bar)
        self.table=QTableWidget(0,4)
        style_table(self.table)
        self.table.setHorizontalHeaderLabels(['Семейство','Мои действия','Стратегия','Разница, п.п.'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.cellClicked.connect(self.pick);v.addWidget(self.table)
        self.examples=QListWidget();v.addWidget(self.examples)
        v.addWidget(QLabel('Разница долей описывает выбор действий, а не потерю EV.'))
        close=QPushButton('Вернуться к потерям EV');close.clicked.connect(self.accept);v.addWidget(close)
        self.which.currentIndexChanged.connect(self.render)
        self.resize(690,460)
        if self.cohorts:self.render(0)
        else:
            self.coverage.setText(f'Сопоставимо 0/{len(rows)}. '+('; '.join(f'{k}: {n}' for k,n in self.reasons.items()) or 'нет наблюдений')+'. Можно посмотреть потери EV.')
            self.which.hide();self.table.hide();self.examples.hide()

    def render(self,i):
        c=self.cohorts[i]
        self.coverage.setText(f'Сопоставимо {len(c.members)}/{c.total}. '+('; '.join(f'{k}: {n}' for k,n in c.reasons.items()) or 'Все решения сопоставимы.'))
        self.families=list(c.model)
        for bar,values in zip(self.bars,[c.player,c.model]):
            bar.set_mix([(k,None,values[k],0) for k in self.families])
        self.table.setRowCount(len(self.families))
        for i,k in enumerate(self.families):
            for j,text in enumerate((name(k),f'{100*c.player[k]:.1f}%',f'{100*c.model[k]:.1f}%',f'{100*(c.player[k]-c.model[k]):+.1f}')):
                self.table.setItem(i,j,QTableWidgetItem(text))
        self.pick(0)

    def pick(self,i,*_):
        if not self.cohorts or not 0<=i<len(self.families):return
        c=self.cohorts[self.which.currentIndex()]
        self.table.selectRow(i)
        for bar in self.bars:bar.choose(i)
        self.examples.clear()
        for r in c.examples[self.families[i]]:
            self.examples.addItem(f'№{r.hand_id} · момент {r.step+1} · {name(self.families[i])}')
        if not self.examples.count():self.examples.addItem('Так не сыграно ни в одном сопоставимом решении.')
