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
            label(f"{' '.join(s['hero'])}  ·  {' '.join(s['board']) or 'без борда'}  ·  {s['position']}  ·  {s['street']}\nБанк {fmt(s['pot'])} BB · стек {fmt(s['stack'])} BB · колл {fmt(s['to_call'])} BB")
            toggle=QPushButton('История до хода')
            toggle.setCheckable(True);v.addWidget(toggle)
            history=label(' / '.join(filter(None,[s['preflop'],*[' '.join(map(str,h)) + (f' до {fmt(s["amounts"][i])}' if i<len(s['amounts']) and s['amounts'][i] is not None else '') for i,h in enumerate(s['history'])]])) or 'Нет записи')
            history.hide();toggle.toggled.connect(history.setVisible)
        elif hand:
            label('Действия исходной руки: '+hand)
        scope={'abstract':'частоты абстрактной группы, не точной руки','exact':'частоты расчёта руки'}.get(r.frequency_scope,'без подтверждённых частот')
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
            self.detail.setText(f'{name(x.kind)} до {fmt(x.total)} BB · отставание от лучшего {fmt(peak-x.ev)} {self.unit}'+diff)
        table.currentCellChanged.connect(picked);self.bar.picked.connect(table.selectRow)
        table.selectRow(0)


def show_compare(parent,r,attempt=None):
    dialog=QDialog(parent);dialog.setWindowTitle('Сравнить действия')
    v=QVBoxLayout(dialog);v.addWidget(CompareActions(r,attempt,dialog))
    close=QPushButton('Вернуться');v.addWidget(close);close.clicked.connect(dialog.accept)
    dialog.resize(740,480);dialog.exec()
