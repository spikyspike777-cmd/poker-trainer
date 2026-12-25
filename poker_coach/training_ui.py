"""Отчёт, решение вслепую и локальная очередь повторов. Исходная сессия только читается."""
from PySide6.QtCore import QSettings,Qt
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QComboBox,QListWidget,QDoubleSpinBox,QCheckBox
from .training_review import Decision,select,summary
from .betting import from_state
from .coach import ACTION_RU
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

class Report(QDialog):
    def __init__(self,parent,rows,visit=None,later=None):
        super().__init__(parent);self.setWindowTitle('Решения и упражнения');self.rows=list(rows);self.visit=visit;self.later=later or Later();v=QVBoxLayout(self);bar=QHBoxLayout();v.addLayout(bar);self.controls=[]
        for i,name in enumerate(('Позиция','Улица','Стек, BB','Банк, BB','Ситуация')):
            box=QComboBox();box.addItem(name,None)
            for x in sorted({r.filters()[i] for r in self.rows}):box.addItem(x,x)
            bar.addWidget(box);self.controls.append(box);box.currentIndexChanged.connect(self.fill)
        self.mode=QComboBox();self.mode.addItems(['Все решения','Повторяющиеся ошибки','На потом']);v.addWidget(self.mode);self.mode.currentIndexChanged.connect(self.fill)
        self.stat=QLabel();v.addWidget(self.stat);self.list=QListWidget();v.addWidget(self.list)
        buttons=QHBoxLayout();v.addLayout(buttons)
        for text,fn in [('Открыть момент',self.locate),('Повторить вслепую',self.practice),('Убрать из «На потом»',self.remove)]:
            b=QPushButton(text);b.clicked.connect(fn);buttons.addWidget(b)
        self.list.itemDoubleClicked.connect(lambda _:self.practice());self.resize(790,480);self.fill()
    def fill(self,*args):
        mode=self.mode.currentIndex();self.visible=select(self.later.items() if mode==2 else self.rows,[b.currentData() for b in self.controls],mode==1);self.list.clear()
        q=summary(self.visible);self.stat.setText(f"Наблюдений: {q['total']} · покрытие EV: {q['rated']}/{q['total']} · потери: "+(', '.join(f'{v:.3g} {u}' for u,v in q['loss'].items()) or 'не измерено'))
        for r in self.visible:self.list.addItem(f"№{r.hand_id} · момент {r.step+1} · {r.street} · {r.filters()[0]} · "+(f'{r.measured:g} {r.unit}' if r.measured is not None else 'пропуск: '+(r.reason or 'нет EV')))
        if self.visible:self.list.setCurrentRow(0)
    def selected(self):
        i=self.list.currentRow();return self.visible[i] if 0<=i<len(self.visible) else None
    def locate(self):
        r=self.selected()
        if r and self.visit and r.locator:self.accept();self.visit(r)
        elif r:self.practice()
    def practice(self):
        r=self.selected()
        if r and r.state:Exercise(self,r,self.later).exec()
        elif r:self.stat.setText(r.reason or 'Отсутствует состояние до хода.')
    def remove(self):
        r=self.selected()
        if r:self.later.put(r,True);self.fill()
