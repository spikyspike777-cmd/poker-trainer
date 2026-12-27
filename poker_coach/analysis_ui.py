"""Common table controls and the range/EV inspector."""

from collections import defaultdict

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from . import charts, ranges
from .coach import ACTION_RU
from .state import Contest, TablePlayer
from .ui_theme import current
from .ui_widgets import RangeMatrix, label, panel


def inspect(parent, a, initial_key=None):
    d = QDialog(parent)
    d.setWindowTitle("Диапазоны и ожидание действий")
    layout = QVBoxLayout(d)
    layout.setContentsMargins(16, 10, 16, 10)
    layout.setSpacing(6)
    layout.addWidget(label(a.headline, "headline"))
    row = QHBoxLayout()
    row.setSpacing(16)
    layout.addLayout(row)
    data = a.opponents or ([("Соперник", a.villain)] if a.villain else [])
    has_hero = any(w > 0 for w, _ in a.hand_ev.values())
    if data or has_hero:
        left, col = panel()
        row.addWidget(left)
        who = QComboBox()
        who.addItems([name for name, _ in data])
        if has_hero:
            who.addItem('Мой диапазон · EV в BB')
        col.addWidget(who)
        subset = QComboBox()
        subset.addItems(['Все', 'Пары', 'Одномастные', 'Разномастные'])
        col.addWidget(subset)
        legend = label('', 'caption', wrap=True)
        legend.setFixedWidth(364)
        col.addWidget(legend)
        matrix = RangeMatrix(28)
        col.addWidget(matrix)
        note = label("", "caption", wrap=True)
        note.setFixedWidth(364)
        note.setMinimumHeight(52)
        col.addWidget(note)
        details = {}

        def refresh(*_):
            index = who.currentIndex()
            hero = index == len(data)
            details.clear()
            key_class = subset.currentIndex()
            def visible(k):
                return (not key_class or (len(k) == 2, k.endswith('s'), k.endswith('o'))[key_class-1])
            entries = []
            if hero:
                entries = [(h, w, ev) for h, (w, ev) in a.hand_ev.items() if w > 0]
            else:
                vr = data[index][1]
                ws = vr.weights if vr.weights is not None else [1.] * len(vr.combos)
                entries = [(''.join(map(str, h)), w, None) for h, w in zip(vr.combos, ws) if w > 0]
            full = sum(w for _, w, _ in entries)
            groups = defaultdict(list)
            for h, w, ev in entries:
                key = charts.hand_key([h[:2], h[2:]])
                if visible(key):
                    groups[key].append((h, w, ev))
            mass = sum(w for items in groups.values() for _, w, _ in items)
            n = sum(map(len, groups.values()))
            group_ev = ''
            if hero:
                means = {k: sum(w * ev for _,w,ev in xs)/sum(w for _,w,_ in xs) for k,xs in groups.items()}
                if mass:
                    average = sum(w * ev for xs in groups.values() for _, w, ev in xs) / mass
                    group_ev = f' · EV группы {average:+.2f} BB'
                matrix.set_ev(means, a.hero_key if a.hero_key in means else None)
                for k, xs in groups.items():
                    details[k] = f'{k} · среднее EV {means[k]:+.2f} BB\n' + '   '.join(f'{h} {ev:+.2f}' for h,w,ev in xs)
                explanation = 'EV с учётом весов. Зелёный — плюс, красный — минус. Справа — ваша рука.'
            else:
                weights = ranges.matrix(vr, threshold=0.)
                # The general overview suppresses very small weights. Here
                # every hand included in the legend must also be selectable.
                matrix.set_data({k: weights[k] for k in groups if k in weights}, None)
                for k, xs in groups.items():
                    details[k] = (f'{k} · {len(xs)} комбинаций · {sum(w for _,w,_ in xs)/full:.2%} диапазона\n'
                                  + '   '.join(f'{h} {w/full:.2%}' for h,w,_ in xs))
                explanation = 'Цвет показывает относительную интенсивность, не вероятность действия.'
            share = f'{mass/full:.2%} веса' if full else 'нет веса'
            legend.setText(f'{subset.currentText()} · комбинаций {n} · {share}{group_ev}\n{explanation}')
            note.setText('Выберите ячейку для разбивки по мастям.' if groups else 'В этой группе нет данных с положительным весом.')

        who.currentIndexChanged.connect(refresh)
        subset.currentIndexChanged.connect(refresh)
        matrix.selected.connect(lambda k: note.setText(details.get(k, f"{k} · нет в выбранном диапазоне")))
        refresh()
        if initial_key:
            matrix.selected.emit(initial_key)
    else:
        row.addWidget(label('Нет данных диапазона соперника и героя.', 'caption'))
    right, col = panel("Ожидание действий")
    right.setMinimumWidth(390)
    scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(420)
    scroll.setWidget(right);row.addWidget(scroll)
    rows=sorted(a.all_actions,key=lambda x:-x[3])
    payout_details=a.tournament_values
    if payout_details:
        msg=['Ход · фишки BB · за место · баунти сразу · будущие баунти (оценка)']
        for v in payout_details['actions']:msg.append(f"{ACTION_RU.get(v['action'],v['action'])} {v['to']:g}: {v['chip_bb']:+.2f} BB · {v['placing']:.2f} · {v['immediate']:.2f} · {v['future']:.2f}")
        if payout_details.get('risk'):
            q=payout_details['risk'];msg.append(f"Без ничьих: по фишкам {q['chip_threshold']:.1%}, по выплатам {q['prize_threshold']:.1%}, премия за риск {100*q['risk_premium']:+.1f} п.п.")
        col.addWidget(label('\n'.join(msg),'caption',wrap=True))
    if rows:
        def label_for(x):
            if not x:
                return "не измерено"
            return ACTION_RU.get(x["kind"], x["kind"]) + (f" до {x['total']:g}" if x["kind"] in ("bet","raise","allin") else "")
        def as_action(row):
            return {'kind': row[0], 'total': row[1]}
        best = a.best_ev_action or as_action(rows[0])
        summary = f"EV в {a.ev_unit}, {a.ev_origin}. Лучший по EV — {label_for(best)}."
        if a.has_frequencies:
            frequent = a.most_frequent_action or as_action(max(rows, key=lambda x: x[2]))
            summary += f" Чаще всего — {label_for(frequent)}."
        if a.close_decision:
            summary += " Ходы близки (разница ≤ 1% банка)."
        col.addWidget(label(summary, "caption", wrap=True))
    grid = QGridLayout()
    grid.setVerticalSpacing(12)
    grid.setHorizontalSpacing(12)
    col.addLayout(grid)
    for j, name in enumerate(("Ход", "Частота" if a.has_frequencies else "", "EV", "От лучшего")):
        grid.setRowMinimumHeight(0,22);grid.addWidget(label(name, "caption"), 0, j)
    pal = current()
    for i, (kind, amount, freq, ev) in enumerate(rows):
        grid.setRowMinimumHeight(2*i+1,26)
        name = ACTION_RU[kind]
        if kind in ("bet", "raise", "allin"):
            name += f" {amount:g}"
        detail = next((x for x in a.action_values if x['kind'] == kind and x['total'] == amount), None)
        if detail:
            name += f" · +{detail['paid_now']:g} / всего {detail['total']:g} BB"
        gap = ev - rows[0][3]
        grid.addWidget(QLabel(name), 2 * i + 1, 0)
        if a.has_frequencies:
            grid.addWidget(QLabel(f"{freq:.1%}"), 2 * i + 1, 1)
        value = QLabel(f"{ev:+.3f}")
        value.setStyleSheet("color:" + (pal.green if abs(gap) < 1e-6 else pal.text))
        grid.addWidget(value, 2 * i + 1, 2)
        grid.addWidget(QLabel(f"{gap:.3f}" if abs(gap) > 1e-6 else "Лучший"), 2 * i + 1, 3)
        bar = QProgressBar()
        bar.setTextVisible(False)
        bar.setFixedHeight(5)
        bar.setRange(0, 1000)
        bar.setValue(round(1000 * (1 + gap / max(0.000001, rows[0][3] - rows[-1][3]))))
        bar.setStyleSheet(
            f"QProgressBar {{background:{pal.fill}; border:0; border-radius:2px;}} QProgressBar::chunk {{background:{pal.green if i == 0 else pal.accent}; border-radius:2px;}}"
        )
        grid.addWidget(bar, 2 * i + 2, 0, 1, 4)
    if not rows:
        col.addWidget(label("Для этого решения нет оценок EV.", "caption"))
    if a.history_scenarios:
        h=a.history_scenarios
        col.addWidget(label(h["status"],"caption",wrap=True))
        for scenario in h["scenarios"]:
            col.addWidget(label(f"{scenario['weight']:.0%} · {scenario['label']}","caption",wrap=True))
        if h["scenarios"]:
            col.addWidget(label(f"Остальные: {h['other']:.0%}; отброшено априорной массы: {h['discarded']:.0%}. "+h["question"],"caption",wrap=True))
    if a.sizing_events:
        col.addWidget(label("Проверка размеров · итоговый вклад за улицу","caption"))
        for event in a.sizing_events:
            col.addWidget(label(f"До {event['total']:g} BB · {event['status']}: {event['reason']}", "caption", wrap=True))
    if a.sensitivity:
        col.addWidget(label("Чувствительность · отрыв двух лучших EV", "caption"))
        for text in a.sensitivity:
            col.addWidget(label(text, "caption", wrap=True))
    col.addStretch()
    col.addWidget(
        label(
            (
                "ICM · разница ожидаемых выплат. Ставки в BB."
                if a.unit != "BB"
                else "Суммы и EV в BB. Длина полосы показывает положение между худшим и лучшим EV."
            )
            + (
                " Справа показана ваша рука. Карта слева усредняет EV стратегии по мастям с учётом весов. На флопе используется выборка выходов."
                if has_hero
                else ""
            )
            + (
                " Частоты относятся к группе похожих рук. EV рассчитано для ваших карт."
                if a.has_frequencies and "MCCFR+" in a.source
                else ""
            )
            + (" Модель фолда и колла без дальнейших ставок." if a.modeled and not a.history_scenarios else ""),
            "caption",
            wrap=True,
        )
    )
    foot = label(a.source, "caption", wrap=True)
    foot.setTextFormat(Qt.TextFormat.PlainText)
    layout.addWidget(foot)
    d.exec()


def amount(x):
    box = QDoubleSpinBox()
    box.setRange(0.0, 1e8)
    box.setDecimals(4)
    box.setValue(x)
    box.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
    return box


class TournamentFields(QWidget):
    def __init__(self,tournament=False,ante=0.,payouts=(),allow_post=False,config=None):
        super().__init__()
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.mode = QComboBox()
        self.mode.addItems(["Кэш", "Турнир · по фишкам", "Денежные выплаты · ICM"])
        self.mode.setCurrentIndex(2 if payouts else int(tournament))
        form.addRow("Формат", self.mode)
        self.ante = amount(ante)
        form.addRow("Анте большого блайнда, BB", self.ante)
        self.prizes = QLineEdit(" ".join(f"{v:g}" for v in payouts))
        self.prizes.setPlaceholderText("Например 50 30 20")
        form.addRow("Выплаты по местам", self.prizes)
        self.post = QCheckBox("Выставить анте BB и блайнды 0,5 / 1")
        form.addRow(self.post)
        cfg=config.model_dump() if hasattr(config,'model_dump') else config or {}
        self.outside=QLineEdit(' '.join(str(v) for v in cfg.get('other_stacks',[])));self.outside.setPlaceholderText('Пусто = только игроки за столом');form.addRow('Остальные стеки, BB',self.outside)
        self.unknown=QLineEdit(f"{cfg.get('assumed_count',0)} × {cfg.get('assumed_stack',0)}" if cfg.get('assumed_count') else '');self.unknown.setPlaceholderText('Например: 20 × 35 (оценка, не известные стеки)');form.addRow('Неизвестные: число × стек',self.unknown)
        self.ko=QComboBox();self.ko.addItems(['Прогрессивный PKO','Фиксированный KO']);self.ko.setCurrentIndex(int(cfg.get('bounty_model')=='fixed'));form.addRow('Правило баунти',self.ko)
        self.fraction=QDoubleSpinBox();self.fraction.setRange(0,100);self.fraction.setValue(100*cfg.get('immediate_fraction',.5));self.fraction.setSuffix('%');form.addRow('Сразу за выбивание',self.fraction);self.ko.currentIndexChanged.connect(lambda i:self.fraction.setEnabled(i==0));self.fraction.setEnabled(self.ko.currentIndex()==0)
        self.note = label(
            "В готовой раздаче анте уже входит в банк. Для ICM укажите все оставшиеся стеки, включая игроков в пасе. Для PKO укажите баунти в единицах выплат. В PKO не выплаченная сразу часть переносится на голову победителя; в фиксированном KO всё выплачивается сразу.",
            "caption",
            wrap=True,
        )
        form.addRow(self.note)

        def update(idx):
            form.setRowVisible(self.ante, idx > 0)
            form.setRowVisible(self.prizes,idx==2)
            for field in (self.outside,self.unknown,self.ko,self.fraction):form.setRowVisible(field,idx==2)
            form.setRowVisible(self.post, idx > 0 and allow_post)
            form.setRowVisible(self.note, idx > 0)

        self.mode.currentIndexChanged.connect(update)
        update(self.mode.currentIndex())

    def values(self, n):
        import math

        mode = self.mode.currentIndex()
        prizes=[];outside=[];count=0;average=0.
        if mode==2:
            try:
                outside=[float(x.replace(',','.')) for x in self.outside.text().split()]
                if self.unknown.text().strip():
                    bits=self.unknown.text().lower().replace('×','x').replace('*','x').split('x');count=int(bits[0]);average=float(bits[1].replace(',','.'));assert len(bits)==2 and count>0 and average>0
                if any(not math.isfinite(x) or x<=0 for x in outside) or not math.isfinite(average) or n+len(outside)+count>2000:raise ValueError
            except (ValueError,IndexError,AssertionError):raise ValueError('Укажите положительные внешние стеки и явную оценку в формате 20 × 35.')
            try:
                prizes = [float(t.replace(",", ".")) for t in self.prizes.text().split()]
            except ValueError:
                raise ValueError("Разделите выплаты пробелами")
            if (
                not prizes
                or len(prizes)>n+len(outside)+count
                or any(not math.isfinite(x) or x < 0 for x in prizes)
                or not prizes[0]
                or prizes != sorted(prizes, reverse=True)
            ):
                raise ValueError("Укажите призы по убыванию через пробел, не больше числа игроков")
        return dict(tournament=mode>0,payouts=prizes,ante=self.ante.value() if mode else 0.,other_stacks=outside,assumed_count=count,assumed_stack=average,bounty_model='fixed' if self.ko.currentIndex() else 'progressive',immediate_fraction=self.fraction.value()/100)


def edit_table(tab):
    d = QDialog(tab)
    d.setWindowTitle("Состав банка и формат игры")
    col = QVBoxLayout(d)
    col.setSpacing(12)
    old = tab.contest
    bb = tab.blind.value() or 1.0
    count_hint, tournament, ante = tab.pending_table or (2, False, 0.0)
    fields = (
        TournamentFields(old.tournament,old.ante,old.payouts,config=old) if old else TournamentFields(tournament, ante)
    )
    col.addWidget(fields)
    count = QComboBox()
    count.addItems([str(i) for i in range(2, 10)])

    count.setCurrentText(str(len(old.players) if old else count_hint))
    row = QHBoxLayout()
    row.addWidget(QLabel("Игроков за столом"))
    row.addWidget(count)
    row.addStretch()
    col.addLayout(row)
    grid = QGridLayout()
    col.addLayout(grid)
    for j, t in enumerate(("Место", "Позиция", "Стек, BB", "На улице", "Ранее, BB", "В игре","Баунти PKO")):
        grid.addWidget(label(t, "caption"), 0, j)
    positions = ["UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO", "BTN", "SB", "BB"]

    def tab_position(pos):
        return pos if tab.hero_pos.findText(pos) >= 0 else "UTG"

    used = [tab.hero_pos.currentText(), tab.vil_pos.currentText()]
    order = used + [p for p in reversed(positions) if p not in used]
    rows = []
    for i in range(9):
        p = old.players[i] if old and i < len(old.players) else None
        name = p.name if p else "Я" if not i else f"Игрок {i + 1}"
        pos = QComboBox()
        pos.addItems(positions)
        pos.setCurrentText(p.pos if p else order[i])
        active = QCheckBox()
        active.setChecked(p.active if p else True)
        if i < 2:
            active.setEnabled(False)
            if not p or tab_position(p.pos) != used[i]:
                pos.setCurrentText(used[i])
        stack = tab.stack.value() / bb if not i else p.stack if p else 100.0
        bet = p.bet if p else tab.to_call.value() / bb if i == 1 else 0.0
        cells = (QLabel(name), pos, amount(stack), amount(bet), amount(p.prior if p else 0.0), active,amount(p.bounty if p else 0.))
        cells[0].setTextFormat(Qt.TextFormat.PlainText)
        cells[0].setMaximumWidth(110)
        rows.append(cells)
        for j, cell in enumerate(cells):
            grid.addWidget(cell, i + 1, j)

    def resize(n):
        for i, cells in enumerate(rows):
            for cell in cells:
                cell.setVisible(i < n)
            cells[-1].setVisible(i < n and fields.mode.currentIndex() == 2)
        grid.itemAtPosition(0, 6).widget().setVisible(fields.mode.currentIndex() == 2)
        d.adjustSize()

    fields.mode.currentIndexChanged.connect(lambda _:resize(int(count.currentText())))
    count.currentIndexChanged.connect(lambda i: resize(i + 2))
    resize(int(count.currentText()))
    col.addWidget(
        label(
            "Стек после ставок. Введите вклады на текущей и прошлых улицах. Колл определяется по наибольшей ставке. Остаток банка считается общим.",
            "caption",
            wrap=True,
        )
    )
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Применить")
    buttons.button(QDialogButtonBox.StandardButton.Ok).setObjectName("primary")
    buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
    col.addWidget(buttons)
    buttons.rejected.connect(d.reject)

    def save():
        try:
            players = [
                TablePlayer(
                    name=name.text(),
                    pos=pos.currentText(),
                    stack=stack.value(),
                    bet=bet.value(),
                    prior=prior.value(),
                    bounty=bounty.value() if fields.mode.currentIndex()==2 else 0.,
                    active=active.isChecked(),
                )
                for name, pos, stack, bet, prior, active,bounty in rows[: int(count.currentText())]
            ]
            if len(set(p.pos for p in players)) != len(players):
                raise ValueError("У каждого игрока должна быть своя позиция")
            obj = Contest(players=players, **fields.values(len(players)))
        except ValueError as exc:
            QMessageBox.warning(d, "Проверьте ввод", str(exc))
            return
        tab.hero_pos.setCurrentText(tab_position(players[0].pos))
        tab.vil_pos.setCurrentText(tab_position(players[1].pos))
        tab.stack.setValue(players[0].stack * bb)
        tab.to_call.setValue((max(p.bet for p in players if p.active) - players[0].bet) * bb)
        tab.set_contest(obj if obj.tournament or sum(p.active for p in players) > 2 else None)
        d.accept()

    buttons.accepted.connect(save)
    d.exec()
