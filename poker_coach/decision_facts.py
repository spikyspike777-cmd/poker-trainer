"""Объяснение только из наблюдений и измеренных чисел, независимо от текстовых заметок."""
from .coach import ACTION_RU
def explain(state,a):
    out=[]
    if state.to_call>0:
        cost=min(state.stack,state.to_call);den=state.pot+cost
        if state.extra_villains or state.contest and state.contest.payouts:out.append(f'Цена колла {cost:g} BB. Отношение доплаты к банку после колла {cost/den:.1%}; это не турнирный порог и не учитывает ограничения побочных банков.')
        else:out.append(f'Шансы банка без рейка: {cost:g} / ({state.pot:g} + {cost:g}) = {cost/den:.1%}.')
    else:out.append('Доплата не требуется.')
    rows=sorted(a.all_actions,key=lambda r:-r[3])
    if len(rows)>=2:
        best,second=rows[:2]
        def label(row):return ACTION_RU.get(row[0],row[0])+(f' до {row[1]:g}' if row[0] in ('bet','raise','allin') else '')
        out.append(f'По EV: {label(best)} {best[3]:+.3g}, {label(second)} {second[3]:+.3g}. Разница {best[3]-second[3]:.3g} {a.ev_unit}, {a.ev_origin}.')
    elif not rows:out.append('Сравнимая EV альтернатив здесь не измерена.')
    if a.villain:out.append(f'Исходный для объяснения диапазон: {a.villain.label}, {len(a.villain.combos)} комбинаций. '+('Изменение решения проверено отдельной чувствительностью.' if any(str(x).startswith('Диапазон ') for x in a.sensitivity) else 'Изменение EV при другом диапазоне отдельно не измерялось.'))
    if state.infer_line or a.history_scenarios.get('scenarios'):out.append('Главная неопределённость: история до текущего решения установлена не полностью.')
    elif state.villain_adj is None:out.append('Главное неизвестное: индивидуальная стратегия соперника. Использован модельный диапазон.')
    elif not state.villain_adj.hands:out.append('Для профиля не подтверждено число наблюдений; точность его влияния неизвестна.')
    return out
