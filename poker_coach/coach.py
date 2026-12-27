"""Стратег на правилах поверх чисел + текстовый разбор без LLM.

Постфлоп — эвристика с уточнением солвером для поддерживаемых ситуаций.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import betting, calc, charts, preflop_gto, ranges
from .params import P
from .solver import Solver, Spot, default_solver
from .state import GameState, PreflopLine as L, to_eval7

# Использовать ли префлоп-таблицу из решений солвера (иначе — только ручные чарты).
USE_GTO_TABLE = True

# Солвер для постфлопа. None — только эвристика. Заменяется любой реализацией solver.base.Solver.
SOLVER: Solver | None = default_solver()

ACTION_RU = {"fold": "Фолд", "check": "Чек", "call": "Колл", "bet": "Бет", "raise": "Рейз", "allin": "Олл-ин"}


@dataclass
class Analysis:
    action: str
    amount: float | None = None          # размер бета / рейза «до», в bb
    sizing: str = ""                     # например «75% банка»
    equity: float | None = None
    required: float = 0.0                # эквити, нужное для колла
    spr: float = 0.0
    hand: str = ""
    outs: dict[str, list[str]] = field(default_factory=dict)
    villain: ranges.VillainRange | None = None
    reasons: list[str] = field(default_factory=list)
    source: str = ""                     # откуда совет: чарт, эвристика или солвер
    iterations: int = 0
    gap_bb: float | None = None
    converged: bool | None = None
    diagnostics: str = ""
    modeled: bool = False
    sensitivity: list[str] = field(default_factory=list)
    hero_key: str = ""
    hand_ev: dict[str, tuple[float, float]] = field(default_factory=dict)
    unit: str = "BB"
    ev_origin: str = "текущее решение"
    ev_unit: str = "BB"
    raw_origin: str = "текущее решение"
    raw_actions: list = field(default_factory=list)
    action_values: list = field(default_factory=list)
    best_ev_action: dict | None = None
    most_frequent_action: dict | None = None
    close_decision: bool = False
    stop_reason: str = ""
    chance_diagnostics: dict = field(default_factory=dict)
    multiway_diagnostics: dict = field(default_factory=dict)
    tournament_values: dict = field(default_factory=dict)
    sizing_events: list = field(default_factory=list)
    history_scenarios: dict = field(default_factory=dict)
    preflop_context: dict = field(default_factory=dict)
    observed_explanation:list[str]=field(default_factory=list)
    opponents: list[tuple[str, ranges.VillainRange]] = field(default_factory=list)
    all_actions: list[tuple[str, float, float, float]] = field(default_factory=list)   # все действия солвера
    mix: list[tuple[str, float | None, float, float]] = field(default_factory=list)
    # ^ смешанная стратегия солвера: (действие, размер, частота, EV в bb)

    @property
    def has_frequencies(self) -> bool:
        return not self.modeled and any(f > 0 for _, _, f, _ in self.all_actions)

    @property
    def headline(self) -> str:
        s = ACTION_RU[self.action]
        if self.amount is not None and self.action in ("bet", "raise"):
            s += f" {self.amount:g} bb"
            if self.sizing:
                s += f" ({self.sizing})"
        elif self.action == "call" and self.amount:
            s += f" {self.amount:g} bb"
        return s


def _group(kind: str) -> str:
    return {"fold": "fold", "check": "passive", "call": "passive"}.get(kind, "aggressive")


def matches(a: Analysis, kind: str) -> bool:
    """Совпадает ли действие игрока (fold/check/call/bet/raise) с советом по типу.

    Если солвер смешивает, верным считается любое действие, которое он сам выбирает хотя бы в 15% случаев.
    """
    if a.mix:
        return sum(f for k, _a, f, _e in a.mix if _group(k) == _group(kind)) >= 0.15
    return _group(kind) == _group(a.action)


def intermediate(state):
    """Cheap solver pass for an interactive preview. Never persist as the final result."""
    cfg = state.calculation
    if not (cfg.progressive and state.board and cfg.mode != "fast"):
        return None
    local = cfg.model_copy(
        update=dict(
            mode="fast",
            adaptive=False,
            extended=False,
            refine=False,
            progressive=False,
            sensitivity=False,
            range_sensitivity=False,
            disk_cache=False,
            multiway_cfr=cfg.multiway_cfr or cfg.mode in ("accurate", "maximum"),
        )
    )
    try:
        result = analyze(state.model_copy(update={"calculation": local}))
    except ValueError:
        return None
    if not result.all_actions:
        return None
    result.diagnostics = "Предварительный расчёт · уточняю EV…"
    result.converged = None
    return result


def with_opponent_evidence(base,mode,adjustment,bias,table=None):
    """0 — тот же базовый ввод; 1 — только диапазон; 2 — также модель ответа."""
    if not mode:return base
    adj=adjustment.model_copy(update={'fold_to_bet':None}) if mode==1 else adjustment
    return base.model_copy(update={'contest':table if table is not None else base.contest,
            'villain_adj':adj,'response_bias':bias if mode==2 and not base.extra_villains else 0})

def analyze(state: GameState, use_table: bool = True, fast: bool = False, *, heuristic: bool = False) -> Analysis:
    """Совет для ситуации.

    use_table=False — префлоп только по ручным чартам.
    heuristic=True — пропустить солвер постфлопа для предварительного ответа.
    fast=True — без цепочки решений прошлых улиц и с узкими диапазонами из чартов: в несколько раз
    быстрее и немного менее точно. Так считаются ходы ботов, чтобы стол не замирал.
    """
    if state.requested_size is not None:
        bounds=betting.from_state(state); to=state.requested_size
        if not bounds.legal(to):
            base=analyze(state.model_copy(update={"requested_size":None}),use_table,fast,heuristic=heuristic)
            # Do not mutate a shared previously cached result.
            from copy import copy
            base=copy(base)
            reason=(f"ниже минимума до {bounds.minimum:g} BB" if to<bounds.minimum else
                    f"выше остатка до {bounds.maximum:g} BB" if to>bounds.maximum else "повышение не открыто")
            base.sizing_events=[*base.sizing_events,dict(total=to,status="отклонён",reason=reason)]
            base.reasons=[f"Запрошенный размер до {to:g} BB отклонён: {reason}. Базовое решение сохранено.",*base.reasons]
            return base
    if fast:
        token = ranges.fast_mode.set(True)
        try:
            from .calculation import Calculation

            settings = Calculation(
                mode="fast", rake_pct=state.calculation.rake_pct, cap_bb=state.calculation.cap_bb
            )
            return analyze(state.model_copy(update={"calculation": settings}), use_table, heuristic=heuristic)
        finally:
            ranges.fast_mode.reset(token)
    cfg = state.calculation
    if not heuristic and (state.board or state.contest) and (cfg.sensitivity or cfg.range_sensitivity or cfg.disk_cache):
        from .solver import storage, sensitivity

        def compute(query):
            local = query.calculation.model_copy(update={"sensitivity":False,"range_sensitivity":False,"disk_cache":False})
            return analyze(query.model_copy(update={"calculation": local}), use_table)

        def run(query):
            if cfg.disk_cache:
                return storage.remember(query, SOLVER, use_table, lambda: compute(query))
            return compute(query)

        base = run(state)
        if (cfg.sensitivity or cfg.range_sensitivity) and base.all_actions:
            from .decision_facts import explain as observed
            base=sensitivity.check(state,base,run);base.observed_explanation=observed(state,base);return base
        return base
    if not state.board:
        from . import preflop_formats as pf
        ledger=state.contest or state.preflop_table
        pf_line=_implied_actions(state) or ""
        if ledger:
            ctx=pf.key(state,pf_line)
            live=[p for p in ledger.players if p.active]
            aliases=lambda p:p if p in ("SB","BB","BTN","CO","HJ","UTG") else "UTG"
            temp=state.model_copy(update={"contest":ledger,"hero_invested":live[0].bet,
                "to_call":min(live[0].stack,betting.ledger_high(live,True)-live[0].bet),
                "extra_villains":[(aliases(p.pos),L.VILLAIN_OPEN_HERO_CALL) for p in live[2:]]})
            pot, price = betting.call_terms(temp)
            fee = 0. if ledger.tournament else temp.calculation.fee(pot + price)
            seed = Analysis("fold", required=0. if ledger.payouts else calc.pot_odds(pot - fee, price),
                            spr=calc.spr(temp.stack, temp.pot))
            result=pf.short(temp,seed,pf_line) if use_table else None
            if result is not None:return _legal_advice(temp,result)
            if (state.contest is None and use_table and (ctx.seats!=6 or abs(ctx.effective-100)>.51 or ctx.ante or any(abs(p.bet+p.stack-100)>.51 for p in live) or ctx.format!="кэш")):
                state=temp
    if state.contest is not None:
        from .contest import estimate

        pot, call = betting.call_terms(state)
        fee = 0 if state.contest.tournament else state.calculation.fee(pot + call)
        result = Analysis(
            action="check",
            required=calc.pot_odds(pot - fee, call),
            spr=calc.spr(state.stack, state.pot),
        )
        a=_legal_advice(state, estimate(state, result, heuristic))
        if not state.board:pf.describe(state,a,pf_line,"модель стола")
        if state.board and len(state.contest.players)>2:
            seats=state.contest.players
            actual=sum(p.prior for p in seats)
            a.history_scenarios=dict(status=("Диапазоны соперников: по отдельным вкладам предыдущих улиц." if actual else
                                            "Прошлые вклады неизвестны: банк каждой пары оценён пропорционально."),
                                      shared_pot=state.pot,prior_contributions=[p.prior for p in seats],
                                      unaccounted=max(0.,state.pot-sum(p.bet+p.prior for p in seats)),scenarios=[])
        return a
    state = betting.effective_hu(state)
    from .solver import scenarios
    recovery = scenarios.recover_single_bet(state)
    if recovery:
        state, recovery_note = recovery
    hero, board = to_eval7(state.hero_cards), to_eval7(state.board)
    missing_pre=bool(state.board and state.infer_line and state.preflop_actions is None and not state.extra_villains)
    prior=ranges.flop_ranges(state) if missing_pre else None  # villain_range applies the full observed history once
    vr = ranges.villain_range(state, prior)
    fee = state.calculation.fee(state.pot + state.to_call) if board else 0
    a = Analysis(action="fold", villain=vr, spr=calc.spr(state.stack, state.pot),
                 required=calc.pot_odds(state.pot - fee, state.to_call))
    multiway = bool(board and state.extra_villains and vr is not None)
    if multiway:
        a.equity = calc.equity_multiway(hero, [vr.combos] + ranges.extra_ranges(state), board)
    elif vr is not None:
        a.equity = calc.equity_vs_range(hero, vr.combos, board, weights=vr.weights)
    if board:
        a.hand = calc.hand_name(hero, board)
        a.outs = calc.outs(hero, board)
        adj = state.villain_adj
        if multiway:
            _postflop_multiway(state, a)
        else:
            _postflop(state, a)
        if multiway:
            pass                             # ни солвер, ни профиль одного оппонента тут не применимы
        elif adj is not None and adj.exploit:
            _exploit(state, a, adj)          # солвер считает оппонента равновесным — тут он не подходит
        elif not heuristic and SOLVER is not None and (state.hero_invested == 0 or getattr(SOLVER, "supports_path", False)):
            _solve(state, a, hero, board, prior)
    else:
        _preflop(state, a, use_table)
    if state.calculation.rake_pct:
        if not board:
            a.source += " · префлоп без пересчёта рейка"
        else:
            a.source += " · " + state.calculation.rake_label
            if not a.all_actions:
                a.source += " (только шансы банка)"
    if recovery:
        a.history_scenarios = recovery_note
        a.reasons.insert(0, recovery_note["status"])
        a.source += " · восстановленная ставка"
    a=_legal_advice(state,a)
    if scenarios.needed(state):
        a=scenarios.explain(state,a,not heuristic and not ranges.fast_mode.get(),analyze,_legal_advice)
    return a


def _legal_advice(state,a):
    from .decision_facts import explain as observed
    a=_legal_advice_core(state,a);a.observed_explanation=observed(state,a);return a

def _legal_advice_core(state, a):
    """Do not publish a solver's value for an action removed from its tree."""
    b = betting.from_state(state)
    aggressive = ("bet", "raise", "allin")
    def legal(kind, amount):
        if kind in aggressive:
            to = b.maximum if kind == "allin" else amount
            return to is not None and b.legal(to)
        return True
    if not b.complete and b.high > 0:
        a.reasons.append("История ставок неполная: точный минимум рейза и права игроков не подтверждены.")
    if not legal(a.action, a.amount) or any(not legal(k, v) for k, v, _, _ in a.all_actions):
        previous = a.action
        # A constrained tree needs a new solve. Never keep strategy weights
        # or EVs from the illegal tree attached to this fallback.
        a.mix, a.all_actions, a.hand_ev = [], [], {}
        a.converged = a.gap_bb = None
        a.diagnostics = ""
        a.sizing = ""
        if previous in aggressive and b.can_raise:
            a.amount = min(b.maximum, max(b.minimum, a.amount or b.maximum))
            a.action = ("allin" if abs(a.amount - b.maximum) <= betting.EPS else
                        "raise" if b.high else "bet")
            if a.action == "allin":
                a.amount = None
        elif b.due > betting.EPS:
            a.action = "call" if a.equity is not None and a.equity >= a.required else "fold"
            a.amount = b.due if a.action == "call" else None
        else:
            a.action, a.amount = "check", None
        a.source = "Запасная эвристика по легальным действиям"
        a.reasons = ["Исходное дерево содержит недопустимое повышение. EV для изменённого дерева не рассчитан."]
    if a.action == "call":
        a.amount = b.due
    if a.unit != "BB" and a.all_actions:
        a.ev_origin = "относительно фолда" if a.all_actions[0][0] == "fold" else "относительно чека"
        a.ev_unit = "единицы призовых выплат"
    elif state.contest and state.contest.tournament:
        a.ev_unit = "турнирные BB"
    if not a.raw_actions and a.all_actions:
        a.raw_actions = list(a.all_actions)
        a.raw_origin = a.ev_origin
    if not a.all_actions:
        a.raw_actions = []
        a.stop_reason = "EV не рассчитан"
        return a
    if a.converged is not None:
        a.stop_reason = "порог сходимости" if a.converged else "лимит итераций"
    else:
        a.stop_reason = "бюджет выборки" if a.modeled or "MCCFR" in a.source else "завершённый расчёт без оценки сходимости"
    if a.chance_diagnostics.get("status") == "не хватает выборки":
        a.stop_reason += "; не хватает выборки"
    a.action_values = [
        dict(kind=k, paid_now=max(0., to-b.paid) if k not in ("fold", "check") else 0.,
             total=to, frequency=f if a.has_frequencies else None, ev=value, unit=a.ev_unit,
             origin=a.ev_origin, source=a.source, stop=a.stop_reason)
        for k,to,f,value in a.all_actions
    ]
    rank = sorted(a.action_values, key=lambda x: -x["ev"])
    a.best_ev_action = rank[0]
    if a.has_frequencies:
        a.most_frequent_action = max(a.action_values, key=lambda x: x["frequency"])
    # Chip-EV proximity is scale dependent. Never reuse this threshold for ICM units.
    if len(rank)>1 and a.unit == "BB":
        a.close_decision = rank[0]["ev"] - rank[1]["ev"] <= .01 * state.pot
    return a


# ---------- префлоп: чарты ----------

def _implied_actions(s: GameState) -> str | None:
    """Запись префлоп-линии для стандартных ситуаций, если её не передали явно."""
    if s.preflop_actions is not None:
        return s.preflop_actions
    h, v = s.hero_pos, s.villain_pos
    blind = {"SB": 0.5, "BB": 1.0}.get(h, 0.0)
    if s.preflop_line == L.UNOPENED:
        return ""
    if s.preflop_line == L.VS_OPEN:
        return f"{v}/{s.to_call + blind:.1f}bb"
    if s.preflop_line == L.VS_3BET:
        mine = charts.OPEN_SIZE.get(h, 2.5)
        return f"{h}/{mine:.1f}bb/{v}/{s.to_call + mine:.1f}bb"
    return None


def _preflop_table(s: GameState, a: Analysis) -> bool:
    """Совет из таблицы решений солвера. False — линии в таблице нет."""
    line = _implied_actions(s)
    hit = preflop_gto.lookup(line, s.hero_pos, s.hero_cards) if USE_GTO_TABLE and line is not None else None
    if hit is None:
        return False
    key = charts.hand_key(s.hero_cards)
    a.source = "префлоп-таблица из решений солвера (PokerBench, 6-max, 100bb)"
    if not hit.same_sizes:
        a.source += "; другая линия размеров, оценка"
        a.reasons.append(f"Для этой руки использована линия {hit.source_line}, исходная линия {line}. "
                         "Перенос размера ставки — эвристика, а не решение исходного дерева.")
    if hit.kind == "raise":
        amount = hit.amount
        if not hit.same_sizes and s.to_call > 0:          # размеры ставок в раздаче другие — масштабируем рейз
            amount = round(max(amount, 2.2 * (s.to_call + s.hero_invested)), 1)
        a.action, a.amount = ("allin", None) if amount >= s.stack + s.hero_invested else ("raise", amount)
    elif hit.kind == "allin":
        a.action = "allin"
    else:
        a.action, a.amount = hit.kind, (s.to_call if hit.kind == "call" else None)
    what = {"raise": "рейз", "allin": "олл-ин", "call": "колл", "check": "чек", "fold": "фолд"}[hit.kind]
    spot = "при открытии" if line == "" else "в этой линии торговли"
    if hit.exact:
        a.reasons.append(f"{key} с {s.hero_pos} {spot}: солвер выбирает {what}.")
    else:
        a.reasons.append(f"Точно {key} в таблице для этой линии нет; решение взято по ближайшим рукам "
                         f"({', '.join(hit.neighbours)}): {what}.")
    if a.equity is not None:
        a.reasons.append(f"Ваше эквити против его диапазона (верхние {a.villain.percent:.0f}% рук) — {a.equity:.0%}, "
                         f"для колла по шансам банка нужно {a.required:.0%}.")
    from .preflop_formats import describe
    describe(s,a,line,"PokerBench",closest=hit.source_line,hit=hit)
    if line == "":
        a.reasons.append(_pos_note(s.hero_pos))
    elif s.villain_pos:
        a.reasons.append("Вы в позиции: будете ходить последним на постфлопе." if s.in_position
                         else "Вы без позиции: на постфлопе придётся ходить первым.")
    return True


_SHOVE_CALL = {1: "TT+, AQs+, AKo", 2: "TT+, AQs+, AKo", 3: "QQ+, AKs, AKo"}


def _preflop_other(s: GameState, a: Analysis) -> None:
    """Нестандартная линия, которой нет в таблице: грубые правила по числу рейзов."""
    key = charts.hand_key(s.hero_cards)
    toks = [x for x in (s.preflop_actions or "").split("/") if x]
    acts = list(zip(toks[::2], toks[1::2]))
    n = sum(1 for _p, x in acts if x.endswith("bb") or x == "allin")
    allin = any(x == "allin" for _p, x in acts)
    a.source = "упрощённое правило для редкой префлоп-линии"
    if n == 0:                                                    # лимпы
        rng = charts.vs_open_ranges("BB", "SB")[0] if s.hero_pos == "BB" else charts.RFI.get(s.hero_pos, charts.RFI["BTN"])
        if charts.in_range(s.hero_cards, rng):
            a.action, a.amount = "raise", round(3.0 + sum(1 for _p, x in acts if x == "call"), 1)
            a.reasons.append(f"{key} достаточно сильна, чтобы рейзить против лимпа.")
        else:
            a.action = "check" if s.to_call == 0 else "fold"
            a.reasons.append(f"{key} слишком слаба для рейза против лимпа.")
        return
    if allin or n >= 4:
        rng = _SHOVE_CALL.get(n, "KK+, AKs")
        a.action, a.amount = ("call", s.to_call) if charts.in_range(s.hero_cards, rng) else ("fold", None)
        a.reasons.append(f"Против олл-ина после {n} рейзов коллируем только {rng}.")
        return
    raise_rng, call_rng = ("KK+", "") if n >= 2 else ("QQ+, AKs", "JJ-TT, AQs, AKo")
    if charts.in_range(s.hero_cards, raise_rng):
        a.action, a.amount = "raise", round(2.3 * (s.to_call + s.hero_invested), 1)
    elif charts.in_range(s.hero_cards, call_rng):
        a.action, a.amount = "call", s.to_call
    a.reasons.append(f"В банке уже {n} рейз(а) и несколько игроков — продолжаем только с очень сильными руками.")


UTG_6MAX_OPEN = 0.15      # типичная доля рук открытия с UTG за столом на шестерых


def _tighten_early(s: GameState, a: Analysis) -> None:
    """Столы на 7–9 игроков: из ранних позиций и против опена из них играют уже, чем по чартам 6-max.

    Таблицы солвера для таких столов нет, поэтому диапазон UTG стола на шестерых обрезается до типичной
    для 9-max доли рук. Это оценка.
    """
    opening = s.preflop_line == L.UNOPENED and s.hero_tight > 0
    versus = s.preflop_line == L.VS_OPEN and s.villain_tight > 0
    if not (opening or versus) or a.action == "fold":
        return
    key = charts.hand_key(s.hero_cards)
    if opening:
        keys = preflop_gto.range_keys("", "UTG", "raise") or ()
        base = list(charts.keys_to_combos(keys)) if keys else charts.combos(charts.RFI["UTG"])
        kept = ranges.early(base, s.hero_tight)
    else:                          # против узкого опена продолжаем во столько же раз уже
        line = preflop_gto.abstract(f"{s.villain_pos}/2.0bb")
        keys = [k for kind in ("raise", "call") for k in (preflop_gto.range_keys(line, s.hero_pos, kind) or ())]
        r3, rc = charts.vs_open_ranges(s.hero_pos, s.villain_pos)
        base = list(charts.keys_to_combos(tuple(keys))) if keys else charts.combos(r3) + charts.combos(rc)
        kept = charts.scale_range(base, min(1.0, s.villain_tight / UTG_6MAX_OPEN))
    hero = set(to_eval7(s.hero_cards))
    pct = 100 * len(kept) / 1326
    if any(set(c) == hero for c in kept):
        a.reasons.append(f"Поправка на большой стол: {'открываемся' if opening else 'продолжаем'} верхними "
                         f"{pct:.0f}% рук, {key} в них входит.")
    else:
        a.action, a.amount, a.sizing = "fold", None, ""
        a.reasons.append(
            f"Поправка на большой стол: {'с такой ранней позиции открываются' if opening else 'против опена из ранней позиции продолжают'} "
            f"только верхними {pct:.0f}% рук, {key} в них не входит — фолд. Таблицы солвера для столов на 7–9 игроков нет, "
            "это оценка.")
    a.source += "; с поправкой на ранние позиции большого стола"


def _preflop(s: GameState, a: Analysis, use_table: bool = True) -> None:
    _preflop_inner(s, a, use_table)
    _tighten_early(s, a)
    if not a.preflop_context:
        from .preflop_formats import describe
        describe(s,a,_implied_actions(s) or "","учебный чарт",closest="6-max · 100 BB · без анте")


def _preflop_inner(s: GameState, a: Analysis, use_table: bool = True) -> None:
    if use_table and _preflop_table(s, a):
        return
    if s.preflop_line == L.OTHER:
        _preflop_other(s, a)
        return
    key = charts.hand_key(s.hero_cards)
    a.source = "префлоп-чарт 6-max, 100bb"
    blind = {"SB": 0.5, "BB": 1.0}.get(s.hero_pos, 0.0)
    if s.preflop_line == L.UNOPENED:
        rng = charts.rfi_range(s.hero_pos)
        pct = charts.range_percent(rng)
        if charts.in_range(s.hero_cards, rng):
            a.action, a.amount = "raise", charts.OPEN_SIZE[s.hero_pos]
            a.reasons.append(f"{key} входит в диапазон открытия с {s.hero_pos} (верхние {pct:.0f}% рук).")
        else:
            a.reasons.append(f"{key} слабее диапазона открытия с {s.hero_pos} (верхние {pct:.0f}% рук).")
        a.reasons.append(_pos_note(s.hero_pos))
        return
    if s.preflop_line == L.VS_OPEN:
        raise_rng, call_rng = charts.vs_open_ranges(s.hero_pos, s.villain_pos)
        open_size = s.to_call + blind
        mult = charts.THREEBET_SIZE_IP if s.in_position else charts.THREEBET_SIZE_OOP
        raise_to, raise_name = round(open_size * mult, 1), "3-бет"
    elif s.preflop_line == L.VS_3BET:
        raise_rng, call_rng = charts.vs_3bet_ranges(s.hero_pos)
        raise_to, raise_name = round((s.to_call + charts.OPEN_SIZE.get(s.hero_pos, 2.5)) * 2.3, 1), "4-бет"
    else:
        raise_rng, call_rng = charts.VS_4BET
        raise_to, raise_name = None, "олл-ин"
    if charts.in_range(s.hero_cards, raise_rng):
        a.action, a.amount = ("allin", None) if raise_to is None or raise_to >= s.stack else ("raise", raise_to)
        a.sizing = raise_name
        a.reasons.append(f"{key} — в диапазоне на {raise_name} против: {a.villain.label}.")
    elif charts.in_range(s.hero_cards, call_rng):
        a.action, a.amount = "call", s.to_call
        a.reasons.append(f"{key} — в диапазоне колла против: {a.villain.label}.")
    else:
        a.reasons.append(f"{key} не входит ни в диапазон колла, ни в диапазон на {raise_name} в этой ситуации.")
    a.reasons.append(f"Ваше эквити против его диапазона (верхние {a.villain.percent:.0f}% рук) — {a.equity:.0%}, "
                     f"для колла по шансам банка нужно {a.required:.0%}.")
    if a.action == "fold" and a.equity > a.required:
        a.reasons.append("Эквити формально хватает, но оно не учитывает, что без позиции и инициативы "
                         "реализовать его на следующих улицах не получится полностью.")
    a.reasons.append("Вы в позиции: будете ходить последним на постфлопе." if s.in_position
                     else "Вы без позиции: на постфлопе придётся ходить первым.")


def _pos_note(pos: str) -> str:
    left = {"UTG": 5, "HJ": 4, "CO": 3, "BTN": 2, "SB": 1}[pos]
    return f"За вами ещё {left} игрок(а/ов): чем их больше, тем сильнее нужна рука для открытия."


# ---------- постфлоп: правила поверх чисел ----------

def _bet(s: GameState, a: Analysis, frac: float) -> None:
    amt = round(s.pot * frac, 1)
    if amt >= s.stack * 0.8:
        a.action, a.amount = "allin", None
    else:
        a.action, a.amount, a.sizing = "bet", amt, f"{frac:.0%} банка"


def _postflop(s: GameState, a: Analysis) -> None:
    a.source = "эвристика: эквити против шансов банка (не солвер)"
    eq, n_outs, river = a.equity, calc.count_outs(a.outs), s.street == "river"
    draw = n_outs >= 8
    a.reasons.append(f"Сейчас у вас {a.hand}. Против диапазона оппонента ({a.villain.label}) "
                     f"ваше эквити — {eq:.0%}.")
    if n_outs:
        parts = ", ".join(f"{len(v)} на {k}" for k, v in a.outs.items())
        mult = 4 if s.street == "flop" else 2
        a.reasons.append(f"Аутов: {n_outs} ({parts}). Правило «{mult}»: ≈{min(n_outs * mult, 100)}% усилиться "
                         f"{'к риверу' if s.street == 'flop' else 'на ривере'}.")
    pos = "в позиции" if s.in_position else "без позиции"
    if s.to_call > 0:
        a.reasons.append(f"Нужно доставить {s.to_call:g} bb в банк {s.pot:g} bb — колл окупается "
                         f"при эквити от {a.required:.0%}.")
        margin = P["call_margin_river"] if river else (
            P["call_margin"] - 0.04 if draw and s.stack - s.to_call >= 2 * s.pot else P["call_margin"])
        if s.to_call >= s.stack:
            if eq >= a.required:
                a.action, a.amount = "call", s.to_call
            a.reasons.append("Для колла нужен весь стек. Решение зависит от эквити и шансов банка.")
        elif eq >= (P["raise_eq_river"] if river else P["raise_eq"]):
            raise_to = round(s.hero_invested + s.to_call * 3, 1)
            if raise_to >= s.hero_invested + s.stack * 0.6:
                a.action = "allin"
            else:
                a.action, a.amount, a.sizing = "raise", raise_to, "3× ставки"
            a.reasons.append("Вы далеко впереди его диапазона ставки — рейз для велью: "
                             "худшие руки и дро заплатят.")
        elif eq >= a.required + margin:
            a.action, a.amount = "call", s.to_call
            if eq < a.required:
                a.reasons.append("Эквити чуть ниже нужного, но стеки глубокие: если дро закроется, "
                                 "вы доберёте ставки на следующих улицах (подразумеваемые шансы).")
            else:
                a.reasons.append(f"Эквити {eq:.0%} выше нужных {a.required:.0%} — колл выгоден, "
                                 "но для рейза рука недостаточно сильна.")
        else:
            a.reasons.append(f"Эквити {eq:.0%} ниже нужных {a.required:.0%} — колл в минус.")
    else:
        if eq >= P["value_big"]:
            _bet(s, a, 0.75)
            a.reasons.append("Очень сильная рука против его диапазона — крупный бет для велью.")
        elif eq >= P["value"]:
            _bet(s, a, 0.5)
            a.reasons.append("Вы впереди большей части его диапазона — бет для велью и защиты от дро.")
        elif eq >= P["thin"] and not river and s.in_position:
            _bet(s, a, 0.33)
            a.reasons.append("Средняя по силе рука в позиции — небольшой бет: добрать с худших рук "
                             "и не раздувать банк.")
        elif draw and not river and eq >= P["semibluff_eq"]:
            _bet(s, a, 0.5)
            a.reasons.append("Сильное дро — полублеф: можно выиграть сразу, а если заколлируют, "
                             "остаются ауты.")
        else:
            a.action = "check"
            a.reasons.append("Рука со средней или слабой силой — чек: ставка выбьет худшие руки, "
                             "а заколлируют только лучшие." if eq >= 0.35 else
                             "Рука слабая против его диапазона — чек, не вкладываем фишки.")
    a.reasons.append(f"Вы {pos}; SPR (стек к банку) = {a.spr:.1f}"
                     + (" — стеки мелкие, любая крупная ставка ведёт к олл-ину." if a.spr < 3 else "."))


def _postflop_multiway(s: GameState, a: Analysis) -> None:
    """Банк на трёх и более игроков: осторожная эвристика (солверы такие споты не решают)."""
    k = len(s.extra_villains) + 1
    eq, n_outs, river = a.equity, calc.count_outs(a.outs), s.street == "river"
    a.source = f"эвристика для банка на {k + 1} игроков (солверы такие споты не решают)"
    a.reasons.append(f"Сейчас у вас {a.hand}. В банке {k} оппонента(ов): ваше эквити против всех их диапазонов "
                     f"сразу — {eq:.0%} (при равных силах было бы {1 / (k + 1):.0%}).")
    if n_outs:
        parts = ", ".join(f"{len(v)} на {name}" for name, v in a.outs.items())
        a.reasons.append(f"Аутов: {n_outs} ({parts}).")
    if s.to_call > 0:
        a.reasons.append(f"Нужно доставить {s.to_call:g} bb в банк {s.pot:g} bb — колл окупается "
                         f"при эквити от {a.required:.0%}.")
        margin = P["mw_call_margin"] + (0.04 if river else (-0.03 if n_outs >= 8 else 0.0))
        if eq >= P["mw_raise"]:
            raise_to = round(s.hero_invested + s.to_call * 3, 1)
            if raise_to >= s.hero_invested + s.stack * 0.6:
                a.action = "allin"
            else:
                a.action, a.amount, a.sizing = "raise", raise_to, "3× ставки"
            a.reasons.append("Рука сильнее диапазонов всех оппонентов вместе — рейз для велью.")
        elif eq >= a.required + margin:
            a.action, a.amount = "call", s.to_call
            a.reasons.append("Эквити хватает для колла. Рейзить не стоит: за вами ещё игроки, "
                             "и против нескольких диапазонов рука недостаточно сильна.")
        else:
            a.reasons.append(f"Эквити {eq:.0%} ниже нужных {a.required:.0%} — фолд.")
    elif eq >= P["mw_value"]:
        _bet(s, a, 0.66)
        a.reasons.append("Сильная рука против нескольких оппонентов — ставка для велью и защиты: "
                         "чем больше игроков, тем чаще кто-то из них усилится.")
    else:
        a.action = "check"
        a.reasons.append("Против нескольких оппонентов блефы и полублефы почти не работают: "
                         "хотя бы один из них обычно попал в борд. Чек.")
    a.reasons.append(f"Вы {'в позиции' if s.in_position else 'без позиции'} к основному оппоненту; "
                     f"SPR (стек к банку) = {a.spr:.1f}.")


def _exploit(s: GameState, a: Analysis, adj) -> None:
    """Поправить эвристический совет под отклонения конкретного оппонента."""
    a.reasons.insert(0, f"Профиль оппонента за {adj.hands} раздач — {adj.label}: " + "; ".join(adj.notes) + ".")
    a.source += f"; с поправкой на профиль оппонента ({adj.hands} раздач)"
    ftb, eq = adj.fold_to_bet, a.equity
    if s.to_call > 0 or ftb is None:
        return
    river = s.street == "river"
    if ftb >= 0.5 and a.action == "check" and eq < 0.5:
        _bet(s, a, 0.5)
        a.reasons.append(f"Блеф: сама рука слабая, но он сбрасывает на ставку примерно в {ftb:.0%} случаев. "
                         f"Ставке в полбанка достаточно срабатывать в 33% случаев.")
    elif ftb <= 0.14:
        if a.action in ("bet", "allin") and eq < 0.5:
            a.action, a.amount, a.sizing = "check", None, ""
            a.reasons.append(f"Без блефа: он сбрасывает на ставку всего в {ftb:.0%} случаев, "
                             "поэтому ставить стоит только с рукой, которая выигрывает на вскрытии.")
        elif eq >= 0.55 and (a.action == "check" or (a.action == "bet" and a.sizing != "75% банка")):
            _bet(s, a, 0.75)
            a.reasons.append("Крупная ставка для велью: он коллирует слишком широко, "
                             "поэтому добираем больше даже со средними по силе руками"
                             + (" — на ривере это особенно выгодно." if river else "."))


def _mix_label(kind: str, amount: float | None, pot: float) -> str:
    if kind in ("bet", "raise") and amount:
        tail = f" ({amount / pot:.0%} банка)" if kind == "bet" else ""
        return f"{ACTION_RU[kind].lower()} {amount:g} bb{tail}"
    return ACTION_RU[kind].lower()


CHECK_TO_AGGRESSOR = False      # игрок без позиции не ставит первым, если последним ставил игрок в позиции


def _oop_can_lead(s: GameState) -> bool:
    """Игрок без позиции обычно чекает в того, кто ставил на прошлой улице, — убираем его ставку первым из дерева."""
    if not CHECK_TO_AGGRESSOR or (s.infer_line and not s.preflop_actions):
        return True
    if s.to_call > 0 and s.in_position:
        return True                            # оппонент без позиции уже поставил первым
    oop = "villain" if s.in_position else "hero"
    last = [who for st, who, k in s.history if st != s.street and k in ("bet", "raise")]
    if not last:                               # на постфлопе ещё никто не ставил — агрессор тот, кто рейзил на префлопе
        hero_raised = s.preflop_line in (L.HERO_OPEN_VILLAIN_CALL, L.HERO_3BET_VILLAIN_CALL)
        return ("hero" if hero_raised else "villain") == oop or bool(
            [1 for st, _w, _k in s.history if st != s.street])     # после улицы без ставок лид возможен
    return last[-1] == oop


def _calibrate(s: GameState, a: Analysis, pot0: float) -> bool:
    """Заменить выбор «самое частое действие» на ответ модели, обученной на эталоне PokerBench."""
    from . import calibrate
    facing = s.to_call > 0
    if facing:                                   # все действия, разрешённые правилами, а не только ветки дерева
        legal = {"fold", "call"} | ({"raise"} if s.stack > s.to_call else set())
    else:
        legal = {"check"} | ({"bet"} if s.stack > 0 else set())
    feats, _best, _top, _freq = calibrate.features(a, s, legal)
    fam = calibrate.choose(feats)
    if fam is None or fam == calibrate.family(a.action, facing):
        return False
    cands = [x for x in a.all_actions if calibrate.family(x[0], facing) == fam]
    if cands:
        kind, amount, _f, _ev = max(cands, key=lambda x: x[3])       # лучший по EV размер внутри выбранного типа
    elif fam == "raise":                         # в дереве солвера такого рейза нет — берём стандартный размер
        amount = round(3 * (s.to_call + s.hero_invested), 1)
        kind = "raise"
    elif fam == "bet":
        kind, amount = "bet", round(0.75 * pot0, 1)
    else:
        return False
    if kind in ("bet", "raise") and amount >= s.stack + s.hero_invested:
        kind = "allin"
    a.action = kind
    a.amount = s.to_call if kind == "call" else amount if kind in ("bet", "raise") else None
    a.sizing = f"{amount / pot0:.0%} банка" if kind == "bet" else (f"{amount / max(1e-9, s.to_call + s.hero_invested):.2f}× ставки" if kind == "raise" else "")
    return True


def _solve(s: GameState, a: Analysis, hero, board, prior=None) -> None:
    """Если солвер умеет этот спот — заменить эвристический совет равновесной стратегией."""
    path = None
    cur = [(k, amt) for (st, _w, k), amt in zip(s.history, s.history_amounts) if st == s.street] \
        if len(s.history_amounts) == len(s.history) else None
    inferred_raise = False
    if s.hero_invested > 0:
        if not cur:
            # Infer only a legal minimal bet/raise, never treat it as observed history.
            if (
                not s.infer_line
                or s.to_call <= 0
                or s.hero_invested < 1
                or (s.to_call < s.hero_invested and s.to_call < s.stack)
            ):
                return
            inferred_raise = True
            cur = ([("check", 0.0)] if s.in_position else []) + [
                ("bet", s.hero_invested),
                ("raise", s.hero_invested + s.to_call),
            ]
        path = [(1, 0.0) if k == "check" else (2, 0.0) if k == "call" else (3, amt) for k, amt in cur]
    pot0 = s.pot - s.to_call - 2 * s.hero_invested   # банк на начало улицы
    stack0 = s.stack + s.hero_invested               # стек героя на начало улицы
    solver = SOLVER.configured(s.calculation) if hasattr(SOLVER, "configured") else SOLVER
    memory_note=''
    try:solved = ranges.solved_ranges(s, solver) if P["solved_ranges"] and not ranges.fast_mode.get() else None
    except MemoryError as error:
        solved=None;memory_note=str(error)+'; для предыдущих улиц взята приближённая модель диапазонов.'
    chained = solved is not None
    if not chained and ranges.missing_history(s):
        solved = prior or ranges.flop_ranges(s)  # без прошлых улиц — взвешенный префлоп-диапазон
    partial = False
    if not solved and s.history and not ranges.fast_mode.get():
        solved = ranges.replay_fallback(s)
        partial = solved is not None
    if solved:
        h_range, h_w, v_range, v_w = solved
    else:
        h_range, h_w, v_range, v_w = ranges.hero_range(s), None, ranges.villain_start(s), None
    if s.calculation.range_tilt:
        from .solver.evidence import tilt

        v_w = tilt(board, v_range, v_w, s.calculation.range_tilt)
    lead = _oop_can_lead(s) or bool(path and path[0][0] == 3)
    spot = Spot(
        hero=tuple(hero),
        board=board,
        hero_range=h_range,
        villain_range=v_range,
        pot=pot0,
        stack=stack0,
        hero_in_position=s.in_position,
        facing_bet=s.to_call if path is None else 0.0,
        oop_can_lead=lead,
        hero_weights=h_w,
        villain_weights=v_w,
        path=path,
        response_bias=s.response_bias,
        requested_size=s.requested_size,
        collect_ev=not ranges.fast_mode.get(),
    )
    if pot0 <= 0 or not solver.supports(spot) or not spot.villain_range:
        return
    try:
        res = solver.solve(spot)
    except MemoryError as error:
        a.reasons.insert(0,str(error)+'; показана резервная эвристика, без измеренного EV.');return
    except ValueError:
        return                                       # сыгранной линии нет в дереве солвера — остаётся эвристика
    a.iterations, a.gap_bb, a.converged = res.iterations, res.gap_bb, res.converged
    a.diagnostics = res.diagnostics(pot0)
    if memory_note:a.diagnostics+=' · '+memory_note
    a.chance_diagnostics = dict(getattr(res,"chance_diagnostics",{}))
    a.sizing_events=list(getattr(res,"sizing_events",[]))
    info = a.chance_diagnostics
    if "turns" in info:
        coverage = "все выходы карт" if info["full_enumeration"] else "выборка для торговли"
        a.diagnostics += f" · {coverage} {info['turns']} × {info['rivers_per_turn']} (тёрн × ривер)"
        if "requested_rivers" in info:
            a.diagnostics += f" · достигнут лимит памяти, запрошено риверов на тёрн — {info['requested_rivers']}"
        if info["exact_turn_showdown"] and not info["full_enumeration"]:
            a.diagnostics += " · точное вскрытие на каждом тёрне"
    rare_line = info.get("line_probability", 1.0) < 0.01
    if rare_line:
        a.diagnostics += " · редкая линия флопа (<1%)"
    if "leader" in info:
        kind,total=info["leader"]
        played=ACTION_RU[kind]+(f" до {total:g} BB" if kind in ("bet","raise","allin") else "")
        a.diagnostics += (f" · по EV ({played}): {info['status']}; "
                          f"{info['ordered_draws']} упорядоченных продолжений по всем повторам")
    genuine={frozenset(map(str,hand)) for hand,w in zip(h_range,h_w if h_w is not None else [1.]*len(h_range)) if w>0}
    # Keep counterfactual EV for diagnostics, never interpret off-range probe mass as probability.
    a.hand_ev = {k: (mass if frozenset((k[:2],k[2:])) in genuine else 0., value + s.hero_invested)
                 for k,(mass,value) in res.hand_ev.items()}
    a.hero_key = charts.hand_key(s.hero_cards)
    a.raw_origin = "начало улицы"
    a.raw_actions = [(x.kind, x.amount, x.freq, x.ev) for x in res.actions]
    a.all_actions = [(x.kind, x.amount, x.freq, x.from_decision(s.hero_invested)) for x in res.actions]
    acts = [x for x in res.actions if x.freq >= 0.05] or res.actions
    total = sum(x.freq for x in acts)
    acts.sort(key=lambda x: -x.freq)
    a.mix = [(x.kind, s.to_call if x.kind == "call" else x.amount if x.kind in ("bet", "raise") else None,
              x.freq / total, x.from_decision(s.hero_invested)) for x in acts]
    kind, amount, freq, _ev = a.mix[0]
    a.action, a.amount = kind, amount
    a.sizing = f"{amount / pot0:.0%} банка" if kind == "bet" else (f"{amount / max(1e-9, s.to_call + s.hero_invested):.2f}× ставки" if kind == "raise" else "")
    a.equity = res.equity
    live = [(c, w) for c, w in zip(res.villain_combos, res.villain_weights) if w > 0]
    a.villain.combos = [c for c, _ in live]
    a.villain.weights = [w for _, w in live]
    a.villain.narrowed = True
    a.villain.label = a.villain.label.split(",")[0] + "; частоты рук — из решения солвера"
    calibrated = _calibrate(s, a, pot0) if P["calibrate"] else False
    eq = a.equity
    r = [f"Сейчас у вас {a.hand}. Против рук, с которыми оппонент доходит до этой точки, ваше эквити — {eq:.0%}."]
    if s.to_call > 0:
        r.append(f"Нужно доставить {s.to_call:g} bb в банк {s.pot:g} bb — по шансам банка нужно {a.required:.0%}.")
    parts = "; ".join(f"{_mix_label(k, amt, pot0)} — {f:.0%} (EV {ev + 0.0:+.1f} bb)" for k, amt, f, ev in a.mix)
    r.append(f"Стратегия с этой рукой: {parts}.")
    if len(a.mix) > 1 and a.mix[1][2] >= 0.25 and abs(a.mix[0][3] - a.mix[1][3]) <= 0.01 * pot0:
        r.append("Солвер смешивает действия: их ожидание почти одинаково, поэтому ошибкой не будет ни одно из них.")
    kind = a.action
    if calibrated:
        r.append("Действие выбрано моделью, обученной на эталонных решениях: в похожих спотах эталон "
                 f"выбирает «{ACTION_RU[kind].lower()}», хотя наш солвер чаще играет иначе.")
    if not calibrated:
        # A hand's raw equity cannot tell us which better hands would fold.
        # Compare actual branches at this node, under the same strategy.
        alternative = max((x for x in a.all_actions
                           if x[0] != kind or (kind in ("raise", "bet") and x[1] != amount)),
                          default=None, key=lambda x: x[3])
        if alternative:
            other, size, _, value = alternative
            label = ACTION_RU[other]
            if other in ("bet", "raise", "allin"):
                label += f" до {size:g} BB"
            delta = _ev - value
            r.append(f"Чаще всего солвер выбирает «{ACTION_RU[kind]}». "
                     f"Разница EV с вариантом «{label}» составляет {delta:+.3f} BB.")
    r.append(f"Вы {'в позиции' if s.in_position else 'без позиции'}. SPR (стек к банку) = {a.spr:.1f}.")
    if inferred_raise:
        r.insert(
            0,
            f"Допущение по вкладам · ваш бет {s.hero_invested:g} BB и рейз до {s.hero_invested + s.to_call:g} BB. Проверьте историю.",
        )
    if prior and not chained:
        labels = {"limp": "лимп", "open": "опен", "three": "3-бет", "four": "4-бет"}
        r.append(
            "Предполагаемые линии префлопа · "
            + " · ".join(f"{labels[k]} {w:.0%}" for k, w in ranges.line_weights(s).items() if w >= 0.005)
        )
    if partial:
        r.append(
            "История неполная. Веса рук обновлены по действиям и известным размерам ставок на прошлых улицах."
        )
    elif solved and not chained and len(board) > 3:
        r.append("Без истории веса рук на прошлых улицах оценены по росту банка, силе рук и дро.")
    ranked = sorted((x.ev for x in res.actions), reverse=True)
    if len(ranked) > 1:
        margin = ranked[0] - ranked[1]
        if margin < 0.01 * pot0:
            r.insert(1, f"Два лучших хода близки по EV. Разница {margin:.3f} BB, меньше 1% банка.")
    if rare_line:
        r.insert(0, "При заданных диапазонах солвер доходит до этой линии флопа реже чем в 1% случаев. "
                    "EV чувствителен к диапазону соперника. Проверьте историю и размер ставки.")
    a.reasons = r
    budget = " · лимит ×2" if s.calculation.extended else ""
    a.source = f"{res.name} · {s.calculation.profile.title}{budget} · {a.diagnostics} · диапазоны — " + (
        "из решения солвером прошлых улиц"
        if chained
        else "вероятностная оценка по неполной истории" if partial
        else "оценка без истории"
        if solved and (prior or len(board) > 3)
        else "взвешенные префлоп-диапазоны"
        if solved
        else "по префлоп-чартам и ставкам на прошлых улицах"
    )


def explain(a: Analysis) -> str:
    lines = [f"Совет: {a.headline}", ""] + [f"• {r}" for r in [*a.observed_explanation,*a.reasons]] + ["", f"Источник совета: {a.source}."]
    return "\n".join(lines)
