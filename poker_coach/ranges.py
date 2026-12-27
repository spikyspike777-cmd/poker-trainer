"""Оценка диапазона оппонента: стартовый — из чартов, сужение — эвристикой."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass

import eval7

from . import calc, charts, preflop_gto, range_data
from .params import P
from .state import GameState, POSITIONS, PreflopLine as L, to_eval7

fast_mode = ContextVar("fast_mode", default=False)

_SB_CALL_FALLBACK = "JJ-22, AQs-A8s, KTs+, QTs+, JTs, T9s, 98s, AQo-AJo, KQo"


@dataclass
class VillainRange:
    combos: list[calc.Combo]
    label: str
    percent: float           # доля от всех стартовых рук до учёта борда
    narrowed: bool = False
    weights: list[float] | None = None   # вес каждой комбинации (от солвера); None — все равны




def start_range(line: L, me: str, opp: str | None):
    """Префлоп-диапазон игрока `me`, если с ЕГО точки зрения раздача шла по линии `line` против `opp`.

    -> (комбинации, описание) или None, если диапазон для такой линии не определён.
    """
    if opp is None:
        return None
    # (линия для таблицы, действие, строка ручного чарта, описание)
    if line in (L.HERO_OPEN_VILLAIN_CALL, L.VS_3BET):
        spec = ("", "raise", charts.RFI.get(me, charts.RFI["BTN"]), f"открытие рейзом с {me}")
    elif line == L.VILLAIN_OPEN_HERO_CALL:
        spec = (f"{opp}/r", "call", charts.vs_open_ranges(me, opp)[1] or _SB_CALL_FALLBACK,
                f"колл с {me} против опена с {opp}")
    elif line in (L.HERO_3BET_VILLAIN_CALL, L.VS_4BET):
        spec = (f"{opp}/r", "raise", charts.vs_open_ranges(me, opp)[0], f"3-бет с {me} против опена с {opp}")
    elif line == L.VILLAIN_3BET_HERO_CALL:
        spec = (f"{me}/r/{opp}/r", "call", charts.vs_3bet_ranges(me)[1], f"колл 3-бета с {me}")
    else:
        return None
    abs_line, kind, chart, label = spec
    keys = preflop_gto.range_keys(abs_line, me, kind) if P["table_ranges"] and not fast_mode.get() else None
    if keys:
        return list(charts.keys_to_combos(keys)), label
    return charts.combos(chart), label


def start_weighted(line: L, me: str, opp: str | None, tight: float = 0.0):
    """Как start_range, но с весами рук: -> (комбинации, веса, описание) или None.

    Если включены диапазоны из данных и для линии они есть, веса берутся оттуда; иначе все веса равны 1.
    """
    got = start_range(line, me, opp)
    if got is None:
        return None
    if tight:                                          # ранняя позиция большого стола: верхняя часть диапазона UTG
        combos = early(got[0], tight)
        return combos, [1.0] * len(combos), got[1] + f", сужено до {tight:.0%} рук (большой стол)"
    if P["data_ranges"]:
        data = range_data.lookup(line.value, me, opp)
        if data:
            return list(data[0]), list(data[1]), got[1]
    return list(got[0]), [1.0] * len(got[0]), got[1]


def villain_start_weighted(state: GameState):
    """Стартовый диапазон оппонента с весами (с поправкой на профиль, если она есть)."""
    h, v, line = state.hero_pos, state.villain_pos, state.preflop_line
    if line in (L.UNOPENED, L.OTHER, L.VS_4BET) or v is None:
        got = _start(state)
        return (list(got[0]), [1.0] * len(got[0]), got[1]) if got else None
    got = start_weighted(_MIRROR[line], v, h, state.villain_tight)
    scale = _scales(state)[0]
    if got and abs(scale - 1) >= 0.05:
        scaled = charts.scale_range(got[0], scale)
        prior = {frozenset(c): w for c, w in zip(got[0], got[1])}
        # Preserve relative frequencies on the overlap. New fringe hands enter
        # at the lower quartile of the original positive weights.
        positive = sorted(w for w in got[1] if w > 0)
        fringe = positive[len(positive) // 4] if positive else 1.0
        return scaled, [prior.get(frozenset(c), fringe) for c in scaled], got[2]
    return got


_MIRROR = {
    L.VS_OPEN: L.HERO_OPEN_VILLAIN_CALL,               # оппонент открылся — с его стороны «я открылся»
    L.VILLAIN_OPEN_HERO_CALL: L.HERO_OPEN_VILLAIN_CALL,
    L.VS_3BET: L.HERO_3BET_VILLAIN_CALL,               # оппонент сделал 3-бет
    L.VILLAIN_3BET_HERO_CALL: L.HERO_3BET_VILLAIN_CALL,
    L.HERO_OPEN_VILLAIN_CALL: L.VILLAIN_OPEN_HERO_CALL,
    L.HERO_3BET_VILLAIN_CALL: L.VILLAIN_3BET_HERO_CALL,
}


def _start(state: GameState):
    """Стартовый диапазон оппонента: (комбинации, описание) или None."""
    h, v, line = state.hero_pos, state.villain_pos, state.preflop_line
    if line in (L.UNOPENED, L.OTHER) or v is None:
        return None
    if line == L.VS_4BET:                              # оппонент открылся и сделал 4-бет
        keys = preflop_gto.range_keys(f"{v}/r/{h}/r", v, "raise") if P["table_ranges"] and not fast_mode.get() else None
        combos = list(charts.keys_to_combos(keys)) if keys else charts.combos(charts.vs_3bet_ranges(v)[0])
        return combos, f"4-бет с {v}"
    got = start_range(_MIRROR[line], v, h)
    if got and state.villain_tight:
        return early(got[0], state.villain_tight), got[1] + f", сужено до {state.villain_tight:.0%} рук (большой стол)"
    return got


_STREET_CARDS = {"flop": 3, "turn": 4, "river": 5}
STREETS_ORDER = ["flop", "turn", "river"]
def narrow(combos, board, kind: str, in_position: bool, bluff_scale: float = 1.0):
    """Сузить диапазон после одного действия игрока на борде `board` (эвристика)."""
    if len(combos) < 4:
        return combos
    ranked = sorted(combos, key=lambda c: eval7.evaluate(list(c) + board), reverse=True)
    if kind == "check":
        return ranked[int(len(ranked) * P["check_back_drop"]):] if in_position else ranked
    keep, bluffs = P[f"{kind}_keep"], P.get(f"{kind}_bluffs", 0.0)
    n = max(1, int(len(ranked) * keep))
    kept, rest = ranked[:n], ranked[n:]
    k = int(len(ranked) * min(0.35, bluffs * bluff_scale))
    if k:
        kept, rest = kept + rest[-k:], rest[:-k]
    if len(board) < 5:
        need = 4 if kind == "call" else 8          # колл — любые дро, ставка — сильные дро
        kept += [c for c in rest if calc.count_outs(calc.outs(list(c), board)) >= need]
    return kept


def _scales(state: GameState) -> tuple[float, float]:
    adj = state.villain_adj
    return (adj.range_scale, adj.bluff_scale) if adj else (1.0, 1.0)


def early(combos, open_pct: float):
    """Сузить диапазон открытия до `open_pct` всех рук (ранние позиции столов на 7–9 игроков)."""
    target = int(open_pct * 1326)
    if not open_pct or len(combos) <= target:
        return list(combos)
    return charts.scale_range(combos, target / len(combos))


def _through_history(combos, state: GameState, who: str, in_position: bool, include_current: bool):
    board = to_eval7(state.board)
    bluff_scale = _scales(state)[1] if who == "villain" else 1.0
    for street, actor, kind in state.history:
        if actor != who or (street == state.street and not include_current):
            continue
        combos = narrow(combos, board[:_STREET_CARDS[street]], kind, in_position, bluff_scale)
    return combos


def hero_range(state: GameState) -> list[calc.Combo]:
    """Диапазон героя на начало текущей улицы (нужен солверу): чарты + сужение по его действиям."""
    combos, _ = start_range(state.preflop_line, state.hero_pos, state.villain_pos)
    combos = calc.live_combos(early(combos, state.hero_tight), to_eval7(state.board))
    return _through_history(combos, state, "hero", state.in_position, include_current=False)


def villain_start(state: GameState) -> list[calc.Combo]:
    """Диапазон оппонента на начало текущей улицы: префлоп-линия + действия на прошлых улицах."""
    base, _ = _start(state)
    combos = calc.live_combos(charts.scale_range(base, _scales(state)[0]), to_eval7(state.board))
    return _through_history(combos, state, "villain", not state.in_position, include_current=False)


def extra_ranges(state: GameState) -> list[list[calc.Combo]]:
    """Диапазоны остальных оппонентов в мультивей-банке, суженные по их действиям."""
    dead = to_eval7(state.hero_cards) + to_eval7(state.board)
    board = to_eval7(state.board)
    out = []
    for i, (pos, line) in enumerate(state.extra_villains, start=2):
        got = start_range(_MIRROR.get(line, L.VILLAIN_OPEN_HERO_CALL), pos, state.hero_pos)
        combos = calc.live_combos(got[0] if got else charts.combos(charts.RFI["BTN"]), dead)
        for street, actor, kind in state.history:
            if actor == f"v{i}":
                combos = narrow(combos, board[:_STREET_CARDS[street]], kind, False)
        out.append(combos)
    return out


def villain_range(state: GameState, prior=None) -> VillainRange | None:
    if prior:
        # The preview uses the same public prior as CFR. Remove private blockers
        # and condition on the current bet only in this heuristic copy.
        hero, board = to_eval7(state.hero_cards), to_eval7(state.board)
        combos = calc.live_combos(prior[2], hero)
        from .solver.evidence import update

        implied = None
        if state.to_call > 0:
            implied = (
                "raise" if state.hero_invested else "bet",
                state.to_call / max(0.1, state.pot - state.to_call),
            )
        weights = update(
            state,
            "villain",
            prior[2],
            prior[3],
            current=True,
            bluffs=_scales(state)[1],
            ip=not state.in_position,
            implied=implied,
        )
        by_hand = dict(zip(prior[2], weights))
        return VillainRange(
            combos,
            "оценка по позициям, стеку и банку",
            100 * len(prior[2]) / 1326,
            True,
            [by_hand[c] for c in combos],
        )
    start = _start(state)
    if start is None:
        return None
    base, label = start
    hero, board = to_eval7(state.hero_cards), to_eval7(state.board)
    scale, bluff_scale = _scales(state)
    scaled = charts.scale_range(base, scale)
    combos = calc.live_combos(scaled, hero + board)
    vr = VillainRange(combos, label, 100 * len(scaled) / 1326)
    if abs(scale - 1) >= 0.05:
        vr.label += f", с поправкой на профиль (×{scale:g})"
    if not board:
        return vr
    if state.history:
        vr.combos = _through_history(combos, state, "villain", not state.in_position, include_current=True)
        if len(vr.combos) < len(combos):
            vr.label += ", сужен по его действиям на постфлопе"
            vr.narrowed = True
    elif state.to_call > 0:
        vr.combos = narrow(combos, board, "bet", not state.in_position, bluff_scale)
        vr.label += ", после ставки оставлены сильные руки, дро и часть блефов"
        vr.narrowed = True
    return vr


def matrix(vr: VillainRange | None, *, threshold: float = 0.02) -> dict[str, float]:
    """Для сетки 13×13: 'AKs' -> доля комбинаций этой руки в диапазоне (0..1)."""
    if vr is None:
        return {}
    cnt: dict[str, float] = {}
    ws = vr.weights or [1.0] * len(vr.combos)
    top = max(ws, default=1.0) or 1.0
    for (a, b), w in zip(vr.combos, ws):
        k = charts.hand_key([str(a), str(b)])
        cnt[k] = cnt.get(k, 0.0) + w / top
    full = lambda k: 6 if len(k) == 2 else (4 if k[2] == "s" else 12)
    return {k: min(1.0, n / full(k)) for k, n in cnt.items() if n / full(k) > threshold}


def solved_ranges(state: GameState, solver):
    """Диапазоны на начало текущей улицы из решения прошлых улиц солвером, а не из правил сужения.

    Прошлые улицы решаются по очереди (флоп, затем тёрн); после каждой берутся веса рук, с которыми
    равновесная стратегия играет именно ту линию, что была сыграна. -> (руки героя, веса, руки оппонента, веса)
    или None, если так посчитать нельзя (нет сумм ставок, мультивей, линии нет в дереве солвера).
    """
    hist, amts = state.history, state.history_amounts
    past = [s for s in ("flop", "turn") if s != state.street and STREETS_ORDER.index(s) < STREETS_ORDER.index(state.street)]
    if not past or len(amts) != len(hist) or state.extra_villains or not hasattr(solver, "reach_after"):
        return None
    initial = state.model_copy(update={"pot":state.pot, "to_call":0., "hero_invested":0.})
    # сколько каждый вложил на каждой улице
    inv = {s: {"hero": 0.0, "villain": 0.0} for s in STREETS_ORDER}
    for (street, actor, kind), amount in zip(hist, amts):
        if street not in inv or actor not in ("hero", "villain"):
            return None
        if kind in ("bet", "raise"):
            inv[street][actor] = amount
        elif kind == "call":
            inv[street][actor] = max(inv[street].values())
    spent = {a: sum(inv[s][a] for s in past) for a in ("hero", "villain")}
    cur_hero, cur_vil = state.hero_invested, state.hero_invested + state.to_call
    pot = state.pot - spent["hero"] - spent["villain"] - cur_hero - cur_vil
    stack = state.stack + spent["hero"] + cur_hero
    if pot <= 0:
        return None
    board = to_eval7(state.board)
    initial = initial.model_copy(update={"board": state.board[:3], "pot": pot, "stack": stack})
    start_h, start_v = inferred_starts(initial)
    if start_h is None or start_v is None:
        return None
    hero_ip = state.in_position
    combos = {"hero": list(start_h[0]), "villain": list(start_v[0])}
    weights = {"hero": list(start_h[1]), "villain": list(start_v[1])}
    oop, ip = ("villain", "hero") if hero_ip else ("hero", "villain")
    for street in past:
        b = board[:_STREET_CARDS[street]]
        for a in combos:                                   # убираем руки, которые бьются с бордом
            keep = [i for i, c in enumerate(combos[a]) if c[0] not in b and c[1] not in b and weights[a][i] > 1e-4]
            combos[a], weights[a] = [combos[a][i] for i in keep], [weights[a][i] for i in keep]
        acts = [(actor, kind, amount) for (st, actor, kind), amount in zip(hist, amts) if st == street]
        if not acts or min(len(combos["hero"]), len(combos["villain"])) < 2:
            return None
        path = [(1, 0.0) if k == "check" else (2, 0.0) if k == "call" else (3, amount) for _a, k, amount in acts]
        # A recorded check conveys information only if betting was possible.
        if any(actor != (oop if i % 2 == 0 else ip) for i, (actor, _, _) in enumerate(acts)):
            return None
        # Only a check-through or a called bet closes a heads-up street.
        kinds = [k for _, k, _ in acts]
        if kinds != ["check", "check"]:
            bets = kinds[1:] if kinds[0] == "check" else kinds
            if len(bets) < 2 or bets[0] != "bet" or bets[-1] != "call" or any(
                k != "raise" for k in bets[1:-1]
            ):
                return None
        try:
            r_oop, r_ip = solver.reach_after(b, combos[oop], combos[ip], weights[oop], weights[ip], pot, stack, path, lead=True)
        except ValueError:
            return None                                    # сыгранной линии нет в дереве солвера
        for a, r in ((oop, r_oop), (ip, r_ip)):
            top = max(r, default=0.0)
            if top < 1e-6:
                return None                                # солвер так не играет никогда — диапазон не определён
            weights[a] = [x / top for x in r]
        c = max(inv[street].values())
        pot, stack = pot + 2 * c, stack - c
    # Solve public ranges. Both backends remove blockers per hand and return
    # zero weight on combinations incompatible with the known hero hand.
    dead = {"hero": set(board), "villain": set(board)}
    out = []
    for a in ("hero", "villain"):
        keep = [i for i, c in enumerate(combos[a]) if c[0] not in dead[a] and c[1] not in dead[a] and weights[a][i] > 1e-3]
        if len(keep) < 2:
            return None
        # Ривер или блокеры героя могли исключить комбинацию с наибольшим весом.
        top = max(weights[a][i] for i in keep)
        out += [[combos[a][i] for i in keep], [weights[a][i] / top for i in keep]]
    return tuple(out)


def missing_history(state):
    return bool(state.board and not state.extra_villains and
                not any(st != state.street for st, _, _ in state.history))


def _paths(state):
    """Approximate posterior over preflop paths, integrating unknown earlier bet sizes."""
    from math import exp, log

    # Detailed anchored histories supersede the coarser pressure approximation.
    from .solver import scenarios
    if state.flop_start_pot is not None or any(st!=state.street for st,_,_ in state.history):
        rr=scenarios.reconstruct(state,limit=None)
        if rr["scenarios"]:
            result={}
            for row in rr["scenarios"]:
                base=row["pot_flop"];sizes=[]
                for st in STREETS_ORDER[:len(state.board)-3]:
                    last=max((v for (k,_,kind),v in zip(row["events"],row["amounts"]) if k==st and kind in ("bet","raise")),default=0.)
                    sizes.append(0. if any(k==st and act in ("bet","raise") for k,_,act in state.history) else last/max(.1,base))
                    base+=2*last
                key=(row["preflop"],tuple(sizes));result[key]=result.get(key,0.)+row["weight"]
            return result
    pot = max(0.1, state.pot - state.to_call - 2 * state.hero_invested)
    depth = state.stack + state.hero_invested + pot / 2
    blind = state.hero_pos in ("BB", "SB") or state.villain_pos in ("BB", "SB")
    three = 0.19
    if (
        state.villain_adj
        and state.villain_adj.three_bet is not None
        and POSITIONS.index(state.hero_pos) < POSITIONS.index(state.villain_pos)
    ):
        three = min(0.55, max(0.04, state.villain_adj.three_bet * 2.4))
    from .calculation import texture

    # The pot evolves as base * multiplier + known contributions.
    # A recorded street must not also receive an inferred barrel.
    paths = [(1.0, 0.0, 1.0, ())]
    recorded = {}
    for i, (street, _, kind) in enumerate(state.history):
        amt = state.history_amounts[i] if i < len(state.history_amounts) else 0
        if kind in ("bet", "raise") and amt > 0:
            recorded[street] = max(recorded.get(street, 0.0), 2 * amt)
        elif kind == "check":
            recorded.setdefault(street, 0.0)

    board = to_eval7(state.board)
    for count in range(3, len(board)):
        st = STREETS_ORDER[count - 3]
        if st in recorded:
            paths = [(x, paid + recorded[st], w, (*sizes, 0.0)) for x, paid, w, sizes in paths]
            continue
        # Only the public board as it was on that street is available.
        wet = texture(board[:count]) == "wet"
        priors = (0.32, 0.18, 0.28, 0.16, 0.06) if wet else (0.42, 0.28, 0.19, 0.08, 0.03)
        paths = [
            (x * (1 + 2 * size), paid * (1 + 2 * size), w * q, (*sizes, size))
            for x, paid, w, sizes in paths
            for size, q in zip((0.0, 1 / 3, 0.75, 1.0, 1.5), priors)
        ]
    probs = {}
    for key, base, prior in (
        ("limp", 2.4, 0.15 if blind else 0.055),
        ("open", 5.6, 0.65),
        ("three", 18.5, three),
        ("four", 43.0, 0.035),
    ):
        if key == "four" and depth < 16:
            continue
        center = min(base, max(2.0, depth * 1.35))
        for x, paid, w, sizes in paths:
            probs[key, sizes] = prior * w * exp(-0.5 * (log(pot / (center * x + paid)) / 0.32) ** 2)
    total = sum(probs.values())
    if not total:
        return {("open", (0.0,) * max(0, len(board) - 3)): 1.0}
    return {k: v / total for k, v in probs.items()}


def line_weights(state):
    result = {}
    for (line, _), weight in _paths(state).items():
        result[line] = result.get(line, 0.0) + weight
    return result


def _street_pressure(state):
    # A large river pot may come from preflop raises or from later
    # barrels. Integrate each street separately, retaining check-throughs.
    pressures = [0.0] * (len(state.board) - 3)
    for (_, sizes), weight in _paths(state).items():
        for i, size in enumerate(sizes):
            pressures[i] += weight * size / (0.35 + size)
    return pressures


def three_bet_share(state):
    return line_weights(state).get("three", 0.)


def inferred_starts(state):
    """Mix public weighted priors for each seat. Preserve user-specified lines."""
    if not state.infer_line or state.preflop_actions is not None:
        return (start_weighted(state.preflop_line, state.hero_pos, state.villain_pos, state.hero_tight),
                villain_start_weighted(state))
    first = POSITIONS.index(state.hero_pos) < POSITIONS.index(state.villain_pos)
    single = L.HERO_OPEN_VILLAIN_CALL if first else L.VILLAIN_OPEN_HERO_CALL
    three = L.VILLAIN_3BET_HERO_CALL if first else L.HERO_3BET_VILLAIN_CALL
    paths = line_weights(state)
    priors = [{}, {}]
    for key, prob in paths.items():
        if prob < 0.002:
            continue
        line = three if key in ("three", "four") else single
        candidate = state.model_copy(update={"preflop_line": line})
        pair = (start_weighted(line, state.hero_pos, state.villain_pos, state.hero_tight),
                villain_start_weighted(candidate))
        if key in ("limp", "four"):
            built = []
            for side, pos in enumerate((state.hero_pos, state.villain_pos)):
                pool = (
                    charts.combos("QQ+, AKs, AKo, A5s")
                    if key == "four"
                    else charts.combos(
                        "JJ-22, AQs-A2s, KQs-K5s, QJs-Q7s, JTs-J7s, T9s-T6s, 98s, 87s, 76s, 65s, 54s, AQo-A7o, KQo-K9o, QJo, JTo"
                    )
                )
                scale = _scales(state)[0] if side else 1.0
                pool = charts.scale_range(pool, scale * (1.3 if pos == "BB" and key == "limp" else 1.0))
                built.append((pool, [1.0] * len(pool)))
            pair = built
        for output, got in zip(priors, pair):
            if not got or sum(got[1]) <= 0:
                continue
            total = sum(got[1])
            for combo, w in zip(*got[:2]):
                key = tuple(sorted(combo, key=str))
                output[key] = output.get(key, 0.) + prob * w / total
    return tuple((list(d), list(d.values()), "оценка без истории") if d else None for d in priors)


def _past_weights(combos, weights, board, state):
    # Smooth likelihood of continuing on *previous* boards, with a nonzero
    # floor for checks/bluffs. No current-street bet or private hero blockers.
    if len(board) <= 3:
        return weights
    if state.infer_line:
        pressures = _street_pressure(state)
    else:
        pot = state.pot - state.to_call - 2 * state.hero_invested
        base = 18.5 if state.preflop_line in (L.HERO_3BET_VILLAIN_CALL, L.VILLAIN_3BET_HERO_CALL) else 5.5
        pressure = max(0.0, min(1.0, (pot / base - 1.0) / (len(board) - 3)))
        pressures = [pressure] * (len(board) - 3)
    if not any(pressures):
        return weights
    out = list(weights)
    for count,pressure in enumerate(pressures,3):
        past = board[:count]
        values = [eval7.evaluate([*c, *past]) for c in combos]
        mass = {}
        for v, w in zip(values, out):
            mass[v] = mass.get(v, 0.) + w
        total, below = sum(out), 0.
        percentile = {}
        for v, w in sorted(mass.items()):
            percentile[v] = (below + w / 2) / total
            below += w
        for i, combo in enumerate(combos):
            made = percentile[values[i]]
            draw = min(1., calc.count_outs(calc.outs(list(combo), past)) / 9)
            out[i] *= 1 - .8 * pressure * (1 - max(made, .75 * draw))
    return out


def flop_ranges(state: GameState):
    """Взвешенные стартовые диапазоны без действий прошлых улиц: (руки героя, веса, руки оппонента, веса) или None."""
    if state.extra_villains or not state.villain_pos:
        return None
    sh, sv = inferred_starts(state)
    if sh is None or sv is None:
        return None
    board = to_eval7(state.board)
    dead = {0: set(board), 1: set(board)}
    out = []
    for i, (combos, weights, _label) in enumerate((sh, sv)):
        keep = [k for k, c in enumerate(combos) if c[0] not in dead[i] and c[1] not in dead[i]]
        if len(keep) < 2:
            return None
        live = [combos[k] for k in keep]
        ws = [weights[k] for k in keep]
        if missing_history(state) or (state.infer_line and len(board)>3):
            ws = _past_weights(live, ws, board, state)
        out += [live, ws]
    return tuple(out)


def replay_fallback(state):
    """Previous-street posterior for the subgame, excluding current-street evidence."""
    from .solver.evidence import update

    prior = flop_ranges(state)
    if not prior:
        return None
    h, hw, v, vw = prior
    return (
        h,
        update(state, "hero", h, hw, current=False, ip=state.in_position),
        v,
        update(state, "villain", v, vw, current=False, bluffs=_scales(state)[1], ip=not state.in_position),
    )
