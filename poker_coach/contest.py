"""Multiway and tournament decisions. All money except prizes is in BB."""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import eval7
import numpy as np

from . import calc, charts, ranges, preflop_gto, requests
from .calculation import bet_sizes
from .state import POSITIONS, to_eval7

SAMPLES = {"fast": 800, "standard": 3000, "accurate": 9000, "maximum": 24000}


def icm(stacks, payouts, initial=None):
    """Expected prize of seat zero. Split tied simultaneous exits by their starting stacks."""
    prizes = tuple(payouts) + (0.0,) * (len(stacks) - len(payouts))
    from .tournament import EPS

    if stacks[0] <= EPS:
        starting = initial if initial is not None else stacks
        ahead = sum(s > EPS or starting[i] > starting[0] + EPS for i, s in enumerate(stacks))
        tied = sum(s <= EPS and abs(starting[i] - starting[0]) <= EPS for i, s in enumerate(stacks))
        return sum(prizes[ahead : ahead + tied]) / tied
    others = [x for x in stacks[1:] if x > EPS]
    total = stacks[0] + sum(others)

    @lru_cache(None)
    def value(mask):
        rank = mask.bit_count()
        if rank >= len(payouts):
            return 0.0
        remaining = max(stacks[0], total - sum(x for i, x in enumerate(others) if mask & (1 << i)))
        return (
            stacks[0] * prizes[rank]
            + sum(x * value(mask | (1 << i)) for i, x in enumerate(others) if not mask & (1 << i))
        ) / remaining

    return value(0)


def layers(contributed, eligible, dead=0.0):
    """Separate unmatched returns from pots. Folded players fund pots but cannot win them."""
    pots, refunds = [], [0.0] * len(contributed)
    previous = 0.0
    if dead > 0:
        pots.append((dead, tuple(eligible)))
    for level in sorted(set(x for x in contributed if x > 0)):
        paid = [i for i, x in enumerate(contributed) if x >= level]
        amount = (level - previous) * len(paid)
        previous = level
        if len(paid) == 1:
            refunds[paid[0]] += amount
            continue
        contenders = tuple(i for i in eligible if i in paid)
        if not contenders:
            contenders = pots[-1][1] if pots else tuple(eligible)
        if pots and pots[-1][1] == contenders:
            pots[-1] = (pots[-1][0] + amount, contenders)
        else:
            pots.append((amount, contenders))
    return pots, refunds


HAND_INDEX = {key: i for i, key in enumerate(preflop_gto.ALL_KEYS)}


@lru_cache(maxsize=256)
def preflop_defense(pos, opener, band, scale):
    """Chart membership by starting hand. Collapse reraises to continues in this one-step model."""
    if band == 1:
        spec = charts.RFI.get(pos, charts.RFI["SB"])
    elif band == 2:
        spec = ", ".join(filter(None, charts.vs_open_ranges(pos, opener)))
    elif band == 3:
        spec = ", ".join(charts.vs_3bet_ranges(pos))
    else:
        spec = ", ".join(charts.VS_4BET)
    keys = {charts.hand_key(list(map(str, hand))) for hand in charts.scale_range(spec, scale)}
    return np.array([key in keys for key in preflop_gto.ALL_KEYS])


def public_prior(state, player=None):
    """Use actual earlier contributions when recorded; otherwise label the per-pair estimate."""
    seats = state.contest.players
    previous = max(0.0, state.pot - sum(p.bet for p in seats))
    opponent = player or seats[1]
    recorded=sum(p.prior for p in seats)
    pair=seats[0].prior+opponent.prior if recorded>0 else previous*2/sum(p.active for p in seats)
    return state.model_copy(
        update=dict(
            pot=max(.1,pair),
            hero_invested=0.0,
            to_call=0.0,
            extra_villains=[],
            preflop_seats=len(seats),
            contest=None,
        )
    )


def player_range(state, player, index):
    hero, board = to_eval7(state.hero_cards), to_eval7(state.board)
    pos = player.pos if player.pos in POSITIONS else "UTG"
    adj = player.adjustment or (state.villain_adj if index == 1 else None)
    if not board:
        if player.bet <= 1:
            pool = list(combinations(eval7.Deck().cards, 2))
            label = "без рейза"
        elif player.bet > 6:
            pool = charts.combos(
                ", ".join(charts.vs_3bet_ranges(pos) if player.bet <= 15 else charts.VS_4BET)
            )
            label = "крупный рейз"
        else:
            pool = charts.combos(charts.RFI.get(pos, charts.RFI["SB"]))
            label = "открытие"
        hands = calc.live_combos(
            charts.scale_range(pool, adj.range_scale if adj and player.bet > 1 else 1.0), hero
        )
        return ranges.VillainRange(hands, label, len(hands) / 13.26)

    actor = "villain" if index == 1 else f"v{index}"
    actions = [(st, "villain", k) for st, a, k in state.history if a == actor]
    line = state.preflop_line if index == 1 else state.extra_villains[index - 2][1]
    sub = state.model_copy(
        update=dict(
            villain_pos=pos,
            villain_adj=adj,
            extra_villains=[],
            preflop_line=line,
            history=actions,
            to_call=max(0.0, player.bet - state.hero_invested),
            history_amounts=[],
            contest=None,
        )
    )
    from .solver.evidence import update, tilt

    seats = state.contest.players
    previous = max(0.0, state.pot - sum(p.bet for p in seats))
    prior = ranges.flop_ranges(
        public_prior(state,player).model_copy(update=dict(villain_pos=pos, villain_adj=adj, preflop_line=line))
    )
    if prior:
        hands, mass = prior[2:]
        high = max(p.bet for p in seats if p.active)
        implied = None
        if player.bet > state.hero_invested and player.bet == high:
            implied = ("bet", player.bet / max(0.1, previous))
        weights = update(
            state,
            actor,
            hands,
            mass,
            current=True,
            bluffs=adj.bluff_scale if adj else 1.0,
            ip=not sub.in_position,
            implied=implied,
        )
        weights = tilt(board, hands, weights, state.calculation.range_tilt)
        keep = calc.live_combos(hands, hero)
        by_hand = dict(zip(hands, weights))
        vr = ranges.VillainRange(
            keep,
            "оценка по действиям и размерам ставок",
            len(hands) / 13.26,
            bool(actions or implied),
            [by_hand[h] for h in keep],
        )
    else:
        vr = ranges.villain_range(sub)
    if vr is None:
        raise ValueError(f"Уточните диапазон игрока {player.name}")
    return vr


def candidates(state, players, high):
    from .betting import ledger_high
    high=ledger_high(players,not state.board)
    hero = players[0]
    due = min(hero.stack, high - hero.bet)
    if due > 0:
        yield "fold", hero.bet
        yield "call", hero.bet + due
    else:
        yield "check", hero.bet
    from .betting import from_state
    b = from_state(state)
    if not b.can_raise:
        return
    cap = min(hero.bet + hero.stack, max(p.bet + p.stack for p in players[1:]))
    if cap <= high or not any(p.stack > 0 and p.bet + p.stack > high for p in players[1:]):
        return
    prof = state.calculation.profile
    if not state.board and high <= 1:
        targets = {2.0, 2.5, 3.0}
    elif high:
        targets = {round(high * x, 2) for x in prof.raises}
    else:
        targets = {round(state.pot * x, 1) for x in bet_sizes(to_eval7(state.board), state.pot, cap, prof)}
    if cap <= 2 * state.pot or (not state.board and cap <= 15):
        targets.add(cap)
    if state.requested_size:
        targets.add(state.requested_size)
    minimum = b.minimum
    # Covering players may need to announce the full minimum; any excess
    # is refunded at settlement. Do not invent a short raise to another stack.
    cap = max(cap, minimum)
    for to in sorted({min(cap, x) for x in targets | {minimum} if b.legal(min(cap, x))}):
        yield ("allin" if abs(to - b.maximum) < 1e-6 else "raise" if high else "bet"), to


def settle(totals, eligible, dead, scores, fee):
    """Resolve a fixed response pattern for a batch of sampled deals."""
    if len(eligible)==len(totals) and all(isinstance(x,(bool,np.bool_)) for x in eligible):eligible=[i for i,yes in enumerate(eligible) if yes]
    pots, refunds = layers(totals, eligible, dead)
    money = sum(x for x, _ in pots)
    factor = 1 - fee(money) / money if money else 1.0
    awards = np.tile(np.asarray(refunds), (len(scores), 1))
    for amount, seats in pots:
        ranks = scores[:, seats]
        winners = ranks == ranks.max(axis=1, keepdims=True)
        awards[:, seats] += amount * factor * winners / winners.sum(axis=1, keepdims=True)
    return awards


def knockout_value(final,totals,eligible,scores,bounties,immediate=.5,model='progressive',other=(),parts=False):
    from .tournament import bounty_ledger
    direct=np.zeros(len(final));future=np.zeros(len(final))
    for i,(st,ranks) in enumerate(zip(final,scores)):
        if i % 128 == 0:
            requests.check()
        all_ranks=tuple(ranks)+(0,)*(len(st)-len(ranks))  # сфолдившие места не имеют доступной силы
        ledger=bounty_ledger(st,totals,eligible,all_ranks,bounties,immediate,model)
        direct[i]=ledger['cash'][0];future[i]=sum(ledger['remaining'])*st[0]/(sum(st)+sum(other))
    return (direct,future) if parts else direct+future


def estimate(state, a, preview=False):
    """Compare actions using paired samples. Opponents decide before the runout is exposed."""
    table = state.contest
    players = [p for p in table.players if p.active]
    inactive = [p for p in table.players if not p.active]
    hero = players[0]
    from .betting import ledger_high
    high = ledger_high(players,not state.board)
    if abs(min(hero.stack, high - hero.bet) - min(hero.stack, state.to_call)) > 0.0001:
        raise ValueError("Колл расходится со ставками. Проверьте вклады игроков на улице")
    dead = state.pot - sum(p.bet + p.prior for p in table.players)
    if dead < -0.0001:
        raise ValueError("Сумма вкладов больше банка. Укажите банк с учётом всех ставок")
    if len(players) != 2 + len(state.extra_villains):
        raise ValueError("Проверьте число активных соперников")
    hero_cards, board = to_eval7(state.hero_cards), to_eval7(state.board)
    n = 400 if preview else SAMPLES[state.calculation.mode] * (2 if state.calculation.extended else 1)
    from .tournament import fields,field_icm,risk_premium
    other=fields(table)
    use_cfr = state.calculation.multiway_cfr or state.calculation.mode in ("accurate", "maximum")
    fallback = ""
    if (
        board
        and use_cfr
        and not other
        and not preview
        and (len(players) > 2 or table.payouts)
        and sum(p.stack > 0 for p in players) > 1
    ):
        from .solver.rust_cfr import solver_rs
        from .solver import multiway

        if table.payouts and getattr(solver_rs, "SOLVER_REVISION", 0) < 7:
            fallback = "Для многоуличного ICM нужна ревизия 7 расширения Rust."
        elif hasattr(solver_rs, "multiway"):
            try:
                return multiway.solve(state, a, players, list(candidates(state, players, high)), n)
            except ValueError as exc:
                fallback = f"MCCFR+ недоступен для этой позиции · {exc}"
        else:
            fallback = "Для MCCFR+ обновите расширение Rust до ревизии 6."
    views = [player_range(state, p, i) for i, p in enumerate(players[1:], 1)]
    a.villain, a.opponents = views[0], [(p.name, v) for p, v in zip(players[1:], views)]
    scores = np.empty((n, len(players)), dtype=np.int64)
    current = np.empty((n, len(views)), dtype=np.int64)
    deals = calc.joint_deals(
        hero_cards, [v.combos for v in views], board, n, weights=[v.weights for v in views]
    )
    for row, (hands, full) in enumerate(deals):
        if row % 128 == 0:
            requests.check()
        scores[row, 0] = eval7.evaluate(hero_cards + full)
        for i, hand in enumerate(hands):
            scores[row, i + 1] = eval7.evaluate(list(hand) + full)
            current[row, i] = (
                eval7.evaluate(list(hand) + board)
                if board
                else HAND_INDEX[charts.hand_key(list(map(str, hand)))]
            )
    winners = scores == scores.max(axis=1, keepdims=True)
    a.equity = float(np.mean(winners[:, 0] / winners.sum(axis=1)))
    # Midranks handle shared boards and ties. No future cards enter the response model.
    if board:
        from scipy.stats import rankdata

        strength = (rankdata(current, axis=0) - 0.5) / n
    thresholds = np.random.default_rng(42).random(current.shape)
    initial = tuple(p.stack + p.bet + p.prior for p in players + inactive)
    starting = tuple(stack + p.ante_paid for stack, p in zip(initial, players + inactive))
    prizes = table.payouts
    bounty=[p.bounty for p in players+inactive] if prizes else []
    fee = (lambda pot: 0.0) if table.tournament or not board else state.calculation.fee

    @lru_cache(maxsize=8192)
    def prize(stacks):
        return field_icm(tuple(stacks)+other,tuple(prizes),starting+other)

    rows = [];components=[];largest_bound=0.;icm_draws=0
    for kind, to in candidates(state, players, high):
        requests.check()
        folded = kind == "fold"
        target = max(high, to)
        if folded and not board and sum(p.stack > 0 for p in players[1:]) == 1:
            # After a fold against an all-in short BB, the last funded
            # opponent need not complete a nominal blind nobody can call.
            target = max(p.bet for p in players[1:])
        mask = np.full(n, 0 if folded else 1, dtype=int)
        for i, p in enumerate(players[1:], 1):
            price = max(0.0, min(target - p.bet, p.stack))
            if not price or (folded and len(players) == 2):
                mask |= 1 << i
                continue
            adj = p.adjustment or (state.villain_adj if i == 1 else None)
            if not board:
                # The BB checking behind is handled above. A player defending
                # a short stack faces only the portion they can actually call.
                effective = p.bet + price
                band = 1 if effective <= 1 else 2 if effective <= 4 else 3 if effective <= 15 else 4
                opener = hero if to > high else max(players, key=lambda seat: seat.bet)
                opener_pos = opener.pos if opener.pos in POSITIONS else "UTG"
                pos = p.pos if p.pos in POSITIONS else "UTG"
                scale = round(adj.range_scale, 2) if adj else 1.0
                defend = preflop_defense(pos, opener_pos, band, scale)
                mask |= defend[current[:, i - 1]].astype(int) << i
                continue
            base = adj.fold_to_bet if adj and adj.fold_to_bet is not None else 0.30
            pressure = price / max(0.01, state.pot)
            target_fold = np.clip(base + 0.22 * np.log(max(0.1, pressure) / 0.75), 0.06, 0.94)
            prob = np.clip(0.5 + 3.5 * (target_fold - strength[:, i - 1]), 0.01, 0.99)
            mask |= (thresholds[:, i - 1] >= prob).astype(int) << i
        payout = np.empty(n)
        chip = np.empty(n);cash=np.zeros(n);remaining=np.zeros(n);placing=np.zeros(n)
        for key in np.unique(mask):
            sample = mask == key
            eligible = [i for i in range(len(players)) if key & (1 << i)]
            if not eligible:
                eligible = [max(range(1, len(players)), key=lambda i: players[i].bet)]
            costs = (
                [to - hero.bet]
                + [
                    min(p.stack, max(0.0, target - p.bet)) if i in eligible else 0.0
                    for i, p in enumerate(players[1:], 1)
                ]
                + [0.0] * len(inactive)
            )
            totals = [round(p.prior + p.bet + x, 6) for p, x in zip(players + inactive, costs)]
            awards = settle(totals, eligible, max(0.0, dead), scores[sample], fee)
            chip[sample] = awards[:, 0] - costs[0]
            if prizes:
                final = np.maximum(0.0, np.round(awards + np.array(initial) - np.array(totals), 7))
                if any(bounty):cash[sample],remaining[sample]=knockout_value(final,totals,eligible,scores[sample],bounty,table.immediate_fraction,table.bounty_model,other,True)
                # ICM is symmetric in live opponents. Keep identities only for
                # simultaneous eliminations where initial stacks break ties.
                if not folded and hero.stack > costs[0]:
                    final[:, 1:].sort(axis=1)
                unique, reverse = np.unique(final, axis=0, return_inverse=True)
                estimates=[prize(tuple(v)) for v in unique];placing[sample]=np.asarray([x[0] for x in estimates])[reverse.reshape(-1)]
                largest_bound=max(largest_bound,max((max(z[0]-z[1][0],z[1][1]-z[0]) for z in estimates),default=0.));icm_draws=max(icm_draws,max(z[2] for z in estimates))
                payout[sample]=placing[sample]+cash[sample]+remaining[sample]
        rows.append((kind, to, chip, payout if prizes else chip))
        if prizes:components.append(dict(action=kind,to=to,chip_bb=float(chip.mean()),placing=float(placing.mean()),immediate=float(cash.mean()),future=float(remaining.mean())))
    best = max(rows, key=lambda r: r[3].mean())
    a.action = best[0]
    a.amount = best[1] - hero.bet if a.action == "call" else best[1] if a.action in ("bet", "raise") else None
    a.unit = "приз." if prizes else "BB"
    origin = rows[0][3] if prizes else 0.0
    a.all_actions = [(k, t, 0.0, float(np.mean(value - origin))) for k, t, _, value in rows]
    a.raw_actions = [(k, t, 0.0, float(np.mean(value))) for k, t, _, value in rows]
    a.raw_origin = "абсолютная ожидаемая выплата" if prizes else "текущее решение"
    a.modeled = True
    if prizes:a.tournament_values=dict(actions=components,risk=risk_premium(table,state.pot),external=len(other),assumed=table.assumed_count,icm_draws=icm_draws,icm_event_bound=largest_bound,utility_origin="абсолютная выплата; chip_bb от текущего решения")
    # Raw chip odds are not the ICM call threshold and can include ineligible side pots.
    if prizes or len(players) > 2:
        a.required = 0.0
    a.hand = calc.hand_name(hero_cards, board) if board else charts.hand_key(state.hero_cards)
    a.source = (
        ("ICM · несколько столов" if other else "ICM · финальный стол")
        if prizes
        else "Турнир · chip EV"
        if table.tournament
        else "Мультивей · chip EV"
    )
    a.source += f" · {n} симуляций · {state.calculation.profile.title}"
    a.reasons = [
        f"{len(players)} в банке. Эквити при общем вскрытии {a.equity:.1%}. "
        f"EV выбранного хода по фишкам {best[2].mean():+.2f} BB."
    ]
    if prizes:
        a.reasons.append(
            f"ICM · ожидаемая выплата {best[3].mean():.3f}. Изменения EV показаны в единицах призов "
            + ("относительно фолда." if high > hero.bet else "относительно чека.")
        )
    if len(rows) > 1:
        second = sorted(rows, key=lambda r: r[3].mean())[-2]
        diff = best[3] - second[3]
        err = 1.96 * diff.std() / np.sqrt(n)
        a.reasons.append(
            f"Преимущество над вторым ходом {diff.mean():.3f} ± {err:.3f} {a.unit} "
            "(95% интервал ошибки выборки)."
        )
    a.reasons.append(
        "Модель одного решения. Ответы соперников — фолд или колл, затем вскрытие без новых ставок. "
        "Учитываются разные стеки и побочные банки."
    )
    if other:
        a.reasons.append(f"На других столах ещё {len(other)} игроков (по предположению: {table.assumed_count}). Модель ответа: фолд/колл без дальнейшей торговли. ICM: "+(f"{icm_draws} выборок, 95% погрешность отдельной выплаты до {largest_bound:.3f}." if icm_draws else "точный для заданных стеков."))
    if any(bounty):
        a.source += " · " + ('фиксированный KO' if table.bounty_model=='fixed' else 'PKO')
        if other:a.reasons.append('Баунти игроков за другими столами неизвестны и не входят в оценку будущих баунти.')
        a.reasons.append(f"Баунти: {100*(1 if table.bounty_model=='fixed' else table.immediate_fraction):g}% сразу; остаток на победителя, будущая ценность приближена долей фишек.")
    if fallback:
        a.reasons.append(fallback)
    if not board:
        a.reasons.append(
            "Префлоп · продолжения по чартам с учётом позиции и доступной суммы колла. Ререйзы сведены к коллам."
        )
    if dead > 0:
        a.reasons.append(f"Банк без разбивки по игрокам {dead:g} BB распределяется как общий.")
    if table.tournament:
        a.reasons.append(f"Анте {table.ante:g} BB уже включено в банк. Без рейка за раздачу.")
    elif state.calculation.rake_pct:
        a.source += " · " + state.calculation.rake_label
    return a
