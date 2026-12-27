"""Public range sampling and private information abstraction for Rust MCCFR+."""

from bisect import bisect_left, bisect_right
from dataclasses import replace
from functools import lru_cache
from itertools import combinations

import eval7
import numpy as np

from .. import calc, ranges, requests
from ..state import to_eval7

POSTFLOP = ("SB", "BB", "UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO", "BTN")
KINDS = ("fold", "check", "call", "bet", "raise", "allin")


@lru_cache(maxsize=1600)
def _ranks(board):
    """Public reference distribution, independent of anyone's private hand."""
    deck = [c for c in eval7.Deck().cards if c not in board]
    return sorted(eval7.evaluate([*board, x, y]) for x, y in combinations(deck, 2))


@lru_cache(maxsize=65536)
def _visible(board, hand, bins):
    cards = [*board, *hand]
    value = eval7.evaluate(cards)
    dist = _ranks(board)
    q = (bisect_left(dist, value) + bisect_right(dist, value)) / (2 * len(dist))
    # Preserve the top few percent of made hands in separate buckets.
    bucket = min(bins - 1, int((1 - (1 - q) ** 0.65) * bins))
    if len(board) < 5:
        suits = [c.suit for c in cards]
        ranks = {c.rank for c in cards}
        if 12 in ranks:
            ranks.add(-1)
        draw = any(suits.count(c.suit) == 4 for c in hand) or any(
            len(ranks.intersection(range(i, i + 5))) == 4 for i in range(-1, 9)
        )
        bucket += bins * int(draw)
    return bucket, value


def encode(hand, board, full, bins):
    # Remember own earlier bucket when advancing, never inspect a later
    # runout to classify a decision on an earlier street.
    seq = [0] * 3
    key = 0
    for j in range(len(board), 6):
        known = tuple(sorted(full[:j], key=str))
        bucket, rank = _visible(known, tuple(hand), bins if j == len(board) else 6 if bins == 15 else 4)
        texture = 0
        if bins == 15 and j > len(board):
            # Keep paired boards and three-flush boards distinct on later streets.
            texture = int(len({c.rank for c in known}) < j) + 2 * int(
                max(sum(c.suit == s for c in known) for s in range(4)) >= 3
            )
        key = key * 128 + texture * 32 + bucket + 1
        seq[j - len(board)] = key
    return seq, rank


def public_ranges(state, players):
    from ..contest import player_range, public_prior

    public = state.model_copy(update={"hero_cards": []})
    views = [player_range(public, p, i) for i, p in enumerate(players[1:], 1)]
    single = public_prior(public)
    prior = ranges.flop_ranges(single)
    if prior:
        hands, weights = prior[:2]
        from .evidence import update

        weights = update(public, "hero", hands, weights, current=True, ip=single.in_position)
    else:
        hands, weights = ranges.hero_range(single), None
    return hands, weights, views


def split_key(hand,known):
    """Только уже видимые карты: натс, блокер к старшему флешу и тип дро."""
    known=tuple(sorted(known,key=str));cards=list(known)+list(hand)
    nuts=int(eval7.evaluate(cards)>=_ranks(known)[-1])
    suits=[sum(c.suit==j for c in cards) for j in range(4)]
    counts=[sum(c.suit==suit for c in known) for suit in range(4)]
    relevant={suit for suit,n in enumerate(counts) if n==max(counts) and n>=2 and n+5-len(known)>=3}
    aceblock=int(any(c.rank==12 and c.suit in relevant for c in hand))
    ranks={c.rank for c in cards};ranks|={-1} if 12 in ranks else set()
    draw=int(len(known)<5 and 4 in suits)+2*int(len(known)<5 and any(len(ranks.intersection(range(j,j+5)))==4 for j in range(-1,9)))
    return 1+draw+4*aceblock+8*nuts

def solve(state, a, players, actions, n,*,train_seed=217,test_seed=571,repeat=True):
    import solver_rs

    hero = to_eval7(state.hero_cards)
    board = to_eval7(state.board)
    cfg = state.calculation
    wide = cfg.mode in ("accurate", "maximum")
    bins = 15 if cfg.mode == "maximum" else 12 if wide else 8
    # Place folded players last. Their chips fund the pots but they cannot act.
    positions = ("BB", "SB", "BTN") if state.heads_up_table and all(
        p.pos in ("BB", "SB", "BTN") for p in players
    ) else POSTFLOP
    order = sorted(range(len(players)), key=lambda i: positions.index(players[i].pos))
    inactive = [p for p in state.contest.players if not p.active]
    seats = [(p.prior, p.bet, p.stack, p.active) for p in [*[players[i] for i in order], *inactive]]

    refine=cfg.multiway_refine and getattr(solver_rs,'SOLVER_REVISION',0)>=11
    selected=set();encode_refined=False
    def record(hands, full):
        requests.check()
        result=[]
        for seat,i in enumerate(order):
            seq,rank=encode(hands[i],board,full,bins)
            if encode_refined:
                split=(seat,seq[0]) in selected
                seq=[key*17+(split_key(hands[i],full[:len(board)+j]) if split else 0) if key else 0 for j,key in enumerate(seq)]
            result.append((seq,rank))
        return result+[([0,0,0],0)]*len(inactive)

    start, prior, views = public_ranges(state, players)
    pools = [start, *[v.combos for v in views]]
    weights = [prior, *[v.weights for v in views]]
    if refine:
        from ..contest import settle
        from collections import defaultdict
        pilot=list(calc.joint_deals([],pools,board,min(n,256),seed=train_seed+17053,weights=weights))
        basic=[record(h,f) for h,f in pilot]
        stakes=[p[0]+p[1] for p in seats];ranks=np.asarray([[x[1] for x in d] for d in basic])
        pilot_fee = (lambda pot: 0.0) if state.contest.tournament else cfg.fee
        payouts = settle(stakes, [j for j, p in enumerate(seats) if p[3]],
                         max(0, state.pot - sum(stakes)), ranks, pilot_fee)
        groups=defaultdict(list)
        for d,award in zip(basic,payouts):
            for i in range(len(order)):groups[i,d[i][0][0]].append(award[i])
        qualified=[(float(np.var(v)),k) for k,v in groups.items() if len(v)>=6 and np.std(v)>.1*state.pot]
        selected=set(k for _,k in sorted(qualified,reverse=True)[:max(1,len(groups)//3)]);encode_refined=True
    train=[record(h,f) for h,f in calc.joint_deals([],pools,board,n,seed=train_seed,weights=weights)]
    test = []
    share = 0.0
    for hands, full in calc.joint_deals(hero, pools[1:], board, n, seed=test_seed, weights=weights[1:]):
        deal = record([hero, *hands], full)
        test.append(deal)
        ranks = [r for _, r in deal[: len(players)]]
        best = max(ranks)
        if ranks[order.index(0)] == best:
            share += 1 / ranks.count(best)
    high = max(p.bet for p in players)
    from ..betting import from_state
    increment = from_state(state).increment
    rate = 0.0 if state.contest.tournament else cfg.rake_pct / 100
    fee = (rate, cfg.cap_bb or state.pot + sum(p.stack for p in players))
    root = [(KINDS.index(kind), to) for kind, to in actions]
    opts = {}
    prizes = state.contest.payouts
    if prizes:
        ordered = [*[players[i] for i in order], *inactive]
        initial = [p.stack + p.prior + p.bet + p.ante_paid for p in ordered]
        bounties = [p.bounty for p in ordered]
        opts["tournament"]=(prizes,initial,bounties if any(bounties) else [])
        f=1. if state.contest.bounty_model=='fixed' else state.contest.immediate_fraction
        if getattr(solver_rs,'SOLVER_REVISION',0)>=12:opts.update(bounty_fraction=f,prize_report=solver_rs.PrizeReport())
        elif any(bounties) and f!=.5:raise ValueError("Для выбранных правил KO требуется новая ревизия Rust.")
    opts.update(requests.native_args())
    if refine:opts['weighted']=True
    freq, values, infos, truncated, visits, coverage = solver_rs.multiway(
        seats,
        order.index(0),
        state.pot,
        5 - len(board),
        root,
        increment,
        2 if wide else 1,
        wide,
        fee,
        train,
        test,**opts
    )
    samples = np.asarray(values)
    if prizes and 'prize_report' in opts:
        from ..tournament import risk_premium
        a.tournament_values=dict(actions=[dict(action=k,to=to,chip_bb=vals[0],placing=vals[1],immediate=vals[2],future=vals[3]) for (k,to),vals in zip(actions,opts['prize_report'].values)],risk=risk_premium(state.contest,state.pot),external=0,assumed=0,icm_draws=0,utility_origin='абсолютная выплата; chip_bb от текущего решения')
    if prizes:
        raw_ev = samples.mean(axis=0)
        samples = samples - samples[:, [0]]
        a.unit = "приз."
    ev = samples.mean(axis=0)
    # Show exactly the prior used by the rollouts, conditioning only on blockers.
    a.opponents = []
    for player, view in zip(players[1:], views):
        keep = calc.live_combos(view.combos, hero)
        by_hand = dict(zip(view.combos, view.weights)) if view.weights else None
        a.opponents.append(
            (player.name, replace(view, combos=keep, weights=[by_hand[c] for c in keep] if by_hand else None))
        )
    a.villain = a.opponents[0][1]
    a.equity = share / n
    a.required = 0.0
    a.hand = calc.hand_name(hero, board)
    a.iterations = n
    a.all_actions = [(k, t, float(f), float(value)) for (k, t), f, value in zip(actions, freq, ev)]
    # Frequency is for the abstract hand. Rank recommendations by independent
    # rollout EV for the actual cards, including hands outside the training prior.
    best = int(ev.argmax())
    a.action, to = actions[best]
    a.amount = to - players[0].bet if a.action == "call" else to if a.action in ("bet", "raise") else None
    a.source = f"Мультивей · MCCFR+ · {cfg.profile.title} · {n} раздач обучения · {n} проверочных"
    if prizes:
        a.source = a.source.replace("Мультивей", "ICM")
        if any(bounties):
            a.source += " · фиксированный KO" if state.contest.bounty_model == "fixed" else " · PKO"
    elif state.contest.tournament:
        a.source += " · Турнир по фишкам"
    elif rate:
        a.source += " · " + cfg.rake_label
    origin=("относительно фолда" if actions[0][0]=="fold" else "относительно чека") if prizes else "от текущего решения"
    a.reasons = [
        f"{len(players)} в банке. Эквити при общем вскрытии {a.equity:.1%}. EV выбранного действия {ev[best]:+.2f} {a.unit} {origin}.",
        f"Игра до ривера с рейзами. Обучено {infos} узлов стратегии. Ваша группа рук встретилась {visits} раз. Частоты относятся к группе, EV рассчитано для ваших карт.",
        "Приближённая стратегия. Сходимость к равновесию для нескольких игроков не гарантирована.",
    ]
    if prizes:
        a.reasons.append("ICM по конечным стекам каждой ветки, включая игру после вашего фолда.")
        if any(bounties):
            a.reasons.append(f'Баунти: {100*f:g}% сразу, остальное на победителя. Будущий пул приблизительно распределён пропорционально фишкам.')
    if len(actions) > 1:
        second = max((i for i in range(len(ev)) if i != best), key=ev.__getitem__)
        diff = samples[:, best] - samples[:, second]
        err = 1.96 * diff.std(ddof=1) / np.sqrt(n)
        a.reasons.append(
            f"Преимущество над вторым ходом {diff.mean():+.3f} ± {err:.3f} {a.unit} по выборке проверочных раздач."
        )
        if diff.mean() <= err:
            a.diagnostics = "По этой выборке два лучших хода близки по EV."
    direct, pooled, passive = coverage
    a.multiway_diagnostics=dict(train_seed=train_seed,test_seed=test_seed,n_train=len(train),n_test=len(test),infos=infos,visits=visits,truncated=truncated,direct=direct,pooled=pooled,passive=passive,refined_groups=len(selected),weighted=refine)
    total = direct + pooled + passive
    if total and (pooled or passive):
        a.reasons.append(
            f"Проверка продолжений. По изученным веткам {direct / total:.1%}, по похожим ситуациям {pooled / total:.1%}, без данных {passive / total:.1%} (чек или колл)."
        )
    if total and direct / total < 0.5:
        a.diagnostics = "Мало изученных продолжений. Оценка EV приближённая."
    if visits < 20:
        a.reasons.append("Мало примеров для вашей группы рук. Частоты ненадёжны.")
    if not visits:
        a.diagnostics = "Для этой группы нет частот. Рекомендация основана на проверке EV."
        a.all_actions = [(k, t, 0.0, v) for k, t, _, v in a.all_actions]
    if prizes:
        a.raw_origin = "абсолютная ожидаемая выплата"
        a.raw_actions = [
            (kind, to, frequency, float(value))
            for (kind, to, frequency, _), value in zip(a.all_actions, raw_ev, strict=True)
        ]
    if truncated:
        a.reasons.append(
            "Достигнут лимит памяти дерева. Для части продолжений доступны только обобщённые частоты."
        )
    if refine and repeat:
        from ..coach import Analysis
        other=solve(state,Analysis('check'),players,actions,n,train_seed=train_seed+1987,test_seed=test_seed,repeat=False)
        other_best=max(other.all_actions,key=lambda r:r[3]);matched=(a.action,actions[best][1])==other_best[:2]
        a.multiway_diagnostics.update(second_train_seed=train_seed+1987,leader_repeated=matched,second_action=other_best[0],second_amount=other_best[1],second_ev=other_best[3])
        a.reasons.append('Два обучения на разных сдачах, одна общая проверочная выборка: '+('лучший ход совпал.' if matched else 'лучшие ходы различаются.'))
    return a
