"""Public range sampling and private information abstraction for Rust MCCFR+."""

from bisect import bisect_left, bisect_right
from dataclasses import replace
from functools import lru_cache
from itertools import combinations

import eval7
import numpy as np

from .. import calc, ranges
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


def solve(state, a, players, actions, n):
    import solver_rs

    hero = to_eval7(state.hero_cards)
    board = to_eval7(state.board)
    cfg = state.calculation
    wide = cfg.mode in ("accurate", "maximum")
    bins = 15 if cfg.mode == "maximum" else 12 if wide else 8
    # Place folded players last. Their chips fund the pots but they cannot act.
    order = sorted(range(len(players)), key=lambda i: POSTFLOP.index(players[i].pos))
    inactive = [p for p in state.contest.players if not p.active]
    seats = [(p.prior, p.bet, p.stack, p.active) for p in [*[players[i] for i in order], *inactive]]

    def record(hands, full):
        return [encode(hands[i], board, full, bins) for i in order] + [([0, 0, 0], 0)] * len(inactive)

    start, prior, views = public_ranges(state, players)
    pools = [start, *[v.combos for v in views]]
    weights = [prior, *[v.weights for v in views]]
    train = [
        record(hands, full)
        for hands, full in calc.joint_deals([], pools, board, n, seed=217, weights=weights)
    ]
    test = []
    share = 0.0
    for hands, full in calc.joint_deals(hero, pools[1:], board, n, seed=571, weights=weights[1:]):
        deal = record([hero, *hands], full)
        test.append(deal)
        ranks = [r for _, r in deal[: len(players)]]
        best = max(ranks)
        if ranks[order.index(0)] == best:
            share += 1 / ranks.count(best)
    high = max(p.bet for p in players)
    amounts = [
        amt
        for (st, _, k), amt in zip(state.history, state.history_amounts)
        if st == state.street and k in ("bet", "raise")
    ]
    increment = max(1.0, high - players[0].bet)
    if amounts and abs(amounts[-1] - high) < 1e-5:
        increment = max([1.0, *[x - y for x, y in zip(amounts, [0.0, *amounts])]])
    rate = 0.0 if state.contest.tournament else cfg.rake_pct / 100
    fee = (rate, cfg.cap_bb or state.pot + sum(p.stack for p in players))
    root = [(KINDS.index(kind), to) for kind, to in actions]
    opts = {}
    prizes = state.contest.payouts
    if prizes:
        ordered = [*[players[i] for i in order], *inactive]
        initial = [p.stack + p.prior + p.bet + p.ante_paid for p in ordered]
        bounties = [p.bounty for p in ordered]
        opts["tournament"] = (prizes, initial, bounties if any(bounties) else [])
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
    if prizes:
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
        a.source = a.source.replace("Мультивей", "ICM") + (" · PKO" if any(bounties) else "")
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
            a.reasons.append("PKO · 50% баунти сразу, будущие баунти оценены пропорционально фишкам.")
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
    if truncated:
        a.reasons.append(
            "Достигнут лимит памяти дерева. Для части продолжений доступны только обобщённые частоты."
        )
    return a
