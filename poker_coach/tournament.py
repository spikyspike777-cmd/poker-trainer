"""Утилита турнирных выплат. Денежные компоненты не складываются с chip EV."""

from functools import lru_cache
import math

import numpy as np

from . import requests

EPS = 1e-7


def bounty_ledger(stacks, levels, active, ranks, heads, immediate=.5, model='progressive'):
    n = len(stacks)
    if not 0 <= immediate <= 1 or model not in ('progressive', 'fixed') or not (
        len(levels) == len(heads) == len(ranks) == n
    ):
        raise ValueError('Проверьте правила и число баунти.')
    cash = np.zeros(n)
    carry = np.zeros(n)
    remain = np.asarray(heads, dtype=float).copy()
    f = 1. if model == 'fixed' else immediate
    for i, head in enumerate(heads):
        # A player all-in from the BB ante has a claim on the shared pot,
        # despite having no contribution to any higher layer.
        if not head or stacks[i] > EPS or i not in active:
            continue
        can = [j for j in active if j != i and stacks[j] > EPS and levels[j] + EPS >= levels[i]]
        if not can:
            continue
        best = max(ranks[j] for j in can)
        win = [j for j in can if ranks[j] == best]
        remain[i] -= head
        for j in win:
            cash[j] += head * f / len(win)
            carry[j] += head * (1 - f) / len(win)
            remain[j] += head * (1 - f) / len(win)
    return dict(cash=cash, carried=carry, remaining=remain)


@lru_cache(maxsize=4096)
def field_icm(stacks, payouts, initial, draws=2048):
    """Prize of seat 0, an interval for Monte Carlo uncertainty and draws used."""
    from .contest import icm

    if len(stacks) > 2000 or any(not math.isfinite(x) or x < 0 for x in stacks):
        raise ValueError('Некорректное поле для расчёта ICM.')
    live = sum(x > EPS for x in stacks)
    if live <= 9 or stacks[0] <= EPS:
        x = icm(stacks, payouts, initial)
        return x, (x, x), 0

    # Pay each top-k finish the difference to the next lower payout.
    # Top 1 and top 2 have linear-time exact formulae even for large fields.
    # The winner-takes-all call threshold must equal the chip threshold.
    hero = float(stacks[0])
    others = sorted(x for x in stacks[1:] if x > EPS)
    pay = np.zeros(live)
    pay[:min(live, len(payouts))] = payouts[:live]
    if others[0] == hero == others[-1]:
        x = math.fsum(pay) / live
        return x, (x, x), 0
    total = math.fsum([hero, *others])
    first = hero / total
    second = math.fsum((x / total) * (hero / max(hero, total - x)) for x in others)
    base = float(pay[-1] + (pay[0] - pay[1]) * first + (pay[1] - pay[2]) * (first + second))
    diff = pay[:-1] - pay[1:]
    indices = np.flatnonzero(diff[2:]) + 2
    if not len(indices):
        return base, (base, base), 0
    if draws < 64:
        raise ValueError('Слишком мало выборок для ICM.')

    # Conditional on the k-th opponent's exponential arrival time t, hero
    # finishes in the top k with probability 1-exp(-hero*t). Integrate hero
    # analytically instead of counting very rare events in a large field.
    rng = np.random.default_rng(814902)
    rates = np.asarray(others)
    gaps = diff[indices]
    summed = 0.
    for start in range(0, draws, 128):
        requests.check()
        race = rng.exponential(1, (min(128, draws - start), len(others))) / rates
        if len(indices) <= 8:
            race.partition(indices, axis=1)
        else:
            race.sort(axis=1)
        summed += float((-np.expm1(-hero * race[:, indices]) * gaps).sum())
    avg = base + summed / draws
    radius = float(gaps.sum()) * math.sqrt(math.log(40) / (2 * draws))
    return avg, (max(0., avg - radius), min(max(payouts), avg + radius)), draws


def fields(table):
    known = tuple(table.other_stacks)
    return known + (table.assumed_stack,) * table.assumed_count if table.assumed_count else known


def risk_premium(table, pot):
    from .contest import settle

    ps = table.players
    live = [p for p in ps if p.active]
    if not table.payouts or len(live) != 2:
        return None
    h, v = live
    if v.stack > EPS or h.bet >= v.bet:
        return None
    cost = min(h.stack, v.bet - h.bet)
    ordered = [h, v] + [p for p in ps if not p.active]
    prior = [p.prior + p.bet for p in ordered]
    dead = max(0., pot - sum(prior))
    stacks = [p.stack for p in ordered]
    heads = [p.bounty for p in ordered]
    external = fields(table)
    start = tuple(p.stack + p.bet + p.prior + p.ante_paid for p in ordered) + external

    def utility(paid, actors, win):
        ranks = [int(i == win) for i in range(len(ordered))]
        levels = [p + x for p, x in zip(prior, paid)]
        gain = settle(levels, actors, dead, np.array([ranks]), lambda p: 0.)[0]
        final = tuple(stacks[i] - paid[i] + gain[i] for i in range(len(stacks)))
        part = field_icm(final + external, tuple(table.payouts), start)[0]
        ledger = bounty_ledger(final, levels, actors, ranks, heads, table.immediate_fraction, table.bounty_model)
        value = part + ledger['cash'][0] + sum(ledger['remaining']) * final[0] / sum(final + external)
        return float(value), float(final[0])

    zeros = [0.] * len(ordered)
    paid = [cost, *zeros[1:]]
    f, fold_chips = utility(zeros, [1], 1)
    w, win_chips = utility(paid, [0, 1], 0)
    l, loss_chips = utility(paid, [0, 1], 1)
    if w <= l + 1e-8 or win_chips <= loss_chips + EPS:
        return None
    # Use the same eligible side pots and refunds for both thresholds.
    chip = (fold_chips - loss_chips) / (win_chips - loss_chips)
    break_even = (f - l) / (w - l)
    return dict(
        chip_threshold=chip,
        prize_threshold=break_even,
        risk_premium=break_even - chip,
        assumption='Два исхода без ничьих. Расчёт для известного олл-ина.',
    )
