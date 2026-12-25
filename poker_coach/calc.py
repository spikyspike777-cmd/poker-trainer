"""Точные вычисления: эквити, ауты, шансы банка, SPR. Никакой LLM."""
from __future__ import annotations

from itertools import combinations
from functools import lru_cache

import eval7

Combo = tuple[eval7.Card, eval7.Card]

HAND_ORDER = ["High Card", "Pair", "Two Pair", "Trips", "Straight", "Flush",
              "Full House", "Quads", "Straight Flush"]
HAND_RU = {
    "High Card": "старшая карта", "Pair": "пара", "Two Pair": "две пары", "Trips": "сет/трипс",
    "Straight": "стрит", "Flush": "флеш", "Full House": "фулл-хаус", "Quads": "каре",
    "Straight Flush": "стрит-флеш",
}
OUT_RU = {**HAND_RU, "Pair": "топ-пару (оверкарта)"}


def _rank(cards) -> int:
    return HAND_ORDER.index(eval7.handtype(eval7.evaluate(cards)))


def hand_name(hero, board) -> str:
    return HAND_RU[eval7.handtype(eval7.evaluate(hero + board))]


def live_combos(rng: list[Combo], dead) -> list[Combo]:
    dead = set(dead)
    return [c for c in rng if c[0] not in dead and c[1] not in dead]


def equity_vs_range(hero, rng: list[Combo], board, mc_iters: int = 30000, *, weights=None) -> float:
    """Доля банка, которую рука героя в среднем выигрывает против диапазона.

    С флопа — полный перебор оставшихся карт, на префлопе — Монте-Карло.
    """
    dead = set(hero + board)
    if weights is None:
        weights = [1.0] * len(rng)
    weighted = [(a, b, w) for (a, b), w in zip(rng, weights, strict=True)
                if a not in dead and b not in dead and w > 0]
    if not weighted:
        raise ValueError("В диапазоне оппонента не осталось рук")
    if len(board) < 3:
        hr = eval7.HandRange("AA")
        hr.hands = [((a, b), w) for a, b, w in weighted]
        return eval7.py_hand_vs_range_monte_carlo(hero, hr, board, mc_iters)
    deck = [c for c in eval7.Deck().cards if c not in set(hero + board)]
    score = total = 0.0
    for runout in combinations(deck, 5 - len(board)):
        full = board + list(runout)
        hv = eval7.evaluate(hero + full)
        rs = set(runout)
        for a, b, w in weighted:
            if a in rs or b in rs:
                continue
            vv = eval7.evaluate([a, b] + full)
            total += w
            if hv > vv:
                score += w
            elif hv == vv:
                score += 0.5 * w
    return score / total


@lru_cache(maxsize=256)
def _public_outs(board):
    return tuple((c,_rank([*board,c])) for c in eval7.Deck().cards if c not in board)

def outs(hero, board) -> dict[str, list[str]]:
    """Карты, которые усиливают руку героя, по типу усиления. Только флоп и тёрн.

    Считаются «по категории» (флеш, стрит, сет...) и не проверяют, что усиление
    точно даёт лучшую руку — часть аутов может быть «грязной».
    """
    if len(board) not in (3, 4):
        return {}
    cur = _rank(hero + board)
    hero_ranks = {c.rank for c in hero}
    top_board = max(c.rank for c in board)
    board_paired = len({c.rank for c in board}) < len(board)
    res: dict[str, list[str]] = {}
    for card,board_rank in _public_outs(tuple(board)):
        if card in hero:
            continue
        new = _rank(hero + board + [card])
        if new <= cur or new <= board_rank:
            continue
        name = HAND_ORDER[new]
        if name in ("Pair", "Two Pair", "Trips") and card.rank not in hero_ranks:
            continue
        if name == "Pair" and card.rank < top_board:
            continue
        if name == "Two Pair" and board_paired and card.rank < top_board:
            continue          # «две пары» за счёт пары на борде — слабое усиление, аутом не считаем
        res.setdefault(OUT_RU[name], []).append(str(card))
    return res


def count_outs(o: dict[str, list[str]]) -> int:
    return sum(len(v) for v in o.values())


def pot_odds(pot: float, to_call: float) -> float:
    """Минимальное эквити, при котором колл окупается. pot уже включает ставку оппонента."""
    return to_call / (pot + to_call) if to_call > 0 else 0.0


def spr(stack: float, pot: float) -> float:
    return stack / pot


def is_weak_showdown(cards, board) -> bool:
    """Рука, с которой ставка на ривере была блефом: без пары либо пара ниже второй карты борда."""
    kind = eval7.handtype(eval7.evaluate(cards + board))
    if kind == "High Card":
        return True
    if kind != "Pair":
        return False
    board_ranks = sorted(c.rank for c in board)
    if len(set(board_ranks)) < len(board_ranks):
        return True                                   # пара лежит на борде
    mine = [c.rank for c in cards]
    pair_rank = mine[0] if mine[0] == mine[1] else next(r for r in mine if r in board_ranks)
    return pair_rank < board_ranks[-2]


def joint_deals(hero, ranges, board, iters, seed=0, weights=None):
    """Sample the product of ranges conditioned on no collisions, including private blockers."""
    import random
    from bisect import bisect
    from itertools import accumulate

    rng = random.Random(seed)
    dead = set(hero) | set(board)
    pools = []
    for hands, ws in zip(ranges, weights or [None] * len(ranges), strict=True):
        pairs = [
            (h, w)
            for h, w in zip(hands, ws if ws is not None else [1.0] * len(hands), strict=True)
            if w > 0 and not dead.intersection(h)
        ]
        if not pairs:
            raise ValueError("В диапазоне одного из оппонентов не осталось рук")
        live, mass = zip(*pairs)
        pools.append((live, list(accumulate(mass))))
    deck = [c for c in eval7.Deck().cards if c not in dead]
    need = 5 - len(board)
    if len(pools) >= 7:
        # Many tight ranges can require hundreds of trials per valid deal.
        # Vectorize whole-deal rejection, keeping independent products and
        # seat order. One bit per physical card fits in a uint64.
        import numpy as np

        random_state = np.random.default_rng(seed)
        masks = [
            np.array([sum(1 << (4 * c.rank + c.suit) for c in h) for h in hs], dtype=np.uint64)
            for hs, _ in pools
        ]
        remaining = iters
        for _ in range(max(1, (iters * 1024 + 8191) // 8192)):
            used = np.zeros(8192, dtype=np.uint64)
            valid = np.ones(8192, dtype=bool)
            picks = []
            for (_, cdf), mask in zip(pools, masks):
                index = np.searchsorted(cdf, random_state.random(8192) * cdf[-1], side="right").clip(
                    max=len(cdf) - 1
                )
                cards = mask[index]
                valid &= (used & cards) == 0
                used |= cards
                picks.append(index)
            for i in np.flatnonzero(valid)[:remaining]:
                hands = [hs[idx[i]] for (hs, _), idx in zip(pools, picks)]
                seen = {card for h in hands for card in h}
                yield hands, list(board) + rng.sample([c for c in deck if c not in seen], need)
                remaining -= 1
            if remaining == 0:
                return
        raise ValueError("Слишком мало совместимых рук. Проверьте диапазоны игроков")
    done = 0
    for _ in range(max(500, iters * 100)):
        hands, used = [], set()
        for live, cum in pools:
            hand = live[bisect(cum, rng.random() * cum[-1], hi=len(cum) - 1)]
            if hand[0] in used or hand[1] in used:
                break  # discard the whole deal, not just the later seat
            used.update(hand)
            hands.append(hand)
        else:
            full = list(board)
            if need:
                full += rng.sample([c for c in deck if c not in used], need)
            yield hands, full
            done += 1
            if done == iters:
                return
    raise ValueError("Слишком мало совместимых рук. Проверьте диапазоны игроков")


def equity_multiway(
    hero, ranges: list[list[Combo]], board, iters: int = 2500, seed: int = 0, *, weights=None
) -> float:
    """Доля общего банка с учётом всех участников ничьей."""
    score = 0.0
    for hands, full in joint_deals(hero, ranges, board, iters, seed, weights):
        hv = eval7.evaluate(list(hero) + full)
        other = [eval7.evaluate(list(h) + full) for h in hands]
        if hv >= max(other):
            score += 1 / (1 + other.count(hv))
    return score / iters
