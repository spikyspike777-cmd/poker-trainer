"""Обёртка над солвером на Rust (каталог solver_rs): флоп, тёрн и ривер один на один.

Сборка: cd solver_rs && maturin build --release && pip install target/wheels/solver_rs-*.whl
Если расширение не собрано, тренер считает ривер солвером на Python, а остальное — эвристикой.
"""
from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import BoundedSemaphore, Lock
from copy import copy
from dataclasses import dataclass
from array import array
from itertools import combinations
from functools import lru_cache

import eval7

from .. import requests
from ..calculation import Calculation, bet_sizes

from ..calc import equity_vs_range
from .base import ActionFreq, SolverResult, Spot

try:
    import solver_rs
    if not hasattr(solver_rs, "solve"):  # нашлась папка с исходниками solver_rs/, а не собранное расширение
        solver_rs = None
except ImportError:                      # расширение не собрано
    solver_rs = None

_background = ThreadPoolExecutor(max_workers=1, thread_name_prefix="river")
_idle = BoundedSemaphore(1)


def _prefetch(task):
    """Allow one speculative river solve across the application, never queue stale work."""
    if not _idle.acquire(blocking=False):
        return
    try:
        job = _background.submit(copy_context().run, task)
    except RuntimeError:
        _idle.release()
        return
    job.add_done_callback(lambda _: _idle.release())


@lru_cache(maxsize=1)
def _bundled_turn_net():
    from .. import valuenet

    return valuenet.load()


_KINDS = {0: "fold", 1: "check", 2: "call", 3: "bet", 4: "raise", 5: "allin"}
CHECK, CALL, BET = (1, 0.0), (2, 0.0), 3


def _idx(card: eval7.Card) -> int:
    return card.rank * 4 + card.suit


@lru_cache(maxsize=12)
def _runouts(board):
    deck = [c for c in eval7.Deck().cards if c not in board]
    return [(x, y, [*board, x, y]) for x, y in combinations(deck, 2)]


@lru_cache(maxsize=5000)
def _rank_vector(board, hand):
    a, b = hand
    return array(
        "I",
        (0 if x in hand or y in hand else eval7.evaluate([a, b, *full]) for x, y, full in _runouts(board)),
    )


def _flop_edges(board, ranges, gpu=False):
    return _flop_data(board, ranges, gpu)[0]


def _flop_data(board, ranges, gpu=False, turns=()):
    # Relabel suits consistently across public cards and both ranges. This
    # allows equivalent boards to reuse cached rank vectors without changing
    # the caller's ordering of hands or the original card-removal constraints.
    deck = eval7.Deck().cards
    order = sorted(
        range(4),
        key=lambda s: tuple(sorted((c.rank for c in board if c.suit == s), reverse=True)),
        reverse=True,
    )

    def canonical(cards):
        return tuple(sorted((deck[4 * c.rank + order.index(c.suit)] for c in cards), key=_idx))

    public = canonical(board)
    def ranks(side):
        vectors = []
        for i, hand in enumerate(side):
            if i % 16 == 0:
                requests.check()
            vectors.append(_rank_vector(public, canonical(hand)))
        return vectors

    left, right = map(ranks, ranges)
    requests.check()
    edges = None
    if gpu:
        from .accelerate import cuda_edges

        edges = cuda_edges(left, right)
    if edges is None:
        edges = solver_rs.flop_edges(left, right)
    if not turns:
        return edges, None

    # Reuse the 1,176 unordered boards, including both orders of each
    # pair. Index the *same* suit permutation used for the cached ranks.
    import numpy as np

    indexes = {c: [] for c in deck if c not in public}
    for i, (x, y, _) in enumerate(_runouts(public)):
        indexes[x].append(i)
        indexes[y].append(i)
    cols = [i for t in turns for i in indexes[canonical([deck[t]])[0]]]
    conditional = tuple(np.ascontiguousarray(np.asarray(side)[:, cols]) for side in (left, right))
    return edges, conditional


def _spread(cards, k: int, offset: int):
    """k карт, равномерно покрывающих ранги и масти: колода по рангам режется на k частей, из каждой — одна карта."""
    cards = sorted(cards, key=lambda c: (c.rank, c.suit))
    out = []
    for i in range(k):
        chunk = cards[i * len(cards) // k:(i + 1) * len(cards) // k]
        want = (i + offset) % 4
        out.append(next((c for c in chunk if c.suit == want), chunk[(i + offset) % len(chunk)]))
    return out


def hand_values(hands, villains, hero_reach, villain_reach, frequencies, values):
    """Joint reach including card removal, plus EV under the average policy."""
    from collections import defaultdict

    blocked, same = defaultdict(float), defaultdict(float)
    total = sum(villain_reach)
    for (a, b), weight in zip(villains, villain_reach):
        blocked[a] += weight
        blocked[b] += weight
        same[frozenset((a, b))] += weight
    out = {}
    for i, (a, b) in enumerate(hands):
        mass = hero_reach[i] * (total - blocked[a] - blocked[b] + same[frozenset((a, b))])
        if mass > 1e-14:
            ev = sum(f[i] * v[i] for f, v in zip(frequencies, values))
            out[str(a) + str(b)] = (mass, ev)
    return out


@dataclass(frozen=True)
class _FlopPlan:
    turns: int
    rivers: int
    conditional: bool = False

    def diagnostics(self):
        return dict(
            turns=self.turns,
            rivers_per_turn=self.rivers,
            ordered_draws=self.turns * self.rivers,
            full_enumeration=self.turns == 49 and self.rivers == 48,
            exact_turn_showdown=self.conditional or self.rivers == 48,
        )


class RustCFR:
    name = "свой солвер на Rust (CFR+)"

    def __init__(self, bet_sizes=(0.33, 0.75), turn_sizes=(0.33, 0.75), turn_river_sizes=(0.75,),
                 turn_river_raise: bool = False, flop_sizes=(0.5,), flop_turn_sizes=(0.66,),
                 flop_river_sizes=(0.75,), raise_mult: float = 3.0, iterations: int = 300,
                 turn_iterations: int = 120, flop_iterations: int = 80, flop_cards: int = 10,
                 solve_flop: bool = True, max_raises: int = 1, flop_sampling: str = "random",
                 turn_river_raises: int | None = None, value_net=None):
        # чем раньше улица, тем проще дерево: иначе считать слишком долго
        self.bet_sizes = bet_sizes                       # ривер
        self.turn_sizes, self.turn_river_sizes, self.turn_river_raise = turn_sizes, turn_river_sizes, turn_river_raise
        self.flop_sizes, self.flop_turn_sizes, self.flop_river_sizes = flop_sizes, flop_turn_sizes, flop_river_sizes
        self.raise_mult = raise_mult
        self.iterations, self.turn_iterations, self.flop_iterations = iterations, turn_iterations, flop_iterations
        self.flop_cards = flop_cards  # nominal square budget, redistributed for live flops
        self.solve_flop = solve_flop
        self.flop_sampling = flop_sampling               # как выбирать карты тёрна и ривера на флопе
        self.flop_seed = 0
        # число рейзов на ривере внутри решения тёрна (по умолчанию 0 или 1 — по флагу turn_river_raise)
        self.turn_river_raises = turn_river_raises
        # сеть-оценщик «после тёрна» (poker_coach.valuenet.load): если задана, ривер внутри решения тёрна
        # не перебирается, его оценивает сеть
        self.value_net = value_net
        # Keep the low-level constructor compatible with RiverCFR and old benchmarks.
        self.alternate = False
        self.quadratic = None
        self.dcfr = False
        self.exact_flop = False
        self.nested = True  # allow matched comparisons with the original square sampler
        self.max_raises = max_raises
        self.river_raises = None
        self._cache: dict = {}
        self._policies: dict = {}
        self._cache_lock = Lock()
        self.calculation = None

    @classmethod
    def for_mode(cls, mode):
        settings = Calculation(mode=mode)
        prof = settings.profile
        flop, turn, river = prof.iterations
        solver = cls(turn_river_raise=mode != "fast", flop_cards=prof.draws,
                     flop_sampling="balanced", iterations=river, turn_iterations=turn, flop_iterations=flop)
        solver.river_raises = 1 if mode == "fast" else 2
        solver.alternate = True
        solver.calculation = settings
        return solver

    @classmethod
    def accurate(cls):
        return cls.for_mode("accurate")

    def configured(self, settings):
        """Keep per-job settings isolated, sharing only fully keyed immutable results."""
        if settings == self.calculation:
            return self
        if self.calculation is None or settings.mode != self.calculation.mode:
            solver = self.for_mode(settings.mode)
            solver.solve_flop = self.solve_flop
            solver.value_net = self.value_net
            solver._cache = self._cache
            solver._policies = self._policies
            solver._cache_lock = self._cache_lock
        else:
            solver = copy(self)
        solver.calculation = settings
        solver.flop_sampling = "texture" if settings.flop_texture else "balanced"
        return solver

    @staticmethod
    def available() -> bool:
        return getattr(solver_rs, "SOLVER_REVISION", 0) >= 5

    supports_path = True      # умеет решать споты, где герой уже ставил на этой улице

    def supports(self, spot: Spot) -> bool:
        streets = (3, 4, 5) if self.solve_flop else (4, 5)
        return (self.available() and len(spot.board) in streets and spot.stack > 0
                and spot.facing_bet <= spot.stack and len(spot.villain_range) >= 2)

    # ---------- раскладка продолжений борда ----------

    def _flop_plan(self, ranges):
        draws = min(49, self.flop_cards)
        if draws < 1:
            raise ValueError("Нужна хотя бы одна карта продолжения")
        if (self.calculation and self.calculation.mode == "maximum"
                and not self.calculation.flop_texture and max(map(len, ranges)) <= 90):
            draws = max(18, draws)
        # Limit the two orientations of the signed 16-bit residual matrices
        # to 64 MB in total. The public sample never uses actual hole cards.
        if (7 <= draws < 49 and self._control(3) and self.nested
                and self.flop_sampling == "balanced"
                and (self.flop_turn_sizes or self.flop_river_sizes)
                and getattr(solver_rs, "SOLVER_REVISION", 0) >= 15
                and len(ranges[0]) * len(ranges[1]) * 49 <= 16_000_000):
            return _FlopPlan(49, round(draws * draws / 49), True)
        return _FlopPlan(draws, min(draws, 48))

    def _layout(self, board, plan=None):
        """-> (полные борды для вскрытий, карты выходов, что дальше, веса, что после текущей улицы)."""
        deck = [c for c in eval7.Deck().cards if c not in board]
        if len(board) == 5:
            return [board], [], [], [], 0
        if len(board) == 4:
            return [board + [c] for c in deck], [[_idx(c) for c in deck]], [list(range(len(deck)))], [1 / 44], -1
        # A flop is an unordered set. Keep the same sample on permutations of its cards.
        seed = "".join(sorted(map(str, board))) if self.flop_sampling in ("balanced","texture") else "".join(map(str, board))
        rng = random.Random(seed + (str(self.flop_seed) if self.flop_seed else ""))
        if self.flop_cards < 1:
            raise ValueError("Нужна хотя бы одна карта продолжения")
        k = plan.turns if plan else min(self.flop_cards, len(deck))

        def pick(cards, off, public):
            count = min(k, len(cards))
            if self.flop_sampling == "texture":
                from .public_chance import texture_sample
                return texture_sample(public,cards,count,rng)
            if self.flop_sampling == "balanced":
                # Systematic sampling with random phase: equal inclusion probability
                # even when the deck size is not divisible by the number of draws.
                ordered = sorted(cards, key=lambda c: (c.rank, rng.random()))
                phase = rng.randrange(len(cards))
                return [ordered[(i * len(cards) + phase) // count] for i in range(count)]
            if self.flop_sampling == "stratified":
                return _spread(cards, count, off)
            return rng.sample(cards, count)
        scheduled = None
        if plan and plan.conditional:
            from .public_chance import river_cycles

            turns, scheduled = river_cycles(deck, plan.rivers, rng)
            k = len(turns)
        else:
            turns = pick(deck, 0, board)
        shows, cards, nexts, weights = [], [[_idx(c) for c in turns]], [[-(i + 2) for i in range(k)]], [49 / (k * 45)]
        for n, t in enumerate(turns):
            if scheduled is None:
                rivers = pick([c for c in deck if c != t], n + 1, [*board, t])
            else:
                rivers = scheduled[n]
            cards.append([_idx(c) for c in rivers])
            nexts.append([len(shows) + j for j in range(len(rivers))])
            weights.append(48 / (len(rivers) * 44))
            shows += [board + [t, r] for r in rivers]
        return shows, cards, nexts, weights, -1

    def _discount(self, street):
        if getattr(solver_rs, "SOLVER_REVISION", 0) < 7:
            return False
        if not self.calculation:
            return self.dcfr
        cfg = self.calculation
        return cfg.algorithm == "dcfr" or (cfg.algorithm == "auto" and street in (4, 5))

    def _control(self, street):
        return (
            street == 3
            and self.flop_cards < 49
            and hasattr(solver_rs, "flop_edges")
            and (self.exact_flop or (self.calculation and self.calculation.mode != "fast"))
        )

    def _warm(self, street):
        if not (
            street == 5
            and self.calculation
            and self.calculation.warm_start
            and not self.calculation.rake_pct
            and getattr(solver_rs, "SOLVER_REVISION", 0) >= 7
        ):
            return False
        from .warm import MODEL

        return MODEL.exists()

    def _network(self, street):
        cfg = self.calculation
        if street != 4 or (cfg and cfg.rake_pct):
            return None
        if self.value_net is not None:
            return self.value_net
        return _bundled_turn_net() if cfg and cfg.turn_net else None

    def _run(self, board, ranges, *args, chance_info=None, **kwargs):
        board = list(board)
        requested = self._flop_plan(ranges) if len(board) == 3 else None
        plan = requested
        # Only the native strategy budget is recoverable. A real allocator
        # failure or cancellation must propagate. Keep every turn and action,
        # taking a shorter prefix of the same public river schedule.
        while True:
            requests.check()
            try:
                result = self._run_plan(board, ranges, *args, plan=plan, **kwargs)
            except getattr(solver_rs, "StrategyMemoryError", ()):
                if not plan or not plan.conditional or plan.rivers == 1:
                    raise
                plan = _FlopPlan(plan.turns, (plan.rivers + 1) // 2, True)
                continue
            if chance_info is not None and plan:
                chance_info.clear()
                chance_info.update(plan.diagnostics())
                if plan != requested:
                    chance_info["requested_rivers"] = requested.rivers
            return result

    def _run_plan(self, board, ranges, weights, pot, stack, extra, lead, hero_p, hero_i, path, want_reach=False,
                  want_expl=False, want_all=False, response_lock=None, requested_size=None, additions=(),
                  alternatives=(), *, plan):
        n = len(board)
        if n == 5:
            raises = self.max_raises if self.river_raises is None else self.river_raises
            cfg = (list(self.bet_sizes), raises, [], [], self.iterations)
        elif n == 4:
            cfg = (list(self.turn_sizes), self.max_raises, [list(self.turn_river_sizes)],
                   [self.turn_river_raises if self.turn_river_raises is not None else (1 if self.turn_river_raise else 0)],
                   self.turn_iterations)
        else:
            cfg = (list(self.flop_sizes), self.max_raises, [list(self.flop_turn_sizes), list(self.flop_river_sizes)],
                   [0, 0], self.flop_iterations)
        sizes, root_raise, deeper_sizes, deeper_raise, iters = cfg
        settings = self.calculation
        net = self._network(n)
        raises, rake, tolerance = (), getattr(self, "audit_rake", None), 0.
        if settings:
            prof = settings.profile
            if settings.extended:
                iters *= 2
            sizes = list(bet_sizes(board, pot, stack, prof))
            raises = prof.raises
            tolerance = prof.tolerance if net is None else 0.
            rake = (settings.rake_pct / 100, settings.cap_bb or pot + 2 * stack)
            # Bound dense future trees by the range widths. A river
            # subtree is allocated per path *and* chance outcome.
            if n < 5 and settings.mode in ("accurate", "maximum"):
                width = max(map(len, ranges))
                maximum = settings.mode == "maximum"
                if n == 4:
                    deeper_sizes = [[0.33, 0.75, 1.25] if maximum and width <= 240 else [0.5, 1.25]]
                    if width <= 180:
                        root_raise = 2
                        if net is None:
                            # More traversals for the extra raise level, still
                            # subject to the same early stopping threshold.
                            iters *= 2
                elif width <= (100 if maximum else 180):
                    deeper_sizes = [[0.33, 0.75], [0.75]]
                    if maximum and width <= 45:
                        deeper_raise = [1, 0]
                    elif not maximum and width <= 90:
                        deeper_sizes[1] = [0.5, 1.25]
                elif maximum and width <= 240:
                    deeper_sizes[0] = [0.33, 0.75]
        if additions:
            sizes = sorted(set(sizes).union(additions))
        warm = self._warm(n)
        native7 = getattr(solver_rs, "SOLVER_REVISION", 0) >= 7
        control = bool(self._control(n))
        dcfr = self._discount(n)
        adaptive = bool(native7 and settings and settings.adaptive and tolerance > 0)
        gpu = bool(control and settings and settings.gpu)
        tree_key = (
            plan,
            settings.strategy_memory_mib if settings else 512,
            warm,
            dcfr,
            adaptive,
            control,
            gpu,
            tuple(board),
            tuple(ranges[0]),
            tuple(ranges[1]),
            tuple(weights[0]),
            tuple(weights[1]),
            pot,
            stack,
            lead,
            iters,
            self.flop_sampling,
            self.flop_seed,
            self.alternate,
            self.quadratic,
            id(net),
            response_lock,
            tuple(sizes),
            raises,
            tolerance,
            rake,
            requested_size,
            tuple(alternatives),
            root_raise,
            tuple(map(tuple, deeper_sizes)),
            tuple(deeper_raise),
            self.raise_mult,
        )
        key = (tree_key, extra, hero_p, hero_i, tuple(path), want_reach, want_expl, want_all)
        predict = bool(
            settings
            and settings.progressive
            and n == 5
            and not path
            and not extra
            and hero_p == 0
            and not want_reach
            and not additions
            and not settings.refine
            and not settings.range_tilt
        )
        reusable = (
            (n < 5 or predict)
            and hasattr(solver_rs, "Snapshot")
            and not requested_size
            and not alternatives
            and not response_lock
            and not want_expl
        )
        requests.check()
        if reusable and want_reach:
            with self._cache_lock:
                saved = self._policies.get(tree_key)
            reaches = saved.reach(path) if saved else None
            if reaches is not None:
                return ([], 0.0, [], *reaches, -1.0, [], [], [], [], 0)
        with self._cache_lock:
            result = self._cache.get(key)
        if result is not None:
            return result
        shows, cards, nexts, dweights, root_next = self._layout(board, plan)
        base = set(board)
        strengths = [[], []]
        for full in shows:
            requests.check()
            dead = set(full) - base
            for side, hands in zip(strengths, ranges):
                side.append([0 if x in dead or y in dead else eval7.evaluate([x, y, *full])
                             for x, y in hands])
        if net is not None:
            root_next = -1000
        opts = {}
        if native7:
            opts = dict(dcfr=dcfr, adaptive=adaptive)
            if control:
                turns = cards[0] if plan.conditional else ()
                edges, conditional = _flop_data(board, ranges, gpu, turns)
                opts["edges"] = edges
                if conditional is not None:
                    opts["turn_ranks"] = conditional
        if reusable:
            opts["snapshot"] = solver_rs.Snapshot()
        if warm:
            from .warm import policy

            opts["warm"] = policy(board, ranges, weights, stack / pot)
        if alternatives:
            if getattr(solver_rs,"SOLVER_REVISION",0)<9:
                raise ValueError("Для точечного уточнения размеров требуется движок ревизии 9")
            opts["alternatives"]=list(alternatives)
        opts.update(requests.native_args())
        if getattr(solver_rs,'SOLVER_REVISION',0)>=13:opts['memory_mib']=settings.strategy_memory_mib if settings else 512
        result = solver_rs.solve(
            [(_idx(a), _idx(b)) for a, b in ranges[0]],
            [(_idx(a), _idx(b)) for a, b in ranges[1]],
            [float(w) for w in weights[0]],
            [float(w) for w in weights[1]],
            strengths[0],
            strengths[1],
            cards,
            nexts,
            dweights,
            root_next,
            float(pot),
            float(stack),
            sizes,
            root_raise,
            deeper_sizes,
            deeper_raise,
            self.raise_mult,
            float(extra),
            lead,
            iters,
            hero_p,
            hero_i,
            [(int(k), float(a)) for k, a in path],
            want_reach,
            want_expl,
            want_all,
            self.alternate,
            [_idx(c) for c in board],
            False,
            net,
            self.quadratic,
            response_lock,
            rake,
            tolerance,
            list(raises),
            requested_size,
            **opts,
        )
        requests.check()
        if reusable and predict:
            hero = set(ranges[hero_p][hero_i])
            bet = opts["snapshot"].next_bet([hero.isdisjoint(h) for h in ranges[1]])
            if bet:
                _prefetch(
                    lambda: self._run(
                        board,
                        ranges,
                        weights,
                        pot,
                        stack,
                        bet,
                        lead,
                        hero_p,
                        hero_i,
                        [CHECK, (BET, bet)],
                        want_all=want_all,
                    )
                )
        # A request can be cancelled while Rust is returning. Commit the
        # strategy and result together, including for a speculative solve.
        with requests.publish(), self._cache_lock:
            if reusable and not predict:
                if tree_key not in self._policies and len(self._policies) >= 4:
                    self._policies.pop(next(iter(self._policies)))
                self._policies[tree_key] = opts["snapshot"]
            if len(self._cache) >= 200:
                self._cache.clear()
            self._cache[key] = result
        return result

    # ---------- интерфейс ----------

    def solve(self, spot: Spot) -> SolverResult:
        primary=self._solve_once(spot)
        if len(spot.board)!=3 or not (self.calculation and self.calculation.flop_texture):
            return primary
        from .public_chance import evidence
        def replicate(seed, draws):
            solver=copy(self);solver.flop_seed=seed;solver.flop_cards=draws
            return solver._solve_once(spot)
        draws=self.flop_cards
        checks=[replicate(self.flop_seed+i,draws) for i in (101,211,317)]
        data=evidence(primary,checks,spot.pot)
        sampled=4*draws*min(draws,48)
        if data["status"]=="не хватает выборки" and draws<18:
            # One prespecified enlargement, validated using fresh seeds.
            draws=min(18,draws+max(2,draws//3))
            primary=replicate(self.flop_seed+401,draws)
            checks=[replicate(self.flop_seed+i,draws) for i in (503,607,701)]
            data=evidence(primary,checks,spot.pot)
            sampled+=4*draws*min(draws,48)
        primary.chance_diagnostics.update(**data, ordered_draws=sampled, draws_per_street=draws)
        return primary

    def _solve_once(self, spot: Spot) -> SolverResult:
        hero_p = 1 if spot.hero_in_position else 0
        hero_range = list(spot.hero_range)
        hw = list(spot.hero_weights) if spot.hero_weights else [1.0] * len(hero_range)
        if not any(set(c) == set(spot.hero) for c in hero_range):
            hero_range.append(spot.hero)
            # Probe an off-range hand with negligible mass, so the opponent does
            # not adapt to a hand the prior would almost never play.
            hw.append(max(hw, default=1.0) * 1e-6)
        vw = list(spot.villain_weights) if spot.villain_weights else [1.0] * len(spot.villain_range)
        ranges, weights = [None, None], [None, None]
        ranges[hero_p], ranges[1 - hero_p] = hero_range, list(spot.villain_range)
        weights[hero_p], weights[1 - hero_p] = hw, vw
        hero_i = next(i for i, c in enumerate(hero_range) if set(c) == set(spot.hero))
        chance = {}
        if spot.path is not None:
            path = list(spot.path)
        elif hero_p == 1 and spot.facing_bet == 0:
            path = [CHECK]
        elif hero_p == 1:
            path = [(BET, spot.facing_bet)]
        elif spot.facing_bet > 0:
            path = [CHECK, (BET, spot.facing_bet)]
        else:
            path = []
        extra = next((a for k, a in path if k == BET), 0.0)      # первая ставка линии должна быть в дереве
        if not extra and spot.requested_size is not None and spot.requested_size < min(1., spot.stack):
            raise ValueError("Недопустимый размер ответа")
        lock = None
        if spot.response_bias:
            if getattr(solver_rs, "SOLVER_REVISION", 0) < 4:
                raise RuntimeError("Для ограничений стратегии пересоберите solver_rs")
            lock = (1 - hero_p, spot.response_bias)

        def evaluate(additions=(), alternatives=()):
            return self._run(
                spot.board,
                ranges,
                weights,
                spot.pot,
                spot.stack,
                extra,
                spot.oop_can_lead,
                hero_p,
                hero_i,
                path,
                want_all=spot.collect_ev or bool(self.calculation and self.calculation.refine),
                response_lock=lock,
                requested_size=spot.requested_size,
                additions=additions,
                alternatives=alternatives,
                chance_info=chance,
            )

        acts, equity, w, *_rest = evaluate()
        added = []
        sizing_events = []
        first_pass = 0
        if self.calculation and self.calculation.refine:
            from .sizing import plan,joint_weights
            def masses(pair):
                return joint_weights(ranges[hero_p],ranges[1-hero_p],pair[hero_p],pair[1-hero_p])
            initial=masses(weights); current=masses(_rest[:2])
            reach=min(1.,sum(current)/max(1e-12,sum(initial))) if path else 1.
            range_aggression=sum(sum(f*m for f,m in zip(row,current)) for act,row in zip(acts,_rest[3]) if act[0]>=3)/max(1e-12,sum(current))
            picks,sizing_events=plan(acts,path,spot.pot,spot.stack,len(spot.board),reach,
                                     max(len(ranges[0]),len(ranges[1])),chance.get("turns", self.flop_cards),
                                     spot.requested_size, range_aggression=range_aggression,
                                     rivers_per_turn=chance.get("rivers_per_turn"))
            if picks and getattr(solver_rs,"SOLVER_REVISION",0)>=9:
                first_pass=_rest[-1]
                # One re-solve; all candidates and the baseline options share its strategy.
                acts,equity,w,*_rest=evaluate(alternatives=tuple(picks))
                present=[amount for k,amount,_,_ in acts if k>=3]
                for event in sizing_events:event.update(node_reach=reach,range_aggression=range_aggression)
                for row in sizing_events:
                    if row["status"]=="предложен" and not any(abs(row["total"]-x)<1e-6 for x in present):
                        row.update(status="отклонён",reason="движок не включил размер в этот узел")
                added=[x/spot.pot for x in picks if any(abs(x-v)<1e-6 for v in present)]
            elif picks:
                for row in sizing_events:
                    if row["status"]=="предложен":row.update(status="отклонён",reason="нужен движок ревизии 9")
        actions = [ActionFreq(_KINDS[k], amt, f, ev) for k, amt, f, ev in acts]
        if len(spot.board) == 3 and sum(w) > 0:
            # Дерево торговли использует выборку, но для одной руки доступны все выходы.
            if not self._control(3):
                equity = equity_vs_range(list(spot.hero), ranges[1 - hero_p], spot.board, weights=w)
            if {a.kind for a in actions} == {"fold", "call"}:
                fold, call = sorted(actions, key=lambda a: a.kind == "call")
                if abs(call.amount - spot.stack) < 1e-8:
                    # После колла олл-ина больше нет решений. EV от начала улицы.
                    total = spot.pot + 2 * call.amount
                    fee = self.calculation.fee(total) if self.calculation else 0.
                    call.ev = equity * (total - fee) - call.amount
                    if abs(call.ev - fold.ev) > 1e-8:
                        call.freq = float(call.ev > fold.ev)
                        fold.freq = 1 - call.freq
        if sum(w) <= 0:
            raise ValueError("После исключения блокеров у линии нет положительного веса")
        name = self.name.replace("CFR+", "DCFR") if self._discount(len(spot.board)) else self.name
        if lock:
            name += " · ограничение ответов соперника"
        if self._control(len(spot.board)):
            name += " · точная оценка вскрытия"
        if self._warm(len(spot.board)):
            name += " · стартовая сеть"
        if added:
            name += f" · уточнение ставок после {first_pass} ит."
        if self._network(len(spot.board)) is not None:
            name += " с нейросетевой оценкой ривера"
        by_hand = {}
        if spot.collect_ev:
            by_hand = hand_values(
                hero_range, ranges[1 - hero_p], _rest[hero_p], _rest[1 - hero_p], _rest[3], _rest[4]
            )
        gap = _rest[2]
        prof = self.calculation.profile if self.calculation else None
        result=SolverResult(actions, equity, ranges[1 - hero_p], list(w), name, _rest[-1],
                            gap if gap >= 0 else None, prof.tolerance * spot.pot if prof else None,
                            tuple(sorted(set(bet_sizes(spot.board, spot.pot, spot.stack, prof)).union(added))) if prof else (), by_hand)
        if chance and path:
            # Use final reaches after any size refinement. The event is the
            # whole public line, integrated over both starting ranges.
            from .sizing import joint_weights

            initial = sum(joint_weights(*ranges, *weights))
            reached = sum(joint_weights(*ranges, *_rest[:2]))
            if initial > 0:
                chance["line_probability"] = min(1.0, max(0.0, reached / initial))
        result.chance_diagnostics = chance
        result.sizing_events=sizing_events
        return result

    def reach_after(self, board, oop, ip, w_oop, w_ip, pot, stack, path, lead=True):
        """Веса рук обоих игроков после того, как на улице сыграна линия `path` (по средней стратегии)."""
        _a, _e, _w, r0, r1, *_rest = self._run(board, [list(oop), list(ip)], [list(w_oop), list(w_ip)], pot, stack,
                                       0.0, lead, 0, 0, path, want_reach=True)
        return list(r0), list(r1)

    def inspect(self, board, oop, ip, w_oop, w_ip, pot, stack, player: int, path=(), lead=True):
        """Для проверки солвера: стратегия и EV ВСЕХ рук игрока `player` в узле после `path` и эксплуатируемость.

        -> (действия [(тип, сумма)], частоты [действие][рука], EV [действие][рука], эксплуатируемость в bb)
        """
        acts, _e, _w, _r0, _r1, expl, freq, ev, *_rest = self._run(
            board, [list(oop), list(ip)], [list(w_oop), list(w_ip)], pot, stack, 0.0, lead, player, 0, list(path),
            want_expl=True, want_all=True)
        return [(_KINDS[k], amt) for k, amt, _f, _v in acts], freq, ev, expl
