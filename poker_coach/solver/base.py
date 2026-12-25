"""Единый интерфейс солвера. Любая реализация (свой CFR, обёртка над внешним
солвером) принимает Spot и возвращает SolverResult — стратегу всё равно, кто считал."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import eval7

Combo = tuple[eval7.Card, eval7.Card]


@dataclass
class Spot:
    """Решение героя на текущей улице. Суммы в bb.

    pot — банк на начало улицы (без ставок этой улицы); stack — эффективный стек на начало улицы;
    facing_bet — ставка оппонента, на которую отвечает герой (0, если ставки нет).
    Диапазоны — на начало улицы, до действий на ней.
    """
    hero: Combo
    board: list[eval7.Card]
    hero_range: list[Combo]
    villain_range: list[Combo]
    pot: float
    stack: float
    hero_in_position: bool
    facing_bet: float = 0.0
    oop_can_lead: bool = True      # может ли игрок без позиции поставить первым (False — «чек в агрессора»)
    hero_weights: list[float] | None = None      # веса рук в диапазонах (None — все равны)
    villain_weights: list[float] | None = None
    # действия на текущей улице до хода героя, по порядку: (1, 0) чек, (2, 0) колл, (3, сумма) ставка или рейз;
    # None — линия восстанавливается по facing_bet
    path: list[tuple[int, float]] | None = None
    response_bias: float = 0.0
    requested_size: float | None = None
    collect_ev: bool = False


@dataclass
class ActionFreq:
    kind: str            # fold / check / call / bet / raise / allin
    amount: float        # сколько всего вложено на улице после действия
    freq: float          # как часто равновесная стратегия выбирает действие с рукой героя
    ev: float            # raw solver EV relative to the beginning of the street

    def from_decision(self, already_paid: float):
        """Keep the backend contract untouched. A fold costs zero from here."""
        return self.ev + already_paid


@dataclass
class SolverResult:
    actions: list[ActionFreq]
    equity: float                                  # эквити героя против диапазона оппонента в этой точке
    villain_combos: list[Combo] = field(default_factory=list)
    villain_weights: list[float] = field(default_factory=list)   # с какой частотой оппонент доходит сюда
    name: str = ""
    iterations: int = 0
    gap_bb: float | None = None
    target_bb: float | None = None
    sizes: tuple[float, ...] = ()
    hand_ev: dict[str, tuple[float, float]] = field(default_factory=dict)
    chance_diagnostics: dict = field(default_factory=dict)
    sizing_events: list = field(default_factory=list)

    @property
    def converged(self):
        if self.gap_bb is None or self.target_bb is None:
            return None
        return self.gap_bb <= self.target_bb

    def diagnostics(self, pot):
        if self.converged is None:
            return f"{self.iterations} ит. · сходимость не измерена"
        status = "порог достигнут" if self.converged else "лимит итераций"
        return (f"{self.iterations} ит. · {status} · ½ NashConv {self.gap_bb / pot:.2%} банка "
                f"(цель ≤ {self.target_bb / pot:.2%})")


class Solver(Protocol):
    def supports(self, spot: Spot) -> bool: ...

    def solve(self, spot: Spot) -> SolverResult: ...
