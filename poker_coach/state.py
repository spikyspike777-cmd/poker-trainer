"""Схема раздачи (GameState) и её проверка. Все суммы — в больших блайндах."""
from __future__ import annotations

from enum import Enum
from typing import Literal

import eval7
from pydantic import BaseModel, Field, field_validator, model_validator

from .profile import Adjust
from .calculation import Calculation

POSITIONS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]
# Порядок хода на постфлопе: кто правее, тот в позиции.
POSTFLOP_ORDER = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]
RANKS = "23456789TJQKA"
SUITS = "cdhs"


class PreflopLine(str, Enum):
    """Что произошло на префлопе между героем и оппонентом."""

    UNOPENED = "unopened"                    # до героя все сбросили
    VS_OPEN = "vs_open"                      # оппонент открылся, ход героя
    VS_3BET = "vs_3bet"                      # герой открылся, оппонент 3-бет, ход героя
    VS_4BET = "vs_4bet"                      # герой 3-бет, оппонент 4-бет, ход героя
    OTHER = "other"                          # любая другая префлоп-линия (лимпы, несколько игроков, олл-ины)
    HERO_OPEN_VILLAIN_CALL = "hero_open_villain_call"
    VILLAIN_OPEN_HERO_CALL = "villain_open_hero_call"
    HERO_3BET_VILLAIN_CALL = "hero_3bet_villain_call"
    VILLAIN_3BET_HERO_CALL = "villain_3bet_hero_call"


PREFLOP_DECISIONS = {PreflopLine.UNOPENED, PreflopLine.VS_OPEN, PreflopLine.VS_3BET, PreflopLine.VS_4BET,
                     PreflopLine.OTHER}

VILLAIN_OPENED = {PreflopLine.VS_OPEN, PreflopLine.VS_4BET, PreflopLine.VILLAIN_OPEN_HERO_CALL,
                  PreflopLine.HERO_3BET_VILLAIN_CALL}
HERO_OPENED = {PreflopLine.VS_3BET, PreflopLine.HERO_OPEN_VILLAIN_CALL, PreflopLine.VILLAIN_3BET_HERO_CALL}

LINE_LABELS = {
    PreflopLine.UNOPENED: "До меня все сбросили",
    PreflopLine.VS_OPEN: "Оппонент открылся рейзом",
    PreflopLine.VS_3BET: "Я открылся, оппонент сделал 3-бет",
    PreflopLine.VS_4BET: "Я сделал 3-бет, оппонент 4-бет",
    PreflopLine.HERO_OPEN_VILLAIN_CALL: "Я открылся, оппонент заколлировал",
    PreflopLine.VILLAIN_OPEN_HERO_CALL: "Оппонент открылся, я заколлировал",
    PreflopLine.HERO_3BET_VILLAIN_CALL: "Я сделал 3-бет, оппонент заколлировал",
    PreflopLine.VILLAIN_3BET_HERO_CALL: "Оппонент сделал 3-бет, я заколлировал",
}


def parse_cards(text: str) -> list[str]:
    """'As Kh', 'AsKh', 'as,kh' -> ['As', 'Kh']. Бросает ValueError на мусоре."""
    s = text.replace(",", " ").replace("10", "T").strip()
    tokens = s.split() if " " in s else [s[i:i + 2] for i in range(0, len(s), 2)]
    out = []
    for t in tokens:
        if len(t) != 2 or t[0].upper() not in RANKS or t[1].lower() not in SUITS:
            raise ValueError(f"Не понимаю карту «{t}». Формат: As, Kh, Td, 7c")
        out.append(t[0].upper() + t[1].lower())
    return out


def to_eval7(cards: list[str]) -> list[eval7.Card]:
    return [eval7.Card(c) for c in cards]


def parse_cards_token(card: str) -> str:
    if not isinstance(card, str):
        raise ValueError("Ожидается обозначение карты")
    parsed = parse_cards(card)
    if len(parsed) != 1:
        raise ValueError("Укажите одну карту")
    return parsed[0]


class TablePlayer(BaseModel):
    model_config = {"allow_inf_nan": False}
    name: str
    pos: str
    stack: float = Field(ge=0)
    bet: float = Field(0, ge=0)
    bounty: float = Field(0,ge=0)
    ante_paid: float = Field(0, ge=0)  # common money, used only to break simultaneous bust ties
    prior: float = Field(0, ge=0)  # verified contributions before this street
    active: bool = True
    adjustment: Adjust | None = None


class Contest(BaseModel):
    other_stacks:list[float]=Field(default_factory=list)
    assumed_count:int=Field(0,ge=0,le=1998)
    assumed_stack:float=Field(0,ge=0)
    immediate_fraction:float=Field(.5,ge=0,le=1)
    bounty_model:Literal['progressive','fixed']='progressive'
    """Hero first, then primary opponent, other active players and folded seats."""

    model_config = {"allow_inf_nan": False}
    players: list[TablePlayer] = Field(min_length=2, max_length=9)
    tournament: bool = False
    payouts: list[float] = Field(default_factory=list)
    ante: float = Field(0, ge=0)

    @model_validator(mode="after")
    def check_table(self):
        if self.assumed_count and self.assumed_stack<=0:raise ValueError('Укажите положительный предполагаемый стек остальных игроков.')
        if any(not (0<x<1e10) for x in self.other_stacks) or len(self.other_stacks)+self.assumed_count+len(self.players)>2000:raise ValueError('Проверьте стеки и размер турнирного поля.')
        if not all(p.active for p in self.players[:2]) or self.players[0].stack <= 0:
            raise ValueError("Проверьте героя и главного соперника")
        if self.payouts and (
            not self.tournament
            or len(self.payouts) > len(self.players)+len(self.other_stacks)+self.assumed_count
            or min(self.payouts) < 0
            or self.payouts[0] <= 0
            or self.payouts != sorted(self.payouts, reverse=True)
        ):
            raise ValueError("Укажите призы по убыванию, не больше числа игроков")
        return self


class BettingContext(BaseModel):
    """Tracked street history, serialized with each decision; old states may omit it."""
    model_config = {"allow_inf_nan": False}
    high: float = Field(ge=0)
    increment: float = Field(gt=0)
    reopened: bool
    opponent: bool
    complete: bool


class GameState(BaseModel):
    model_config = {"allow_inf_nan": False}
    betting_context: BettingContext | None = None
    hero_cards: list[str]
    board: list[str] = Field(default_factory=list)
    hero_pos: str
    villain_pos: str | None = None
    preflop_line: PreflopLine
    pot: float = Field(gt=0, description="Банк сейчас, включая ставку оппонента")
    to_call: float = Field(default=0, ge=0, description="Сколько нужно доставить")
    stack: float = Field(default=100, gt=0, description="Эффективный стек, оставшийся у героя")
    hero_invested: float = Field(default=0, ge=0, description="Сколько герой уже вложил на этой улице")
    history: list[tuple[str, str, str]] = Field(
        default_factory=list,
        description="Постфлоп-действия по порядку: (улица flop/turn/river, hero/villain, check/bet/raise/call)")

    history_amounts: list[float] = Field(
        default_factory=list,
        description="Параллельно history: до какой суммы на улице была ставка или рейз (0 для чека и колла)")
    extra_villains: list[tuple[str, PreflopLine]] = Field(
        default_factory=list,
        description="Остальные оппоненты в банке (кроме основного): позиция и префлоп-линия относительно героя. "
                    "В history их действия помечены 'v2', 'v3', ...")
    hero_tight: float = Field(default=0, ge=0, le=1, description="Какой долей рук открываются с позиции героя, если "
                              "это ранняя позиция стола на 7–9 игроков (0 — поправка не нужна)")
    villain_tight: float = Field(default=0, ge=0, le=1, description="То же для оппонента, открывшегося из ранней позиции")
    in_position_override: bool | None = Field(
        default=None, description="Явно заданная позиция относительно оппонента (для столов больше шести игроков)")
    preflop_actions: str | None = Field(
        default=None, description="Префлоп-действия до героя в нотации PokerBench: 'UTG/2.0bb/BTN/call'")
    contest: Contest | None = None
    preflop_table: Contest | None = None  # verified ledger even if normal 6-max advice uses its chart
    preflop_seats: int | None = Field(None,ge=2,le=9)
    preflop_positions: tuple[str,...] = ()
    preflop_active: tuple[str,...] = ()
    preflop_ante: float | None = Field(None,ge=0,allow_inf_nan=False)
    preflop_opponent_total: float | None = Field(None,ge=0,allow_inf_nan=False)
    calculation: Calculation = Field(default_factory=Calculation)
    scenario_selected: bool = False
    initial_hero_stack: float | None = Field(None,gt=0,allow_inf_nan=False)
    flop_start_pot: float | None = Field(None,gt=0,allow_inf_nan=False)
    preflop_hero_paid: float | None = Field(None,ge=0,allow_inf_nan=False)
    infer_line: bool = False  # preflop line is a placeholder for screenshot/manual input
    requested_size: float | None = Field(None, gt=0, allow_inf_nan=False)
    response_bias: float = Field(default=0, ge=-1, le=1)
    villain_adj: Adjust | None = Field(default=None, description="Поправки на профиль оппонента")

    @field_validator("hero_cards", "board", mode="before")
    @classmethod
    def _parse(cls, v):
        return parse_cards(v) if isinstance(v, str) else [parse_cards_token(c) for c in v] if isinstance(v, (list, tuple)) else v

    @model_validator(mode="after")
    def _check(self):
        if len(self.hero_cards) != 2:
            raise ValueError("У героя должно быть ровно 2 карты")
        if len(self.board) not in (0, 3, 4, 5):
            raise ValueError("На борде должно быть 0, 3, 4 или 5 карт")
        allc = self.hero_cards + self.board
        parse_cards(" ".join(allc))
        if len(set(allc)) != len(allc):
            raise ValueError("Одна и та же карта указана дважды")
        if self.hero_pos not in POSITIONS:
            raise ValueError(f"Позиция героя должна быть одной из {POSITIONS}")
        if self.preflop_line == PreflopLine.OTHER:
            if self.preflop_actions is None:
                raise ValueError("Для нестандартной префлоп-линии нужна запись действий до героя")
        elif self.preflop_line != PreflopLine.UNOPENED:
            if self.villain_pos not in POSITIONS:
                raise ValueError("Укажите позицию оппонента")
            if self.villain_pos == self.hero_pos and self.in_position_override is None:
                raise ValueError("Герой и оппонент не могут сидеть на одной позиции")
        if self.preflop_line == PreflopLine.UNOPENED and self.hero_pos == "BB":
            raise ValueError("Если до BB все сбросили, раздача окончена — решать нечего")
        is_pre = self.preflop_line in PREFLOP_DECISIONS
        # A manually selected opening line fixes the two actors' preflop order.
        # Ledgers can represent limps, reopened action and multiple seats mapped
        # to a single chart position. A guessed opening line is not evidence.
        if (is_pre and self.preflop_line not in (PreflopLine.UNOPENED, PreflopLine.OTHER)
                and not (self.infer_line or self.contest or self.preflop_table)):
            hi, vi = POSITIONS.index(self.hero_pos), POSITIONS.index(self.villain_pos)
            if self.preflop_line in VILLAIN_OPENED and vi > hi:
                raise ValueError(f"Оппонент на {self.villain_pos} ходит после {self.hero_pos} и не мог открыться раньше героя")
            if self.preflop_line in HERO_OPENED and hi > vi:
                raise ValueError(f"Герой на {self.hero_pos} ходит после {self.villain_pos} и не мог открыться раньше оппонента")
        if any(amount < 0 for amount in self.history_amounts):
            raise ValueError("Вклады игроков не могут быть отрицательными")
        if is_pre and self.board:
            raise ValueError("Выбрана префлоп-ситуация, но указан борд")
        if not is_pre and not self.board:
            raise ValueError("Выбрана постфлоп-ситуация — укажите борд (минимум 3 карты)")
        ledger=self.contest or self.preflop_table
        short_blind=bool(is_pre and ledger and self.to_call<=1 and any(p.active and p.stack>0 for p in ledger.players[1:])
                         and any(p.pos=="BB" and p.bet<1 and p.stack==0 for p in ledger.players))
        if self.to_call >= self.pot and not short_blind:
            raise ValueError("Ставка оппонента уже входит в банк, поэтому колл не может быть больше банка")
        return self

    @property
    def street(self) -> str:
        return {0: "preflop", 3: "flop", 4: "turn", 5: "river"}[len(self.board)]

    @property
    def heads_up_table(self) -> bool:
        table = self.contest or self.preflop_table
        return len(table.players) == 2 if table else self.preflop_seats == 2

    @property
    def in_position(self) -> bool:
        if self.in_position_override is not None:
            return self.in_position_override
        if self.villain_pos is None:
            return True
        if self.heads_up_table and {self.hero_pos, self.villain_pos} == {"SB", "BB"}:
            return self.hero_pos == "SB"
        return POSTFLOP_ORDER.index(self.hero_pos) > POSTFLOP_ORDER.index(self.villain_pos)


def classify_preflop(actions: str, hero_pos: str) -> tuple[PreflopLine, str | None]:
    """Префлоп-линия героя по записи действий до него ('UTG/2.0bb/BTN/call') -> (линия, позиция оппонента)."""
    t = [x for x in actions.split("/") if x]
    acts = list(zip(t[::2], t[1::2]))
    is_raise = lambda a: a.endswith("bb") or a == "allin"
    raisers = [p for p, a in acts if is_raise(a)]
    n = len(raisers)
    last_i = max((i for i, (_p, a) in enumerate(acts) if is_raise(a)), default=-1)
    callers = [p for p, a in acts[last_i + 1:] if a == "call"]
    if n == 0:
        return (PreflopLine.UNOPENED, None) if not callers and hero_pos != "BB" else (PreflopLine.OTHER, None)
    if callers or any(a == "allin" for _p, a in acts) or n > 3:
        return PreflopLine.OTHER, None
    last, idx = raisers[-1], POSITIONS.index
    if n == 1 and last != hero_pos and idx(last) < idx(hero_pos):
        return PreflopLine.VS_OPEN, last
    if n == 2 and raisers[0] == hero_pos and idx(hero_pos) < idx(last):
        return PreflopLine.VS_3BET, last
    if n == 3 and raisers[1] == hero_pos and raisers[0] == last and idx(last) < idx(hero_pos):
        return PreflopLine.VS_4BET, last
    return PreflopLine.OTHER, None
