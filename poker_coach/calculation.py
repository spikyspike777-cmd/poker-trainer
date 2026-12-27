"""Calculation settings and public-board betting abstractions shared by the solvers."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Mode = Literal["fast", "standard", "accurate", "maximum"]


@dataclass(frozen=True)
class Profile:
    title: str
    iterations: tuple[int, int, int]  # flop, turn, river ceilings
    draws: int  # nominal square budget, before distributing runouts over all 49 turns
    tolerance: float  # half NashConv / pot
    breadth: tuple[int, int, int]
    raises: tuple[float, ...]


PROFILES = {
    "fast": Profile("Быстрый", (12, 24, 80), 4, 0.025, (2, 2, 2), (3.0,)),
    "standard": Profile("Стандартный", (64, 60, 200), 10, 0.01, (3, 3, 4), (3.0,)),
    "accurate": Profile("Точный", (80, 80, 300), 12, 0.005, (4, 4, 5), (2.2, 3.0)),
    "maximum": Profile("Максимальный", (120, 160, 600), 15, 0.002, (6, 5, 6), (2.2, 3.0, 4.0)),
}


class Calculation(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    mode: Mode = "standard"
    extended: bool = False
    algorithm: Literal["auto", "plus", "dcfr"] = "auto"
    adaptive: bool = False
    progressive: bool = False
    flop_texture: bool = False  # opt-in: experimental sampling plus independent replication
    gpu: bool = False
    warm_start: bool = False
    refine: bool = False
    range_sensitivity: bool = False
    range_tilt: float = Field(0.0, ge=-1, le=1)
    multiway_cfr: bool = False
    multiway_refine: bool = False
    turn_net: bool = False
    strategy_memory_mib:int=Field(512,ge=1,le=4096)
    disk_cache: bool = False
    sensitivity: bool = False
    rake_pct: float = Field(0, ge=0, lt=100)
    cap_bb: float | None = Field(None, gt=0)

    @property
    def profile(self):
        return PROFILES[self.mode]

    def fee(self, pot: float) -> float:
        return min(pot * self.rake_pct / 100, self.cap_bb or pot)

    @property
    def rake_label(self):
        if not self.rake_pct:
            return "Без рейка"
        cap = f"до {self.cap_bb:g} BB" if self.cap_bb else "без лимита"
        return f"Рейк {self.rake_pct:g}% · {cap}"


def texture(board):
    """Classify public texture without conditioning either range on private cards."""
    ranks = {c.rank for c in board}
    paired = len(ranks) < len(board)
    if 12 in ranks:
        ranks.add(-1)  # low ace
    connected = max(sum(i in ranks for i in range(low, low + 5)) for low in range(-1, 9)) >= 3
    suits = max(sum(c.suit == suit for c in board) for suit in range(4))
    if suits >= 3 or (connected and suits >= 2):
        return "wet"
    if paired or (not connected and suits == 1):
        return "dry"
    return "mixed"


def bet_sizes(board, pot, stack, profile):
    """Rank sizes first, then collapse redundant overbets at low SPR."""
    street = len(board) - 3
    spr = stack / pot
    kind = texture(board)
    small = 0.25 if street == 0 else 0.33
    big = (1.25, 1.5, 2.0 if profile.breadth[2] == 6 else 1.25)[street]
    if kind == "dry":
        order = [small, 0.5, 0.75, 0.33, 1.0, big, 1.5]
    elif kind == "wet":
        order = [0.75, 1.0, 0.5, big, 0.33, small, 1.5]
    else:
        order = [0.33, 0.75, 0.5, 1.0, big, small, 1.5]
    if spr <= 1.5:
        order = [small if kind == "dry" else 0.5, 0.33, 0.75, 1.0]
    elif spr >= 6 and street == 0:
        order.insert(2, big)
    elif spr >= 4 and street > 0:
        order.insert(2 if kind == "wet" else 3, big)
    # Retain only distinct bets; short-stack shoves are added by the tree.
    choices = list(dict.fromkeys(f for f in order if 1 <= pot * f < stack and f <= big))
    if street == 2 and big == 2.0 and spr > 1.25 and 1.25 * pot >= 1:
        choices = list(dict.fromkeys([*choices[:4], 1.25, *choices[4:]]))
    return tuple(sorted(choices[: profile.breadth[street]])) or (min(stack, 1.0) / pot,)
