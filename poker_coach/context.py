"""Локальная точка подключения будущей модели. По умолчанию текст никуда не уходит."""
from typing import Callable

from .profile import Adjust
from .state import GameState


def with_context(state: GameState, description: str,
                 interpret: Callable[[str, GameState], Adjust | None] | None = None) -> GameState:
    if not description.strip() or interpret is None:
        return state
    adjustment = interpret(description.strip(), state.model_copy(deep=True))
    if adjustment is None:
        return state
    return state.model_copy(update={"villain_adj": Adjust.model_validate(adjustment)})
