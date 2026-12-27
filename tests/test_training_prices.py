"""Guard the boundary between saved analysis, legal moves and displayed EV."""
from dataclasses import replace
from math import inf, nan

import pytest

from poker_coach.betting import from_state
from poker_coach.training_review import loss_groups, missing_reasons
from poker_coach.training_series import build_queue, rated_actions
from test_training_series import demo_rows


def test_repeated_prices_and_damaged_entries():
    r = demo_rows()[0]
    fold, call, _ = r.alternatives
    corrupted = (('fold', 0, .8, 0), ('allin', None, .5, 40), None, ('call',),
                 ('raise', 50, 0, inf), ('raise', 'bad', .5, 4))
    single = replace(r, alternatives=(fold, *corrupted))
    assert len(rated_actions(single)) == 1
    assert build_queue([single])[1] == 0
    ambiguous = replace(r, alternatives=(fold, call, ('call', call[1], .1, 100)))
    assert ambiguous.grade('call') is None
    assert build_queue([ambiguous])[1] == 0


@pytest.mark.parametrize('bad', [nan, inf, -1, True, '0.5'])
def test_invalid_loss_is_unrated_and_does_not_change_mean(bad):
    r = demo_rows()[0]
    damaged = replace(r, hand_id='bad', measured=bad, reason='')
    group, = loss_groups([damaged, replace(r, measured=.25)])
    assert (group.rated, group.loss, group.average) == (1, .25, .25)
    assert sum(missing_reasons([damaged]).values()) == 1


def test_allin_call_and_inexact_call_total():
    r = demo_rows()[0]
    b = from_state(r.state)
    short = r.state.model_copy(update={'stack': b.due / 2})
    capped = from_state(short)
    assert capped.due == capped.stack and not capped.can_raise
    spot = replace(r, state=short, alternatives=(
        ('fold', b.paid, .4, 0), ('allin', capped.maximum, .6, .75)))
    assert spot.grade('call') == 0 and spot.grade('fold') == .75
    with pytest.raises(ValueError):
        spot.grade('raise', capped.maximum)
    # A saved rounded call that passes the legal check must also be gradable.
    rounded = replace(spot, alternatives=(spot.alternatives[0],
                      ('call', capped.maximum + 4e-9, .6, .75)))
    assert rounded.grade('call') == 0
