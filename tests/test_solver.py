from poker_coach import charts
from poker_coach.coach import analyze
import pytest

from poker_coach.solver import RiverCFR, RustCFR, Spot
from poker_coach.state import GameState, to_eval7

BOARD = to_eval7(["Kh", "7h", "2c", "9s", "3d"])


def _ranges():
    live = lambda r: [c for c in charts.combos(r) if not set(c) & set(BOARD)]
    return live(charts.vs_open_ranges("BB", "BTN")[1]), live(charts.RFI["BTN"])


def _solve(hand, facing=0.0, ip=False):
    hr, vr = _ranges()
    res = RiverCFR(iterations=200).solve(Spot(tuple(to_eval7(hand)), BOARD, hr, vr, 12, 90, ip, facing))
    return res, {a.kind: a for a in res.actions}


def test_frequencies_sum_to_one():
    res, _ = _solve(["Kd", "Qd"])
    assert abs(sum(a.freq for a in res.actions) - 1) < 1e-4
    assert 0 <= res.equity <= 1


def test_set_never_folds_and_air_never_calls():
    _, strong = _solve(["2d", "2s"], facing=8)
    assert strong["fold"].freq < 0.01
    assert strong["raise"].ev > 8
    _, air = _solve(["6d", "5d"], facing=8)
    assert air["call"].freq < 0.05 and air["call"].ev < 0


def test_fold_ev_is_zero_and_bluffcatcher_is_close():
    _, mid = _solve(["As", "7s"], facing=8)
    assert abs(mid["fold"].ev) < 1e-6
    assert abs(mid["call"].ev) < 1.5          # блеф-кэтчер в равновесии почти безразличен


def test_coach_uses_solver_on_river_and_turn():
    kw = dict(hero_cards="As 7s", hero_pos="BB", villain_pos="BTN", preflop_line="villain_open_hero_call", stack=90)
    river = analyze(GameState(board="Kh 7h 2c 9s 3d", pot=20, to_call=8, **kw))
    assert river.mix and "солвер" in river.source
    assert abs(sum(m[2] for m in river.mix) - 1) < 1e-4
    turn = analyze(GameState(board="Kh 7h 2c 9s", pot=20, to_call=8, **kw))
    if RustCFR.available():
        assert turn.mix and "Rust" in turn.source and abs(sum(m[2] for m in turn.mix) - 1) < 1e-4
    else:
        assert not turn.mix and "эвристика" in turn.source


@pytest.mark.skipif(not RustCFR.available(), reason="расширение solver_rs не собрано")
def test_rust_matches_python_on_river():
    hr, vr = _ranges()
    for hand, facing in ((["Kd", "Qd"], 0.0), (["As", "7s"], 8.0), (["6d", "5d"], 8.0)):
        spot = Spot(tuple(to_eval7(hand)), BOARD, hr, vr, 12, 90, False, facing)
        py, rs = RiverCFR(iterations=200).solve(spot), RustCFR(iterations=200).solve(spot)
        assert rs.equity == pytest.approx(py.equity, abs=1e-6)
        for a, b in zip(py.actions, rs.actions):
            assert (a.kind, round(a.amount, 1)) == (b.kind, round(b.amount, 1))
            assert b.freq == pytest.approx(a.freq, abs=0.01) and b.ev == pytest.approx(a.ev, abs=0.01)


@pytest.mark.skipif(not RustCFR.available(), reason="расширение solver_rs не собрано")
def test_rust_turn_is_sane():
    board = BOARD[:4]
    live = lambda r: [c for c in charts.combos(r) if not set(c) & set(board)]
    hr, vr = live(charts.vs_open_ranges("BB", "BTN")[1]), live(charts.RFI["BTN"])
    solve = lambda hand: {a.kind: a for a in RustCFR(turn_iterations=60).solve(
        Spot(tuple(to_eval7(hand)), board, hr, vr, 8, 92, False, 6.0)).actions}
    assert solve(["7d", "7s"])["fold"].freq < 0.01            # сет не сбрасывает
    air = solve(["6d", "5d"])
    assert air["call"].freq < 0.05 and abs(air["fold"].ev) < 1e-9


@pytest.mark.skipif(not RustCFR.available(), reason="расширение solver_rs не собрано")
def test_flop_solver_and_solved_ranges():
    from poker_coach import coach, ranges
    kw = dict(hero_cards="As 7s", hero_pos="BB", villain_pos="BTN", preflop_line="villain_open_hero_call")
    flop = analyze(GameState(board="Kh 7h 2c", pot=8.5, to_call=3, stack=94.5, **kw))
    assert flop.mix and "Rust" in flop.source
    river = GameState(board="Kh 7h 2c 9s 3d", pot=29.5, to_call=9, stack=82.5, **kw,
                      history=[("flop", "hero", "check"), ("flop", "villain", "bet"), ("flop", "hero", "call"),
                               ("turn", "hero", "check"), ("turn", "villain", "bet"), ("turn", "hero", "call"),
                               ("river", "hero", "check"), ("river", "villain", "bet")],
                      history_amounts=[0, 3, 0, 0, 6, 0, 0, 9])
    got = ranges.solved_ranges(river, coach.SOLVER)
    assert got is not None
    h, hw, v, vw = got
    assert len(h) == len(hw) and len(v) == len(vw) and max(vw) == pytest.approx(1.0) and min(vw) > 0
    board = set(to_eval7(river.board))
    assert all(not (set(c) & board) for c in h + v)
    a = analyze(river)
    assert "из решения солвером прошлых улиц" in a.source
    # без сумм ставок цепочку построить нельзя — остаются правила
    assert ranges.solved_ranges(river.model_copy(update={"history_amounts": []}), coach.SOLVER) is None


def _tiny_spot():
    def combos(text):
        return [tuple(to_eval7([c[:2], c[2:]])) for c in text.split()]
    hr = combos("KsKd 8c8d 5h4h")
    vr = combos("6s6d AhAd QhQd")
    return Spot(hr[1], BOARD, hr, vr, 12, 90, False)


@pytest.mark.parametrize("backend", [RiverCFR, RustCFR])
def test_weighted_river_and_ordered_cache(backend):
    if backend is RustCFR and not RustCFR.available():
        pytest.skip("нужно расширение solver_rs")
    solver = backend(iterations=100)
    spot = _tiny_spot()
    spot.villain_weights = [9, 1, 1]
    assert solver.solve(spot).equity == pytest.approx(9/11)
    spot.villain_range.reverse()
    assert solver.solve(spot).equity == pytest.approx(1/11)
    spot.villain_weights = None
    assert solver.solve(spot).equity == pytest.approx(1/3)


@pytest.mark.skipif(not RustCFR.available(), reason="нужно расширение solver_rs")
def test_observed_raise_not_rounded_to_three_times_bet():
    spot = _tiny_spot()
    spot.path = [(3, 4), (3, 10)]
    solver = RustCFR(iterations=80)
    actions = solver.solve(spot).actions
    assert next(a.amount for a in actions if a.kind == "call") == 10
    spot.path = [(3, 4), (3, 6)]
    with pytest.raises(ValueError):
        solver.solve(spot)


@pytest.mark.skipif(not RustCFR.available(), reason="нужно расширение solver_rs")
def test_flop_equity_uses_every_runout_and_weight():
    from poker_coach.calc import equity_vs_range
    spot = _tiny_spot()
    spot.board = BOARD[:3]
    spot.villain_weights = [3, 1, 2]
    solver = RustCFR(flop_iterations=10, flop_cards=4)
    result = solver.solve(spot)
    exact = [equity_vs_range(list(spot.hero), [hand], spot.board) for hand in spot.villain_range]
    assert result.equity == pytest.approx((3*exact[0]+exact[1]+2*exact[2])/6)
    spot.facing_bet = spot.stack
    result = solver.solve(spot)
    call = next(a for a in result.actions if a.kind == "call")
    assert call.ev == pytest.approx(result.equity * (spot.pot + 2*spot.stack) - spot.stack)
    assert call.freq == float(call.ev > 0)


def test_short_stack_cannot_raise_or_win_uncalled_chips():
    state = GameState(hero_cards="Ks Kd", board="Kh 7h 2c 9s 3d", pot=110, to_call=100,
                      stack=5, hero_pos="BB", villain_pos="BTN", preflop_line="villain_open_hero_call")
    for heuristic in (True, False):
        result = analyze(state, heuristic=heuristic)
        assert result.required == pytest.approx(5/20)
        assert result.action == "call" and result.amount == 5
    assert state.pot == 110


def test_public_ranges_do_not_disclose_hero_cards():
    from poker_coach import ranges
    state = GameState(hero_cards="As 7s", hero_pos="BB", villain_pos="BTN",
                      preflop_line="villain_open_hero_call", board="Kh 7h 2c", pot=8, stack=90)
    public = ranges.flop_ranges(state)
    assert public == ranges.flop_ranges(state.model_copy(update={"hero_cards": ["Kd", "Qd"]}))
    assert any(set(c) & set(to_eval7(state.hero_cards)) for c in public[2])


def test_flop_sampling_is_order_invariant_and_can_enumerate():
    solver = RustCFR.accurate()
    board = BOARD[:3]
    shows, cards, *_ = solver._layout(board)
    assert len(shows) == 144
    assert cards == solver._layout(board[::-1])[1]
    assert all(len(set(row)) == 12 for row in cards)
    solver.flop_cards = 49
    shows = solver._layout(board)[0]
    assert len(set(map(tuple, shows))) == 49 * 48


@pytest.mark.skipif(not RustCFR.available(), reason="расширение solver_rs не собрано")
def test_blocked_sample_preserves_half_pot():
    import eval7
    solver = RustCFR(flop_cards=1, flop_sizes=(), flop_turn_sizes=(), flop_river_sizes=(), flop_iterations=1)
    board = BOARD[:3]
    turn = solver._layout(board)[0][0][3]
    other = [c for c in eval7.Deck().cards if c not in board and c != turn]
    _, _, ev, expl = solver.inspect(board, [(turn, other[0])], [tuple(other[1:3])], [1], [1], 10, 90, 0)
    assert ev[0][0] == pytest.approx(5)
    assert expl == pytest.approx(0)


@pytest.mark.skipif(not RustCFR.available(), reason="расширение solver_rs не собрано")
def test_accurate_river_allows_overbet_and_reraise():
    s = RustCFR.accurate()
    spot = _tiny_spot()
    args = (BOARD, spot.hero_range, spot.villain_range, [1]*3, [1]*3, 12, 90, 0)
    assert ("bet", 15) in s.inspect(*args)[0]
    assert ("raise", 36) in s.inspect(*args, path=[(3, 4), (3, 12)])[0]


@pytest.mark.parametrize("backend", [RiverCFR, RustCFR])
def test_solver_blocks_only_at_private_hand(backend):
    if backend is RustCFR and not RustCFR.available():
        pytest.skip("расширение solver_rs не собрано")
    spot = _tiny_spot()
    spot.villain_range = [spot.hero, spot.villain_range[0]]
    solver = backend(iterations=10)
    result = solver.solve(spot)
    assert result.villain_weights[0] == 0 < result.villain_weights[1]
    spot.villain_range = [spot.hero, (spot.hero[0], spot.villain_range[1][0])]
    with pytest.raises(ValueError, match="блокеров"):
        solver.solve(spot)


def test_unfinished_street_does_not_condition_ranges():
    from poker_coach import ranges

    class NoSearch:
        def reach_after(self, *args, **kwargs):
            pytest.fail("Incomplete history reached the solver")

    state = GameState(hero_cards="As 7s", hero_pos="BB", villain_pos="BTN",
                      preflop_line="villain_open_hero_call", board="Kh 7h 2c 9s", pot=8, stack=90,
                      history=[("flop", "hero", "check")], history_amounts=[0])
    assert ranges.solved_ranges(state, NoSearch()) is None


def test_profile_preserves_relative_weights(monkeypatch):
    from poker_coach import ranges
    from poker_coach.profile import Adjust

    state = GameState(hero_cards="As 7s", hero_pos="BB", villain_pos="BTN",
                      preflop_line="villain_open_hero_call", board="Kh 7h 2c", pot=8, stack=90,
                      villain_adj=Adjust(range_scale=1.5))
    hands = _tiny_spot().villain_range
    monkeypatch.setattr(ranges, "start_weighted", lambda *args: (hands, [1, .6, .2], "fixture"))
    expanded, weights, _ = ranges.villain_start_weighted(state)
    assert expanded[:3] == hands
    assert weights == pytest.approx([1, .6, .2, .2])
