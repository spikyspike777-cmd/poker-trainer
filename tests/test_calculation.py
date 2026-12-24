from dataclasses import replace

import pytest

from poker_coach import coach, ranges
from poker_coach.calculation import PROFILES, Calculation, bet_sizes, texture
from poker_coach.solver import RiverCFR, RustCFR, Spot
from poker_coach.state import GameState, to_eval7


def cards(text):
    return to_eval7(text.split())


def combos(text):
    return [tuple(cards(hand)) for hand in text.split(",")]


def spot():
    hero = combos("Ks Kd,8c 8d,5h 4h")
    villain = combos("6s 6d,Ah Ad,Qh Qd")
    return Spot(hero[1], cards("Kh 7h 2c 9s 3d"), hero, villain, 12, 90, False)


rust = pytest.mark.skipif(not RustCFR.available(), reason="Rust solver v5 required")


def test_sizing_profiles():
    dry, wet = cards("As 7d 2h"), cards("Jh Th 9d")
    assert texture(dry) == "dry" and texture(wet) == "wet"
    p = PROFILES["standard"]
    assert bet_sizes(wet, 10, 40, p) != bet_sizes(dry, 10, 40, p)
    assert bet_sizes(dry, 10, 40, p) != bet_sizes(dry, 10, 100, p)
    assert len(bet_sizes(wet, 10, 100, p)) >= 3
    assert len(bet_sizes(wet + cards("2s"), 10, 100, p)) >= 3
    assert bet_sizes(dry, 10, 2, p)  # all-in is allowed
    assert all(f * 2 >= 1 for f in bet_sizes(dry, 2, 100, p))
    for board in (dry, wet, wet + cards("2s"), wet + cards("2s 3h")):
        sizes = [bet_sizes(board, 10, 100, prof) for prof in PROFILES.values()]
        assert all(set(previous) <= set(next_) for previous, next_ in zip(sizes, sizes[1:]))
        assert sizes[-1] == tuple(sorted(set(sizes[-1])))


@rust
def test_convergence_reports_budget_and_target():
    s = RustCFR().configured(Calculation(mode="fast"))
    assert s.iterations == PROFILES["fast"].iterations[2]
    a = s.solve(spot())
    assert 0 < a.iterations < s.iterations
    assert a.converged and 0 <= a.gap_bb <= a.target_bb
    s.iterations = 1
    b = s.solve(spot())
    assert b.iterations == 1 and not b.converged and b.gap_bb > b.target_bb


@rust
def test_size_injection_and_cache():
    s = RustCFR.for_mode("maximum")
    st = spot()
    raw = s.solve(st)
    custom = s.solve(replace(st, requested_size=7.56))
    assert any(a.kind == "bet" and a.amount == 7.56 for a in custom.actions)
    assert raw == s.solve(st) and raw != custom
    vs = s.solve(replace(st, facing_bet=4, requested_size=10.12))
    assert {round(a.amount, 2) for a in vs.actions if a.kind == "raise"} == {8.8, 10.12, 12.0, 16.0}
    assert sum(a.freq for a in vs.actions) == pytest.approx(1)


@pytest.mark.parametrize("backend", [RiverCFR, pytest.param(RustCFR, marks=rust)])
def test_rake_on_allin_and_ties_and_cache(backend):
    solver = backend()
    cfg = Calculation(rake_pct=5, cap_bb=1)
    st = replace(spot(), board=cards("Ac Kc Qc Jc Tc"), stack=10, facing_bet=10)

    def call(s, state):
        result = s.solve(state)
        return next(a.ev for a in result.actions if a.kind == "call")

    assert call(solver, st) == pytest.approx(6)
    assert call(solver.configured(cfg), st) == pytest.approx(5.5)
    assert call(solver.configured(Calculation(rake_pct=5)), st) == pytest.approx(5.2)
    assert call(solver, st) == pytest.approx(6)
    nuts = replace(spot(), hero=spot().hero_range[0], stack=10, facing_bet=10)
    assert call(solver.configured(cfg), nuts) == pytest.approx(21)


@rust
def test_rake_excludes_uncalled_bets_and_uses_actual_profile_payoff():
    s = RustCFR.for_mode("standard").configured(Calculation(rake_pct=5))
    st = replace(spot(), response_bias=1.0)
    result = s.solve(st)
    assert all(a.ev == pytest.approx(11.4) for a in result.actions if a.kind == "bet")
    assert result.gap_bb is not None and result.gap_bb >= 0
    # With a fee the profile payoff is less than the pot. Subtracting the
    # whole pot here would falsely report convergence on the first iteration.
    s.iterations = 1
    assert s.solve(spot()).gap_bb > 0
    # In a forced showdown both best responses give the current payoff.
    raw = RustCFR(bet_sizes=(), iterations=10)
    args = (st.board, st.hero_range, st.villain_range, [1] * 3, [1] * 3, 12, 90, 0)
    assert raw.inspect(*args)[-1] == pytest.approx(0)


def test_pot_odds_after_rake_and_unmatched_return():
    state = GameState(
        hero_cards="Ks Kd",
        board="Kh 7h 2c 9s 3d",
        pot=110,
        to_call=100,
        stack=5,
        hero_pos="BB",
        villain_pos="BTN",
        preflop_line="villain_open_hero_call",
        calculation=Calculation(rake_pct=10, cap_bb=1),
    )
    for quick in (False, True):
        result = coach.analyze(state, heuristic=quick)
        assert result.required == pytest.approx(5 / 19)
        assert "Рейк" in result.source


def test_unknown_history_marginalizes_without_leaking_hero_cards():
    state = GameState(
        hero_cards="As 7s",
        board="Kh 7h 2c 9s",
        pot=22,
        to_call=4,
        stack=80,
        hero_pos="BB",
        villain_pos="BTN",
        preflop_line="villain_open_hero_call",
        infer_line=True,
    )
    public = ranges.flop_ranges(state)
    assert public == ranges.flop_ranges(state.model_copy(update={"hero_cards": ["Kd", "Qd"]}))
    assert public == ranges.flop_ranges(state.model_copy(update={"pot": 18, "to_call": 0}))
    small = state.model_copy(update={"pot": 9})
    assert ranges.three_bet_share(state) > ranges.three_bet_share(small)
    assert public != ranges.flop_ranges(small)
    assert public != ranges.flop_ranges(state.model_copy(update={"infer_line": False}))
    assert all(w > 0 for w in public[1] + public[3])
    assert not any(set(c) & set(cards("Kh 7h 2c 9s")) for c in public[0] + public[2])

    preview = coach.analyze(state, heuristic=True)
    assert preview.villain.weights and "оценка" in preview.villain.label
    assert len(preview.villain.weights) == len(preview.villain.combos)
    assert all(not set(hand) & set(cards("As 7s")) for hand in preview.villain.combos)


@rust
def test_flop_allin_uses_exact_equity_and_matched_rake():
    st = replace(spot(), board=cards("Kh 7h 2c"), stack=10, facing_bet=10)
    s = RustCFR.for_mode("fast").configured(Calculation(mode="fast", rake_pct=5))
    result = s.solve(st)
    call = next(a for a in result.actions if a.kind == "call")
    assert call.ev == pytest.approx(result.equity * 32 * 0.95 - 10)


def test_settings_are_consistent_in_window_and_persist(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings, QTimer
    from PySide6.QtWidgets import QApplication, QDoubleSpinBox
    from poker_coach import ui, session_ui

    app = QApplication.instance() or QApplication([])
    prefs = QSettings(str(tmp_path / "test.ini"), QSettings.Format.IniFormat)
    live = session_ui.LiveSession
    monkeypatch.setattr(ui, "QSettings", lambda *args: prefs)
    monkeypatch.setattr(session_ui, "LiveSession", lambda: live(":memory:"))
    window = ui.MainWindow()
    window.solve_mode.setCurrentIndex(2)

    def edit():
        dlg = app.activeModalWidget()
        rate, cap = dlg.findChildren(QDoubleSpinBox)
        rate.setValue(5)
        cap.setValue(2.5)
        dlg.accept()

    QTimer.singleShot(0, edit)
    window.edit_rake()
    expected = Calculation(mode="accurate", rake_pct=5, cap_bb=2.5)
    window.trainer.picker.set_cards(["As", "Ks"], ["7d", "8h", "2c"])
    assert window.trainer.state().calculation == expected
    assert (
        window.live_session.calculation
        == window.game_tab.game.calculation
        == window.session.calculation
        == expected
    )
    assert window.trainer.state().infer_line
    window.close()
    second = ui.MainWindow()
    assert second.calculation == expected
    second.close()


def test_practice_actions_follow_board_and_mode():
    from poker_coach.engine import Game, H
    import random

    game = Game(2, rng=random.Random(12))
    game.pending = [H]
    game.street, game.board = "flop", ["As", "7d", "2h"]
    game.prev, game.cur = 10, 0
    for p in game.players:
        p.inv, p.stack, p.folded = 0, 90, False
    game.calculation = Calculation(mode="maximum")
    assert [o.to for o in game.options() if o.kind == "raise"] == [2.5, 3.3, 5, 7.5, 10, 12.5, 90]
    game.calculation = Calculation(mode="fast")
    assert [o.to for o in game.options() if o.kind == "raise"] == [2.5, 5, 90]
    game.board = ["Jh", "Th", "9d"]
    assert [o.to for o in game.options() if o.kind == "raise"] == [7.5, 10, 90]
    game.calculation = Calculation(mode="maximum")
    game.cur = game.players[1].inv = 4
    assert [o.to for o in game.options() if o.kind == "raise"] == [8.8, 12, 16, 90]


@pytest.mark.parametrize("backend", [RiverCFR, pytest.param(RustCFR, marks=rust)])
def test_requested_amount_must_be_legal_or_a_short_shove(backend):
    solver = backend().configured(Calculation(mode="fast"))
    with pytest.raises(ValueError):
        solver.solve(replace(spot(), requested_size=0.25))
    with pytest.raises(ValueError):
        solver.solve(replace(spot(), facing_bet=4, requested_size=7))
    res = solver.solve(replace(spot(), stack=7, facing_bet=4, requested_size=7))
    assert any(a.kind == "allin" and a.amount == 7 for a in res.actions)
