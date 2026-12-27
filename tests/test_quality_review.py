"""Cross-check the same price and legal actions in each entry point."""

from copy import deepcopy

import pytest
from PySide6.QtWidgets import QApplication

from poker_coach import coach, ui, vision
from poker_coach.calculation import Calculation
from poker_coach.state import Contest, GameState, TablePlayer
from poker_coach.table_reader import Seat


@pytest.fixture
def form():
    app = QApplication.instance() or QApplication([])
    tab = ui.TrainerTab()
    yield tab
    tab.close()
    app.processEvents()


def river(**changes):
    args = dict(
        hero_cards="2c 3c",
        board="As Ks Qs Js Ts",
        hero_pos="BB",
        villain_pos="BTN",
        pot=20,
        stack=4,
        hero_invested=4,
        to_call=4,
        preflop_line="villain_open_hero_call",
        history=[("river", "hero", "bet"), ("river", "villain", "raise")],
        history_amounts=[4, 8],
        calculation=Calculation(mode="fast"),
    )
    return GameState(**(args | changes))


@pytest.mark.parametrize(
    "line,hero,opponent",
    [
        ("vs_open", "UTG", "BB"),
        ("vs_3bet", "BB", "CO"),
        ("vs_4bet", "CO", "BTN"),
    ],
)
def test_preflop_rejects_reversed_order(line, hero, opponent):
    with pytest.raises(ValueError, match="ходи"):
        GameState(
            hero_cards="As Qc",
            hero_pos=hero,
            villain_pos=opponent,
            pot=10,
            to_call=2,
            preflop_line=line,
        )


@pytest.mark.parametrize(
    "key", ["pot", "stack", "to_call", "hero_invested", "history_amounts"]
)
def test_non_finite_inputs_do_not_reach_solver(key):
    with pytest.raises(ValueError):
        river(**{key: [4, float("inf")] if key == "history_amounts" else float("inf")})


@pytest.mark.parametrize("street", ["preflop", "river"])
def test_unmatched_overbet_is_not_part_of_the_price(street):
    t = Contest(
        tournament=True,
        players=[
            TablePlayer(pos="BB", name="Hero", stack=10, bet=0),
            TablePlayer(pos="BTN", name="Villain", stack=0, bet=100),
        ],
    )
    base = dict(
        hero_invested=0, stack=10, to_call=10, pot=110, history=[], history_amounts=[]
    )
    if street == "preflop":
        s = river(**base, board=[], preflop_line="vs_open", preflop_table=t)
    else:
        s = river(**base, contest=t)
    a = coach.analyze(s, heuristic=True)
    assert a.required == pytest.approx(10 / 30)
    assert "33.3%" in a.observed_explanation[0]
    assert not any(k in ("bet", "raise", "allin") for k, *_ in a.all_actions)


def test_two_seat_screenshot_uses_both_contributions_and_opponent_allin(form):
    form.blind.setValue(20)
    s = river()
    r = vision.Reading(
        unit="chips",
        blind=20,
        hero=s.hero_cards,
        board=s.board,
        pot=400,
        stack=1900,
        to_call=80,
        hero_pos="BB",
        villain_pos="BTN",
        seats=[
            Seat(40, 100, stack=1900, bet=80, active=True, hero=True, position="BB"),
            Seat(40, 5, stack=0, bet=160, active=True, position="BTN"),
        ],
    )
    before = deepcopy(r)
    form.apply_reading(r, r.pot)
    st = form.state()
    assert (st.stack, st.to_call, st.hero_invested, st.pot) == (4, 4, 4, 20)
    assert st.hero_pos == "BB" and st.villain_pos == "BTN"
    a = coach.analyze(st, fast=True)
    assert {k for k, *_ in a.all_actions} == {"call", "fold"}
    assert a.best_ev_action["ev"] == pytest.approx(8, abs=1e-4)
    from poker_coach.solver.sensitivity import variants

    assert all(not label.startswith(("Стек", "Колл")) for label, _ in variants(st))
    form.blind.setValue(40)
    st = form.state()
    assert (st.stack, st.to_call, st.hero_invested, st.pot) == (2, 2, 2, 10)
    assert r == before


def test_imported_tournament_history_survives_opening_in_trainer(form):
    t = Contest(
        tournament=True,
        payouts=[80, 20],
        players=[
            TablePlayer(pos="BB", name="H", stack=4, bet=4, prior=4),
            TablePlayer(pos="BTN", name="V", stack=0, bet=8, prior=4),
        ],
    )
    s = river(contest=t)
    form.set_state(s)
    restored = form.state()
    assert restored.contest == s.contest
    assert (
        restored.history == s.history and restored.history_amounts == s.history_amounts
    )
    form.clear()
    assert form.contest is None


def test_overlay_displays_call_cost_and_clears_previous_result(form):
    overlay = ui.Overlay()
    a = coach.analyze(river(), fast=True)
    overlay.show_advice(a.headline, a)
    rows = overlay.alternatives.text().splitlines()
    assert rows[0].startswith("Колл 4 BB · EV +8.000")
    assert rows[1].startswith("Фолд · EV ")
    legacy = coach.Analysis("call", all_actions=a.all_actions)
    overlay.show_advice("Архив", legacy)
    assert overlay.alternatives.text().startswith("Колл · EV +8.000")
    overlay.show_text("Изменены данные")
    assert "Колл" not in overlay.alternatives.text()
    overlay.close()


def test_nonstandard_preflop_line_can_be_presented(form):
    s = GameState(
        hero_cards="As Qc",
        hero_pos="BB",
        villain_pos="SB",
        pot=23,
        to_call=13,
        hero_invested=5,
        preflop_actions="SB/call/BB/5.0bb/SB/18.0bb",
        preflop_line="other",
    )
    a = coach.analyze(s, heuristic=True)
    form._receive(form.revision, s, None, a, False)
    assert form.analysis is a


def test_sensitivity_rebuilds_price_but_respects_observed_action():
    from poker_coach import betting
    from poker_coach.solver.sensitivity import variants

    ctx = dict(high=4, increment=4, reopened=True, opponent=True, complete=True)
    s = river(
        history=[], history_amounts=[], stack=30, hero_invested=0, betting_context=ctx
    )
    changed = [q for label, q in variants(s) if label.startswith("Колл")]
    assert len(changed) == 2
    for q in changed:
        b = betting.from_state(q)
        assert b.due == q.to_call and q.pot - b.due == pytest.approx(16)
        assert b.minimum == pytest.approx(2 * b.due)
    for known in (
        river(),
        river(
            history=[], history_amounts=[], betting_context=ctx | {"opponent": False}
        ),
    ):
        assert all(not label.startswith("Колл") for label, _ in variants(known))


def test_cancel_after_native_computation_preserves_both_caches(monkeypatch):
    from poker_coach import requests
    from poker_coach.solver.rust_cfr import RustCFR, solver_rs
    from poker_coach.state import to_eval7

    if not hasattr(solver_rs, "Snapshot"):
        pytest.skip("requires native snapshot support")
    token = requests.Request()
    solve = solver_rs.solve

    def cancel(*args, **kwargs):
        result = solve(*args, **kwargs)
        token.cancel()
        return result

    monkeypatch.setattr(solver_rs, "solve", cancel)
    solver = RustCFR.for_mode("fast")
    ranges = [[tuple(to_eval7(cards.split()))] for cards in ("As Qc", "Jd Jh")]
    with token.bind(), pytest.raises(requests.Cancelled):
        solver._run(
            to_eval7("Ks 7d 8h Ts".split()),
            ranges,
            [[1.0], [1.0]],
            10.0,
            50.0,
            0.0,
            True,
            0,
            0,
            [],
        )
    assert not solver._policies and not solver._cache


def test_prefetch_inherits_request():
    from threading import Event
    from poker_coach import requests
    from poker_coach.solver.rust_cfr import _prefetch

    token = requests.Request()
    done = Event()
    observed = []

    def task():
        observed.append(requests.current())
        done.set()

    with token.bind():
        _prefetch(task)
    assert done.wait(timeout=5) and observed == [token]


@pytest.mark.parametrize("size", [7, 8, 9])
def test_multiway_preserves_actual_early_positions(size):
    import random
    from poker_coach.engine import Game

    g = Game(n_players=size, rng=random.Random(222))
    g._deal()
    while g.pending:
        actor = g.pending[0]
        due = max(p.inv for p in g.players) - g.players[actor].inv
        g._apply(actor, "call" if due else "check", 0)
    g._end_round()
    state = g.state(g.pending[0])
    seats = [p.pos for p in state.contest.players]
    assert set(seats) == {p.label for p in g.players} and len(set(seats)) == size


def test_sb_acts_last_only_on_a_two_seat_table():
    seats = [
        TablePlayer(name="H", pos="SB", stack=40),
        TablePlayer(name="V", pos="BB", stack=40),
    ]
    hu = river(hero_pos="SB", villain_pos="BB", contest=Contest(players=seats))
    assert hu.in_position
    folded = TablePlayer(name="X", pos="BTN", stack=25, active=False)
    assert not river(
        hero_pos="SB", villain_pos="BB", contest=Contest(players=seats + [folded])
    ).in_position


def test_snapshot_preflop_short_shove_keeps_actual_bet(form):
    from poker_coach import betting

    r = vision.Reading(
        unit="BB",
        hero=["As", "Ac"],
        pot=11,
        stack=95,
        to_call=9,
        hero_pos="BB",
        villain_pos="BTN",
        seats=[
            Seat(20, 80, stack=95, bet=1, active=True, hero=True, position="BB"),
            Seat(20, 10, stack=0, bet=10, active=True, position="BTN"),
        ],
    )
    form.apply_reading(r, r.pot)
    s = form.state()
    assert s.preflop_table and not betting.from_state(s).can_raise
    assert not form.answer_btns["aggressive"].isEnabled()
    a = coach.analyze(s)
    assert a.required == pytest.approx(9 / 20)
    assert {row["kind"] for row in a.action_values} == {"fold", "call"}


def test_retry_screenshot_confirmation_counts_bets_once(form, monkeypatch):
    from PySide6.QtGui import QImage

    r = vision.Reading(
        unit="BB",
        hero=["As", "Ac"],
        board=["Js", "2c", "4d"],
        pot=10,
        pot_includes_bets=False,
        stack=95,
        to_call=3,
        blind=1,
        hero_pos="BB",
        villain_pos="BTN",
        seats=[
            Seat(20, 80, stack=95, bet=0, active=True, hero=True, position="BB"),
            Seat(20, 10, stack=35, bet=3, active=True, position="BTN"),
        ],
    )
    notices = []
    monkeypatch.setattr(
        ui.QMessageBox, "warning", lambda *args: notices.append(args[-1])
    )
    dialog = ui.ScreenshotDialog(QImage(100, 100, QImage.Format.Format_RGB32), r, form)
    dialog.vil_pos.setCurrentText("BB")
    dialog.confirm()
    assert notices == ["Выберите разные позиции."]
    dialog.vil_pos.setCurrentText("BTN")
    dialog.confirm()
    assert dialog.result() == ui.QDialog.DialogCode.Accepted
    assert dialog.pot.value() == r.pot == 13
    assert r.pot_includes_bets and dialog.pot_mode.currentData()


def test_review_import_is_cancellable_and_recalculates_without_reopening(
    form, monkeypatch
):
    from pathlib import Path
    from threading import Event
    from poker_coach import hh

    text = (
        (Path(__file__).parent / "data/royal_split.hh")
        .read_text(encoding="utf-8")
        .split("*** FLOP")[0]
    )
    tab = ui.SessionTab()
    rates = []

    def solve(s):
        rates.append(s.calculation.rake_pct)
        return coach.Analysis(
            "call",
            all_actions=[("call", 4, 1, -s.calculation.rake_pct), ("fold", 1, 0, 0)],
        )

    def finish():
        assert tab.worker.wait(5000)
        QApplication.processEvents()
        assert tab.worker is None

    monkeypatch.setattr(hh, "analyze", solve)
    tab.load_text(text)
    finish()
    assert tab.list.count() and len(tab.hands) == 1
    original = tab.archive
    started, resume = Event(), Event()

    def slow(s):
        started.set()
        assert resume.wait(5)
        return solve(s)

    monkeypatch.setattr(hh, "analyze", slow)
    tab.set_calculation(Calculation(rake_pct=3))
    assert not tab.recalculate.isHidden()
    tab.recalculate.click()
    try:
        assert started.wait(5)
        assert not tab.cancel_button.isHidden()
        tab.set_calculation(Calculation(rake_pct=5))
    finally:
        resume.set()
    finish()
    assert tab.archive is original
    assert tab.hands[0].decisions[0].ev_loss == 0
    assert "отменён" in tab.import_status.text()
    tab.recalculate.click()
    finish()
    assert tab.recalculate.isHidden()
    assert rates == [0, 3, 5] and tab.hands[0].decisions[0].ev_loss == 5
    assert len(tab.archive.texts) == 1 and not tab.archive.duplicates
    tab.close()


def test_recover_one_missing_bet_before_solving_in_fast_mode(monkeypatch):
    from poker_coach import hh
    from poker_coach.solver.scenarios import recover_single_bet
    from tools.history_audit import masks

    hand = hh.parse_hand(
        hh.split_hands(ui.SessionTab.SAMPLE.read_text(encoding="utf-8"))[0],
        calculation=Calculation(mode="fast"),
        state_only=True,
    )
    full = hand.decisions[-1].state
    partial = dict(masks(full))["одна ставка"]
    original = partial.model_dump()
    calls = []

    def spy(state, analysis, *_):
        calls.append(state)

    monkeypatch.setattr(coach, "_solve", spy)
    report = coach.analyze(partial)
    assert len(calls) == 1
    assert calls[0].history == full.history
    assert calls[0].history_amounts == full.history_amounts
    assert partial.model_dump() == original
    assert [row[:3] for row in report.history_scenarios["facts"]] == partial.history
    assert "3 BB" in report.history_scenarios["status"]
    assert "Предположение" in report.reasons[0]
    assert recover_single_bet(full) is None
    assert recover_single_bet(dict(masks(full))["всё до решения"]) is None
    for changes in (
        dict(flop_start_pot=None),
        dict(infer_line=True),
        dict(history_amounts=[]),
        dict(pot=12),
    ):
        assert recover_single_bet(partial.model_copy(update=changes)) is None


def test_recovery_rejects_multiple_compatible_betting_lines():
    from poker_coach.solver.scenarios import recover_single_bet, reconstruct

    # Hero calls in position. Both bet/call and check/bet/raise/call can
    # explain the same five-chip investment on a six-chip starting pot.
    s = river(
        board="Qs 9d 3d 8s",
        hero_pos="BTN",
        villain_pos="BB",
        preflop_line="hero_open_villain_call",
        history=[("flop", "hero", "call")],
        history_amounts=[0.0],
        flop_start_pot=6,
        hero_invested=0,
        to_call=0,
        stack=40,
        pot=16,
    )
    assert len(reconstruct(s)["scenarios"]) > 1
    assert recover_single_bet(s) is None
