import json
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QComboBox

from poker_coach import calc, coach, contest, hh, ranges, session, session_profile, table_text, vision
from poker_coach.calculation import Calculation
from poker_coach.state import GameState, to_eval7
from poker_coach.table_reader import Seat


def test_blockers_and_tied_board():
    hero = to_eval7(["Ah", "Qh"])
    board = to_eval7("Ac Kc Qc Jc Tc".split())
    pool = [tuple(to_eval7(h.split())) for h in ("9d 6h", "9s 7s", "5s 4d")]
    assert calc.equity_multiway(hero, [pool, pool], board, 100) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        calc.equity_multiway(hero, [pool[:1], pool[:1]], board, 1)
    draws = list(calc.joint_deals(hero, [pool, pool], board, 10, weights=[[1, 0, 0], [0, 1, 0]]))
    assert all(x == pool[:2] for x, y in draws)


def test_pots_refunds_rake_and_splits():
    scores = np.array([[4, 3, 2], [4, 4, 0], [3, 2, 4]])
    values = contest.settle([10.0, 30.0, 50.0], [0, 1, 2], 0, scores, lambda pot: 0.0)
    assert values.tolist() == [[30, 40, 20], [15, 55, 20], [0, 0, 90]]
    paid = contest.settle([10.0, 30.0, 50.0], [0, 1, 2], 0, scores, lambda pot: 0.1 * pot)
    assert np.allclose(paid.sum(axis=1), 83.0)
    assert paid[0].tolist() == [27, 36, 20]
    assert contest.settle([10.0, 30.0, 30.0], [0, 1], 0, scores, lambda pot: 0.0)[-1].tolist() == [
        30,
        40,
        0,
    ]


def test_icm_exact_probabilities_and_simultaneous_bust():
    assert contest.icm([10, 30], [80, 20]) == pytest.approx(35)
    assert contest.icm([50, 30, 20], [60, 30, 10]) == pytest.approx(
        10 + 0.5 * 50 + 20 * (0.3 * 0.5 / 0.7 + 0.2 * 0.5 / 0.8)
    )
    assert contest.icm([0, 0, 100], [60, 30, 10], [40, 20, 40]) == 30
    assert contest.icm([0, 0, 100], [60, 30, 10], [20, 20, 60]) == 20
    assert sum(
        contest.icm([i, *[j for j in (20, 30, 50) if i != j]], [65, 35]) for i in [20, 30, 50]
    ) == pytest.approx(100)


def test_tournament_ante_and_config():
    t = session.fresh(3)
    t.update(tournament=True, payouts=[65, 35], ante=1.0, cards=["As", "Kh"])
    session.post_blinds(t)
    assert t["pot"] == 2.5 and t["call"] == 1 and t["seats"][2]["stack"] == 98.0
    assert sum(p["stack"] for p in t["seats"]) + t["pot"] == 300
    with pytest.raises(ValueError):
        session.post_blinds(t)
    st = session.state(t)
    a = coach.analyze(st, heuristic=True)
    b = coach.analyze(st.model_copy(update={"calculation": Calculation(rake_pct=10)}), heuristic=True)
    assert a.all_actions == b.all_actions and a.modeled and "ICM" in a.source
    assert a.unit != "BB" and len(a.opponents) == 2
    new = session.fresh(3, t)
    assert new["ante"] == 1 and new["payouts"] == [65, 35] and new["pot"] == 0


def test_multiplayer_allin_on_shared_board():
    t = session.fresh(3)
    t.update(cards=["As", "Kh"], board="Ac Kc Qc Jc Tc".split(), pot=26, call=10)
    t["seats"][0].update(stack=10)
    for p in t["seats"][1:]:
        p.update(stack=0, bet=10)
    a = coach.analyze(session.state(t))
    assert a.equity == pytest.approx(1 / 3)
    assert a.action == "call" and len(a.all_actions) == 2
    assert a.all_actions[1][-1] == pytest.approx(2)
    assert a.converged is None


def test_hh_multiway_and_ante():
    raw = (Path(__file__).parents[1] / "samples" / "pokerstars_sample.txt").read_text()
    raw = raw.replace("Bravo: folds", "Bravo: calls $0.10", 1).replace(
        "Echo: calls $0.15", "Echo: calls $0.15\nBravo: calls $0.15", 1
    )
    raw = raw.replace("Delta: posts small blind", "Hero: posts the ante $0.02\nDelta: posts small blind", 1)
    hand = hh.parse_hand(raw.split("*** TURN ***")[0])
    assert hand.net_bb == pytest.approx(-5.7)
    flop = hand.decisions[-1]
    assert flop.advice.modeled and len(flop.advice.opponents) == 2
    assert flop.state.pot == pytest.approx(8.2)


def reading():
    return vision.Reading(
        hero=["As", "Kd"],
        board=["7c", "4h", "2d"],
        pot=6,
        to_call=0,
        seats=[
            Seat(50, 90, 90, 0, True, True, "BTN", True, "Me"),
            Seat(10, 12, 90, 0, True, False, "SB", False, "Max"),
            Seat(90, 12, 90, 0, True, False, "BB", False, "Lin"),
        ],
    )


def test_confirmable_actions_and_missing_amount():
    r = reading()
    t, _, _ = session.merge(session.fresh(3), r, 1)
    r.seats[1].stack, r.seats[1].bet = 87, None
    r.seats[2].stack, r.seats[2].bet = 87, 3
    r.to_call, r.pot = 3, 12
    update, _, proposal = session.merge(t, r, 1)
    assert [e["kind"] for e in session.proposal_events(proposal)] == ["bet", "call"]
    assert update["seats"][1]["bet"] == 3 and update["events"] == []
    assert t["seats"][1]["bet"] == 0
    r.pot = 13
    assert session.merge(t, r, 1)[2] is None
    r.pot = 12
    r.seats[0].hero = False
    assert session.merge(t, r, 1)[2]


def test_closing_call_next_street():
    r = reading()
    t, _, _ = session.merge(session.fresh(3), r, 1)
    session.action(t, 1, "bet", 3)
    session.action(t, 2, "call")
    r.pot = 15
    r.board.append("Qs")
    for p in r.seats:
        p.stack = 87
    new, _, proposal = session.merge(t, r, 1)
    assert proposal["kind"] == "call" and proposal["street"] == "flop"
    assert new["pot"] == 15 and new["call"] == 0


def test_tournament_ocr_and_allin():
    r = reading()
    box = lambda x, y: [[x - 1, y], [x + 1, y], [x + 1, y + 1], [x - 1, y + 1]]
    for s in r.seats:
        s.x *= 15
        s.y *= 9
    table_text.apply_text(
        r,
        [
            (box(50, 10), "Tournament 100 / 200 BB Ante 200", 0.99),
            (box(600, 400), "Pot 20 BB", 0.99),
            (box(150, 115), "All-in", 0.99),
        ],
        (1000, 1920, 3),
    )
    assert r.tournament and r.ante == 1 and r.blind == 1 and r.seats[1].stack == 0


def test_path_weights_profile_and_depth():
    s = GameState(
        hero_cards="As Qh",
        board="Kh Ts 7c",
        pot=2,
        stack=90,
        hero_pos="BTN",
        villain_pos="BB",
        preflop_line="hero_open_villain_call",
        infer_line=True,
    )
    assert ranges.line_weights(s)["limp"] > 0.5
    big = s.model_copy(update={"pot": 50})
    assert ranges.line_weights(big)["four"] > 0.5
    assert ranges.line_weights(big.model_copy(update={"stack": 2})) != ranges.line_weights(big)
    low = session_profile.adjustment([], {"3BET": 15, "HANDS": 5, "FOLD": 80}, "flop", 3, 6, "BTN")[0]
    high = session_profile.adjustment([], {"3BET": 15, "HANDS": 500, "FOLD": 80}, "flop", 3, 6, "BTN")[0]
    assert high.fold_to_bet > low.fold_to_bet
    assert ranges.three_bet_share(
        s.model_copy(update={"villain_adj": high, "pot": 12})
    ) > ranges.three_bet_share(s.model_copy(update={"villain_adj": low, "pot": 12}))


def test_tournament_dialog_and_inspector(tmp_path):
    from poker_coach import ui, session_ui, analysis_ui

    app = QApplication.instance() or QApplication([])
    tab = session_ui.LiveSession(tmp_path / "local.db")

    def edit():
        d = app.activeModalWidget()
        f = d.findChild(analysis_ui.TournamentFields)
        f.mode.setCurrentIndex(2)
        f.prizes.setText("50 30 20")
        f.ante.setValue(1.0)
        f.post.setChecked(True)
        d.accept()

    QTimer.singleShot(0, edit)
    tab.amounts()
    assert tab.t["pot"] == 2.5 and tab.t["tournament"]
    tab.close()
    form = ui.TrainerTab()
    form.apply_reading(reading(), 6)
    assert len(form.state().extra_villains) == 1
    a = coach.analyze(form.state(), heuristic=True)
    assert a.modeled and len(a.opponents) == 2
    form.coach.show_analysis(a)

    def inspect():
        d = app.activeModalWidget()
        d.findChild(QComboBox).setCurrentIndex(1)
        d.findChild(analysis_ui.RangeMatrix).selected.emit("AQo")
        d.accept()

    QTimer.singleShot(0, inspect)
    form.coach.details.click()
    form.clear()
    assert form.contest is None
    form.close()


def test_level_change_and_tournament_history():
    t = session.fresh(3)
    t.update(tournament=True, blind=100)
    session.change_level(t, 200)
    assert t["blind"] == 200 and t["seats"][1]["stack"] == 50
    raw = (
        (Path(__file__).parents[1] / "samples" / "pokerstars_sample.txt").read_text().split("*** TURN ***")[0]
    )
    raw = raw.replace("Hold'em No Limit", "Tournament #1501 Hold'em No Limit")
    a = hh.parse_hand(raw, calculation=Calculation(mode="fast", rake_pct=7))
    assert a.decisions[0].state.contest.tournament
    assert a.decisions[0].state.to_call == 1
    assert all(d.advice and d.advice.modeled and "Турнир" in d.advice.source for d in a.decisions)


def test_doubled_budget_and_assumed_action():
    from poker_coach.solver import RiverCFR

    extended = Calculation(mode="fast", extended=True)
    assert RiverCFR().configured(extended).iterations == 160
    t = session.fresh(2)
    t.update(tournament=True, cards=["As", "Kh"], pot=5.0)
    st = session.state(t).model_copy(update={"calculation": extended})
    assert "1600 симуляций" in coach.analyze(st).source
    if not getattr(coach.SOLVER, "supports_path", False):
        return
    s = GameState(
        hero_cards="As Qh",
        board="Kh Ts 7c 2h 4c",
        pot=30,
        stack=90,
        hero_pos="BTN",
        villain_pos="BB",
        preflop_line="hero_open_villain_call",
        infer_line=True,
        hero_invested=4,
        to_call=8,
        calculation=extended,
    )
    a = coach.analyze(s)
    assert a.all_actions and "Допущение" in a.reasons[0]


def save_report(a):
    return json.dumps(dict(analysis=session.pack_analysis(a), actions=a.all_actions, options=[0]))


def test_restored_matrix_and_strategy_ev():
    if not getattr(coach.SOLVER, "supports_path", False):
        pytest.skip("requires Rust solver")
    s = GameState(
        hero_cards="As Qh",
        board="Kh Ts 7c 2h 4c",
        pot=12,
        stack=70,
        hero_pos="BTN",
        villain_pos="BB",
        preflop_line="hero_open_villain_call",
        calculation=Calculation(mode="fast"),
    )
    a = coach.analyze(s)
    restored = session.restore_analysis(json.loads(save_report(a)))
    assert restored.hero_key == "AQo"
    assert ranges.matrix(restored.villain) == ranges.matrix(a.villain)
    mass, ev = next(v for k, v in restored.hand_ev.items() if k in ("AsQh", "QhAs"))
    assert mass > 0
    assert ev == pytest.approx(sum(f * value for _, _, f, value in a.all_actions))


def test_reopen_multiway_snapshot(tmp_path):
    from poker_coach import session_ui

    app = QApplication.instance() or QApplication([])
    path = tmp_path / "reopen.db"
    tab = session_ui.LiveSession(path)
    t = session.fresh(3)
    t.update(tournament=True, payouts=[65, 35], cards=["As", "Qh"])
    session.post_blinds(t)
    a = coach.analyze(session.state(t), heuristic=True)
    fid = tab.store.save(tab.hid, t, "ICM")
    with tab.store.db:
        tab.store.db.execute("UPDATE frames SET report=? WHERE id=?", (save_report(a), fid))
    tab.close()
    view = session_ui.LiveSession(path)
    restored = view.coach.analysis
    assert restored.unit == a.unit and restored.opponents[1][0] == a.opponents[1][0]
    assert ranges.matrix(restored.opponents[1][1]) == ranges.matrix(a.opponents[1][1])
    assert not view.coach.details.isHidden() and view.coach.details.isEnabled()
    view.close()
    app.processEvents()


def test_nine_seat_icm_and_short_stack_options():
    t = session.fresh(9)
    t.update(tournament=True, payouts=[55, 30, 15], cards=["As", "Qh"])
    session.post_blinds(t)
    st = session.state(t)
    a = coach.analyze(st, heuristic=True)
    assert len(a.opponents) == 8
    assert all(kind != "allin" for kind, *_ in a.all_actions)
    assert all(np.isfinite(ev) for *_, ev in a.all_actions)
    st.contest.players[0].stack = 9
    assert ("allin", 9) in list(contest.candidates(st, st.contest.players, 1))
    assert contest.preflop_defense("BB", "BTN", 2, 1.0)[contest.HAND_INDEX["AA"]]
    assert not contest.preflop_defense("BB", "BTN", 4, 1.0)[contest.HAND_INDEX["72o"]]


def test_mixed_ocr_units_do_not_double_convert_bb():
    def item(x, y, text):
        return ([[x, y]] * 4, text, 0.98)

    for pot, call, stack, expected in [
        ("Pot 20 BB", "Call 2 BB", "30K", (1, 20, 2, 15, 1)),
        ("Pot 40000", "Call 2 BB", "15 BB", (2000, 40000, 4000, 30000, 2000)),
    ]:
        r = vision.Reading(seats=[Seat(500, 700)])
        table_text.apply_text(
            r,
            [
                item(200, 20, "Sit & Go 1K/2K BB Ante 1 BB"),
                item(800, 450, pot),
                item(1000, 910, call),
                item(500, 723, stack),
            ],
            (1080, 1920),
        )
        assert (r.blind, r.pot, r.to_call, r.seats[0].stack, r.ante) == expected


def test_partial_table_requires_review_and_preserves_folded_stack():
    from poker_coach import ui

    app = QApplication.instance() or QApplication([])
    tab = ui.TrainerTab()
    r = reading()
    r.tournament = True
    r.seats[2].stack = None
    tab.apply_reading(r, 6)
    with pytest.raises(ValueError, match="Мультивей"):
        tab.state()
    r.seats[2].stack = 40
    r.seats[2].active = False
    tab.apply_reading(r, 6)
    players = tab.state().contest.players
    assert len(players) == 3
    assert players[2].stack == 40 and not players[2].active
    tab.clear()
    assert not tab.pending_table
    tab.close()
    app.processEvents()


def test_short_raise_does_not_reopen_betting_and_ante_is_common():
    t = session.fresh(3)
    t.update(tournament=True, ante=1.0, cards=["As", "Kh"])
    session.post_blinds(t)
    players = session.state(t).contest.players
    assert sum(p.ante_paid for p in players) == 1
    assert sum(p.prior + p.bet for p in players) == 1.5
    session.change_cards(t, t["cards"], ["Qd", "Js", "7c"])
    session.action(t, 0, "bet", 5)
    t["seats"][1]["stack"] = 6.0
    session.action(t, 1, "raise", 6)
    st = session.state(t)
    assert list(contest.candidates(st, st.contest.players, 6)) == [("fold", 5), ("call", 6)]
