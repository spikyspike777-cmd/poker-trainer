from copy import deepcopy

import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage
from PySide6.QtCore import QTimer

from poker_coach import session as live, session_profile as profile, session_ui as ui, vision
from poker_coach.table_reader import Seat
from poker_coach.solver import RustCFR, Spot
from poker_coach.state import to_eval7

app = QApplication.instance() or QApplication([])


def reading(amount=0):
    return vision.Reading(
        hero=["As", "Kd"],
        board=["7c", "4h", "2d"],
        pot=50 + amount,
        to_call=amount,
        blind=10, unit='chips', pot_includes_bets=True,
        seats=[
            Seat(23, 80, 900, 0, True, True, "BTN", True, "Me"),
            Seat(61, 14, 900 - amount, amount, True, False, "BB", False, "Max"),
        ],
    )


def test_merge():
    t, _, _ = live.merge(live.fresh(), reading(), 10)
    assert t["pot"] == 5 and len(t["seats"]) == 2 and t["seats"][1]["name"] == "Max"
    r = reading(30)
    r.seats.reverse()
    next_t, _, proposal = live.merge(t, r, 10)
    assert proposal["kind"] == "bet" and proposal["i"] == 1 and proposal["paid"] == 3
    assert t["pot"] == 5 and next_t["events"] == []
    assert live.state(next_t).to_call == 3
    _, _, same = live.merge(next_t, r, 10)
    assert same is None
    r.pot = 110
    assert live.merge(t, r, 10)[2] is None
    t["pins"] = ["1.stack"]
    changed, notes, _ = live.merge(t, r, 10)
    assert changed["seats"][1]["stack"] == 90 and notes
    assert live.merge(t, r, 10, unpin=True)[0]["seats"][1]["stack"] == 87
    r.hero = ["Ah", "Th"]
    with pytest.raises(ValueError):
        live.merge(t, r, 10)


def test_actions():
    t = live.fresh(2)
    for i, k, a in [(0, "blind", 0.5), (1, "blind", 1), (0, "raise", 3), (1, "call", 0)]:
        live.action(t, i, k, a)
    assert t["pot"] == 6 and t["call"] == 0
    live.change_cards(t, ["As", "Kd"], ["7c", "4h", "2d"])
    live.action(t, 1, "check")
    live.action(t, 0, "bet", 3)
    live.action(t, 1, "raise", 10)
    s = live.state(t)
    assert s.pot == 19 and s.to_call == 7 and s.hero_invested == 3
    assert s.history_amounts == [0, 3, 10] and s.preflop_line == "hero_open_villain_call"
    assert live.state(t, False).history == []
    with pytest.raises(ValueError):
        live.action(t, 0, "check")
    live.action(t, 0, "call")
    assert t["pot"] == 26 and all(s["stack"] == 87 for s in t["seats"])
    live.change_cards(t, t["cards"], t["board"] + ["Th"])
    assert t["call"] == 0 and all(s["bet"] == 0 for s in t["seats"])


def test_persistence(tmp_path):
    path = tmp_path / "test.sqlite"
    db = live.Journal(path)
    t, _, _ = live.merge(live.fresh(), reading(), 10)
    fid = db.save(1, t, "shot", b"png")
    live.action(t, 0, "bet", 3)
    live.action(t, 1, "fold")
    db.save(1, t, "actions")
    assert not db.previous("Max", 1)
    new = live.fresh(2, t)
    assert new["seats"][1]["pos"] == "BTN" and new["seats"][0]["stack"] == 90  # uncalled 3 BB returned when the opponent folded
    assert not new["events"] and not new["cards"] and new["seats"][1]["active"]
    db.new_hand(1, new, 5)
    db.set_profile("Max", dict(VPIP=12, notes="test"))
    db.db.close()
    db = live.Journal(path)
    assert db.profile("Max")["VPIP"] == 12 and db.get(fid)["cards"] == t["cards"]
    prev = db.previous("Max", 2)
    assert profile.observations(prev)[1]["FOLD"] == (1, 1)
    assert not db.previous("Max", 1)
    db.save(2, new, "change")
    db.undo(2)
    assert len(db.frames(2)) == 1 and db.hands(1)[0]["result"] == 5


def test_model():
    box = [[0, 0], [0, 20], [100, 20], [100, 0]]
    v = profile.hud([(box, "VPIP 29,5% PFR 12% Fold to bet 80 3-bet 6", 0.95), (box, "WTSD 20", 0.55)])
    assert v == dict(VPIP=29.5, PFR=12, FOLD=80, **{"3BET": 6})
    adj, bias, _ = profile.adjustment([], v, "turn", 10, 20, "BB")
    assert bias > 0 and adj.range_scale > 1 and not adj.exploit
    assert profile.predict_fold([], []) is None
    example = [([1, 0, 1, 0, 2 * (i % 2), 0], i % 2) for i in range(120)]
    assert profile.predict_fold(example, example[-1][0]) > 0.7
    a = [("bet", 4, 0.3, 2), ("check", 0, 0.7, 3)]
    assert profile.loss(a, dict(kind="bet", to=4)) == 1
    assert profile.loss(a, dict(kind="bet", to=7)) is None


@pytest.mark.skipif(not RustCFR.available(), reason="Rust required")
def test_response_locks_do_not_leak_into_baseline():
    hero = tuple(to_eval7(["5h", "4d"]))
    opp = [tuple(to_eval7(x.split())) for x in ("Ah Ad", "Qh Qd")]
    spot = Spot(hero, to_eval7("Kh 7h 2c 9s 3d".split()), [hero], opp, 12, 90, False)
    solver = RustCFR.accurate()
    initial = solver.solve(spot)
    spot.response_bias = 1
    assert all(a.ev == pytest.approx(12) for a in solver.solve(spot).actions if a.kind == "bet")
    spot.response_bias = -1
    assert all(a.ev == pytest.approx(-a.amount) for a in solver.solve(spot).actions if a.kind == "bet")
    spot.response_bias = 0
    assert solver.solve(spot) == initial


def test_screen_to_report(tmp_path, monkeypatch):
    tab = ui.LiveSession(tmp_path / "live.sqlite")
    tab.show()
    img = QImage(100, 50, QImage.Format.Format_RGB888)
    img.fill(0)
    monkeypatch.setattr(ui, "choose", lambda *a: img)
    monkeypatch.setattr(ui, "image_task", lambda parent, caption, fn: fn())
    monkeypatch.setattr(ui.vision, "read", lambda *a: reading())
    monkeypatch.setattr(ui, "accept", lambda *a: True)
    tab.load()
    assert tab.t["pot"] == 5 and tab.shot_view.isEnabled()
    tab.amounts()
    tab.seat(1)
    tab.cards()
    t = deepcopy(tab.t)
    live.change_cards(t, t["cards"], t["board"] + ["Ts", "Qh"])
    tab.save(t, "river")
    tab.store.set_profile("Max", dict(FOLD=80))
    tab.mode.setCurrentIndex(2)
    tab.solve()
    assert tab.job.wait(15000)
    app.processEvents()
    assert tab.coach.analysis and "ограничение" in tab.coach.analysis.source
    assert tab.rows[-1]["report"]
    tab.next_hand()
    assert tab.hid == 2 and len(tab.t["seats"]) == 2
    tab.hands.setCurrentIndex(0)
    assert not tab.live
    tab.fork()
    assert tab.live and tab.gid == 2
    QTimer.singleShot(0, lambda: app.activeModalWidget().reject())
    tab.summary()
    tab.close()


def test_recover_missing_street_without_charging_twice():
    t, _, _ = live.merge(live.fresh(), reading(), 10)
    live.change_cards(t, t["cards"], t["board"] + ["Th"])
    before = deepcopy(t["seats"])
    for i, k, a in [(1, "check", 0), (0, "bet", 1), (1, "call", 0)]:
        live.backfill(t, i, "flop", k, a)
    assert live.state(t).history_amounts == [0, 1, 0]
    assert t["seats"] == before and t["pot"] == 5
    assert profile.observations([(1, t, 1)])[1]["FOLD"] == (0, 1)


def test_note_stats_are_validated(monkeypatch):
    from poker_coach import vision_remote

    monkeypatch.setenv("POKER_VISION_MODEL", "test")
    monkeypatch.setattr(vision_remote,"_request",lambda body:'{"facts":[{"player":"BB","stat":"FOLD","percent":40,"sample":null,"quote":"FOLD 40%"}]}')
    assert vision_remote.inspect_notes("FOLD 40%","BB")[0].percent==40
    with pytest.raises(ValueError):vision_remote.inspect_notes("часто сбрасывает","BB")
    monkeypatch.setattr(vision_remote,"_request",lambda body:'{"FOLD":120}')
    with pytest.raises(ValueError):vision_remote.inspect_notes("notes","BB")


def test_batch_review(tmp_path, monkeypatch):
    from PySide6.QtCore import QEventLoop

    tab = ui.LiveSession(tmp_path / "game.sqlite")
    t = live.fresh(2)
    t.update(cards=["As", "Kh"], pot=1.5)
    tab.save(t, "deal")
    frame = tab.fid
    live.action(t, 0, "raise", 3)
    tab.save(t, "raise")
    loop = QEventLoop()
    monkeypatch.setattr(tab, "summary", loop.quit)
    tab.batch([frame])
    QTimer.singleShot(5000, loop.quit)
    loop.exec()
    assert tab.rows[-2]["report"]
    assert not tab.rows[-1]["report"]
    tab.close()


def test_real_dialog_flow(tmp_path):
    tab = ui.LiveSession(tmp_path / "live.sqlite")
    tab.show()

    def confirm():
        d = app.activeModalWidget()
        d.accept()

    for fn in (tab.amounts, lambda: tab.seat(1), tab.cards, tab.next_hand):
        QTimer.singleShot(0, confirm)
        fn()
    assert tab.hid == 2
    tab.close()


def test_confirmed_fold_on_following_screenshot():
    r = reading()
    r.seats[1].position = "SB"
    r.seats.append(Seat(4, 14, 900, 0, True, False, "BB", False, "Pat"))
    t, _, _ = live.merge(live.fresh(), r, 10)
    assert len(live.state(t).extra_villains) == 1
    r.seats[2].active = False
    updated, notes, _ = live.merge(t, r, 10)
    with pytest.raises(ValueError,match='Неполный снимок'):live.state(updated)
    updated['pins'].append(str(next(i for i,s in enumerate(updated['seats']) if s['name']=='Pat'))+'.active')  # мастер явно подтвердил фолд, рубашки сами по себе не доказательство
    assert not live.state(updated).extra_villains
    assert any("фолд" in note for note in notes)
    t["pins"] = ["1.active", "2.active"]
    assert live.merge(t, r, 10)[0]["seats"] == t["seats"]
    r.seats[1].active = False
    t["pins"] = []
    assert live.merge(t, r, 10)[0]["seats"] == t["seats"]

def test_ocr_uncertainty_requires_explicit_review_even_for_default_numbers():
    r=reading();r.seats[0].stack=None;r.stack=None;r.to_call=None
    for s in r.seats:s.bet=None;s.position=''
    t,_,_=live.merge(live.fresh(),r,10)
    assert {'0.stack','call','dealer'}==set(t['ocr_unresolved'])
    with pytest.raises(ValueError,match='Неполный снимок'):live.state(t)
    t['pins']+=['0.stack','dealer','call']
    assert t['seats'][0]['stack']==100 and live.state(t).stack==90 and live.state(t).to_call==0

def test_collected_pot_and_bb_units_are_normalized_once():
    r=reading(30);r.pot=50;r.pot_includes_bets=False
    assert live.merge(live.fresh(),r,10)[0]['pot']==8
    r.unit='BB';r.pot=5;r.seats[1].bet=3
    assert live.merge(live.fresh(),r,10)[0]['pot']==8
