"""Local session journal. All table amounts are BB, bets are totals on this street."""

from __future__ import annotations

import json
import math
import sqlite3
from copy import deepcopy

from .state import GameState, classify_preflop
from .state import PreflopLine as Line

STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
MOVES = dict(fold="Фолд", check="Чек", call="Колл", bet="Бет", raise_="Рейз", blind="Блайнд")
MOVES["raise"] = MOVES.pop("raise_")
POSITIONS = ["BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO"]


def positions(n):
    if n == 2:
        return ["BTN", "BB"]
    if not 3 <= n <= 9:
        raise ValueError("За столом от 2 до 9 мест")
    middle = {
        3: [],
        4: ["CO"],
        5: ["HJ", "CO"],
        6: ["UTG", "HJ", "CO"],
        7: ["UTG", "LJ", "HJ", "CO"],
        8: ["UTG", "UTG+1", "LJ", "HJ", "CO"],
        9: POSITIONS[3:],
    }
    return POSITIONS[:3] + middle[n]


def rotate(t, dealer):
    for i, pos in enumerate(positions(len(t["seats"]))):
        t["seats"][(dealer + i) % len(t["seats"])]["pos"] = pos


def fresh(n=6, previous=None):
    seats = [dict(name="", stack=100.0, bet=0.0, active=True, pos="") for _ in range(n)]
    t = dict(
        seats=seats,
        hero=0,
        villain=1,
        board=[],
        cards=[],
        pot=0.0,
        call=0.0,
        blind=1.0,
        events=[],
        line="",
        pins=[],
        seen=False,
    )
    dealer = 0
    if previous:
        for i, s in enumerate(previous["seats"][:n]):
            seats[i].update(name=s["name"], stack=s["stack"])
            if s["pos"] == "BTN":
                dealer = (i + 1) % n
        t.update(hero=previous["hero"] % n, villain=previous["villain"] % n, blind=previous["blind"])
        if t["hero"] == t["villain"]:
            t["villain"] = (t["hero"] + 1) % n
    rotate(t, dealer)
    return t


def title(t, i):
    return t["seats"][i]["name"] or ("Я" if i == t["hero"] else f"Игрок {i + 1}")


def recalc(t):
    t["call"] = round(max(s["bet"] for s in t["seats"]) - t["seats"][t["hero"]]["bet"], 6)


def change_cards(t, cards, board):
    if len(board) not in STREETS or len(cards) not in (0, 2) or len(set(cards + board)) != len(cards + board):
        raise ValueError("Выберите 0 или 2 карты героя и 0, 3, 4 или 5 разных карт борда")
    if len(board) < len(t["board"]) and any(
        e["street"] not in list(STREETS.values())[: list(STREETS).index(len(board)) + 1] for e in t["events"]
    ):
        raise ValueError("Сначала отмените действия более поздней улицы")
    if len(board) != len(t["board"]):
        for s in t["seats"]:
            s["bet"] = 0.0
        t["call"] = 0.0
        t["pins"] = [k for k in t["pins"] if not k.endswith(".bet") and k != "call"]
    t.update(cards=cards, board=board)


def action(t, i, kind, amount=0.0):
    """Apply one observed action without charging a prior contribution twice."""
    s = t["seats"][i]
    high = max(p["bet"] for p in t["seats"])
    if not t["board"] and t["pot"] >= 1 and kind != "blind":
        # A partial preflop snapshot may show the pot but omit both blind chips.
        high = max(1.0, high)
    due = max(high - s["bet"], t["call"] if i == t["hero"] else 0)
    if kind not in MOVES or not s["active"] or s["stack"] <= 0:
        raise ValueError("Выберите игрока в раздаче со стеком")
    if (kind == "check" and due > 0) or (kind == "call" and due <= 0):
        raise ValueError("Проверьте размер колла")
    if kind == "blind" and t["board"]:
        raise ValueError("Блайнды выставляются до флопа")
    if kind in ("bet", "raise") and (
        amount <= max(high, s["bet"] + due) or (kind == "bet") != (max(high, due) == 0)
    ):
        raise ValueError("Проверьте тип действия и итоговую сумму ставки")
    target = (
        amount
        if kind in ("bet", "raise", "blind")
        else s["bet"] + (min(due, s["stack"]) if kind == "call" else 0)
    )
    delta = round(target - s["bet"], 6)
    if delta < 0 or delta > s["stack"] + 1e-6 or (kind == "blind" and delta == 0):
        raise ValueError("Сумма выходит за пределы стека")
    t["events"].append(
        dict(
            i=i,
            street=STREETS[len(t["board"])],
            kind=kind,
            to=target,
            paid=delta,
            facing=due,
            pot=t["pot"],
            pos=s["pos"],
        )
    )
    s.update(stack=round(s["stack"] - delta, 6), bet=target, active=kind != "fold")
    t["pot"] = round(t["pot"] + delta, 6)
    recalc(t)
    if i != t["hero"] and kind in ("bet", "raise"):
        t["villain"] = i
    if not t["seats"][t["villain"]]["active"]:
        t["villain"] = next(
            (j for j, p in enumerate(t["seats"]) if j != t["hero"] and p["active"]), t["villain"]
        )


def backfill(t, i, street, kind, amount):
    """Record a missed action whose chips are already reflected in the snapshot."""
    order = list(STREETS.values())
    if order.index(street) > order.index(STREETS[len(t["board"])]):
        raise ValueError("Эта улица ещё не началась")
    same = [e for e in t["events"] if e["street"] == street]
    high = max((e["to"] for e in same), default=0)
    if street == "preflop" and kind != "blind":
        high = max(1.0, high)
    mine = max((e["to"] for e in same if e["i"] == i), default=0)
    if kind == "blind" and street != "preflop":
        raise ValueError("Блайнд возможен только на префлопе")
    if kind == "check" and high > mine or kind == "call" and high <= mine:
        raise ValueError("Сначала внесите предшествующие ставки этой улицы")
    if kind in ("bet", "raise") and (amount <= high or (kind == "bet") != (high == 0)):
        raise ValueError("Проверьте сумму ставки и порядок рейзов")
    target = amount if kind in ("blind", "bet", "raise") else high if kind == "call" else mine
    t["events"].append(
        dict(
            i=i,
            street=street,
            kind=kind,
            to=target,
            paid=target - mine,
            facing=high - mine,
            pot=None,
            pos=t["seats"][i]["pos"],
            backfill=True,
        )
    )
    t["events"].sort(key=lambda e: order.index(e["street"]))


def merge(old, r, blind, *, replace=False, unpin=False):
    """Build a proposal. Seat identities follow clockwise order, anchored at hero."""
    if not (
        r.seats or r.hero or r.board or r.stack is not None or r.pot is not None or r.to_call is not None
    ):
        raise ValueError("На снимке не обнаружено данных стола")
    if r.fixed_limit or blind <= 0:
        raise ValueError("Нужен стол No Limit и положительный большой блайнд")
    t = deepcopy(old)
    notes = list(r.notes)
    seats = list(r.seats)
    if len(seats) > 9:
        raise ValueError("Слишком много мест, проверьте снимок")
    if len(seats) >= 2:
        cx = sum(s.x for s in seats) / len(seats)
        cy = sum(s.y for s in seats) / len(seats)
        seats.sort(key=lambda s: math.atan2(s.y - cy, s.x - cx))
        if len(seats) != len(t["seats"]):
            if (t["seen"] or t["events"] or t["pins"] or any(s["name"] for s in t["seats"])) and not replace:
                raise ValueError("Число мест изменилось. Проверьте стол или начните новую сессию")
            t = fresh(len(seats))
        anchor = next((i for i, s in enumerate(seats) if s.hero), None)
        if anchor is None:
            anchor = max(range(len(seats)), key=lambda i: seats[i].y)
            if t["seen"] or t["events"]:
                raise ValueError("Не удалось сопоставить место героя. Обновите стол вручную")
            notes.append("Нижнее место принято за героя. Проверьте выбор")
        shift = (anchor - t["hero"]) % len(seats)
        seats = seats[shift:] + seats[:shift]
    else:
        seats = []
        notes.append("Места не распознаны. Проверьте подписи и стеки")
    if unpin:
        t["pins"] = []
    # Keep manual seat names even when a duplicate OCR token comes first.
    existing = {s["name"] for s in t["seats"] if s["name"]}

    def put(obj, k, value, prefix=""):
        if value is None or value == obj[k]:
            return
        if prefix + k in t["pins"]:
            notes.append(f"Сохранена правка {prefix + k} · на снимке {value}")
        else:
            obj[k] = value

    def bb(v):
        return None if v is None else round(v / blind, 6)

    t["blind"] = blind
    if r.hero and t["cards"] and set(r.hero) != set(t["cards"]) and "cards" not in t["pins"] and not unpin:
        raise ValueError("Сменились карты героя. Начните новую раздачу или исправьте карты")
    if r.hero and t["cards"] and set(r.hero) != set(t["cards"]):
        notes.append("Карты отличаются. Убедитесь, что это та же раздача")
    if r.hero and "cards" not in t["pins"]:
        t["cards"] = list(r.hero)
    if r.board and r.board != t["board"]:
        if r.board[: len(t["board"])] == t["board"]:
            change_cards(t, t["cards"], list(r.board))
        else:
            notes.append("Борд отличается от сохранённого. Проверьте смену раздачи")
    if len(set(t["cards"] + t["board"])) != len(t["cards"] + t["board"]):
        raise ValueError("Повтор карты на снимке")
    if seats and not all(s.position for s in seats):
        notes.append("Позиции определены частично. Укажите дилера в разделе «Банк и позиции»")
    observed = any(p.active and not p.hero for p in seats)
    anchored = seats and seats[t["hero"]].hero and all(
        not src.nickname or not dst["name"] or src.nickname == dst["name"]
        for src, dst in zip(seats, t["seats"])
    )
    for i, src in enumerate(seats):
        dst = t["seats"][i]
        prefix = f"{i}."
        if src.nickname and dst["name"] and src.nickname != dst["name"]:
            notes.append(f"Место {i + 1} · проверьте смену игрока на {src.nickname}")
        elif src.nickname and (dst["name"] or src.nickname not in existing):
            put(dst, "name", src.nickname, prefix)
        elif src.nickname:
            notes.append(f"Ник на месте {i + 1} уже занят. Проверьте рассадку")
        for k in ("stack", "bet"):
            put(dst, k, bb(getattr(src, k)), prefix)
        if src.position and all(s.position for s in seats):
            put(dst, "pos", src.position, prefix)
        if src.position and src.position == r.villain_pos and i != t["hero"]:
            put(t, "villain", i)
        if observed and not old["seen"] and not old["events"]:
            put(dst, "active", src.active or i == t["hero"], prefix)
        elif observed and anchored and i != t["hero"] and dst["active"] and not src.active:
            put(dst, "active", False, prefix)
            if not dst["active"]:
                notes.append(f"{title(t, i)} · на снимке не видно карт. Проверьте фолд")
    put(t["seats"][t["hero"]], "stack", bb(r.stack), f"{t['hero']}.")
    put(t, "pot", bb(r.pot))
    due = max(s["bet"] for s in t["seats"]) - t["seats"][t["hero"]]["bet"]
    put(t, "call", bb(r.to_call) if r.to_call is not None else due if seats else None)
    if not seats:
        for key, pos in (("hero", r.hero_pos), ("villain", r.villain_pos)):
            if pos:
                put(t, key, next((j for j, s in enumerate(t["seats"]) if s["pos"] == pos), t[key]))
    if t["villain"] == t["hero"] or not t["seats"][t["villain"]]["active"]:
        t["villain"] = next(
            (i for i, s in enumerate(t["seats"]) if i != t["hero"] and s["active"]),
            (t["hero"] + 1) % len(t["seats"]),
        )
    names = set()
    for i, seat in enumerate(t["seats"]):
        if seat["name"] and seat["name"] in names:
            notes.append(f"Повтор ника на месте {i + 1}. Проверьте вручную")
            seat["name"] = ""
        names.add(seat["name"])
    t["seen"] = True
    inferred = None
    if (
        old["seen"]
        and old["board"] == t["board"]
        and len(t["seats"]) == len(old["seats"])
        and seats
        and old["hero"] == t["hero"]
        and not any(
            src.nickname and old["seats"][i]["name"] and src.nickname != old["seats"][i]["name"]
            for i, src in enumerate(seats)
        )
    ):
        changed = [
            i
            for i, (a, b) in enumerate(zip(old["seats"], t["seats"]))
            if (a["stack"], a["bet"]) != (b["stack"], b["bet"])
        ]
        if len(changed) == 1:
            i = changed[0]
            target = t["seats"][i]["bet"]
            high = max(s["bet"] for s in old["seats"])
            trial = deepcopy(old)
            kind = "call" if target <= high else "raise" if high else "bet"
            try:
                action(trial, i, kind, target)
                if (
                    seats[i].stack is not None
                    and seats[i].bet is not None
                    and r.pot is not None
                    and (old["board"] or high >= 1)
                    and abs(trial["pot"] - t["pot"]) < 1e-5
                    and trial["call"] == t["call"]
                    and all(trial["seats"][i][k] == t["seats"][i][k] for k in ("bet", "stack"))
                ):
                    inferred = trial["events"][-1]
            except ValueError:
                pass
        if changed and not inferred:
            notes.append("Между снимками есть неоднозначные действия. История не дополнена")
    return t, notes, inferred


def state(t, history=True):
    h, v = t["hero"], t["villain"]
    hero, opp = t["seats"][h], t["seats"][v]
    if h == v or not hero["active"] or not opp["active"]:
        raise ValueError("Укажите героя и активного соперника")
    if len({s["pos"] for s in t["seats"]}) != len(t["seats"]):
        raise ValueError("Позиции повторяются. Укажите дилера")

    def pos(s):
        return "UTG" if s["pos"] in ("UTG+1", "UTG+2", "LJ") else s["pos"]

    hp, vp = pos(hero), pos(opp)
    events = t["events"] if history else []
    pre = [e for e in events if e["street"] == "preflop" and e["kind"] != "blind"]
    raises = [e["i"] for e in pre if e["kind"] in ("bet", "raise")]
    extra = [i for i, s in enumerate(t["seats"]) if s["active"] and i not in (h, v)]
    actions = None
    if t["board"]:
        opened = raises[-1] == h if raises else hp not in ("BB", "SB")
        if len(raises) > 1:
            line = Line.HERO_3BET_VILLAIN_CALL if opened else Line.VILLAIN_3BET_HERO_CALL
        else:
            line = Line.HERO_OPEN_VILLAIN_CALL if opened else Line.VILLAIN_OPEN_HERO_CALL
        line = t["line"] or line
    elif pre:
        pre = [e for e in pre if e["kind"] != "fold"]
        actions = "/".join(
            f"{pos(t['seats'][e['i']])}/{str(e['to']) + 'bb' if e['kind'] in ('bet', 'raise') else e['kind']}"
            for e in pre
        )
        line, vp = classify_preflop(actions, hp)
    else:
        line = Line.VS_OPEN if t["call"] > 1 else Line.OTHER if hp == "BB" else Line.UNOPENED
        if line == Line.OTHER:
            actions = ""
    actors = {h: "hero", v: "villain", **{i: f"v{j + 2}" for j, i in enumerate(extra)}}
    post = [e for e in events if e["street"] != "preflop" and e["i"] in actors and e["kind"] != "fold"]
    if t["board"] and t["pot"] <= t["call"] + 2 * hero["bet"]:
        raise ValueError("Банк должен включать все ставки и фишки с прошлых улиц")
    if t["board"] and not extra and opp["stack"] == 0 and not t["call"]:
        raise ValueError("Соперник в олл-ине, решений больше нет")
    return GameState(
        hero_cards=t["cards"],
        infer_line=bool(t["board"] and not t["line"] and not pre),
        board=t["board"],
        pot=t["pot"],
        to_call=t["call"],
        stack=min(hero["stack"], opp["stack"] + t["call"])
        if t["board"] and not extra and opp["stack"] + t["call"] > 0
        else hero["stack"],
        hero_pos=hp,
        villain_pos=vp,
        preflop_line=line,
        preflop_actions=actions,
        hero_invested=hero["bet"] if t["board"] else 0,
        extra_villains=[(pos(t["seats"][i]), Line.VILLAIN_OPEN_HERO_CALL) for i in extra]
        if t["board"]
        else [],
        in_position_override=positions(len(t["seats"])).index(hero["pos"])
        > positions(len(t["seats"])).index(opp["pos"])
        if hp == vp
        else None,
        history=[(e["street"], actors[e["i"]], e["kind"]) for e in post],
        history_amounts=[e["to"] if e["kind"] in ("bet", "raise") else 0 for e in post],
    )


class Journal:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS games(id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS hands(id INTEGER PRIMARY KEY,game INTEGER, result REAL);
        CREATE TABLE IF NOT EXISTS frames(id INTEGER PRIMARY KEY AUTOINCREMENT,hand INTEGER,caption TEXT,data TEXT,png BLOB,report TEXT);
        CREATE INDEX IF NOT EXISTS frames_hand ON frames(hand,id);
        CREATE TABLE IF NOT EXISTS profiles(name TEXT PRIMARY KEY,data TEXT);
        """)
        if not self.games():
            self.new_game()

    def games(self):
        return self.db.execute("SELECT * FROM games ORDER BY id DESC").fetchall()

    def hands(self, game):
        return self.db.execute("SELECT * FROM hands WHERE game=? ORDER BY id", (game,)).fetchall()

    def frames(self, hand):
        return self.db.execute(
            "SELECT id,caption,report FROM frames WHERE hand=? ORDER BY id", (hand,)
        ).fetchall()

    def get(self, fid):
        return json.loads(self.db.execute("SELECT data FROM frames WHERE id=?", (fid,)).fetchone()[0])

    def new_game(self, n=6):
        with self.db:
            g = self.db.execute("INSERT INTO games DEFAULT VALUES").lastrowid
            self.new_hand(g, fresh(n))
        return g

    def new_hand(self, game, t, result=None):
        with self.db:
            self.db.execute(
                "UPDATE hands SET result=? WHERE id=(SELECT max(id) FROM hands WHERE game=?)", (result, game)
            )
            hid = self.db.execute("INSERT INTO hands(game) VALUES(?)", (game,)).lastrowid
            self.save(hid, t, "Начало раздачи")
        return hid

    def save(self, hand, t, caption, png=None):
        names = [s["name"] for s in t["seats"] if s["name"]]
        if len(set(names)) != len(names):
            raise ValueError("Никнеймы за столом должны отличаться")
        with self.db:
            return self.db.execute(
                "INSERT INTO frames(hand,caption,data,png) VALUES(?,?,?,?)",
                (hand, caption, json.dumps(t, ensure_ascii=False), png),
            ).lastrowid

    def undo(self, hand):
        rows = self.frames(hand)
        if len(rows) > 1:
            with self.db:
                self.db.execute("DELETE FROM frames WHERE id=?", (rows[-1]["id"],))

    def previous(self, name, before):
        if not name:
            return []
        rows = self.db.execute(
            """SELECT h.id,f.data FROM hands h JOIN frames f ON
        f.id=(SELECT max(id) FROM frames WHERE hand=h.id)
        WHERE h.id<? AND EXISTS(SELECT 1 FROM hands n WHERE n.game=h.game AND n.id>h.id AND n.id<=?)
        ORDER BY h.id""",
            (before, before),
        )
        result = []
        for row in rows:
            t = json.loads(row["data"])
            if t.get("replay"):
                continue
            for i, s in enumerate(t["seats"]):
                if s["name"] == name:
                    result.append((row["id"], t, i))
        return result

    def profile(self, name):
        row = self.db.execute("SELECT data FROM profiles WHERE name=?", (name,)).fetchone()
        return json.loads(row[0]) if row else {}

    def set_profile(self, name, data):
        if not name.strip():
            raise ValueError("Укажите ник игрока")
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO profiles VALUES(?,?)", (name, json.dumps(data, ensure_ascii=False))
            )
