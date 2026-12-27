"""Local session journal. All table amounts are BB, bets are totals on this street."""

from __future__ import annotations

import json
import math
import sqlite3
from copy import deepcopy

from . import betting
from .state import Contest, GameState, TablePlayer, classify_preflop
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
    from uuid import uuid4
    seats = [dict(seat_id=uuid4().hex,name="", stack=100.0, bet=0.0, active=True, pos="") for _ in range(n)]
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
        tournament=False, payouts=[], ante=0.,
    )
    dealer = 0
    if previous:
        for i, s in enumerate(previous["seats"][:n]):
            seats[i].update(seat_id=s.get('seat_id',seats[i]['seat_id']),name=s['name'], stack=s['stack'],bounty=s.get('bounty',0.))
            if s.get('player_id'):seats[i]['player_id']=s['player_id']
            if s['pos']=='BTN':dealer=(i+1)%n
        t.update(hero=previous["hero"] % n, villain=previous["villain"] % n, blind=previous["blind"])
        for k in ('tournament','payouts','ante','other_stacks','assumed_count','assumed_stack','immediate_fraction','bounty_model'):
            if k in previous:t[k]=deepcopy(previous[k])
        if t["hero"] == t["villain"]:
            t["villain"] = (t["hero"] + 1) % n
    rotate(t, dealer)
    return t


def title(t, i):
    return t["seats"][i]["name"] or ("Я" if i == t["hero"] else f"Игрок {i + 1}")


def action_caption(t, event):
    suffix = f" {event['to']:g}" if event["paid"] else ""
    return f"{title(t, event['i'])} · {MOVES[event['kind']]}{suffix}"


def review_fields(t):
    """Describe fields requiring confirmation using the same seat numbers as the editor."""
    names = {"hero": "место героя", "dealer": "дилер", "pot": "банк", "call": "сумма колла"}
    labels = []
    for field in t.get("ocr_unresolved", ()):
        if field in t.get("pins", ()):
            continue
        index, _, key = field.partition(".")
        if index.isdigit() and key in ("stack", "active"):
            label = "стек" if key == "stack" else "участие в раздаче"
            labels.append(f"{label} игрока на месте {int(index) + 1}")
        else:
            labels.append(names.get(field, field))
    return labels


def _price_to_match(t):
    hero = t["seats"][t["hero"]]
    high = max(s["bet"] for s in t["seats"])
    if not t["board"] and t["pot"] and sum(p["active"] and p["stack"] > betting.EPS for p in t["seats"]) >= 2:
        high = max(high, 1.)
    return round(max(0., high - hero["bet"]), 6)


def recalc(t):
    hero = t["seats"][t["hero"]]
    t["call"] = min(hero["stack"], _price_to_match(t))


def _return_excess(t):
    seats = t["seats"]
    i, extra = betting.refund([p["bet"] for p in seats])
    if extra <= betting.EPS or not t["events"] or any(
        j != i and q["active"] and q["stack"] > betting.EPS for j, q in enumerate(seats)
    ):
        return
    p = seats[i]
    p["bet"] = round(p["bet"] - extra, 6)
    p["stack"] = round(p["stack"] + extra, 6)
    t["pot"] = round(t["pot"] - extra, 6)
    # This is settlement, not another player decision / training example.
    t["events"][-1]["refund"] = {"i": i, "amount": extra}


def change_cards(t, cards, board):
    if len(board) not in STREETS or len(cards) not in (0, 2) or len(set(cards + board)) != len(cards + board):
        raise ValueError("Выберите 0 или 2 карты героя и 0, 3, 4 или 5 разных карт борда")
    if len(board) < len(t["board"]) and any(
        e["street"] not in list(STREETS.values())[: list(STREETS).index(len(board)) + 1] for e in t["events"]
    ):
        raise ValueError("Сначала отмените действия более поздней улицы")
    if len(board) != len(t["board"]):
        if len(board) > len(t["board"]):
            if any(e["street"] == STREETS[len(t["board"])] for e in t["events"]):
                _return_excess(t)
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
    limits = betting.from_session(t, i)
    if kind != "blind":
        high, due = limits.high, limits.due
    if not math.isfinite(amount):
        raise ValueError("Размер ставки должен быть конечным числом")
    if kind in ("bet", "raise"):
        limits.validate(amount)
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
    if kind in ("fold", "call"):
        _return_excess(t)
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
    if kind not in MOVES or not math.isfinite(amount):
        raise ValueError("Проверьте действие и размер ставки")
    if kind in ("bet", "raise"):
        r = betting.Round(1. if street == "preflop" else 0.)
        for e in same:
            if e["kind"] != "refund":
                r.observe(e["i"], e["kind"], e["to"])
        # The chips have already been charged. A positive current stack
        # rules out a short all-in at this unrecorded final action.
        stack = amount - mine + t["seats"][i]["stack"]
        r.bounds(i, mine, stack, high).validate(amount)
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
    if r.fixed_limit or not math.isfinite(blind) or blind <= 0:
        raise ValueError("Нужен стол No Limit и положительный большой блайнд")
    from . import session_gap
    observation=session_gap.fingerprint(r)
    if old.get('observation',{}).get('id')==observation and not unpin and blind==old['blind']:
        return deepcopy(old),['Этот снимок уже учтён. Новых действий нет.'],None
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
        if anchor is None and (t["seen"] or t["events"]):
            known = {s["name"]: i for i, s in enumerate(t["seats"]) if s["name"]}
            matches = [
                (j - known[s.nickname]) % len(seats) for j, s in enumerate(seats) if s.nickname in known
            ]
            if len(matches) >= 2 and len(set(matches)) == 1:
                anchor = (t["hero"] + matches[0]) % len(seats)
                notes.append("Места сопоставлены по совпадающим никам. Проверьте героя")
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
    native_unit = 1.0 if r.unit == "BB" else blind

    def bb(value):
        return None if value is None else round(value / native_unit, 6)

    if r.tournament and not t["seen"] and not t["events"]:
        t["tournament"] = True
        if r.ante is not None:
            t["ante"] = bb(r.ante)
        notes.append("Обнаружен турнир. Проверьте уровень, анте и выплаты")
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

    if (old.get("tournament") and not t["seen"] and not t["events"] and not t["board"]
            and not t["pot"] and blind != t["blind"]):
        change_level(t, blind)
    else:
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
        notes.append("Позиции определены частично. Укажите дилера в разделе «Банк и турнир»")
    observed = any(p.active and not p.hero for p in seats)
    anchored = seats and (seats[t["hero"]].hero or anchor is not None and old["seen"]) and all(
        not src.nickname or not dst["name"] or src.nickname == dst["name"]
        for src, dst in zip(seats, t["seats"])
    )
    for i, src in enumerate(seats):
        dst = t["seats"][i]
        prefix = f"{i}."
        if src.nickname and dst['name'] and src.nickname != dst['name']:
            raise ValueError(f'На месте {i+1} другой игрок. Сверьте рассадку вручную или начните новую сессию: чужой стек не перенесён.')
        elif src.nickname and (dst["name"] or src.nickname not in existing):
            put(dst, "name", src.nickname, prefix)
        elif src.nickname:
            notes.append(f"Ник на месте {i + 1} уже занят. Проверьте рассадку")
        for k in ("stack", "bet"):
            put(dst, k, bb(getattr(src, k)), prefix)
        if src.position and all(s.position for s in seats) and "dealer" not in t["pins"]:
            put(dst, "pos", src.position, prefix)
        if src.position and src.position == r.villain_pos and i != t["hero"]:
            put(t, "villain", i)
        if observed and not old["seen"] and not old["events"]:
            put(dst, "active", src.active or i == t["hero"], prefix)
        elif (anchored and src.active and prefix + "active" in old.get("ocr_unresolved", ())
              and prefix + "active" not in old["pins"]):
            # Card backs reappeared before a tentative fold was confirmed.
            put(dst, "active", True, prefix)
        elif observed and anchored and i != t["hero"] and dst["active"] and not src.active:
            put(dst, "active", False, prefix)
            if not dst["active"]:
                notes.append(f"{title(t, i)} · на снимке не видно карт. Проверьте фолд")
    if not seats:
        for key, pos in (("hero", r.hero_pos), ("villain", r.villain_pos)):
            if pos:
                put(t, key, next((j for j, s in enumerate(t["seats"]) if s["pos"] == pos), t[key]))
    put(t["seats"][t["hero"]], "stack", bb(r.stack), f"{t['hero']}.")
    pot=r.pot
    if pot is not None and r.pot_includes_bets is False:
        pot=pot+sum(s.bet or 0 for s in seats)
    put(t, 'pot', bb(pot))
    if r.to_call is not None:
        put(t, "call", bb(r.to_call))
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
    pending = set(old.get("ocr_unresolved", ())) - set(old["pins"])
    first = not old["seen"] and not old["events"]
    unresolved = []
    if not anchored and (first or "hero" in pending):
        unresolved.append("hero")
    if (first or "dealer" in pending) and not (seats and all(s.position for s in seats)):
        unresolved.append("dealer")
    for i, seat in enumerate(t["seats"]):
        mark = f"{i}.active"
        if old["seen"] and not seat["active"] and mark not in t["pins"] and (
            mark in pending or (i < len(old["seats"]) and old["seats"][i]["active"])
        ):
            unresolved.append(mark)

    t["observation"] = {"id": observation, "new_hand_signals": session_gap.new_hand_signals(old, r)}
    t.pop("history_candidates", None)
    inferred = None
    if (
        old["seen"]
        and anchored
        and len(t["seats"]) == len(old["seats"])
        and old["hero"] == t["hero"]
        and old["blind"] == blind
        and r.pot is not None
        and not pending.intersection(("dealer", "hero", "pot"))
        and not any(k.endswith(".active") for k in pending)
        and all(a["pos"] == b["pos"] for a, b in zip(old["seats"], t["seats"]))
    ):
        inferred = reconstruct(old, t, seats, r, notes)
    if old["seen"] and not inferred and r.pot is not None and t["pot"] > old["pot"]:
        notes.append("Не удалось однозначно восстановить ходы. Проверьте историю")

    # Reconcile the price only after any missing bets have been reconstructed.
    recovered = t.get("history_candidates", {}).get("recovered", ())
    visible_bets = bool(seats) and all(
        src.bet is not None or f"{i}.bet" in recovered or f"{i}.bet" in t["pins"]
        for i, src in enumerate(seats) if t["seats"][i]["active"]
    )
    verified = {i for i, src in enumerate(seats) if src.stack is not None}
    if r.stack is not None:
        verified.add(t["hero"])
    if old["seen"] and old["board"] == t["board"] and r.pot is not None and abs(old["pot"] - t["pot"]) < 1e-6:
        verified.update(old.get("known_stacks", ()))
    if old["events"] and not old["seen"]:
        verified.update(range(len(t["seats"])))
    for i, seat in enumerate(t["seats"]):
        if f"{i}.stack" in t["pins"] or f"{i}.stack" in recovered:
            verified.add(i)
        if seat["active"] and i not in verified:
            unresolved.append(f"{i}.stack")
    t["known_stacks"] = sorted(verified)
    if "call" not in t["pins"]:
        if visible_bets:
            hero = t["seats"][t["hero"]]
            due = _price_to_match(t)
            # The button can show either the entire opposing bet or just
            # the part of it the hero can cover.
            capped = min(due, hero["stack"]) if t["hero"] in verified else due
            if r.to_call is None or min(abs(t["call"] - x) for x in (capped, due)) <= 1e-5:
                t["call"] = capped
            else:
                notes.append(f"По ставкам колл {capped:g} BB, по кнопке {t['call']:g} BB. Проверьте суммы")
                unresolved.append("call")
                inferred = None
                t.pop("history_candidates", None)
        elif r.to_call is None:
            unresolved.append("call")
    if r.pot is None and "pot" not in t["pins"]:
        unresolved.append("pot")
    t["ocr_unresolved"] = unresolved
    missing = review_fields(t)
    if missing:
        notes.append("До разбора проверьте " + ", ".join(missing) + ".")
    return t, notes, inferred


def reconstruct(old,t,seats,reading,notes):
    from .session_gap import enumerate_gap
    trial=deepcopy(t);visible=deepcopy(seats);inferred=[]
    if old['board']==t['board']:
        for i,v in enumerate(visible):
            if i not in old.get('known_stacks',()) or f'{i}.stack' in t['pins'] or f'{i}.bet' in t['pins']:continue
            a=old['seats'][i];b=trial['seats'][i]
            if v.bet is None and v.stack is not None:
                b['bet']=round(a['bet']+a['stack']-b['stack'],6);v.bet=b['bet'];inferred.append((i,'bet'))
            elif v.stack is None and v.bet is not None:
                b['stack']=round(a['stack']+a['bet']-b['bet'],6);v.stack=b['stack'];inferred.append((i,'stack'))
    choices,cut=enumerate_gap(old,trial,visible)
    if choices:
        for i,k in inferred:
            t['seats'][i][k]=trial['seats'][i][k]
            notes.append(f"Место {i+1}: {'ставка' if k=='bet' else 'стек'} восстановлена по сохранению фишек.")
        t["history_candidates"] = {
            "observation": t["observation"]["id"], "lines": choices,
            "bounded": True, "truncated": cut, "recovered": [f"{i}.{key}" for i, key in inferred],
        }
        if len(choices)>1:
            notes.append('Несколько легальных историй дают один и тот же кадр; выберите вариант или оставьте пропуск.')
            return {'ambiguous':True,'alternatives':choices}
        seq=choices[0]
        return seq[0] if len(seq)==1 else {'sequence':seq}
    if seats and any(s.stack is None or s.bet is None for s in seats):
        notes.append('Один из вкладов или стеков не виден; порядок действий не подтверждён.')
    return None


def proposal_events(proposal):
    return proposal.get('sequence',[proposal]) if proposal and not proposal.get('ambiguous') else []


def change_level(t, blind):
    if (
        not t.get("tournament")
        or t["pot"]
        or t["events"]
        or t["board"]
        or not math.isfinite(blind)
        or blind <= 0
    ):
        raise ValueError("Изменить уровень можно только перед новой турнирной раздачей")
    ratio = t["blind"] / blind
    for p in t["seats"]:
        p["stack"] = round(p["stack"] * ratio, 6)
    if "other_stacks" in t:
        t["other_stacks"] = [round(stack * ratio, 6) for stack in t["other_stacks"]]
    if "assumed_stack" in t:
        t["assumed_stack"] = round(t["assumed_stack"] * ratio, 6)
    t["blind"] = blind


def post_blinds(t):
    """Post BB ante before blinds, only on an empty tournament hand."""
    if not t.get("tournament") or t["board"] or t["pot"] or t["events"] or any(s["bet"] for s in t["seats"]):
        raise ValueError("Автоматически выставить блайнды можно только в начале пустой турнирной раздачи")
    bb = next(i for i, s in enumerate(t["seats"]) if s["pos"] == "BB")
    sb = next(i for i, s in enumerate(t["seats"]) if s["pos"] == ("BTN" if len(t["seats"]) == 2 else "SB"))
    if not t["seats"][bb]["stack"] or not t["seats"][sb]["stack"]:
        raise ValueError("Проверьте стеки на блайндах")
    seat = t["seats"][bb]
    ante = min(t["ante"], seat["stack"])
    seat["stack"] -= ante
    t["pot"] = ante
    t["posted_ante"] = [bb, ante]
    for i, size in ((sb, 0.5), (bb, 1.0)):
        if t["seats"][i]["stack"]:
            action(t, i, "blind", min(size, t["seats"][i]["stack"]))


def contest(t, order):
    seats = []
    street = STREETS[len(t["board"])]
    ante_seat, paid = t.get("posted_ante", (None, 0.0))
    for i in order:
        p = t["seats"][i]
        prior = sum(e["paid"] for e in t["events"] if e["i"] == i and e["street"] != street)
        prior -= sum(e["refund"]["amount"] for e in t["events"]
                     if e["street"] != street and e.get("refund", {}).get("i") == i)
        # An ante is common dead money, even when only the BB pays it.
        seats.append(
            TablePlayer(
                name=title(t, i),
                pos=p["pos"],
                stack=p["stack"],
                bet=p["bet"],
                active=p["active"],
                prior=prior,
                ante_paid=paid if i == ante_seat else 0.0,
                bounty=p.get("bounty",0.) if t.get("payouts") else 0.,
            )
        )
    if sum(p.bet + p.prior for p in seats) > t["pot"] + 1e-5:
        raise ValueError("Сумма вкладов больше банка. Проверьте историю и банк")
    return Contest(
        players=seats,
        tournament=t.get("tournament", False),
        payouts=t.get('payouts',[]),ante=t.get('ante',0.),
        **{k:t[k] for k in ('other_stacks','assumed_count','assumed_stack','immediate_fraction','bounty_model') if k in t},
    )


def state(t, history=True):
    unknown = review_fields(t)
    if unknown:
        raise ValueError("Неполный снимок. В редакторе стола проверьте " + ", ".join(unknown) + ".")
    h, v = t["hero"], t["villain"]
    hero, opp = t["seats"][h], t["seats"][v]
    if h == v or not hero["active"] or not opp["active"]:
        raise ValueError("Укажите героя и активного соперника")
    if len({s["pos"] for s in t["seats"]}) != len(t["seats"]):
        raise ValueError("Позиции повторяются. Укажите дилера")

    def pos(s):
        return "UTG" if s["pos"] in ("UTG+1", "UTG+2", "LJ") else s["pos"]

    hp, vp = pos(hero), pos(opp)
    bounds = betting.from_session(t if history else {**t, 'events': []}, h)
    events = t["events"] if history else []
    pre = [e for e in events if e["street"] == "preflop" and e["kind"] not in ("blind", "refund")]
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
    post = [e for e in events if e["street"] != "preflop" and e["i"] in actors and e["kind"] not in ("fold", "refund")]
    detailed = t.get("tournament") or bool(extra and (t["board"] or any(p["bet"] > 1 for p in t["seats"])))
    if detailed and not t["board"]:
        vp = pos(opp)
        if line == Line.UNOPENED and hp == "BB":
            line, actions = Line.OTHER, ""
    if t["board"] and not detailed and t["pot"] <= t["call"] + 2 * hero["bet"]:
        raise ValueError("Банк должен включать все ставки и фишки с прошлых улиц")
    if t["board"] and not extra and opp["stack"] == 0 and not t["call"]:
        raise ValueError("Соперник в олл-ине, решений больше нет")
    return betting.effective_hu(GameState(
        contest=contest(t, [h, v, *extra, *(j for j, s in enumerate(t["seats"]) if not s["active"])])
        if detailed
        else None,
        preflop_table=contest(t,[h,v,*extra,*(j for j,s in enumerate(t['seats']) if not s['active'])]) if not t['board'] else None,
        hero_cards=t["cards"],
        infer_line=bool(t["board"] and not t["line"] and not pre),
        board=t["board"],
        pot=t["pot"],
        to_call=max(t["call"],opp["bet"] - hero["bet"]) if t["board"] and not detailed and not extra else t["call"],
        stack=min(hero["stack"], opp["stack"] + t["call"])
        if t["board"] and not detailed and not extra and opp["stack"] + t["call"] > 0
        else hero["stack"],
        hero_pos=hp,
        villain_pos=vp,
        preflop_line=line,
        preflop_actions=actions,
        hero_invested=hero["bet"],
        betting_context=dict(high=bounds.high, increment=bounds.increment, reopened=bounds.reopened,
                             complete=bounds.complete, opponent=bounds.opponent),
        extra_villains=[
            (pos(t["seats"][i]), Line.VILLAIN_OPEN_HERO_CALL if i in raises else Line.HERO_OPEN_VILLAIN_CALL)
            for i in extra
        ]
        if t["board"] or detailed
        else [],
        in_position_override=positions(len(t["seats"])).index(hero["pos"])
        > positions(len(t["seats"])).index(opp["pos"])
        if hp == vp
        else None,
        history=[(e["street"], actors[e["i"]], e["kind"]) for e in post],
        history_amounts=[e["to"] if e["kind"] in ("bet", "raise") else 0 for e in post],
    ))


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
        if "room" not in {r[1] for r in self.db.execute("PRAGMA table_info(games)")}:self.db.execute("ALTER TABLE games ADD COLUMN room TEXT")
        self.db.execute("CREATE TABLE IF NOT EXISTS profile_versions(id INTEGER PRIMARY KEY,room TEXT,person TEXT,frame INTEGER,data TEXT)")
        self.db.execute("CREATE INDEX IF NOT EXISTS profile_lookup ON profile_versions(room,person,frame)")
        from .session_revision import install
        install(self.db)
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
        row=self.db.execute('SELECT f.data,h.game FROM frames f JOIN hands h ON h.id=f.hand WHERE f.id=?',(fid,)).fetchone()
        t=json.loads(row[0])
        for i,p in enumerate(t['seats']):p.setdefault('seat_id',f"legacy-{row[1]}-{i}")
        return t

    def new_game(self,n=6,room=None):
        with self.db:
            g=self.db.execute("INSERT INTO games(room) VALUES(?)",((room or "").strip() or None,)).lastrowid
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

    def correct_event(self,hand,frame,amount):
        from .session_revision import revise
        return revise(self,hand,frame,amount)

    def rollback_revision(self,hand):
        from .session_revision import restore
        return restore(self,hand)

    def undo(self, hand):
        rows = self.frames(hand)
        if len(rows)>1:
            active=self.db.execute("SELECT previous FROM hand_revisions WHERE hand=? AND active=1 ORDER BY id DESC LIMIT 1",(hand,)).fetchone()
            if active and rows[-1]['id']<=json.loads(active['previous'])[-1]['id']:
                raise ValueError('Этот кадр принадлежит версии. Вернитесь к предыдущей через «Версия ↶».')
            with self.db:
                self.db.execute("DELETE FROM frames WHERE id=?", (rows[-1]["id"],))

    def _room(self,game):
        value=self.db.execute('SELECT room FROM games WHERE id=?',(game,)).fetchone()
        return value[0] if value and value[0] else f'локальная сессия:{game}'

    def _profile_context(self,frame=None):
        query='SELECT f.id,f.report,h.game FROM frames f JOIN hands h ON h.id=f.hand '
        r=self.db.execute(query+('WHERE f.id=?' if frame is not None else 'ORDER BY f.id DESC LIMIT 1'),(frame,) if frame is not None else ()).fetchone()
        return (r[0],self._room(r[2]),bool(r[1])) if r else (0,'локальная',False)

    def previous(self,name,before,*,room=None,player_id=None,at_frame=None):
        if not (name or player_id):return []
        game=self.db.execute('SELECT game FROM hands WHERE id=?',(before,)).fetchone()
        if not game:return []
        limit=at_frame if at_frame is not None else self.db.execute('SELECT max(id) FROM frames WHERE hand=?',(before,)).fetchone()[0]
        scope=room or self._room(game[0]);ident=player_id or name;seen=set();rows=[]
        for r in self.db.execute("""SELECT h.id,h.game,coalesce((SELECT a.data FROM frame_asof a WHERE a.frame=f.id AND a.barrier>? ORDER BY a.barrier,a.id LIMIT 1),f.data) FROM hands h JOIN games g ON g.id=h.game JOIN frames f
          ON f.id=(SELECT max(id) FROM frames WHERE hand=h.id AND id<=?) WHERE h.id<? AND (h.game=? OR g.room=?) ORDER BY h.id""",(limit,limit,before,game[0],scope)):
            if self._room(r[1])!=scope:continue
            t=json.loads(r[2]);key=t.get('external_hand_id') or t.get('hand_id') or r[0]
            if key in seen or t.get('replay') or t.get('exercise'):continue
            for i,seat in enumerate(t['seats']):
                if (seat.get('player_id') or seat['name'])==ident:
                    seen.add(key);rows.append((r[0],t,i));break
        return rows

    def profile(self,name,*,room=None,player_id=None,at_frame=None):
        stamp,default,_=self._profile_context(at_frame);identity=player_id or name
        r=self.db.execute('SELECT data FROM profile_versions WHERE room=? AND person=? AND frame<=? ORDER BY frame DESC,id DESC LIMIT 1',(room or default,identity,stamp)).fetchone()
        return json.loads(r[0]) if r else {}

    def legacy_profile(self,name):
        r=self.db.execute('SELECT data FROM profiles WHERE name=?',(name,)).fetchone()
        return json.loads(r[0]) if r else {}

    def set_profile(self,name,data,*,room=None,player_id=None,at_frame=None):
        if not (name.strip() or player_id):raise ValueError('Укажите идентификатор игрока')
        stamp,default,finished=self._profile_context(at_frame)
        newest,_,new_done=self._profile_context()
        effective=max(stamp+int(finished),newest+int(new_done))
        with self.db:
            self.db.execute('INSERT INTO profile_versions(room,person,frame,data) VALUES(?,?,?,?)',(room or default,player_id or name,effective,json.dumps(data,ensure_ascii=False)))


def pack_analysis(analysis):
    """Compact JSON-compatible snapshot for the local journal, independent of solver changes."""
    saved = {k: v for k, v in vars(analysis).items() if k not in ("opponents", "villain", "all_actions")}
    views = analysis.opponents or ([("Соперник", analysis.villain)] if analysis.villain else [])
    saved["views"] = [
        dict(
            name=name,
            hands=[str(a) + str(b) for a, b in vr.combos],
            weights=vr.weights,
            label=vr.label,
            percent=vr.percent,
            narrowed=vr.narrowed,
        )
        for name, vr in views
    ]
    return saved


def restore_analysis(report):
    from .coach import Analysis
    from .ranges import VillainRange
    from .state import to_eval7

    fields = dict(report["analysis"])
    if "ev_origin" not in fields:
        # Old snapshots lack the exact context required for conversion.
        fields["ev_origin"] = fields["raw_origin"] = "старый отчёт: отсчёт не указан"
        fields["ev_unit"] = fields.get("unit", "BB")
    views = []
    for row in fields.pop("views"):
        hands = [tuple(to_eval7([v[:2], v[2:]])) for v in row["hands"]]
        vr = VillainRange(hands, row["label"], row["percent"], row["narrowed"], row["weights"])
        views.append((row["name"], vr))
    return Analysis(
        **fields, all_actions=report["actions"], villain=views[0][1] if views else None, opponents=views
    )
