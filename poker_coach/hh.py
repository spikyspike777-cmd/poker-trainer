"""Разбор hand history в формате PokerStars: каждое решение героя сверяется с тренером."""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field, replace

from pydantic import ValidationError

from . import betting, calc, requests, session_profile
from .calculation import Calculation
from .coach import Analysis, analyze, matches
from .profile import BASE_VPIP, PlayerStats
from .state import GameState, Contest, TablePlayer, PreflopLine as L, parse_cards, to_eval7

_MONEY = r"[$€£]?([\d,]+(?:\.\d+)?)"
_ACTION = re.compile(rf"^(.+?): (folds|checks|calls|bets|raises)(?: {_MONEY})?(?: to {_MONEY})?")
_STREETS = {"*** FLOP ***": "flop", "*** TURN ***": "turn", "*** RIVER ***": "river"}
STREET_RU = {"preflop": "Префлоп", "flop": "Флоп", "turn": "Тёрн", "river": "Ривер"}


@dataclass
class DecisionReview:
    street: str
    actual: str                           # что сделал герой, по-русски
    kind: str                             # fold / check / call / raise
    state: GameState | None = None
    advice: Analysis | None = None
    matched: bool | None = None           # None — спот не поддерживается
    note: str = ""
    played_total: float | None = None
    ev_loss: float | None = None
    loss_reason: str = ""
    ev_unit: str = ""
    effective_total: float | None = None  # confirmed callable part of a covering HH raise


@dataclass
class HandReview:
    hand_id: str
    hero_cards: list[str]
    hero_pos: str
    board: list[str] = field(default_factory=list)
    decisions: list[DecisionReview] = field(default_factory=list)
    net_bb: float = 0.0


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _cards(text, expected, line):
    try:
        cards = parse_cards(text)
    except ValueError as exc:
        raise ValueError(f"строка {line}: {exc}") from exc
    if len(cards) != expected or len(set(cards)) != expected:
        raise ValueError(f"строка {line}: ожидалось {expected} разных карт")
    return cards


def split_hands(text: str) -> list[str]:
    parts = re.split(r"(?=PokerStars (?:Hand|Game|Zoom Hand) #)", text)
    return [p.strip() for p in parts if "*** HOLE CARDS ***" in p]


def parse_hand(text: str, profiles: dict[str, PlayerStats] | None = None,
               calculation: Calculation = Calculation(), *, state_only: bool = False,
               check_sequence: bool = False) -> HandReview | None:
    """profiles — статистика игроков по прошлым раздачам сессии; пополняется этой раздачей."""
    profiles = profiles if profiles is not None else {}
    from .session import positions

    text = text.lstrip("\ufeff \t\r\n")
    lines = [ln.strip() for ln in text.splitlines()]
    if not lines:
        return None
    m = re.search(rf"\({_MONEY}/{_MONEY}", lines[0])
    hero_m = re.search(r"(?m)^\s*Dealt to (.+?) \[([^\]\n]+)\]", text)
    btn_m = re.search(r"Seat #(\d+) is the button", text)
    if not (m and hero_m and btn_m):
        return None
    bb = _num(m.group(2))
    if bb <= 0:
        raise ValueError("строка 1: большой блайнд должен быть положительным")
    tournament = bool(re.search(r"tournament|турнир", lines[0], re.I))
    hero = hero_m.group(1)
    seats: dict[int, str] = {}
    stacks: dict[str, float] = {}
    for ln in lines:
        if ln.startswith("*** HOLE CARDS"):
            break
        sm = re.match(rf"Seat (\d+): (.+?) \({_MONEY} in chips\)", ln)
        if sm and "sitting out" not in ln:
            seats[int(sm.group(1))] = sm.group(2)
            stacks[sm.group(2)] = _num(sm.group(3)) / bb
    order = sorted(seats)
    if hero not in stacks or not 2 <= len(order) <= 9:
        return None
    btn = int(btn_m.group(1))
    start = next((i for i, s in enumerate(order) if s > btn), 0)
    ring = [seats[s] for s in order[start:] + order[:start]]         # начиная с первого после баттона
    if len(ring) == 2:
        ring = ring[::-1]                                             # один на один баттон — это SB
    ordered = positions(len(ring))
    # Keep real seat identities for multiway action order. Only the six-max
    # chart keys collapse the early positions to UTG.
    seat_pos = dict(zip(ring, ["SB", "BB"] if len(ring) == 2 else ordered[1:] + ordered[:1]))
    pos = {p: "UTG" if seat in ("UTG+1", "UTG+2", "LJ") else seat for p, seat in seat_pos.items()}

    hid = re.search(r"#(\d+)", lines[0]).group(1)
    review = HandReview(hid, _cards(hero_m.group(2), 2, 1 + text.count("\n", 0, hero_m.start(1))), pos[hero])
    inv = {p: 0.0 for p in stacks}                # вложено на текущей улице
    total = {p: 0.0 for p in stacks}              # вложено за раздачу
    active = set(stacks)
    street, board, pot = "preflop", [], 0.0
    pre_raises: list[str] = []                    # кто рейзил на префлопе, по порядку
    pre_callers: list[str] = []                   # коллы и лимпы на префлопе
    history: list[tuple[str, str, str]] = []
    amounts: list[float] = []                     # параллельно history: сумма ставки или рейза
    collected = 0.0
    antes = dict.fromkeys(stacks, 0.0)
    dead_blinds = dict.fromkeys(stacks, 0.0)
    round_state = betting.Round(1.0)
    events: list[tuple[str, str, str, bool]] = []       # (игрок, улица, действие, отвечал ли на ставку)
    shown: dict[str, list[str]] = {}
    pre_tokens: list[str] = []                    # префлоп-линия в нотации PokerBench
    acted: set[str] = set()                       # кто уже вложил деньги добровольно

    def put(player: str, to: float, *, refund=False) -> None:
        nonlocal pot
        delta = to - inv[player]
        if to < -betting.EPS or delta > stacks[player] + betting.EPS or (delta < -betting.EPS and not refund):
            raise ValueError(f"строка {line_no}: вклад игрока выходит за пределы стека")
        inv[player], pot = to, pot + delta
        total[player] += delta
        stacks[player] = max(0.0, stacks[player] - delta)

    incomplete = False
    flop_pot = preflop_hero_paid = None
    for line_no, ln in enumerate(lines, 1):
        if ln.startswith("*** SUMMARY"):
            break
        pm = re.match(rf"(.+?): posts (?:small blind|big blind|the ante|small & big blinds) {_MONEY}", ln)
        if pm and pm.group(1) in inv:
            player, chips = pm.group(1), _num(pm.group(2)) / bb
            if "posts the ante" in ln:
                if chips > stacks[player] + betting.EPS:
                    raise ValueError(f"строка {line_no}: анте превышает стек")
                antes[player] += chips
                stacks[player] = max(0.0, stacks[player] - chips)
                pot += chips
            else:
                # When a returning player posts both blinds, only the big
                # blind is live. The dead part cannot raise the price to call.
                if "posts small & big blinds" in ln and chips > 1:
                    dead = chips - 1
                    dead_blinds[player] += dead
                    pot += dead
                    stacks[player] -= dead
                    chips = 1.0
                put(player, inv[player] + chips)
                round_state.observe(player, "blind", inv[player])
            continue
        key = next((k for k in _STREETS if ln.startswith(k)), None)
        if key:
            incomplete |= any(stacks[p] > .0001 and inv[p] < max(inv.values()) - .0001 for p in active)
            street = _STREETS[key]
            if street == "flop":flop_pot,preflop_hero_paid=pot,inv[hero]
            count = {"flop": 3, "turn": 4, "river": 5}[street]
            cards = _cards(" ".join(re.findall(r"\[([^\]]+)\]", ln)), count, line_no)
            if set(cards).intersection(review.hero_cards):
                raise ValueError(f"строка {line_no}: карта героя повторяется на борде")
            if check_sequence and (len(board) != (0 if count == 3 else count - 1) or cards[:len(board)] != board):
                raise ValueError(f"строка {line_no}: борд не согласуется с предыдущей улицей")
            board = cards
            round_state = betting.Round()
            inv = {p: 0.0 for p in inv}
            continue
        um = re.match(rf"Uncalled bet \({_MONEY}\) returned to (.+)", ln)
        if um and um.group(2) in total:
            player = um.group(2)
            put(player, inv[player] - _num(um.group(1)) / bb, refund=True)
            continue
        cm = re.match(rf"(.+?) collected {_MONEY} from", ln)
        if cm:
            if cm.group(1) == hero:
                collected += _num(cm.group(2)) / bb
            continue
        sh = re.match(r"(.+?): shows \[([^\]]+)\]", ln)
        if sh and sh.group(1) in inv:
            who = sh.group(1)
            cards = _cards(sh.group(2), 2, line_no)
            if who == hero:
                if set(cards) != set(review.hero_cards):
                    raise ValueError(f"строка {line_no}: карты героя на вскрытии изменились")
            elif any(set(cards).intersection(hand) for hand in (board, review.hero_cards, *shown.values())):
                raise ValueError(f"строка {line_no}: повтор карты при вскрытии")
            shown[who] = cards
            continue
        am = _ACTION.match(ln)
        if not am or am.group(1) not in inv:
            continue
        who, verb = am.group(1), am.group(2)
        amount = _num(am.group(3)) / bb if am.group(3) else 0.0
        to = _num(am.group(4)) / bb if am.group(4) else 0.0
        kind = {"folds": "fold", "checks": "check", "calls": "call", "bets": "raise", "raises": "raise"}[verb]
        if who == hero and incomplete:
            review.decisions.append(
                DecisionReview(street, verb, kind, note="В истории пропущен ответ на ставку прошлой улицы.")
            )
        elif who == hero:
            review.decisions.append(_review(
                street, kind, verb, amount, to, hero, pos, board, pot, inv, stacks, active,
                pre_raises, pre_callers, list(zip(history, amounts)), review.hero_cards, profiles,
                "/".join(pre_tokens), calculation, total, tournament, antes, flop_pot, preflop_hero_paid,
                seat_pos, round_state, state_only))
        else:
            events.append((who, street, {"bets": "bet", "raises": "raise", "calls": "call",
                                         "checks": "check", "folds": "fold"}[verb], max(inv.values()) > inv[who]))
        if street == "preflop":
            if verb == "raises":
                pre_tokens.append(f"{pos[who]}/" + ("allin" if "all-in" in ln else f"{to:.1f}bb"))
                acted.add(who)
            elif verb == "calls":
                pre_tokens.append(f"{pos[who]}/call")
                acted.add(who)
            elif verb == "folds" and who in acted:
                pre_tokens.append(f"{pos[who]}/fold")
        if verb == "folds":
            active.discard(who)
        elif verb == "calls":
            put(who, inv[who] + amount)
            if street == "preflop":
                pre_callers.append(who)
        elif verb == "bets":
            put(who, amount)
        elif verb == "raises":
            put(who, to)
            if street == "preflop":
                pre_raises.append(who)
                pre_callers.clear()
        round_state.observe(who, "bet" if verb == "bets" else kind, inv[who])
        if street != "preflop" and verb != "folds":
            history.append((street, who, {"bets": "bet", "raises": "raise", "calls": "call", "checks": "check"}[verb]))
            amounts.append(amount if verb == "bets" else to if verb == "raises" else 0.0)
    review.board = board
    for name in stacks:
        if name == hero:
            continue
        st = profiles.setdefault(name, PlayerStats())
        st.hands += 1
        mine = [e for e in events if e[0] == name]
        pre = [e for e in mine if e[1] == "preflop" and e[2] != "check"]
        if pre:
            st.record_preflop(any(e[2] != "fold" for e in pre), any(e[2] == "raise" for e in pre), BASE_VPIP)
        for _n, st_name, kind, facing in mine:
            if st_name != "preflop":
                st.record_postflop(kind, facing)
        river = [e[2] for e in mine if e[1] == "river"]
        if name in shown and len(board) == 5 and river and river[-1] in ("bet", "raise"):
            st.record_showdown(calc.is_weak_showdown(to_eval7(shown[name]), to_eval7(board)))
    review.net_bb = round(collected - total[hero] - antes[hero] - dead_blinds[hero], 2)
    return review


def _review(street, kind, verb, amount, to, hero, pos, board, pot, inv, stacks, active,
            pre_raises, pre_callers, history, cards, profiles, pre_line, calculation, total, tournament, antes,
            flop_pot, preflop_hero_paid, seat_pos, round_state, state_only=False) -> DecisionReview:
    ru = {"folds": "фолд", "checks": "чек", "calls": f"колл {amount:g} bb",
          "bets": f"бет {amount:g} bb", "raises": f"рейз до {to:g} bb"}[verb]
    d = DecisionReview(street, ru, kind)
    d.played_total = round(to if verb == "raises" else amount if verb == "bets" else
                      inv[hero] + amount if verb == "calls" else inv[hero],8)
    others = sorted((p for p in active if p != hero), key=lambda p: (-inv[p],p))
    n = len(pre_raises)
    line = villain = None
    if street == "preflop":
        if n == 0 and not pre_callers:
            line = L.UNOPENED
        elif n == 1 and pre_raises[0] != hero and not pre_callers:
            line, villain = L.VS_OPEN, pre_raises[0]
        elif n == 2 and pre_raises[0] == hero and not pre_callers:
            line, villain = L.VS_3BET, pre_raises[1]
        elif n == 3 and pre_raises[1] == hero and pre_raises[2] == pre_raises[0] and not pre_callers:
            line, villain = L.VS_4BET, pre_raises[2]
        else:
            line = L.OTHER  # лимпы, несколько игроков, олл-ины — по таблице солвера
    elif len(others) > 1 or (tournament and others):
        villain = others[0]
        line = L.HERO_OPEN_VILLAIN_CALL if pre_raises and pre_raises[0] == hero else L.VILLAIN_OPEN_HERO_CALL
    elif len(others) != 1 or not 1 <= n <= 3:
        d.note = "Не удалось определить префлоп-линию для постфлопа."
    else:
        villain = others[0]
        opened = pre_raises[0] == hero
        if pre_raises[0] not in (hero, villain) or pre_raises[-1] not in (hero, villain):
            d.note = "Рейзил игрок, которого уже нет в раздаче — такие линии пока не поддерживаются."
        elif n == 1:
            line = L.HERO_OPEN_VILLAIN_CALL if opened else L.VILLAIN_OPEN_HERO_CALL
        else:
            # The available re-raised-pot model is approximate for 4-bets.
            # The aggressor is the last raiser, not always the 3-bettor.
            line = L.HERO_3BET_VILLAIN_CALL if pre_raises[-1] == hero else L.VILLAIN_3BET_HERO_CALL
            if n == 3:
                d.note = "4-бет банк оценён по диапазонам 3-бета с учётом последнего агрессора."
    if line is None:
        return d
    if tournament and others:
        villain = others[0]
        if street == "preflop":
            line = L.OTHER
    pre = street == "preflop"
    try:
        multi = bool(tournament and others) or len(others) > 1 and not pre
        seats = [hero, *others, *sorted(set(stacks) - active)]
        table = (
            Contest(
                tournament=tournament,
                ante=sum(antes.values()),
                players=[
                    TablePlayer(
                        name=p,
                        pos=seat_pos[p],
                        ante_paid=antes[p],
                        stack=max(0.0, stacks[p]),
                        bet=inv[p],
                        prior=max(0.0, total[p] - inv[p]),
                        active=p in active,
                        adjustment=profiles[p].adjust() if p in profiles else None,
                    )
                    for p in seats
                ],
            )
            if multi or (pre and others)
            else None
        )
        high = betting.ledger_high(table.players, pre) if table else max(inv[p] for p in active)
        to_call = max(0., high - inv[hero])
        stack = stacks[hero]
        if not pre and not multi:
            # A covering hero can only play for the remaining opponent stack.
            stack = min(stack, stacks[villain] + to_call)
        opponent = any(stacks[p] + inv[p] > high + betting.EPS for p in others)
        bounds = round_state.bounds(hero, inv[hero], stack, high, opponent)
        actors = {hero: "hero", villain: "villain", **{p: f"v{i}" for i, p in enumerate(others[1:], 2)}}
        d.state = GameState(
            in_position_override=(pos[hero] == "SB" if not pre and len(pos) == 2 else
                                  list(pos).index(hero) > list(pos).index(villain)
                                  if villain and pos[villain] == pos[hero] else None),
            betting_context=dict(high=high, increment=bounds.increment, reopened=bounds.reopened,
                                 opponent=opponent, complete=bounds.complete),
            infer_line=not pre and not n,
            contest=table if multi else None,
            preflop_table=table if pre else None,
            extra_villains=[(pos[p], L.VILLAIN_OPEN_HERO_CALL) for p in others[1:]] if multi else [],
            calculation=calculation,
            hero_cards=cards,
            board=board,
            hero_pos=pos[hero],
            villain_pos=pos[villain] if villain else None,
            preflop_line=line,
            pot=round(pot, 6),
            to_call=round(min(to_call, stacks[hero]) if multi or pre else to_call, 6),
            stack=round(stack, 6),
            hero_invested=round(inv[hero], 6),
            initial_hero_stack=round(stacks[hero]+total[hero],6) if stacks[hero]+total[hero]>0 else None,
            preflop_actions=pre_line or ("" if pre else None),
            flop_start_pot=flop_pot,preflop_hero_paid=preflop_hero_paid,
            history=[(st, actors[w], k) for (st, w, k), _a in history if w in actors],
            history_amounts=[round(a, 6) for _h, a in history if _h[1] in actors],
            villain_adj=profiles[villain].adjust() if villain in profiles else None,
        )
        d.state = betting.effective_hu(d.state)
        if state_only:
            return d
        move = {"kind": "bet" if verb == "bets" else kind, "to": d.played_total}
        if not pre and not multi and move["kind"] in session_profile.AGGRESSIVE:
            # Keep the declared amount in the history. In the effective HU
            # tree the corresponding action stops at the callable amount.
            effective_to = round(inv[hero] + stack, 8)
            if d.played_total > effective_to + betting.EPS:
                d.effective_total = move["to"] = effective_to
                d.note = (d.note + f" В EV учтена уравниваемая часть до {effective_to:g} BB.").strip()
        d.advice, d.ev_loss, d.loss_reason = session_profile.assess_move(d.state, move, analyze(d.state), analyze)
        if d.note:
            d.advice = replace(d.advice, reasons=[d.note, *d.advice.reasons])
        d.ev_unit = d.advice.ev_unit
        d.matched = (d.ev_loss <= 1e-6 or (d.advice.unit == "BB" and d.ev_loss <= .01 * d.state.pot)
                     if d.ev_loss is not None else matches(d.advice, kind))
    except (ValidationError, ValueError) as e:
        d.note = "Не удалось разобрать ситуацию: " + str(e).splitlines()[-1].strip()
    return d


class PokerStarsAdapter:
    """Единственный проверенный формат. Повреждённая рука не меняет статистику."""
    header=re.compile(r"(?m)^(?=PokerStars (?:Hand|Game|Zoom Hand) #)")
    key=re.compile(r"^PokerStars (?:Hand|Game|Zoom Hand) #(\d+)")
    def parse(self,text,profiles,calculation,state_only=False):
        first=text.splitlines()[0];mid=self.key.match(first)
        if not mid or not re.search(r"Hold.em No Limit|No Limit Hold.em",first,re.I):raise ValueError("неподдержанный заголовок; нужен PokerStars No Limit Hold’em")
        seated=set(re.findall(r"(?m)^Seat \d+: (.+?) \(",text.split("*** HOLE CARDS")[0]))
        for i,line in enumerate(text.split("*** SUMMARY")[0].splitlines(),1):
            marker=re.match(r'^\*\*\* (.+?) \*\*\*',line)
            if line.startswith('***') and (not marker or marker.group(1) not in ('HOLE CARDS','FLOP','TURN','RIVER','SHOW DOWN','SHOWDOWN')):raise ValueError(f'строка {i}: неподдержанная отметка улицы «{line[:80]}»')
            who,sep,message=line.partition(": ")
            if not sep or who not in seated:continue
            if re.fullmatch(r"(?:folds|checks|(?:calls|bets) "+_MONEY+r"|raises "+_MONEY+r" to "+_MONEY+r")(?: and is all-in)?",message):continue
            if re.match(r"^(posts (?:small blind|big blind|the ante|small & big blinds) |shows \[|mucks hand|doesn.t show hand|has timed out|is sitting out|said[, :])",message):continue
            raise ValueError(f"строка {i}: неподдержанное действие «{message[:100]}»")
        result=parse_hand(text,profiles,calculation,state_only=state_only,check_sequence=True)
        if result is None:raise ValueError("не найдены блайнды, стол, место героя или две закрытые карты")
        return result

class ReviewImport:
    def __init__(self):
        self.texts={};self.hands=[];self.issues=[];self.duplicates=0
        self._settings = None

    def add(self, text, calculation=Calculation(), *, state_only=False):
        result = self.updated(text, calculation, state_only=state_only)
        with requests.publish():
            self.__dict__.update(vars(result))
        return self.hands

    def updated(self, text, calculation, *, state_only=False, progress=None):
        """Build a replacement off-thread. The displayed archive stays valid on cancellation."""
        requests.check()
        result = ReviewImport()
        result.texts = self.texts.copy()
        result.hands = self.hands
        result._settings = self._settings
        adapter = PokerStarsAdapter()
        settings = (calculation, state_only)
        dirty = bool(self.texts) and settings != self._settings
        text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        invalid = (ValueError, TypeError, IndexError, KeyError, AttributeError, ZeroDivisionError)
        for chunk in filter(None, (s.strip() for s in adapter.header.split(text))):
            requests.check()
            m = adapter.key.match(chunk)
            if not m:
                result.issues.append((None, "неподдержанный формат или блок перед заголовком"))
                continue
            hid = m.group(1)
            if hid in result.texts:
                if result.texts[hid] == chunk:
                    result.duplicates += 1
                else:
                    result.issues.append((hid, "уже импортирован другой текст с этим ID"))
                continue
            try:
                adapter.parse(chunk, {}, calculation, True)
            except invalid as error:
                result.issues.append((hid, str(error)))
                continue
            result.texts[hid] = chunk
            dirty = True
        if not dirty:
            return result

        def order(pair):
            hid, chunk = pair
            time = re.search(r"\d{4}/\d\d?/\d\d? \d\d?:\d\d:\d\d", chunk.splitlines()[0])
            return (tuple(map(int, re.findall(r'\d+', time.group(0)))) if time else (), int(hid))

        profiles = {}
        result.hands = []
        total = len(result.texts)
        for index, (hid, chunk) in enumerate(sorted(result.texts.items(), key=order), 1):
            requests.check()
            if progress and (index == 1 or index == total or index % max(1, total // 100) == 0):
                progress((index, total))
            dated = bool(order((hid, chunk))[0])
            tentative = deepcopy(profiles) if dated else {}
            try:
                hand = adapter.parse(chunk, tentative, calculation, state_only)
            except invalid as error:
                result.issues.append((hid, str(error)))
                continue
            result.hands.append(hand)
            if dated:
                profiles = tentative
        requests.check()
        result._settings = settings
        return result


def review_session(text: str, calculation: Calculation = Calculation()) -> list[HandReview]:
    return ReviewImport().add(text,calculation)
