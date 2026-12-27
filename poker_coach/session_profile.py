"""Local HUD and opponent estimates. Missing opportunities do not count as folds."""

import re
from collections import Counter

import numpy as np

from .profile import BASE_FOLD_TO_BET, BASE_VPIP, PlayerStats

FIELDS = {
    "VPIP": "VPIP",
    "PFR": "PFR",
    "3BET": "3-bet",
    "F3BET": "Fold to 3-bet",
    "CBET": "C-bet",
    "FCBET": "Fold to C-bet",
    "WTSD": "WTSD",
    "W$SD": "W$SD",
    "FOLD": "Fold to bet",
    "AGG": "Agg %",
}
PATTERN = r"(?<![A-Z])(?:FOLD[ _-]*TO[ _-]*|F[ _-]*)?(?:3[ _-]*BET|C[ _-]*BET)|VPIP|PFR|WTSD|W\$SD|FOLD[ _-]*TO[ _-]*BET|AGG|HANDS|РУК"


def hud(rows):
    tokens = []
    for box, label, score in rows:
        if score < 0.8:
            continue
        x, y = np.mean(box, axis=0)
        tokens.append((x, y, label.upper(), max(1, np.ptp(np.asarray(box)[:, 1]))))
    out = {}
    for x, y, label, height in tokens:
        for m in re.finditer(PATTERN, label):
            key = re.sub(r"[ _-]", "", m[0]).replace("FOLDTO", "F").replace("РУК", "HANDS")
            if key == "FBET":
                key = "FOLD"
            tail = label[m.end() :].lstrip(" :=")
            number = re.match(r"^(\d+(?:[.,]\d+)?)\s*%?(?![A-Z])", tail)
            if not number and not tail:
                near = [
                    (a - x, t)
                    for a, b, t, _ in tokens
                    if x < a < x + height * 10
                    and abs(b - y) < height * 0.65
                    and re.fullmatch(r"\d+(?:[.,]\d+)?%?", t)
                ]
                if near:
                    number = re.match(r"([\d.,]+)", min(near)[1])
            if number:
                value = float(number[1].replace(",", "."))
                if key == "HANDS" or value <= 100:
                    out[key] = value
    return out


def features(e):
    return [
        1.0,
        *(float(e["street"] == st) for st in ("flop", "turn", "river")),
        min(2.0, e["facing"] / max(0.01, e["pot"] - e["facing"])),
        float(e["pos"] == "BTN"),
    ]


def observations(previous):
    stats = PlayerStats()
    hit, total = Counter(), Counter()
    examples = []

    def record(k, ok):
        total[k] += 1
        hit[k] += int(ok)

    seen=set()
    for hand, t, i in previous:
        seat=t['seats'][i];ident=(t.get('room'),t.get('external_hand_id') or t.get('hand_id') or hand,seat.get('player_id') or seat.get('name') or i)
        if ident in seen or t.get('replay') or t.get('exercise') or t.get('practice'):continue
        seen.add(ident)
        stats.hands += 1
        ev = [e for e in t["events"] if e["kind"] != "refund"]
        pre = [e for e in ev if e["street"] == "preflop" and e["kind"] != "blind"]
        mine = [e["kind"] for e in pre if e["i"] == i]
        aggression = ("bet", "raise")
        if mine:
            vp = any(k in ("bet", "call", "raise") for k in mine)
            pfr = any(k in aggression for k in mine)
            stats.record_preflop(vp, pfr, BASE_VPIP)
            record("VPIP", vp)
            record("PFR", pfr)
        raisers = []
        for e in pre:
            if e["i"] == i:
                if len(raisers) == 1:
                    record("3BET", e["kind"] in aggression)
                if len(raisers) == 2 and raisers[0] == i:
                    record("F3BET", e["kind"] == "fold")
            if e["kind"] in aggression:
                raisers.append(e["i"])
        cbet = False;checked=set();opened=set();counted_cbet=False
        for e in ev:
            if e["street"] == "preflop":
                continue
            k = e['kind'];st=e['street'];actor=e['i']
            if k not in ('bet','raise','fold','call','check'):continue
            if st=='flop' and not counted_cbet and st not in opened and raisers and actor==raisers[-1] and k in ('bet','check'):
                counted_cbet=True
                cbet = k == "bet"
                if e["i"] == i:
                    record("CBET", cbet)
            if actor==i and st in checked and e['facing']>0 and k in ('fold','call','raise'):
                record('XR',k=='raise');checked.discard(st)
            if actor==i and k=='check':checked.add(st)
            if k in ('bet','raise'):opened.add(st)
            if e["i"] == i:
                stats.record_postflop(k, e["facing"] > 0)
                record("AGG", k in aggression)
                if e["facing"] > 0:
                    record('FOLD',k=='fold')
                    frac=(e['facing']/max(.01,e['pot']-e['facing'])) if e['pot'] is not None else -1
                    bucket='?' if frac<0 else '<1/2' if frac<.5 else '1/2–1' if frac<=1 else '>1'
                    record(f'FOLD|{st}|{e["pos"]}|{bucket}',k=='fold')
                    if e["pot"] is not None:
                        examples.append((features(e), float(k == "fold")))
                    if e["street"] == "flop" and cbet and i != raisers[-1]:
                        record("FCBET", k == "fold")
            if k == "raise":
                cbet = False
        if t["board"] and (
            any(e["i"] == i and e["street"] != "preflop" for e in ev) or t["seats"][i]["active"]
        ):
            s = t["seats"][i]
            if s.get("show") or not s["active"]:
                record("WTSD", bool(s.get("show")))
            if s.get("show"):
                record("W$SD", s["show"] == "won")
    return stats, {k: (hit[k], n) for k, n in total.items()}, examples


def predict_fold(examples, query):
    """Small regularized MLP fitted on demand, with a chronological validation tail."""
    if len(examples) < 100:
        return None
    x, y = map(np.asarray, zip(*examples))
    cut = int(0.8 * len(y))
    if min(y[:cut].sum(), cut - y[:cut].sum()) < 10:
        return None
    a = np.random.default_rng(42).normal(0, 0.35, (x.shape[1], 8))
    b = np.zeros(8)
    for _ in range(250):
        z = np.tanh(x[:cut] @ a)
        err = (1 / (1 + np.exp(-z @ b)) - y[:cut]) / cut
        a -= 0.25 * (x[:cut].T @ ((err[:, None] * b) * (1 - z * z)) + 0.005 * a)
        b -= 0.25 * (z.T @ err + 0.005 * b)

    def predict(q):
        return 1 / (1 + np.exp(-np.tanh(q @ a) @ b))

    if np.mean((predict(x[cut:]) - y[cut:]) ** 2) >= np.mean((y[:cut].mean() - y[cut:]) ** 2):
        return None
    return float(predict(np.asarray(query)))


def context_fold(examples,query,cap=.25):
    from .profile import posterior_rate
    weights=[(1. if x[1:4]==query[1:4] else .25)*(.7 if x[5]!=query[5] else 1.)/(1+4*abs(x[4]-query[4])) for x,y in examples]
    mass=sum(weights)
    return posterior_rate(sum(w*y for w,(_,y) in zip(weights,examples)),mass,BASE_FOLD_TO_BET,cap=cap),mass

def adjustment(previous, manual, street, bet, pot, position, neural=False):
    stats, counts, examples = observations(previous)
    adj = stats.adjust()
    # Keep the CFR backend active even if the basic trainer would switch to heuristics.
    adj.label = ""
    # A HUD percentage without a sample count is an explicit manual prior.
    # Otherwise shrink small samples toward the baseline. Do not equate hands
    # to opportunities when recording observed actions.
    hands = manual.get("HANDS")
    def estimate(key, base):
        n=manual.get('sample_by_stat',{}).get(key,hands);confidence=1.0 if n is None else n/(n+40.)
        return base + confidence * (manual[key] / 100 - base)

    if "3BET" in manual:
        adj.three_bet = estimate("3BET", 0.08)
    elif "3BET" in counts:
        hits, n = counts["3BET"]
        adj.three_bet = (hits + 2.0) / (n + 25.0)
    if "VPIP" in manual:
        adj.range_scale = min(1.7, max(0.55, estimate("VPIP",BASE_VPIP) / BASE_VPIP))
    if "AGG" in manual:
        adj.bluff_scale = min(2.5, max(0.3, estimate("AGG",.33) / .33))
    if "FOLD" in manual:
        adj.fold_to_bet = estimate("FOLD", BASE_FOLD_TO_BET)
    elif examples:
        query = features(dict(street=street, facing=bet, pot=pot + bet, pos=position))
        adj.fold_to_bet,mass=context_fold(examples,query)
        if mass:
            adj.notes.append(
                f"Фолд с учётом улицы, позиции и размера ставки {adj.fold_to_bet:.0%} · {len(examples)} ответов"
            )
    learned = None
    if neural and "FOLD" not in manual:
        learned = predict_fold(
            examples, features(dict(street=street, facing=bet, pot=pot + bet, pos=position))
        )
        if learned is not None:
            # Alternative predictive model on the same observations, NOT additional evidence.
            adj.fold_to_bet = min(BASE_FOLD_TO_BET+.25,max(BASE_FOLD_TO_BET-.25,learned))
    p = adj.fold_to_bet
    # Reserve part of the strategy for folding or calling relative to the population baseline.
    bias = (
        0
        if p is None
        else (p - BASE_FOLD_TO_BET) / ((1 - BASE_FOLD_TO_BET) if p >= BASE_FOLD_TO_BET else BASE_FOLD_TO_BET)
    )
    return adj, round(max(-0.65, min(0.65, bias)), 4), learned


AGGRESSIVE = ("bet", "raise", "allin")


def loss(actions, move, state=None):
    """Price a saved move with the same legal nodes and precision as the trainer."""
    from .action_prices import normalize, price_loss, validated_prices
    from .betting import from_state
    bounds = from_state(state) if state is not None else None
    kind, target = move.get("kind"), move.get("to")
    rows = validated_prices(actions, bounds)
    if bounds is None and (kind in ("fold", "check") or kind == "call" and target is None):
        candidates = [x.total for x in rows if x.kind == kind]
        if len(candidates) != 1:
            return None
        target = candidates[0]
    return price_loss(rows, normalize(kind, target, bounds))


def assess_move(state, move, analysis, solve):
    """Price a played size in its own tree, preserving the original state/settings."""
    from .betting import from_state
    from .requests import Cancelled
    value = loss(analysis.all_actions, move, state)
    if value is not None:
        return analysis, value, ""
    if move.get("kind") not in AGGRESSIVE:
        return analysis, None, "нет EV сыгранного хода"
    target = move.get("to")
    if target is None or not np.isfinite(target):
        return analysis, None, "размер сыгранной ставки неизвестен"
    if not from_state(state).legal(target):
        return analysis, None, "размер ставки не разрешён в этом состоянии"
    if not analysis.all_actions:
        return analysis, None, "источник не рассчитывает EV в этом споте"
    try:
        extra = solve(state.model_copy(update={"requested_size": target}))
    except Cancelled:
        raise
    except (ValueError, RuntimeError) as exc:
        return analysis, None, f"пересчёт размера недоступен: {exc}"
    value = loss(extra.all_actions, move, state)
    return (extra, value, "") if value is not None else (analysis, None, "размер не поддерживается деревом после пересчёта")
