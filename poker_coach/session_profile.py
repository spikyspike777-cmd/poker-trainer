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

    for _, t, i in previous:
        stats.hands += 1
        ev = t["events"]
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
        cbet = False
        for e in ev:
            if e["street"] == "preflop":
                continue
            k = e["kind"]
            if e["street"] == "flop" and raisers and e["i"] == raisers[-1] and k in ("bet", "check"):
                cbet = k == "bet"
                if e["i"] == i:
                    record("CBET", cbet)
            if e["i"] == i:
                stats.record_postflop(k, e["facing"] > 0)
                record("AGG", k in aggression)
                if e["facing"] > 0:
                    record("FOLD", k == "fold")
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


def adjustment(previous, manual, street, bet, pot, position, neural=False):
    stats, counts, examples = observations(previous)
    adj = stats.adjust()
    # Keep the CFR backend active even if the basic trainer would switch to heuristics.
    adj.label = ""
    if "VPIP" in manual:
        adj.range_scale = min(1.7, max(0.55, manual["VPIP"] / 100 / BASE_VPIP))
    if "AGG" in manual:
        adj.bluff_scale = min(2.5, max(0.3, manual["AGG"] / 33))
    if "FOLD" in manual:
        adj.fold_to_bet = manual["FOLD"] / 100
    learned = None
    if neural and "FOLD" not in manual:
        learned = predict_fold(
            examples, features(dict(street=street, facing=bet, pot=pot + bet, pos=position))
        )
        if learned is not None:
            adj.fold_to_bet = (learned + (adj.fold_to_bet or BASE_FOLD_TO_BET)) / 2
    p = adj.fold_to_bet
    # Reserve part of the strategy for folding or calling relative to the population baseline.
    bias = (
        0
        if p is None
        else (p - BASE_FOLD_TO_BET) / ((1 - BASE_FOLD_TO_BET) if p >= BASE_FOLD_TO_BET else BASE_FOLD_TO_BET)
    )
    return adj, round(max(-0.65, min(0.65, bias)), 4), learned


def loss(actions, move):
    candidates = [
        ev
        for k, amt, _, ev in actions
        if (k == move["kind"] or k == "allin" and move["kind"] in ("bet", "raise"))
        and (k not in ("bet", "raise", "allin") or abs(amt - move["to"]) < 0.0001)
    ]
    return round(max(a[3] for a in actions) - max(candidates), 4) if candidates else None
