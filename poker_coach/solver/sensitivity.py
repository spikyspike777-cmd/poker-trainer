"""One-field perturbations. Keep already observed bets and calls consistent."""

from ..state import GameState


def variants(state):
    for sign, factor in (("−", 0.9), ("+", 1.1)):
        for field, label in (("pot", "Банк"), ("stack", "Стек"), ("to_call", "Колл")):
            original = getattr(state, field)
            if not original:
                continue
            value = round(original * factor, 6)
            if value <= 0 or value == original:
                continue
            values = state.model_dump()
            values[field] = value
            if field == "to_call":
                if any(st == state.street for st, _, _ in state.history):
                    continue
                values["pot"] += value - original
            if state.contest:
                players = values["contest"]["players"]
                if field == "stack":
                    players[0]["stack"] = value
                if field == "to_call":
                    # There is no unique correction when several players
                    # match the bet. Preserve the bettor's starting stack.
                    matches = [
                        p
                        for p in players[1:]
                        if p["active"] and abs(p["bet"] - state.hero_invested - original) < 1e-5
                    ]
                    if len(matches) != 1:
                        continue
                    matches[0]["bet"] += value - original
                    matches[0]["stack"] -= value - original
                    if (
                        abs(max(p["bet"] for p in players if p["active"]) - state.hero_invested - value)
                        > 1e-5
                    ):
                        continue
                if values["pot"] < sum(p["prior"] + p["bet"] for p in players) - 1e-5:
                    continue
            elif values["pot"] <= values["to_call"] + 2 * values["hero_invested"]:
                continue
            try:
                changed = GameState.model_validate(values)
            except ValueError:
                continue
            yield f"{label} {sign}10%", changed


def check(state, base, compute):
    from ..coach import _group

    lines = []
    changes = 0
    queries = list(variants(state)) if state.calculation.sensitivity else []
    if state.calculation.range_sensitivity and state.board:
        for name, value in (("Сильнее", 0.5), ("Слабее", -0.5)):
            cfg = state.calculation.model_copy(update={"range_tilt": value})
            queries.append(("Диапазон " + name.lower(), state.model_copy(update={"calculation": cfg})))
    for name, query in queries:
        try:
            result = compute(query)
        except ValueError:
            continue
        if not result.all_actions or result.modeled != base.modeled or result.unit != base.unit:
            continue
        changes += int(_group(result.action) != _group(base.action))
        ranked = sorted((v for _, _, _, v in result.all_actions), reverse=True)
        gap = f" · отрыв {ranked[0] - ranked[1]:.3f} {base.unit}" if len(ranked) > 1 else ""
        lines.append(f"{name} → {result.headline}{gap}")
    base.sensitivity = lines
    if lines:
        base.reasons.append(
            f"Устойчивость решения · тип действия совпал в {len(lines)-changes} из {len(lines)} проверок. Подробности в «Диапазоны и EV»."
        )
    else:
        base.reasons.append("Нет сопоставимых вариантов для проверки чувствительности.")
    return base
