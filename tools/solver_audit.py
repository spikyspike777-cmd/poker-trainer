"""Reproducible, offline CFR+ comparison on weighted heads-up deals."""

import argparse
import itertools
import json
import random
import statistics
import subprocess

import eval7
from compare_ref import REF, idx, node_stats
from poker_coach.solver import RustCFR


def cases(street, count, seed):
    rng = random.Random(seed + street)
    for _ in range(count):
        deck = eval7.Deck().cards
        board = rng.sample(deck, street)
        hands = list(itertools.combinations([c for c in deck if c not in board], 2))
        oop, ip = (rng.sample(hands, 40) for _ in range(2))
        w0, w1 = ([rng.randint(1, 10) / 10 for _ in hs] for hs in (oop, ip))
        yield board, oop, ip, w0, w1, 20.0, 180.0


def reference(spots, expanded=False):
    jobs = []
    for board, oop, ip, w0, w1, pot, stack in spots:
        jobs.append(
            dict(
                board=list(map(idx, board)),
                oop=[list(map(idx, h)) for h in oop],
                ip=[list(map(idx, h)) for h in ip],
                w_oop=w0,
                w_ip=w1,
                pot=pot,
                stack=stack,
                street_sizes="33%,75%,125%" if expanded else "33%,75%" if len(board) == 5 else "50%",
                river_sizes="75%",
                raises="3x" if expanded else "",
                max_iters=1000,
                target_pct=0.02,
            )
        )
    return json.loads(subprocess.check_output([str(REF)], input=json.dumps(jobs), text=True))


def audit(spots, expanded=False):
    if expanded:
        # At 44 bb the 3x raise after 15/25 and the re-raise after 6.6->19.8
        # are all-ins in both solvers. No non-equivalent third raise is possible.
        spots = [(*s[:-1], 44.0) for s in spots]
    refs = reference(spots, expanded)
    for alternate in (False, True):
        # Match both the tree and the number of traversals, including on the turn.
        solver = RustCFR(
            max_raises=0,
            turn_sizes=(0.5,),
            iterations=150 if alternate else 300,
            turn_iterations=60 if alternate else 120,
        )
        if expanded:
            solver = RustCFR.accurate()
            solver.iterations = 300 if alternate else 600
        solver.alternate = alternate
        metrics = []
        for args, ref in zip(spots, refs, strict=True):
            acts, freq, ev, expl = solver.inspect(*args, player=0)
            node = ref["oop"]
            if [(k, round(a, 2)) for k, a in acts] != [(k, round(a, 2)) for k, a in node["actions"]]:
                raise ValueError("Different game trees")
            stats = node_stats((acts, freq, ev), node, args[1], args[3], args[5])
            metrics.append(
                [
                    100 * expl / args[5],
                    100 * ref["exploitability_bb"] / args[5],
                    stats["ev_diff_pct"],
                    100 * stats["check_diff"],
                ]
            )
        print(
            "expanded" if expanded else "simple",
            len(spots[0][0]),
            len(spots),
            "alternating" if alternate else "simultaneous",
            "median % pot exploitability / reference / hand EV error / check frequency error (pp)",
            [round(statistics.median(col), 5) for col in zip(*metrics)],
            flush=True,
        )


def audit_turn(spots):
    # The reference uses different rules for raise caps and all-ins here.
    # Measure convergence within our own application tree only.
    for alternate in (False, True):
        solver = RustCFR.accurate()
        solver.alternate = alternate
        if not alternate:
            solver.turn_iterations *= 2
        losses = [100 * solver.inspect(*spot, player=0)[3] / spot[5] for spot in spots]
        print(
            "application turn",
            len(spots),
            "alternating" if alternate else "simultaneous",
            "median exploitability % pot",
            statistics.median(losses),
            flush=True,
        )


def audit_flop(spots):
    # Disable betting to isolate sampling error from equilibrium convergence.
    errors = [[], []]
    for args in spots:
        values = []
        for k, mode in [(49, "random"), (10, "random"), (12, "balanced")]:
            solver = RustCFR(
                flop_cards=k,
                flop_sampling=mode,
                flop_iterations=1,
                flop_sizes=(),
                flop_turn_sizes=(),
                flop_river_sizes=(),
            )
            acts, _, ev, _ = solver.inspect(*args, player=0)
            assert len(acts) == 1
            values.append(ev[0])
        weights = args[3]
        for dst, sample in zip(errors, values[1:]):
            dst.append(
                100
                * sum(w * abs(a - b) for w, a, b in zip(weights, sample, values[0], strict=True))
                / sum(weights)
                / args[5]
            )
    print(
        "flop checkdown",
        len(spots),
        "median weighted hand EV error % pot, random 10 / balanced 12",
        [statistics.median(v) for v in errors],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--river", type=int, default=32)
    parser.add_argument("--turn", type=int, default=12)
    parser.add_argument("--flop", type=int, default=24)
    args = parser.parse_args()
    if args.flop:
        audit_flop(list(cases(3, args.flop, args.seed)))
    for street, n in [(5, args.river), (4, args.turn)]:
        if n:
            spots = list(cases(street, n, args.seed))
            audit(spots)
            if street == 5:
                audit(spots, expanded=True)
            else:
                audit_turn(spots)
