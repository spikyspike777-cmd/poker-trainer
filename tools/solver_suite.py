"""Reproducible comparison against the external postflop-solver, with fixed legal actions."""

import argparse
import hashlib
import json
import random
import statistics
import subprocess
from pathlib import Path
from time import perf_counter

from solver_audit import REF, cases, idx, RustCFR


def jobs(street, count, seed, width=16, live=False):
    rng = random.Random(seed * 31 + street)
    for board, a, b, wa, wb, _, _ in cases(street, count, seed):
        pot = rng.choice([12, 20, 32, 48])
        yield dict(
            board=list(map(idx, board)),
            oop=[list(map(idx, h)) for h in a[:width]],
            ip=[list(map(idx, h)) for h in b[:width]],
            w_oop=wa[:width],
            w_ip=wb[:width],
            pot=pot,
            stack=pot * (12 if live else rng.choice([5, 8, 12])),
            street_sizes="50%" if street < 5 else "50%,75%,125%",
            river_sizes="75%" if street == 4 or live else "",
            max_iters=160,
            target_pct=0.08,
        )


def ref_chunk(cache, chunk):
    spec = json.dumps(chunk, sort_keys=True).encode()
    file = cache / (
        hashlib.sha256(
            spec
            + (REF.parents[2] / "src/main.rs").read_bytes()
            + (REF.parents[2] / "Cargo.lock").read_bytes()
        ).hexdigest()
        + ".json"
    )
    if not file.exists():
        output = subprocess.check_output([str(REF)], input=spec)
        if len(json.loads(output)) != len(chunk):
            raise RuntimeError("Reference output truncated")
        file.write_bytes(output)
    return json.loads(file.read_bytes())


def run(args):
    results = {}
    for street in args.streets:
        batch = list(jobs(street, args.count, args.seed, args.width, args.live))
        start = perf_counter()
        refs = []
        for i in range(0, len(batch), 20):
            refs.extend(ref_chunk(args.cache, batch[i : i + 20]))
            if len(refs) % 200 == 0 or len(refs) == len(batch):
                print("reference", street, len(refs), round(perf_counter() - start, 1), "s", flush=True)
        if not args.reference_only:
            results[str(street)] = evaluate(args, street, batch, refs)
    report = dict(
        draws=args.draws,
        control=not args.no_control,
        count=args.count,
        seed=args.seed,
        width=args.width,
        live=args.live,
        results=results,
    )
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    if args.baseline:
        old = json.loads(args.baseline.read_text())
        if any(old[k] != report[k] for k in ("count", "width", "seed", "live", "draws", "control")) or set(
            old["results"]
        ) != set(results):
            raise ValueError("Mismatched benchmark configuration")
        for st in results:
            for alg, new in results[st].items():
                for key in ("ev", "loss", "ev_p95", "loss_p95", "gap"):
                    if new[key] > old["results"][st][alg][key] * 1.05 + 0.001:
                        raise SystemExit(f"Regression on street {st}, {alg}, {key}: {new[key]}")


def metrics(result, ref, job):
    acts, freq, values, gap = result
    node = ref["oop"]
    if [(k, round(v, 5)) for k, v in acts] != [(k, round(v, 5)) for k, v in node["actions"]]:
        raise ValueError(f"Different root actions: {acts} vs {node['actions']}")
    ids = {tuple(sorted(h)): i for i, h in enumerate(node["hands"])}
    error = loss = check = mass = 0.0
    for i, hand in enumerate(job["oop"]):
        j = ids[tuple(sorted(hand))]
        w = job["w_oop"][i] * sum(w for h, w in zip(job["ip"], job["w_ip"]) if set(hand).isdisjoint(h))
        mass += w
        ours = sum(v[i] * f[i] for v, f in zip(values, freq))
        target = sum(v[j] * f[j] for v, f in zip(node["ev"], node["strategy"]))
        error += w * abs(ours - target)
        chosen = max(range(len(acts)), key=lambda a: freq[a][i])
        loss += w * (max(v[j] for v in node["ev"]) - node["ev"][chosen][j])
        check += w * abs(freq[0][i] - node["strategy"][0][j])
    scale = 100 / job["pot"]
    return dict(
        gap=gap * scale,
        reference_gap=ref["exploitability_bb"] * scale,
        ev=error * scale / mass,
        loss=loss * scale / mass,
        check_pp=100 * check / mass,
    )


def evaluate(args, street, batch, refs):
    import eval7
    from poker_coach.solver.rust_cfr import solver_rs

    if getattr(solver_rs, "SOLVER_REVISION", 0) < 7:
        raise RuntimeError("Rebuild solver_rs 7 first")
    deck = eval7.Deck().cards
    cards = lambda h: [deck[x] for x in h]
    reports = {}
    for algorithm in ("plus", "dcfr"):
        solver = RustCFR(
            bet_sizes=(0.5, 0.75, 1.25),
            turn_sizes=(0.5,),
            max_raises=0,
            iterations=80,
            turn_iterations=32,
            flop_iterations=32,
            flop_cards=args.draws,
            flop_sampling="balanced",
            flop_turn_sizes=(0.75,) if args.live else (),
            flop_river_sizes=(0.75,) if args.live else (),
        )
        solver.alternate = True
        solver.dcfr = algorithm == "dcfr"
        solver.exact_flop = not args.no_control
        start = perf_counter()
        stats = []
        for i, (job, ref) in enumerate(zip(batch, refs, strict=True)):
            ranges = [[tuple(cards(h)) for h in job[key]] for key in ("oop", "ip")]
            result = solver.inspect(
                cards(job["board"]), *ranges, job["w_oop"], job["w_ip"], job["pot"], job["stack"], 0
            )
            stats.append(metrics(result, ref, job))
            if (i + 1) % 200 == 0:
                print(street, algorithm, i + 1, round(perf_counter() - start, 1), "s", flush=True)
        col = {key: sorted(row[key] for row in stats) for key in stats[0]}
        summary = {key: round(statistics.median(v), 6) for key, v in col.items()}
        for key in ("loss", "ev"):
            summary[key + "_p95"] = round(col[key][(95 * len(stats) - 1) // 100], 6)
        reports[algorithm] = summary
        print(street, algorithm, summary, flush=True)
    return reports


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--draws", type=int, default=10)
    p.add_argument("--no-control", action="store_true")
    p.add_argument("--width", type=int, choices=range(2, 41), default=16)
    p.add_argument("--streets", nargs="+", type=int, choices=[3, 4, 5], default=[5, 4, 3])
    p.add_argument("--seed", type=int, default=1923)
    p.add_argument("--reference-only", action="store_true")
    p.add_argument("--live", action="store_true", help="Allow turn and river bets after flop. Much slower.")
    p.add_argument("--report", type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    if args.count <= 0 or (args.live and args.streets != [3]):
        p.error("Positive count required. Use --live only with --streets 3.")
    run(args)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["quality"]:
        from quality_report import run as run_quality
        run_quality(sys.argv[2:])
    else:
        cli()
