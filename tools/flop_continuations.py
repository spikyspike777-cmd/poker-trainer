"""Paired live-flop audit on the same deals and independent solver outputs."""

import argparse
import json
from pathlib import Path
import statistics

import eval7
import numpy as np

from poker_coach.solver.rust_cfr import RustCFR, solver_rs
from solver_suite import jobs, metrics, ref_chunk


def measure(job, reference, algorithm, draws, iterations, nested):
    solver = RustCFR(
        flop_cards=draws,
        flop_iterations=iterations,
        max_raises=0,
        flop_sampling="balanced",
        flop_turn_sizes=(0.75,),
        flop_river_sizes=(0.75,),
    )
    solver.alternate = solver.exact_flop = True
    solver.nested = nested
    solver.dcfr = algorithm == "dcfr"
    deck = eval7.Deck().cards
    board = [deck[c] for c in job["board"]]
    ranges = [[(deck[a], deck[b]) for a, b in job[key]] for key in ("oop", "ip")]
    result = solver.inspect(
        board, *ranges, job["w_oop"], job["w_ip"], job["pot"], job["stack"], 0
    )
    return metrics(result, reference, job)


def compare(rows):
    # Resample whole positions, retaining all paired policies within each.
    n = len(rows)
    indices = np.random.default_rng(923).integers(n, size=(10000, n))
    summary = {}
    for variant in rows[0]:
        report = {}
        for key in rows[0][variant]:
            values = sorted(r[variant][key] for r in rows)
            report[key] = round(statistics.median(values), 6)
            if key in ("ev", "loss"):
                report[key + "_p95"] = round(values[(95 * n - 1) // 100], 6)
        if variant != "square":
            delta = np.array([r[variant]["ev"] - r["square"]["ev"] for r in rows])
            report["lower_ev_error"] = int((delta < 0).sum())
            report["paired_median_delta"] = round(float(np.median(delta)), 6)
            ci = np.percentile(np.median(delta[indices], axis=1), [2.5, 97.5])
            report["paired_median_delta_ci95"] = ci.round(6).tolist()
        summary[variant] = report
    return summary


def run(cache, count, seed):
    if getattr(solver_rs, "SOLVER_REVISION", 0) < 15:
        raise RuntimeError("Rebuild solver_rs 15 first")
    cache.mkdir(parents=True, exist_ok=True)
    batch = list(jobs(3, count, seed, width=16, live=True))
    refs = []
    for i in range(0, count, 20):
        refs.extend(ref_chunk(cache, batch[i : i + 20]))
    settings = {
        "square": (10, 32, False),
        "cycles": (10, 32, True),
        "more_iterations": (10, 64, True),
        "deep": (15, 80, True),
    }
    out = dict(
        seed=seed,
        count=count,
        revision=solver_rs.SOLVER_REVISION,
        settings=settings,
        boards=[j["board"] for j in batch],
        results={},
    )
    for algorithm in ("plus", "dcfr"):
        rows = [{} for _ in batch]
        for variant, config in settings.items():
            for row, job, ref in zip(rows, batch, refs, strict=True):
                row[variant] = measure(job, ref, algorithm, *config)
            print(algorithm, variant, compare(rows)[variant], flush=True)
        out["results"][algorithm] = dict(summary=compare(rows), rows=rows)
    return out


def heldout(cache):
    """Use all frozen flop probes, including bets, raises, rake and zero reach."""
    from quality_cases import digest, suite
    from quality_measure import measure as measure_probe

    if getattr(solver_rs, "SOLVER_REVISION", 0) < 15:
        raise RuntimeError("Rebuild solver_rs 15 first")
    cache.mkdir(parents=True, exist_ok=True)
    variants = {
        "square": (False, 32),
        "cycles": (True, 32),
        "more_iterations": (True, 64),
    }
    rows = []
    for job in suite("heldout"):
        if len(job["board"]) != 3:
            continue
        (reference,) = ref_chunk(cache, [dict(job, memory_limit_bytes=320 * 1024**2)])
        row = dict(
            id=job["id"],
            hash=digest(job),
            texture=job["texture"],
            probe=job["probe"],
            rake_pct=job["rake_pct"],
            spr=job["spr"],
        )
        if "probe" in reference:
            row["reference_line_probability"] = sum(reference["probe"]["reach"]) / sum(
                reference["oop"]["reach"]
            )
        for name, (nested, iterations) in variants.items():
            raw = measure_probe(
                job,
                draws=10,
                with_app=False,
                reference=reference,
                nested=nested,
                flop_iterations=iterations,
            )
            row[name] = {
                k: v
                for k, v in raw.items()
                if k
                not in (
                    "seconds",
                    "ref_seconds",
                    "peak_mb",
                    "ref_peak_mb",
                    "reference_alloc_bytes",
                )
            }
        rows.append(row)
        print(job["id"], row["more_iterations"].get("skip", "ok"), flush=True)

    paired = [r for r in rows if all("policy_ev_error" in r[k] for k in variants)]
    summary = {}
    if paired:
        for name in variants:
            summary[name] = {}
            for metric in (
                "policy_ev_error",
                "action_ev_error",
                "frequent_loss",
                "nashconv_half_pct",
            ):
                values = sorted(r[name][metric] for r in paired)
                summary[name][metric] = round(statistics.median(values), 6)
                summary[name][metric + "_p95"] = round(
                    values[(95 * len(values) - 1) // 100], 6
                )
    return dict(
        revision=solver_rs.SOLVER_REVISION,
        split="heldout",
        draws=10,
        count=len(rows),
        comparable=len(paired),
        settings=variants,
        summary=summary,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--seed", type=int, default=75031)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument(
        "--heldout",
        action="store_true",
        help="Run all frozen flop probes instead of random roots",
    )
    args = p.parse_args()
    if args.count < 1:
        p.error("positive count required")
    report = (
        heldout(args.cache) if args.heldout else run(args.cache, args.count, args.seed)
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n")
