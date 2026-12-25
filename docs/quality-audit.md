# Independent offline solver audit

The original 3,000 simplified and 12 continuation comparisons are unchanged. The new frozen corpus uses 100 flops with later betting, 50 turns and 50 rivers. A separate set of 40/20/20 is evaluated without tuning. SHA fingerprints cover the exact board, ranges, weights, action path, stacks, rake and tree settings. No recorded real hands or screen access is required.

* Both engines implement the control game explicitly: a half-pot opening bet, one 3× raise at the current street, and a half-pot bet but no raises at later streets. Short stacks can shove. This fixed tree is **not** the production profile's entire action set. Different settings are reported separately, never compared by the nearest size. The native builder and upstream ActionTree independently enumerate all decision histories across later streets; the first disagreement stops pricing. The public chance-card sample varies by implementation, so agreement of betting edges does **not** mean identical chance sampling.
* OOP root, IP after check, IP facing a bet and OOP facing a raise are crossed with board textures. Ranges include blocked, weighted samples from the application's preflop ranges; the other cases use seeded random weights. Inputs are checked for blockers, duplicate hands and board overlap up to suit isomorphism. The external upstream is pinned by Cargo.lock; the Python extension has revision 8.
* The metrics distinguish action-value error, policy-value error, regret of the most frequent native action and regret of a real `coach.analyze` recommendation. The last uses a deterministic hand draw by node reach and records the actual source and size. It evaluates the returned choice under the frozen reference model, **not** under an identical full app range. Off-tree output is counted as unpriced; there is no nearest-size proxy. A zero-reach combination, impossible node or exceeded resource budget is not assigned zero EV.
* The reference returns decision-origin EV. Add already paid chips to native street-origin EV only. Weight by joint reach with card removal. ½ NashConv concerns optimization in a given tree; the cross-engine percentages concern agreement in outputs. Neither metric validates the original range data. Loss/error numbers are in % of the **starting pot**.
* Report groups include denominator, median, p95 and bootstrap median CI resampled by position (not by correlated hands). The paired gate aligns exact IDs/hashes and settings, gives CIs for differences including p95, and rejects lost observations or measured regressions without rewriting the baseline. Timings are wall seconds; separate Linux peak RSS for the worker and reference are not the engine's allocation estimate.

## Reproduce

```bash
source .venv/bin/activate
maturin develop --release --locked -m solver_rs/Cargo.toml
cargo build --release --locked --manifest-path tools/ref_compare/Cargo.toml
export PYTHONPATH=. RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_quality_audit.py
python tools/solver_suite.py quality --smoke --report smoke.json
python tools/solver_suite.py quality --report development.json
python tools/solver_suite.py quality --split heldout --report heldout.json
python tools/solver_suite.py quality --case development-3-001 --report replay.json
# Identical positions/settings only. Never automatically replaces before.json.
python tools/solver_suite.py quality --baseline before.json --report after.json
```

The `Independent multi-street audit` workflow runs a development smoke on relevant pull requests. A manually dispatched full run writes separate development and held-out JSON artifacts. Do not select or tune a strategy based on the held-out results.
