"""Part A convergence check at the reporting budget (project.md R7; DECISIONS 2026-11-20 02:17).

For every report_<stage>_<V>_<learner>.json (+ .npz) under the given folders, rebuild the R5 selection metric (seed
mean) at every checkpoint from the stored state means (agg_state_mean) and print its value at 0.9 T and at T, with
the relative drop. The R7 extension rule allows one extension only (to 400,000 updates), so a run whose metric still
falls by more than 5 % between 0.9 T and T at its final budget is reported as "still falling".

Self-check: the metric rebuilt at T must equal the run's own selection_metric_final.mean to 1e-5 relative (the npz
state means are float32, about 1e-7 relative); otherwise the script stops. The largest difference is printed.
A metric below 1e-4 is at numerical zero (variant D) and its relative drop is not meaningful.

Usage: python scripts/study2/partA_convergence.py [--stage tabular] DIR [DIR ...]  (prints a markdown table)
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

DROP = 0.05
FLOOR = 1e-4


def rebuild(meta: dict, agg_sm: np.ndarray) -> np.ndarray:
    """Seed-mean selection metric per checkpoint (run_partA.selection_metric, state means instead of states)."""
    names = meta["state_mean_metrics"]
    mean = np.asarray(agg_sm, dtype=np.float64)[:, 0]     # (metric, head, checkpoint)
    abs_err = mean[names.index("abs_mean_err"), 0]
    heads = meta["heads"]
    if len(heads) > 1:                                    # PDC: base |mean error| and each level's W1 to its target
        parts = [abs_err] + [mean[names.index("w1_own_true"), h] for h in range(1, len(heads))]
        return np.mean(np.stack(parts), axis=0)
    if meta["learner"] in ("mse", "hlgauss"):
        return abs_err
    return mean[names.index("w1"), 0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--stage", default="tabular")
    a = ap.parse_args(argv)
    rows, worst = [], 0.0
    for d in a.dirs:
        for path in sorted(glob.glob(os.path.join(d, f"report_{a.stage}_*_*.json"))):
            meta = json.load(open(path))
            with np.load(path[:-5] + ".npz") as z:
                agg_sm, ck = z["agg_state_mean"], z["checkpoints"]
            m = rebuild(meta, agg_sm)
            own = meta["selection_metric_final"]["mean"]
            rel = abs(m[-1] - own) / max(abs(own), 1e-300)
            if not np.isclose(m[-1], own, rtol=1e-5, atol=1e-12):
                raise SystemExit(f"{path}: rebuilt metric {m[-1]!r} != selection_metric_final {own!r}")
            worst = max(worst, rel if own != 0 else abs(m[-1]))
            T, t09 = int(ck[-1]), int(ck[-2])
            drop = (m[-2] - m[-1]) / m[-2] if m[-2] > 0 else float("nan")
            if m[-1] < FLOOR:
                verdict = "numerical zero"
            elif drop > DROP:
                verdict = "STILL FALLING"
            else:
                verdict = "converged (R7)"
            rows.append((meta["variant"], meta["learner"], meta.get("kappa"), meta["lr"], t09, T, m[-2], m[-1], drop,
                         verdict))
    print("| variant | learner | κ | lr | 0.9T | T | metric 0.9T | metric T | drop | verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.4g} | {r[4]} | {r[5]} | {r[6]:.5g} | {r[7]:.5g} | {r[8]:+.3f} | {r[9]} |")
    n_fall = sum(r[9] == "STILL FALLING" for r in rows)
    print(f"\n{len(rows)} runs; {n_fall} still falling by more than {DROP:.0%} between 0.9 T and T; "
          f"self-check passed for all {len(rows)} (largest relative difference {worst:.1e}).")


if __name__ == "__main__":
    main()
