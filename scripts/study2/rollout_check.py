"""Part A rollout check (project.md §5.2 "Rollout check"; sketch §3).

Per variant and state: W1 and W2 between the empirical law of K Monte Carlo rollouts and the exact ground truth
(GT). This is the estimation error that the Atari diagnostic (project.md §6.7, K = 100) carries. K ∈ {25, 100, 400}
shows the 1/√K scaling; each K is repeated over independent seeds.

Variant T: W1 only (W2 is infinite for t₂ returns); both laws are clipped to the GT grid range, as in the Monte
Carlo check (R3). Sanity line: variant D is deterministic, so its rollout W1 must be at the GT grid's resolution.

Usage: python scripts/study2/rollout_check.py --out DIR [--K 25,100,400] [--seeds 10]
Writes DIR/rollout_check.json (per variant, K: per-state seed means and SDs) and DIR/rollout_check.md (state means).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from pdc_toy1d import gt as G
from pdc_wdist import categorical, empirical, w1, w2

VARIANTS = ("D", "C", "S", "G", "T")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", default="25,100,400")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args(argv)
    Ks = [int(k) for k in a.K.split(",")]
    os.makedirs(a.out, exist_ok=True)
    res, lines = {}, ["| variant | K | W1 state mean (seed SD) | W2 state mean (seed SD) | W1 max over states |",
                      "|---|---|---|---|---|"]
    for v in VARIANTS:
        t0 = time.perf_counter()
        g = G.ground_truth(v)
        lo, hi = g.grid.lo, g.grid.hi
        n = g.probs.shape[0]
        truth = [categorical(g.z, g.probs[s]) for s in range(n)]
        res[v] = {}
        for K in Ks:
            W1 = np.zeros((a.seeds, n))
            W2 = np.full((a.seeds, n), np.nan)
            for sd in range(a.seeds):
                x = G.rollout_estimate(v, K, seed=sd)                  # (n_states, K)
                for s in range(n):
                    e = empirical(np.clip(x[s], lo, hi))
                    W1[sd, s] = w1(truth[s], e)
                    if v != "T":
                        W2[sd, s] = w2(truth[s], e)
            sm1, sm2 = W1.mean(axis=1), W2.mean(axis=1)                # state means per seed
            res[v][str(K)] = dict(
                w1_state=W1.mean(axis=0).tolist(), w1_state_sd=W1.std(axis=0, ddof=1).tolist(),
                w2_state=None if v == "T" else W2.mean(axis=0).tolist(),
                w1_mean=float(sm1.mean()), w1_mean_sd=float(sm1.std(ddof=1)),
                w2_mean=None if v == "T" else float(sm2.mean()),
                w2_mean_sd=None if v == "T" else float(sm2.std(ddof=1)),
                w1_max_state=float(W1.mean(axis=0).max()))
            r = res[v][str(K)]
            w2s = "–" if v == "T" else f"{r['w2_mean']:.4f} ({r['w2_mean_sd']:.4f})"
            lines.append(f"| {v} | {K} | {r['w1_mean']:.4f} ({r['w1_mean_sd']:.4f}) | {w2s} | {r['w1_max_state']:.4f} |")
        res[v]["seconds"] = time.perf_counter() - t0
        print(f"{v}: done in {res[v]['seconds']:.1f} s", flush=True)
    for v in VARIANTS:                                              # 1/sqrt(K) scaling of the state-mean W1
        m = [res[v][str(K)]["w1_mean"] for K in Ks]
        res[v]["w1_ratio_successive_K"] = [m[i] / m[i + 1] if m[i + 1] > 0 else None for i in range(len(m) - 1)]
    lines.append("")
    lines.append("Ratio of state-mean W1 between successive K (1/√K scaling predicts "
                 + ", ".join(f"{np.sqrt(Ks[i + 1] / Ks[i]):.2f}" for i in range(len(Ks) - 1)) + "):")
    for v in VARIANTS:
        lines.append(f"- {v}: " + ", ".join("–" if x is None else f"{x:.2f}" for x in res[v]["w1_ratio_successive_K"]))
    lines.append(f"\nSanity (D is deterministic): max state W1 at K = {Ks[-1]}: "
                 f"{res['D'][str(Ks[-1])]['w1_max_state']:.2e} (GT grid spacing 0.001).")
    res["meta"] = dict(K=Ks, seeds=a.seeds, rng="gt._rng(seed, state, 2)", t_clip="grid range")
    with open(os.path.join(a.out, "rollout_check.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(a.out, "rollout_check.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
