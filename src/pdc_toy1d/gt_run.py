"""Write the exact ground truth of one chain variant to disk (project.md §5.2; brief p1d-chain).

Usage::

    python -m pdc_toy1d.gt_run --variant C --out <dir> [--n-episodes 1000000] [--seed 0] [--kmax 8] [--max-mb 50]

Writes ``<dir>/gt_<V>.npz`` (per-state GT laws, level-k laws with the true V, outside masses, summaries) and
``<dir>/gt_<V>.json`` (parameters, summaries, the Monte Carlo check, timings).

Size rule: the npz always holds the GT laws. It also holds the full level-k laws when GT plus level-k laws fit in
``--max-mb`` (raw float64 bytes); otherwise it keeps only their summaries (mean, sd, quantiles, W1 to the GT,
outside mass), and ``level_k_stored`` is False. The laws can be recomputed in seconds with
:func:`pdc_toy1d.gt.level_k_laws`. With the defaults this applies to T only (its 400,001-atom grid).
"""
# SPEC-QUESTION: the brief asks for level-k laws in the npz and an npz under ~50 MB. For T (400,001 atoms) the GT
# alone is 64 MB raw (53.7 MB compressed) and the level-k laws 512 MB, so T keeps the GT only (see the size rule).
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import numpy as np

from .chain import VARIANTS, make_variant, true_values
from .gt import KMAX, ground_truth, law_mean, law_quantiles, law_sd, level_k_laws, mc_check

QS = (0.1, 0.5, 0.9)


def run(variant: str, out_dir: str, n_episodes: int = 10 ** 6, seed: int = 0, kmax: int = KMAX,
        max_mb: float = 50.0) -> dict:
    """Compute GT, level-k laws (true V) and the Monte Carlo check for ``variant``; write npz and json."""
    os.makedirs(out_dir, exist_ok=True)
    p = make_variant(variant)
    V = true_values(p)

    gt = ground_truth(p)
    z = gt.z
    lk = level_k_laws(p, V, kmax=kmax, grid=gt.grid)
    lk_w1 = lk.w1_to(gt)
    mc = mc_check(p, n_episodes=n_episodes, seed=seed, gt=gt)

    raw_mb = (gt.probs.nbytes + lk.probs.nbytes) / 1e6
    store_lk = raw_mb <= max_mb
    arrays = dict(
        z=z, delta=np.float64(gt.grid.delta), gamma=np.float64(p.gamma), true_values=V,
        gt=gt.probs, gt_outside=gt.outside, gt_outside_cum=gt.outside_cum, gt_iterations=gt.iterations,
        gt_mean=gt.mean(), gt_sd=gt.sd(), gt_q=gt.quantiles(QS),
        lk_outside=lk.outside, lk_outside_cum=lk.outside_cum, lk_w1_to_gt=lk_w1,
        lk_mean=law_mean(lk.probs, z), lk_sd=law_sd(lk.probs, z), lk_q=law_quantiles(lk.probs, z, QS),
        level_k_stored=np.bool_(store_lk),
        mc_w1=np.array([r["w1"] for r in mc["per_state"]]),
        mc_se=np.array([r["se"] for r in mc["per_state"]]),
        mc_passed=np.array([r["passed"] for r in mc["per_state"]]),
    )
    if store_lk:
        arrays["level_k"] = lk.probs
    npz_path = os.path.join(out_dir, f"gt_{p.name}.npz")
    np.savez_compressed(npz_path, **arrays)

    gt_mean = arrays["gt_mean"]
    info = dict(
        variant=p.name,
        params=dataclasses.asdict(p),
        grid=dict(delta=gt.grid.delta, half_width=gt.grid.half_width, size=gt.grid.size),
        true_values=V.tolist(),
        gt=dict(
            mean=gt_mean.tolist(), sd=arrays["gt_sd"].tolist(), quantiles=dict(zip(map(str, QS),
                                                                                  arrays["gt_q"].T.tolist())),
            outside=gt.outside.tolist(), outside_cum=gt.outside_cum.tolist(),
            max_outside_cum=float(gt.outside_cum.max()),
            iterations=gt.iterations.tolist(),
            max_abs_mean_minus_true_value=float(np.max(np.abs(gt_mean - V))),
            mass_error=float(np.max(np.abs(gt.probs.sum(axis=1) - 1.0))),
        ),
        level_k=dict(
            kmax=kmax, V="true_values", stored_in_npz=bool(store_lk), raw_mb=round(raw_mb, 3), max_mb=max_mb,
            w1_to_gt=lk_w1.tolist(), max_outside_cum=float(lk.outside_cum.max()),
        ),
        mc_check=mc,
        seconds=dict(gt=gt.seconds, level_k=lk.seconds, mc=mc["seconds"]),
        npz=dict(file=os.path.basename(npz_path), bytes=os.path.getsize(npz_path)),
    )
    with open(os.path.join(out_dir, f"gt_{p.name}.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--n-episodes", type=int, default=10 ** 6, help="Monte Carlo episodes per state")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kmax", type=int, default=KMAX)
    ap.add_argument("--max-mb", type=float, default=50.0, help="raw-size budget for GT + level-k laws in the npz")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    info = run(a.variant, a.out, n_episodes=a.n_episodes, seed=a.seed, kmax=a.kmax, max_mb=a.max_mb)
    mc = info["mc_check"]
    print(f"gt_run {info['variant']}: grid {info['grid']['size']} atoms; max |mean - V| "
          f"{info['gt']['max_abs_mean_minus_true_value']:.2e}; max outside_cum {info['gt']['max_outside_cum']:.2e}; "
          f"MC n={mc['n_episodes']} all_passed={mc['all_passed']} max W1 {mc['max_w1']:.4f}; "
          f"level_k stored={info['level_k']['stored_in_npz']}; npz {info['npz']['bytes'] / 1e6:.1f} MB; "
          f"{time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
