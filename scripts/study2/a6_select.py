"""A6 control (DECISIONS 2026-11-20 05:35): choose each base learner's step size by MEAN ERROR on the selection seeds.

Reads the raw sweep tables written by `run_partA --phase sweep` (RAW/sweep_tabular_<V>_<learner>.npz), measures each
step size's base mean error with run_partA.measure (state mean of |mean error|, seed mean over the selection seeds,
last checkpoint), and prints the step size with the lowest value, with "low"/"high" when it is a grid edge.

Usage: python scripts/study2/a6_select.py --variant V --learner L --raw RAW --gt GT_NPZ  ->  prints "lr=<x> edge=<e>"
and writes RAW/a6_select_<V>_<L>.json with the full per-step-size table.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from pdc_toy1d import run_partA as RP
from pdc_toy1d.heads import LEARNERS, make_support


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--learner", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--gt", required=True)
    a = ap.parse_args(argv)
    np.seterr(over="ignore", invalid="ignore")
    sup = make_support(a.variant)
    gtc = RP.GTContext(a.variant, a.gt, sup)
    with np.load(os.path.join(a.raw, f"sweep_tabular_{a.variant}_{a.learner}.npz")) as z:
        lrs, seeds, table = np.asarray(z["lrs"], float), np.asarray(z["sel_seeds"]), z["table_base"]
    assert table.shape[1:3] == (lrs.size, seeds.size), (table.shape, lrs.size, seeds.size)
    table = table.reshape(table.shape[0], lrs.size * seeds.size, *table.shape[3:])
    meas = RP.measure(LEARNERS[a.learner], sup, [table], gtc, mode="selection")
    me = np.mean(np.abs(meas["mean_err"][-1, :, 0, :]), axis=-1).reshape(lrs.size, seeds.size).mean(1)
    w1 = np.mean(meas["w1"][-1, :, 0, :], axis=-1).reshape(lrs.size, seeds.size).mean(1)
    me = np.where(np.isfinite(me), me, np.inf)
    i = int(np.argmin(me))
    edge = "low" if lrs[i] == lrs.min() else ("high" if lrs[i] == lrs.max() else "no")
    out = dict(variant=a.variant, learner=a.learner, lrs=lrs.tolist(), mean_err=me.tolist(), w1=w1.tolist(),
               chosen_lr=float(lrs[i]), edge=edge, rule="min over step sizes of the seed-mean state-mean |mean error|")
    with open(os.path.join(a.raw, f"a6_select_{a.variant}_{a.learner}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"lr={lrs[i]!r} edge={edge}")


if __name__ == "__main__":
    main()
