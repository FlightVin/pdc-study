"""Part A reading checks on the cluster arrays (report 00 §6.3–§6.4; predictions A2, A4, A6).

1. A2 (variant C): per state and PDC level k, the learned level's W1 to the full return (seed mean, last checkpoint)
   against the prediction W1 = γ^(10 − s) for s ≤ 10 − k and 0 for s ≥ 11 − k (the level-k law is a point mass at
   the mean while the coin lies beyond k steps).
2. A4 (all variants): per state, MSE's W1 to the GT against the GT's mean absolute deviation around the true value,
   E|X − V(s)|.
3. A6 (variants C, S, G, T): each base learner's mean error (state mean of |mean error|, seed mean over the selection
   seeds 0–2, at the last sweep checkpoint) for every swept step size, recomputed from the raw sweep tables with
   run_partA.measure; the step size that minimises it; and the R5-selected step size for comparison. The literature
   cells of A6 compare methods at their own best step size for the mean, which R5 does not select for W1-selected
   heads.

Usage: python scripts/study2/partA_reading.py --tab DIR --raw DIR --gt DIR --out DIR
  --tab: p1d-a-tab200 results tree (<V>/partA[_k001]/report_*.json/.npz); --raw: $S2/p1d/raw; --gt: $S2/p1d/gt200.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from pdc_toy1d import run_partA as RP
from pdc_toy1d.chain import make_variant
from pdc_toy1d.heads import LEARNERS, make_support


def a2(tab: str) -> list:
    gamma = float(make_variant("C").gamma)
    lines = ["## A2 — variant C, learned level k against the full return (W1 per state)", "",
             "| learner | κ | level | max over states \\|W1 − prediction\\| | state of the max | W1 at s = 0 (pred.) | "
             "max W1 at s ≥ 11 − k (pred. 0) |", "|---|---|---|---|---|---|---|"]
    for sub in ("partA", "partA_k001"):
        for path in sorted(glob.glob(os.path.join(tab, "C", sub, "report_tabular_C_pdc_*.json"))):
            meta = json.load(open(path))
            with np.load(path[:-5] + ".npz") as z:
                agg = z["agg"]
            w1 = agg[meta["metrics"].index("w1"), 0, :, -1, :]                  # (H, N) seed mean, last ckpt
            N = w1.shape[1]
            for h, name in enumerate(meta["heads"]):
                if name == "base":
                    continue
                k = int(name[1:])
                pred = np.array([gamma ** (10 - s) if s <= 10 - k else 0.0 for s in range(N)])
                dev = np.abs(w1[h] - pred)
                tail = w1[h][max(0, 11 - k):]
                lines.append(f"| {meta['learner']} | {meta.get('kappa')} | L{k} | {dev.max():.4f} | {int(dev.argmax())} | "
                             f"{w1[h][0]:.4f} ({pred[0]:.4f}) | {tail.max():.4f} |")
    return lines


def a4(tab: str, gtdir: str) -> list:
    lines = ["", "## A4 — MSE: W1 to the GT against the GT's mean absolute deviation (per state)", "",
             "| variant | max \\|W1 − MAD\\| | max relative | mean W1 | mean MAD |", "|---|---|---|---|---|"]
    for v in ("D", "C", "S", "G", "T"):
        path = os.path.join(tab, v, "partA", f"report_tabular_{v}_mse.json")
        meta = json.load(open(path))
        with np.load(path[:-5] + ".npz") as z:
            w1 = z["agg"][meta["metrics"].index("w1"), 0, 0, -1, :]
        with np.load(os.path.join(gtdir, f"gt_{v}.npz")) as g:
            zz, P, V = np.asarray(g["z"], float), np.asarray(g["gt"], float), np.asarray(g["true_values"], float)
        mad = np.array([np.sum(P[s] * np.abs(zz - V[s])) for s in range(P.shape[0])])
        rel = np.where(mad > 1e-9, np.abs(w1 - mad) / np.maximum(mad, 1e-9), 0.0)
        lines.append(f"| {v} | {np.abs(w1 - mad).max():.4f} | {rel.max():.3f} | {w1.mean():.4f} | {mad.mean():.4f} |")
    return lines


def a6(tab: str, raw: str, gtdir: str) -> tuple:
    lines = ["", "## A6 — base mean error per swept step size (selection seeds 0–2, last sweep checkpoint)", "",
             "| variant | learner | κ | R5-selected lr | mean error at R5 lr | lr with the lowest mean error | its mean "
             "error | its W1 | edge? |", "|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for v in ("C", "S", "G", "T"):
        sup = RP.make_support(v) if hasattr(RP, "make_support") else make_support(v)
        gtc = RP.GTContext(v, os.path.join(gtdir, f"gt_{v}.npz"), sup)
        for name, sub, rawsub in (("mse", "partA", f"tab200_{v}"), ("c51", "partA", f"tab200_{v}"),
                                  ("pc51", "partA", f"tab200_{v}"), ("qr", "partA", f"tab200_{v}"),
                                  ("qr", "partA_k001", f"tab200_{v}_k001")):
            sw = json.load(open(os.path.join(tab, v, sub, f"sweep_tabular_{v}_{name}.json")))
            with np.load(os.path.join(raw, rawsub, f"sweep_tabular_{v}_{name}.npz")) as z:
                lrs, seeds, table = np.asarray(z["lrs"]), np.asarray(z["sel_seeds"]), z["table_base"]
            # raw sweep tables are (n_ck, n_lr, n_seed, N, ...): flatten step size (major) and seed (minor)
            assert table.shape[1:3] == (lrs.size, seeds.size), (table.shape, lrs.size, seeds.size)
            table = table.reshape(table.shape[0], lrs.size * seeds.size, *table.shape[3:])
            meas = RP.measure(LEARNERS[name], sup, [table], gtc, mode="selection")
            me = np.mean(np.abs(meas["mean_err"][-1, :, 0, :]), axis=-1).reshape(lrs.size, seeds.size).mean(1)
            w1 = np.mean(meas["w1"][-1, :, 0, :], axis=-1).reshape(lrs.size, seeds.size).mean(1)
            me = np.where(np.isfinite(me), me, np.inf)
            i = int(np.argmin(me))
            j = int(np.argmin(np.abs(lrs - sw["chosen_lr"])))
            edge = "low" if i == 0 else ("high" if i == lrs.size - 1 else "no")
            key = f"{v}/{name}/{sw['kappa']}"
            out[key] = dict(lrs=lrs.tolist(), mean_err=me.tolist(), w1=w1.tolist(), r5_lr=float(sw["chosen_lr"]),
                            best_mean_lr=float(lrs[i]), edge=edge)
            lines.append(f"| {v} | {name} | {sw['kappa']} | {sw['chosen_lr']:.4g} | {me[j]:.4f} | {lrs[i]:.4g} | "
                         f"{me[i]:.4f} | {w1[i]:.4f} | {edge} |")
    return lines, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tab", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    np.seterr(over="ignore", invalid="ignore")
    os.makedirs(a.out, exist_ok=True)
    lines = a2(a.tab) + a4(a.tab, a.gt)
    l6, j6 = a6(a.tab, a.raw, a.gt)
    lines += l6
    with open(os.path.join(a.out, "partA_reading.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "partA_reading_a6.json"), "w") as fh:
        json.dump(j6, fh, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
