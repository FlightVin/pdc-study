"""Support and normalization diagnostics per run and evaluation point (project.md §14), from diag.jsonl (diag3/v1).

Usage (from research-artifacts/): python3 -I scripts/diag_summary.py data/live results
Writes results/diag_summary.csv and results/diag_summary.md. Columns:
- gbar: reward-scale normalizer applied at that point (rewards are divided by it; floor 1.0).
- y p50 / p90 / max: the normalized 3-step target value (C51: projected target mean before projection; HL-Gauss: the
  target y before clipping), over 1,024 replay windows. The support is [-10, 10].
- out-of-support: C51 fraction of states whose target mass falls above / below the support; HL-Gauss fraction of
  targets clipped to the support.
- pred std: mean standard deviation of the predicted distribution (greedy action).
- top1-top2: mean gap between the best and second-best action value.
- feat erank, dormant: feature effective rank and dormant-unit fraction (tau 0.025).
- grad l2: mean global gradient L2 norm per 256-window chunk; nonfinite: count of non-finite values (grads + params).
"""
import csv
import glob
import json
import os
import sys


def main(data_dir, res_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(data_dir, "dms-*", "*", "dms-*", "s*-lr*", "diag.jsonl"))):
        run = f.split(os.sep)[-3]
        for line in open(f):
            if not line.strip():
                continue
            d = json.loads(line)
            h = d["heads"]["main"]
            if "c51_coverage" in h:
                y = h["c51_coverage"]["mean_before"]
                above, below = h["c51_coverage"]["frac_states_above"], h["c51_coverage"]["frac_states_below"]
                oos = f"{above:.3f} / {below:.3f}"
            elif "hl_clip" in h:
                y = h["hl_clip"]["y"]
                oos = f"clip {h['hl_clip']['clip_frac']:.3f}"
            else:
                y, oos = h["target_mean_a0"], "n/a"
            nonfinite = sum(v.get("nonfinite", 0) for v in d["grads"].values() if isinstance(v, dict)) + \
                sum(v.get("nonfinite", 0) for v in d["params"].values() if isinstance(v, dict))
            rows.append({
                "run": run, "step": d["step"], "family": d["family"], "net": d["net"],
                "gbar": f"{d['gbar']['applied'][0]:.1f}",
                "y_p50": f"{y['p50']:.2f}", "y_p90": f"{y['p90']:.2f}", "y_max": f"{y['max']:.2f}",
                "out_of_support": oos,
                "pred_std": f"{h['spread']['std_greedy']['mean']:.3f}",
                "top1_minus_top2": f"{d['values']['top1_minus_top2']['mean']:.4f}",
                "feat_erank": f"{d['features']['erank']:.1f}", "dormant": f"{d['features']['dormant_frac']:.3f}",
                "grad_l2": f"{d['grads']['all']['l2_mean']:.4f}", "nonfinite": nonfinite,
                "pdc": "yes" if d.get("pdc") else "",
            })
    os.makedirs(res_dir, exist_ok=True)
    cols = list(rows[0]) if rows else []
    with open(os.path.join(res_dir, "diag_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    md = ["# Support and normalization diagnostics", "",
          "One row per run and evaluation point (1,024 replay windows; definitions in `scripts/diag_summary.py`).",
          "Support [-10, 10]. out-of-support: C51 above / below fraction of states; HL-Gauss clipped fraction.", "",
          "| run | step | gbar | y p50 | y p90 | y max | out-of-support | pred std | top1−top2 | erank | dormant | grad l2 | nonfinite |",
          "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['run']} | {r['step']:,} | {r['gbar']} | {r['y_p50']} | {r['y_p90']} | {r['y_max']} | "
                  f"{r['out_of_support']} | {r['pred_std']} | {r['top1_minus_top2']} | {r['feat_erank']} | "
                  f"{r['dormant']} | {r['grad_l2']} | {r['nonfinite']} |")
    open(os.path.join(res_dir, "diag_summary.md"), "w").write("\n".join(md) + "\n")
    print(f"diag rows: {len(rows)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
