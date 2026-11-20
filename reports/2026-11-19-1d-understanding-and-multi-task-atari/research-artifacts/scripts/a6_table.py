"""Build the A6 control table (report 00 §6.3) from harvested files and the a6_extract.sh output.

Usage: python3 -I a6_table.py CELLS_JSON A6_DIR READING_A6_JSON
  CELLS_JSON: the JSON line printed by a6_extract.sh (per cell: abs_mean_err and w1 as [mean, lo, hi], last checkpoint)
  A6_DIR: results/p1d-a-a6/a6 (a6_select_<V>_<L>.json per cell); READING_A6_JSON: results/p1d-a-reading/reading/partA_reading_a6.json
"""
import json, sys
cells = json.load(open(sys.argv[1]))["cells"]; base = sys.argv[2]; r5 = json.load(open(sys.argv[3]))
print("| variant | learner | κ | R5 lr | A6 lr (edge) | sel. mean err at A6 lr | report mean err [95 % CI] (10 seeds) | its W1 | ratio to MSE |")
print("|---|---|---|---|---|---|---|---|---|")
for V in "CSGT":
    mse = cells[f"{V}/mse_k1/agg_report_tabular_{V}_mse.npz"]["abs_mean_err"][0]
    for T, L, K in (("mse_k1", "mse", 1.0), ("c51_k1", "c51", 1.0), ("pc51_k1", "pc51", 1.0), ("qr_k1", "qr", 1.0), ("qr_k0.01", "qr", 0.01)):
        sel = json.load(open(f"{base}/{V}/{T}/a6_select_{V}_{L}.json"))
        i = sel["lrs"].index(sel["chosen_lr"]); c = cells[f"{V}/{T}/agg_report_tabular_{V}_{L}.npz"]
        k5 = r5.get(f"{V}/{L}/{K}")
        r5lr = f"{k5['r5_lr']:.3g}" if k5 else "?"
        m, lo, hi = c["abs_mean_err"]
        print(f"| {V} | {L} | {K:g} | {r5lr} | {sel['chosen_lr']:.3g} ({sel['edge']}) | {sel['mean_err'][i]:.4f} | "
              f"{m:.4f} [{lo:.4f}, {hi:.4f}] | {c['w1'][0]:.3f} | {m / mse:.2f} |")
