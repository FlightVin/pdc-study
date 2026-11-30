"""Independent check of compare_hns.py (different code: numpy + scipy.stats.trim_mean; reads the raw Dopamine JSON files
and the extracted JSONs directly; hard-coded DQN Zoo reference values)."""
import json, csv, sys, os
import numpy as np
from scipy.stats import trim_mean
C, OUT = sys.argv[1], sys.argv[2]
REF = {"Breakout": (1.7, 30.5), "Qbert": (163.9, 13455.0), "Seaquest": (68.4, 42054.7), "Asterix": (210.0, 8503.3)}
h = lambda g, x: (x - REF[g][0]) / (REF[g][1] - REF[g][0])
got = {(r["label"], r["metric"]): r for r in csv.DictReader(open(OUT + "/comparison_iqm.csv"))}
def show(name, key, mine, col):
    v = float(got[key][col]); print(f"{name:45s} script {v:.6f} independent {mine:.6f} |diff| {abs(v - mine):.2e}")
# 1. Dopamine JAX C51 run-level from the raw data files (iteration 199)
v = []
for g in REF:
    j = json.load(open(f"{C}/raw/dopamine/{g.lower()}_CNN.json"))
    v += [h(g, x["Value"]) for x in j if x["Agent"] == "C51" and x["Iteration"] == 199]
show("Dopamine C51 run-level (20)", ("Dopamine JAX C51 (Nature CNN)", "training return, last 1M frames (eps 0.01, sticky 0.25), 200M frames"), trim_mean(v, 0.25), "iqm_run_level")
# 2. multi-task 500k sticky HL-Gauss run-level
M = json.load(open(C + "/pdc_study_multitask_extracted.json"))["records_study2_multitask"]
v = [h(r["game"], r["raw_mean_return"]) for r in M if r["condition"] == "s2-500k-sticky" and r["design"] == "hl" and r["game"] in REF]
show("multi-task 500k sticky HL run-level (%d)" % len(v), ("pdc-study multi-task s2-500k-sticky hl lr 0.0001", "eval, 10 ep, final; 500k steps = 2M frames per game (52M total, 26 games)"), trim_mean(v, 0.25), "iqm_run_level")
# 3. ours plain C51 training return run-level
T = [r for r in csv.DictReader(open(OUT + "/train_last_iter.csv")) if r["method"] == "c51" and r["arch"] == "plain" and r["behavior"] == "mean" and r["game"] in REF]
v = [h(r["game"], float(r["mean_train_return_last_iter"])) for r in T]
show("ours C51 plain training-return run-level (%d)" % len(v), ("ours c51 plain mean", "training return, last 1M frames (eps 0.01, sticky 0.25)"), trim_mean(v, 0.25), "iqm_run_level")
# 4. MuZero Table S1 game-level (middle two of four)
P = json.load(open(C + "/published_extracted.json"))["records"]
v = sorted(h(r["game"], r["raw_score"]) for r in P if r["source"] == "schrittwieser2020_muzero" and r["table"].startswith("Table S1") and r["game"] in REF)
show("MuZero S1 game-level (%d)" % len(v), ("schrittwieser2020_muzero MuZero [Table S1 (30 no-op starts)]", "evaluation, Table S1 (30 no-op starts)"), float(np.mean(v[1:3])), "iqm_game_level")
# 5. ours HL-Gauss plain eval sticky 0.25 game-level from seed means
E = [r for r in csv.DictReader(open(OUT + "/comparison_per_value.csv")) if r["label"] == "ours hlgauss plain mean" and r["metric"].startswith("eval sticky 0.25")]
gm = sorted(np.mean([h(g, float(r["raw"])) for r in E if r["game"] == g]) for g in REF)
show("ours HL plain eval 0.25 game-level", ("ours hlgauss plain mean", "eval sticky 0.25, 100 ep, final 50M"), float(np.mean(gm[1:3])), "iqm_game_level")
