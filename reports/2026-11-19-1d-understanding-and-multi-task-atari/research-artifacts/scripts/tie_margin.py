"""Tie-rule margin (project.md §6.4 item 1, R-P10) from the first study's Step 2 runs.
For each arm and seed: IQM (25 % trimmed mean) of HNS over the 4 games (score = training return, last 10 % of
agent steps); per arm the SD over its 3 seeds; the margin = median of the 13 SDs. Reference scores: DQN Zoo."""
import csv, json, sys, os
import numpy as np
def trim_mean(x, p):
    x = np.sort(np.asarray(x, float)); k = int(np.floor(p * len(x))); return float(np.mean(x[k:len(x) - k]))
root, manifest = sys.argv[1], sys.argv[2]
REF = {"Breakout": (1.7, 30.5), "Qbert": (163.9, 13455.0), "Seaquest": (68.4, 42054.7), "Asterix": (210.0, 8503.3)}
ARMS = {"mse","twohot","hlgauss","c51","qr"} | {f"pdc-{b}-{l}-{h}" for b in ("mse","hlg") for l in ("c51","qr") for h in ("base","rand")}
rows = [r for r in csv.DictReader(open(manifest)) if not r["expid"].startswith("pdc-x-") and r["arm"] in ARMS and r["used"] == "yes"
        and r["algo"] == "dqn" and r["stack"] == "4" and r["sticky"] == "0.25"]
score = {}
cache = {}
for r in rows:
    import glob
    e, proc = r["path"].split("/")[0], r["path"].split("/")[1]
    hits = glob.glob(os.path.join(root, e, "*", proc, "curves.json"))
    assert len(hits) == 1, (r["path"], hits)
    p = hits[0]
    if p not in cache:
        cache[p] = json.load(open(p))
    c = [c for c in cache[p]["curves"] if c["arm"] == r["arm"] and c["seed"] == int(r["seed"])]
    assert len(c) == 1, (r["arm"], r["seed"], p)
    lo, hi = REF[r["game"]]
    score[(r["arm"], r["game"], int(r["seed"]))] = (c[0]["score_last10"] - lo) / (hi - lo)
arms = sorted({k[0] for k in score}); games = sorted({k[1] for k in score}); seeds = sorted({k[2] for k in score})
print("runs", len(score), "arms", len(arms), "games", games, "seeds", seeds)
sds = {}
for a in arms:
    iqm = [trim_mean([score[(a, g, s)] for g in games], 0.25) for s in seeds]
    sds[a] = float(np.std(iqm, ddof=1))
    print(f"{a:20s} IQM per seed {np.round(iqm, 4)}  sd {sds[a]:.4f}")
m = float(np.median(list(sds.values())))
print("MARGIN (median over arms of seed SD of 4-game IQM HNS):", round(m, 4))
