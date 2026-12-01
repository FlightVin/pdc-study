# Independent: glob run dirs (no manifest), numpy/scipy, hard-coded reference; compare with compare_hns outputs.
import glob, json, os, re, csv
import numpy as np
from scipy.stats import trim_mean
A = "/data/user_data/vineethb/pdc-study/arx/runs"; O = os.path.expanduser("~/ae-pdc/run/hns-arx/out-20261201-0100")
REF = {"breakout": (1.7, 30.5), "qbert": (163.9, 13455.0), "seaquest": (68.4, 42054.7), "asterix": (210.0, 8503.3)}
v = {}
for d in glob.glob(A + "/ars-*-ln-*"):
    m = re.fullmatch(r"ars-(c51|hlgauss|pdc)-ln-(\w+)-s([12])", os.path.basename(d))
    if not m or not os.path.exists(d + "/TRAIN_DONE"): continue
    x = [json.loads(l)["return_raw"] for l in open(d + "/metrics/episodes.jsonl") if l.endswith("\n") and 49_750_000 < json.loads(l)["env_steps"] <= 50_000_000]
    lo, hi = REF[m.group(2)]; v[(m.group(1), m.group(2), m.group(3))] = (np.mean(x), (np.mean(x) - lo) / (hi - lo), len(x))
print("LN runs", len(v), "min episodes", min(n for _, _, n in v.values()))
got = {(r["label"], r["metric"]): r for r in csv.DictReader(open(O + "/cmp/comparison_iqm.csv"))}
pg = {(r["label"], r["game"]): r for r in csv.DictReader(open(O + "/cmp/comparison_per_game.csv")) if r["metric"].startswith("training")}
for meth in ("c51", "hlgauss", "pdc"):
    lab = f"ours {meth} layernorm mean"; met = "training return, last 1M frames (eps 0.01, sticky 0.25)"
    h = [v[(meth, g, s)][1] for g in REF for s in "12"]
    gm = sorted(np.mean([v[(meth, g, s)][1] for s in "12"]) for g in REF)
    print(meth, "run IQM ind", round(trim_mean(h, 0.25), 6), "script", round(float(got[(lab, met)]["iqm_run_level"]), 6),
          "| game IQM ind", round(float(np.mean(gm[1:3])), 6), "script", round(float(got[(lab, met)]["iqm_game_level"]), 6),
          "| max raw diff per game", max(abs(np.mean([v[(meth, g, s)][0] for s in "12"]) - float(pg[(lab, g.capitalize())]["raw_mean"])) for g in REF))
