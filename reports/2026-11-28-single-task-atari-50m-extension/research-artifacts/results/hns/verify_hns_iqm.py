# Independent check: no manifest, no shared code; numpy + scipy.stats.trim_mean; hard-coded reference values.
import glob, json, os, csv, re
import numpy as np
from scipy.stats import trim_mean
A = "/data/user_data/vineethb/pdc-study/arx/runs"
REF = {"breakout": (1.7, 30.5), "qbert": (163.9, 13455.0), "seaquest": (68.4, 42054.7), "asterix": (210.0, 8503.3)}
mine = {}
for d in glob.glob(A + "/ars-*"):
    m = re.fullmatch(r"ars-(c51|hlgauss|pdc)(-ln)?(-ut)?-(\w+)-s([12])", os.path.basename(d))
    if not m or m.group(4) not in REF: continue
    for st in ("0.25", "0.00"):
        f = f"{d}/eval/eval-0050000000-sticky{st}.jsonl"
        if not os.path.exists(f + ".DONE"): continue
        x = np.array([json.loads(l)["return_raw"] for l in open(f)], dtype=np.float64)
        assert x.size == 100
        lo, hi = REF[m.group(4)]
        mine[(os.path.basename(d), st)] = ((x.mean() - lo) / (hi - lo), (m.group(1), "layernorm" if m.group(2) else "plain", "upper_tail" if m.group(3) else "mean"))
rows = list(csv.DictReader(open(os.path.expanduser("~/ae/run/hns/out/hns_per_run.csv"))))
done = [r for r in rows if r["hns"] not in ("", "None")]
diff = max(abs(float(r["hns"]) - mine[(r["run_id"], r["sticky"])][0]) for r in done)
print("per-run: script", len(done), "independent", len(mine), "same keys", {(r["run_id"], r["sticky"]) for r in done} == set(mine), "max |diff|", diff)
agg = [r for r in csv.DictReader(open(os.path.expanduser("~/ae/run/hns/out/hns_iqm.csv"))) if r["complete"] == "True"]
for r in agg:
    v = [h for (k, st), (h, c) in mine.items() if st == r["sticky"] and c == (r["method"], r["arch"], r["behavior"])]
    print(r["game_set"], r["method"], r["arch"], r["behavior"], r["sticky"], "n", len(v), "script IQM", round(float(r["iqm_hns"]), 6), "scipy trim_mean", round(trim_mean(v, 0.25), 6), "|diff|", abs(float(r["iqm_hns"]) - trim_mean(v, 0.25)))
