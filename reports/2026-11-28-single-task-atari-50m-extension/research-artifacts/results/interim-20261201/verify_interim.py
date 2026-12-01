# Independent check of the 2026-12-01 interim analysis outputs. No manifest, no shared code: run directories found by
# name; numpy + scipy.stats.trim_mean; hard-coded DQN Zoo reference values. Usage: python verify_interim.py OUT_DIR
import glob, json, os, re, csv, sys
import numpy as np
from scipy.stats import trim_mean

A = "/data/user_data/vineethb/pdc-study/arx/runs"
O = sys.argv[1]
REF = {"breakout": (1.7, 30.5), "qbert": (163.9, 13455.0), "seaquest": (68.4, 42054.7), "asterix": (210.0, 8503.3)}
RX = re.compile(r"ars-(c51|hlgauss|pdc)(-ln)?(-ut)?-(breakout|qbert|seaquest|asterix)-s([12])")


def ident(d):
    m = RX.fullmatch(os.path.basename(d))
    if not m:
        return None
    return dict(method=m.group(1), arch="layernorm" if m.group(2) else "plain", behavior="upper_tail" if m.group(3) else "mean",
                game=m.group(4), seed=int(m.group(5)))


def evals(d, step, st):
    f = f"{d}/eval/eval-{step:010d}-sticky{st}.jsonl"
    if not os.path.exists(f + ".DONE"):
        return None
    return np.array([json.loads(l)["return_raw"] for l in open(f) if l.endswith("\n")], dtype=np.float64)


runs = {}
for d in glob.glob(A + "/ars-*"):
    i = ident(d)
    if i and os.path.exists(d + "/TRAIN_DONE") and os.path.exists(d + "/EVAL_DONE"):
        runs[os.path.basename(d)] = (d, i)
print("finished runs found by name:", len(runs), {b: sum(1 for _, i in runs.values() if i["behavior"] == b) for b in ("mean", "upper_tail")})

# 1. per-run HNS and IQMs
hns = {}
for rid, (d, i) in runs.items():
    for st in ("0.25", "0.00"):
        x = evals(d, 50_000_000, st)
        assert x is not None and x.size == 100, (rid, st)
        lo, hi = REF[i["game"]]
        hns[(rid, st)] = (x.mean() - lo) / (hi - lo)
rows = [r for r in csv.DictReader(open(f"{O}/hns/hns_per_run.csv")) if r["hns"] not in ("", "None")]
print("1. per-run HNS: script", len(rows), "independent", len(hns), "same keys", {(r["run_id"], r["sticky"]) for r in rows} == set(hns),
      "max |diff|", max(abs(float(r["hns"]) - hns[(r["run_id"], r["sticky"])]) for r in rows))
for r in csv.DictReader(open(f"{O}/hns/hns_iqm.csv")):
    if r["complete"] != "True":
        print("   incomplete:", r["game_set"], r["method"], r["arch"], r["behavior"], r["sticky"])
        continue
    v = [h for (rid, st), h in hns.items() if st == r["sticky"] and (runs[rid][1]["method"], runs[rid][1]["arch"], runs[rid][1]["behavior"]) == (r["method"], r["arch"], r["behavior"])]
    print(f"   IQM {r['game_set']} {r['method']} {r['arch']} {r['behavior']} {r['sticky']} n={len(v)} script {float(r['iqm_hns']):.6f} independent {trim_mean(v, 0.25):.6f} |diff| {abs(float(r['iqm_hns']) - trim_mean(v, 0.25)):.1e}")

# 2. training return, last 1M frames, all finished runs; compare per game and IQMs with compare_hns outputs
tr = {}
for rid, (d, i) in runs.items():
    x = [json.loads(l)["return_raw"] for l in open(d + "/metrics/episodes.jsonl")
         if l.endswith("\n") and 49_750_000 < json.loads(l)["env_steps"] <= 50_000_000]
    tr[rid] = (float(np.mean(x)), len(x))
got = {(r["label"], r["metric"]): r for r in csv.DictReader(open(f"{O}/cmp/comparison_iqm.csv"))}
pg = {(r["label"], r["game"]): r for r in csv.DictReader(open(f"{O}/cmp/comparison_per_game.csv")) if r["metric"].startswith("training")}
met = "training return, last 1M frames (eps 0.01, sticky 0.25)"
print("2. training return: runs", len(tr), "min episodes in window", min(n for _, n in tr.values()))
for cond in sorted({(i["method"], i["arch"], i["behavior"]) for _, i in runs.values()}):
    lab = f"ours {cond[0]} {cond[1]} {cond[2]}"
    rs = [(rid, i) for rid, (_, i) in runs.items() if (i["method"], i["arch"], i["behavior"]) == cond]
    h = [(tr[rid][0] - REF[i["game"]][0]) / (REF[i["game"]][1] - REF[i["game"]][0]) for rid, i in rs]
    gm = sorted(np.mean([(tr[rid][0] - REF[g][0]) / (REF[g][1] - REF[g][0]) for rid, i in rs if i["game"] == g]) for g in REF)
    raw = max(abs(np.mean([tr[rid][0] for rid, i in rs if i["game"] == g]) - float(pg[(lab, g.capitalize())]["raw_mean"])) for g in REF)
    k = got.get((lab, met))
    print(f"   {lab:32s} n={len(h)} run IQM ind {trim_mean(h, 0.25):.6f} script {float(k['iqm_run_level']):.6f} | game IQM ind {np.mean(gm[1:3]):.6f} script {float(k['iqm_game_level']):.6f} | max raw diff {raw:.2e}")

# 3. behavior effects: 50M and last-5M differences, recomputed from raw evaluation files
late_steps = list(range(45_250_000, 50_000_001, 250_000))
def late(d, st):
    v = [evals(d, s, st) for s in late_steps]
    assert all(x is not None for x in v), d
    return float(np.mean([x.mean() for x in v]))
be = list(csv.DictReader(open(f"{O}/behavior/behavior_effects.csv")))
md = 0.0; ml = 0.0; n = 0; cons_bad = []
for r in be:
    if r["complete"] != "True" or "effect" in r["method"]:
        continue
    m = r["method"].lower(); ln = "-ln" if r["arch"] == "layernorm" else ""
    fin = {}
    for s in (1, 2):
        for st in ("0.25", "0.00"):
            u = f"{A}/ars-{m}{ln}-ut-{r['game'].lower()}-s{s}"; b = f"{A}/ars-{m}{ln}-{r['game'].lower()}-s{s}"
            dfin = evals(u, 50_000_000, st).mean() - evals(b, 50_000_000, st).mean(); fin[(s, st)] = dfin
            md = max(md, abs(dfin - float(r[f"d_final_s{s}_{st}"])))
            if st == "0.25":
                ml = max(ml, abs((late(u, st) - late(b, st)) - float(r[f"d_late_s{s}_{st}"])))
            n += 1
    sg = {np.sign(v) for v in fin.values()}
    mine = f"yes, {'+' if sg == {1.0} else '-'}" if len(sg) == 1 and 0 not in sg else "no"
    if mine != r["final_consistent"]:
        cons_bad.append((r["arch"], r["game"], r["method"], mine, r["final_consistent"]))
print("3. behavior effects: values", n, "max |50M diff - script|", f"{md:.2e}", "max |last-5M diff - script|", f"{ml:.2e}", "consistency mismatches", cons_bad)

# 4. behavior counters: share of greedy actions changed by the bonus, from TRAIN_DONE
bc = list(csv.DictReader(open(f"{O}/behavior/behavior_counters.csv")))
mx = 0.0
for r in bc:
    c = json.load(open(f"{A}/{r['run_id']}/TRAIN_DONE"))["counters"]
    if c.get("greedy_changed_by_bonus") is None:
        continue
    mx = max(mx, abs(c["greedy_changed_by_bonus"] / c["greedy_actions"] - float(r["changed_share"])))
print("4. behavior counters rows", len(bc), "max |share diff|", mx)
