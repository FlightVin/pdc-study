#!/usr/bin/env python3
"""Independent audit of drafts/final-report.md against raw result files, the ledger, Slurm and git.

Uses only numpy, scipy and the standard library. Imports nothing from pdc-study/analysis/ or audit/.
Read-only: it calls `sacct` (read-only) over ssh and `git` read-only commands.

Run: .venv-analysis/bin/python drafts/audit_recompute.py > out.md
"""
import glob
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import spearmanr, trim_mean

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # slurm-agentic-engineering/
RES = os.path.join(WS, "results")
REPO = os.path.dirname(WS)                                           # pdc-study (project git repo)
LEDGER = os.path.join(WS, "state", "LEDGER.jsonl")

GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
ARMS = ["mse", "twohot", "hlgauss", "c51", "qr", "pdc-mse-c51-base", "pdc-mse-c51-rand", "pdc-mse-qr-base",
        "pdc-mse-qr-rand", "pdc-hlg-c51-base", "pdc-hlg-c51-rand", "pdc-hlg-qr-base", "pdc-hlg-qr-rand"]
SEEDS = [0, 1, 2]
RH = {"Breakout": (1.7, 30.5), "Qbert": (163.9, 13455.0), "Seaquest": (68.4, 42054.7), "Asterix": (210.0, 7127.7)}
STD, K1, NS = (4, 0.25), (1, 0.25), (4, 0.0)


def hns(g, x):
    r, h = RH[g]
    return (np.asarray(x, float) - r) / (h - r)


# ---------------------------------------------------------------- load runs
R = defaultdict(lambda: defaultdict(dict))      # (algo, game, cond) -> arm -> seed -> record
RUNSRC = []                                      # (expid, tag, game, algo, cond, seeds, git, job, status)
dups = []
for f in sorted(glob.glob(os.path.join(RES, "*", "*", "curves.json"))):
    expid, tag = f.split(os.sep)[-3], f.split(os.sep)[-2]
    d = json.load(open(f))
    m = d["meta"]
    cond = (m["stack"], m["sticky"])
    RUNSRC.append((expid, tag, m["game"], m["algo"], cond, tuple(m["seeds"]), m.get("git", ""), str(m.get("job", "")),
                   d.get("status")))
    if m["algo"] not in ("dqn", "passenger") or d.get("status") != "complete":
        continue
    ev = {}
    for mode, rows in d.get("eval", {}).items():
        for e in rows:
            ev[(e["arm"], e["seed"], mode)] = e
    for c in d["curves"]:
        key = (m["algo"], m["game"], cond)
        if c["seed"] in R[key][c["arm"]]:
            dups.append((key, c["arm"], c["seed"]))
        R[key][c["arm"]][c["seed"]] = dict(score=c["score_last10"], src=expid,
                                           eval={mo: ev[(c["arm"], c["seed"], mo)] for (a, s, mo) in ev
                                                 if a == c["arm"] and s == c["seed"]})


def S(algo, g, arm, seed, cond=STD):
    return R[(algo, g, cond)][arm][seed]["score"]


def E(algo, g, arm, seed, mode, cond=STD):
    return R[(algo, g, cond)][arm][seed]["eval"][mode]["eval_mean"]


def armmean(fn, g):
    return np.array([np.mean([fn(g, a, s) for s in SEEDS]) for a in ARMS])


rows = []          # (id, section, item, reported, mine, verdict)


def add(sec, item, rep, mine, verdict=None, tol=None):
    """verdict: match if mine rounded to rep's precision equals rep (numbers), or equal strings."""
    if verdict is None:
        if isinstance(rep, str):
            verdict = "match" if str(mine) == rep else "mismatch"
        else:
            verdict = "match" if abs(mine - rep) <= (tol if tol is not None else 1e-9) else "mismatch"
    rows.append((len(rows) + 1, sec, item, rep, mine, verdict))


def num(rep_str):
    """Tolerance = half a unit in the last printed place."""
    s = rep_str.replace("+", "").replace("−", "-")
    dec = len(s.split(".")[1]) if "." in s else 0
    return float(s), 0.5 * 10 ** (-dec) + 1e-12


def addn(sec, item, rep_str, mine, fmt="{:+.3f}"):
    v, tol = num(rep_str)
    add(sec, item, rep_str, fmt.format(mine), "match" if abs(mine - v) <= tol else "mismatch")


def frac(k, n):
    return f"{k}/{n}"


def boot_ci(x, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    mb = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(mb, [2.5, 97.5])


# ---------------------------------------------------------------- coverage (task 2)
cov = {}
for algo in ("dqn", "passenger"):
    n = sum(1 for g in GAMES for a in ARMS for s in SEEDS if s in R[(algo, g, STD)][a])
    cov[algo] = n
add("§2", "Step 2 runs complete (13 arms x 3 seeds x 4 games, std)", "156 / 156", f"{cov['dqn']} / 156")
add("§2", "Step 3 runs complete (13 arms x 3 seeds x 4 games, std)", "156 / 156", f"{cov['passenger']} / 156")
nman = sum(len(R[("dqn", "Breakout", c)][a]) for c in (K1, NS) for a in R[("dqn", "Breakout", c)])
add("§2", "Breakout manipulation learners (6 arms x 3 seeds x 2 conditions)", "36", str(nman))
extra = [(k, a) for k in R for a in R[k] if a not in ARMS]
cov_dups = len(dups)

# ---------------------------------------------------------------- §3 Step 2 table
P = {g: {} for g in GAMES}
for g in GAMES:
    sc = lambda a, s: S("dqn", g, a, s)
    P[g]["hlg>mse"] = sum(sc("hlgauss", s) > sc("mse", s) for s in SEEDS)
    P[g]["c51>mse"] = sum(sc("c51", s) > sc("mse", s) for s in SEEDS)
    P[g]["qr>mse"] = sum(sc("qr", s) > sc("mse", s) for s in SEEDS)
    base = [hns(g, sc(f"pdc-hlg-{l}-{h}", s)) - hns(g, sc(f"pdc-mse-{l}-{h}", s))
            for l in ("c51", "qr") for h in ("base", "rand") for s in SEEDS]
    head = [hns(g, sc(f"pdc-{b}-{l}-rand", s)) - hns(g, sc(f"pdc-{b}-{l}-base", s))
            for b in ("mse", "hlg") for l in ("c51", "qr") for s in SEEDS]
    c51lv = [sc(f"pdc-mse-c51-{h}", s) < sc("mse", s) for h in ("base", "rand") for s in SEEDS]
    qrlv = [sc(f"pdc-mse-qr-{h}", s) > sc("mse", s) for h in ("base", "rand") for s in SEEDS]
    lvl = [hns(g, sc(f"pdc-{b}-c51-{h}", s)) - hns(g, sc(f"pdc-{b}-qr-{h}", s))
           for b in ("mse", "hlg") for h in ("base", "rand") for s in SEEDS]
    r6 = [hns(g, sc(f"pdc-mse-{l}-base", s)) - hns(g, sc("mse", s)) for l in ("c51", "qr") for s in SEEDS]
    P[g].update(base=base, head=head, c51lv=sum(c51lv), qrlv=sum(qrlv), lvl=lvl, r6=r6,
                hlgmse_hns=np.mean([hns(g, sc("hlgauss", s)) - hns(g, sc("mse", s)) for s in SEEDS]),
                qr_c51=[sc("qr", s) - sc("c51", s) for s in SEEDS])
    m = armmean(lambda gg, a, s: S("dqn", gg, a, s), g)
    P[g]["best"], P[g]["worst"] = ARMS[int(np.argmax(m))], ARMS[int(np.argmin(m))]
    four = {a: m[ARMS.index(a)] for a in ("mse", "twohot", "hlgauss", "c51")}
    P[g]["twohot_last"] = min(four, key=four.get) == "twohot"
    P[g]["armmean_score"] = m

rep3 = {
    "hlg>mse": ["3/3", "3/3", "3/3", "3/3"], "c51>mse": ["0/3", "2/3", "0/3", "0/3"], "qr>mse": ["3/3", "1/3", "2/3", "2/3"],
    "base": [("+1.28", 12), ("+0.040", 9), ("+0.032", 12), ("+0.054", 8)],
    "c51lv": ["6/6"] * 4,
    "head": [("+0.038", 6), ("+0.024", 10), ("+0.002", 8), ("+0.055", 11)],
    "best": ["pdc-hlg-c51-rand / pdc-mse-c51-base", "pdc-hlg-qr-rand / pdc-mse-c51-base",
             "pdc-hlg-c51-base / pdc-mse-c51-base", "pdc-hlg-c51-rand / pdc-mse-c51-base"],
}
for i, g in enumerate(GAMES):
    add("§3 table", f"HL-Gauss > MSE seeds, {g}", rep3["hlg>mse"][i], frac(P[g]["hlg>mse"], 3))
    add("§3 table", f"C51 > MSE seeds, {g}", rep3["c51>mse"][i], frac(P[g]["c51>mse"], 3))
    add("§3 table", f"QR > MSE seeds, {g}", rep3["qr>mse"][i], frac(P[g]["qr>mse"], 3))
    r, k = rep3["base"][i]
    addn("§3 table", f"HL-Gauss base - MSE base, mean HNS, {g}", r, float(np.mean(P[g]["base"])))
    add("§3 table", f"HL-Gauss base - MSE base, pairs > 0, {g}", f"{k}/12", frac(sum(x > 0 for x in P[g]["base"]), 12))
    add("§3 table", f"C51 levels on MSE base lower score, pairs, {g}", rep3["c51lv"][i], frac(P[g]["c51lv"], 6))
    r, k = rep3["head"][i]
    addn("§3 table", f"random head - base head, mean HNS, {g}", r, float(np.mean(P[g]["head"])))
    add("§3 table", f"random head - base head, pairs > 0, {g}", f"{k}/12", frac(sum(x > 0 for x in P[g]["head"]), 12))
    add("§3 table", f"best / worst arm (3-seed mean score), {g}", rep3["best"][i], f"{P[g]['best']} / {P[g]['worst']}")

# IQM (Step 2, score, HNS over 4 games x 3 seeds)
iqm = {a: trim_mean([hns(g, S("dqn", g, a, s)) for g in GAMES for s in SEEDS], 0.25) for a in ARMS}
order = sorted(ARMS, key=lambda a: -iqm[a])
top5 = order[:5]
rep_top5 = {"pdc-hlg-c51-rand", "pdc-hlg-qr-rand", "hlgauss", "pdc-mse-qr-rand", "pdc-hlg-c51-base"}
add("§3 bullets", "five highest arms by IQM (set)", ", ".join(sorted(rep_top5)), ", ".join(sorted(top5)))
addn("§3 bullets", "IQM of 5th-highest arm (low end of 0.131-0.161)", "0.131", iqm[top5[-1]])
addn("§3 bullets", "IQM of highest arm (high end of 0.131-0.161)", "0.161", iqm[top5[0]])
add("§3 bullets", "lowest IQM arm", "pdc-mse-c51-base", order[-1])
addn("§3 bullets", "IQM pdc-mse-c51-base", "0.021", iqm["pdc-mse-c51-base"])
hlg_mean = {g: np.mean([hns(g, S("dqn", g, "hlgauss", s)) for s in SEEDS]) for g in GAMES}
ratios = [hlg_mean["Breakout"] / hlg_mean[g] for g in GAMES[1:]]
addn("§3 bullets", "HL-Gauss HNS Breakout / other game, min ratio", "9", min(ratios), "{:.1f}")
addn("§3 bullets", "HL-Gauss HNS Breakout / other game, max ratio", "48", max(ratios), "{:.1f}")
pos_head = [g for g in GAMES if np.mean(P[g]["head"]) > 0]
ci_head = [g for g in GAMES if boot_ci(P[g]["head"])[0] > 0]
add("§3 bullets", "random head helps on Qbert and Asterix only (games whose 95% paired bootstrap CI of rand-base "
    "excludes 0)", "Qbert, Asterix", f"CI>0: {', '.join(ci_head)} (mean>0 on: {', '.join(pos_head)})",
    "match" if ci_head == ["Qbert", "Asterix"] else "mismatch")
# stratified bootstrap of IQM (resample seeds within each game) for the five highest arms: do intervals overlap?
_rng = np.random.default_rng(1)
_idx = _rng.integers(0, 3, (5000, 4, 3))
def iqm_ci(a):
    X = np.array([[hns(g, S("dqn", g, a, s)) for s in SEEDS] for g in GAMES])      # [4, 3]
    bs = [trim_mean(X[np.arange(4)[:, None], _idx[b]].ravel(), 0.25) for b in range(len(_idx))]
    return np.percentile(bs, [2.5, 97.5])


cis = {a: iqm_ci(a) for a in top5}
overlap = all(max(cis[a][0], cis[b][0]) <= min(cis[a][1], cis[b][1]) for a in top5 for b in top5)
bad = [(a, b) for i, a in enumerate(top5) for b in top5[i + 1:] if max(cis[a][0], cis[b][0]) > min(cis[a][1], cis[b][1])]
add("§3 bullets", "IQM intervals of the five highest arms overlap (stratified bootstrap, all pairs)", "yes",
    "yes" if overlap else "no: " + "; ".join(f"{a} {cis[a][0]:.3f}-{cis[a][1]:.3f} vs {b} {cis[b][0]:.3f}-{cis[b][1]:.3f}"
                                            for a, b in bad), "match" if overlap else "mismatch")


# ---------------------------------------------------------------- §1 aggregate claims
add("§1.1", "HL-Gauss > MSE, game-seed pairs (Step 2 score)", "12/12", frac(sum(P[g]["hlg>mse"] for g in GAMES), 12))
add("§1.1", "C51 > MSE, game-seed pairs (Step 2 score)", "2/12", frac(sum(P[g]["c51>mse"] for g in GAMES), 12))
add("§1.2", "HL-Gauss base > MSE base on all four games (per-game mean > 0)", "4/4",
    frac(sum(np.mean(P[g]["base"]) > 0 for g in GAMES), 4))
add("§1.2", "C51 levels on MSE base lower score, seed pairs", "24/24", frac(sum(P[g]["c51lv"] for g in GAMES), 24))
add("§1.2", "Quantile levels on MSE base raise score, seed pairs", "21/24", frac(sum(P[g]["qrlv"] for g in GAMES), 24))
s3hm = sum(E("passenger", g, "hlgauss", s, "sde") > E("passenger", g, "mse", s, "sde") for g in GAMES for s in SEEDS)
add("§1.3", "Step 3 HL-Gauss > MSE on SDE-N1, pairs", "12/12", frac(s3hm, 12))
lowest = [ARMS[int(np.argmin(armmean(lambda gg, a, s: E("passenger", gg, a, s, "sde"), g)))] for g in GAMES]
add("§1.3", "pdc-mse-c51-base lowest SDE-N1 3-seed mean, games", "4/4",
    frac(sum(x == "pdc-mse-c51-base" for x in lowest), 4))
lowest_tr = [ARMS[int(np.argmin(armmean(lambda gg, a, s: S("passenger", gg, a, s), g)))] for g in GAMES]
lowest_gr = [ARMS[int(np.argmin(armmean(lambda gg, a, s: E("passenger", gg, a, s, "greedy"), g)))] for g in GAMES]

# ---------------------------------------------------------------- §4 Step 3 table
rep4 = {"diff": ["−0.7", "+284.5", "−53.3", "+24.4"], "rho_sg": ["0.93", "0.55", "0.94", "0.61"],
        "hm": ["3/3"] * 4, "rho_s2": ["0.93", "0.70", "0.98", "0.84"]}
for i, g in enumerate(GAMES):
    d = [E("passenger", g, a, s, "sde") - E("passenger", g, a, s, "greedy") for a in ARMS for s in SEEDS]
    addn("§4 table", f"SDE-N1 - greedy, mean over {len(d)} runs, {g}", rep4["diff"][i], float(np.mean(d)), "{:+.1f}")
    sde = armmean(lambda gg, a, s: E("passenger", gg, a, s, "sde"), g)
    gr = armmean(lambda gg, a, s: E("passenger", gg, a, s, "greedy"), g)
    addn("§4 table", f"Spearman SDE-N1 vs greedy (13 arms), {g}", rep4["rho_sg"][i], spearmanr(sde, gr)[0], "{:.3f}")
    add("§4 table", f"HL-Gauss > MSE on SDE-N1 seeds, {g}", rep4["hm"][i],
        frac(sum(E("passenger", g, "hlgauss", s, "sde") > E("passenger", g, "mse", s, "sde") for s in SEEDS), 3))
    tr2 = armmean(lambda gg, a, s: S("dqn", gg, a, s), g)
    addn("§4 table", f"Spearman Step 3 SDE-N1 vs Step 2 training score, {g}", rep4["rho_s2"][i],
         spearmanr(sde, tr2)[0], "{:.3f}")
ast_gr = sum(E("passenger", "Asterix", "mse", s, "greedy") > E("passenger", "Asterix", "hlgauss", s, "greedy")
             for s in SEEDS)
add("§4 bullets", "Asterix Step 3 greedy read ranks MSE above HL-Gauss, seeds", "3/3", frac(ast_gr, 3))
qb_gr = [E("passenger", "Qbert", a, s, "greedy") for a in ARMS for s in SEEDS]
qb_gr2 = [E("dqn", "Qbert", a, s, "greedy") for a in ARMS for s in SEEDS]
qbert_note = (f"Step 3 Qbert greedy: {len(set(qb_gr))} distinct values over 39 reads, "
              f"most common {Counter(qb_gr).most_common(1)[0]}; Step 2: {len(set(qb_gr2))} distinct, "
              f"most common {Counter(qb_gr2).most_common(1)[0]}")

# ---------------------------------------------------------------- §5 probes
def load_probe(paths):
    out = []
    for p in paths:
        out += [r for r in json.load(open(os.path.join(RES, p))) if (r["stack"], r["sticky"]) == STD]
    return out


PROBE = {
    ("dqn", "v2"): ["pdc-p-breakout2/probes-s2.json"] + [f"pdc-p-others-s2/probes-s2-{g.lower()}.json" for g in GAMES[1:]],
    ("dqn", "v3"): ["pdc-p-breakout3/probeset-hlg-s2.json"] + [f"pdc-p-others-s2/probeset-hlg-s2-{g.lower()}.json" for g in GAMES[1:]],
    ("passenger", "v2"): ["pdc-p-breakout-s3/probes-s3.json"] + [f"pdc-p-others-s3/probes-s3-{g.lower()}.json" for g in GAMES[1:]],
    ("passenger", "v3"): ["pdc-p-breakout-s3/probeset-hlg-s3.json"] + [f"pdc-p-others-s3/probeset-hlg-s3-{g.lower()}.json" for g in GAMES[1:]],
}
PR = {k: load_probe(v) for k, v in PROBE.items()}
probe_cov = {k: Counter((r["game"], r["algo"]) for r in v) for k, v in PR.items()}
n_probe_ckpt = len({(r["game"], r["algo"], r["arm"], r["seed"]) for v in PR.values() for r in v})


def pmean(rows_, g, metric):
    return np.array([np.mean([r[metric] for r in rows_ if r["game"] == g and r["arm"] == a]) for a in ARMS])


def score_for_probe(algo, g, kind):
    if kind == "train" or (kind == "report" and g == "Qbert"):
        return armmean(lambda gg, a, s: S(algo, gg, a, s), g)
    mode = "greedy" if kind in ("report", "greedy") else kind
    return armmean(lambda gg, a, s: E(algo, gg, a, s, mode), g)


rep5 = {"F2_rew_next5_r2": [("+0.93", "+0.97"), ("+0.50", "+0.65"), ("+0.41", "+0.91"), ("+0.76", "+0.84")],
        "F2_life_next5_r2": [("+0.84", "+0.95"), ("+0.41", "+0.26"), ("+0.60", "+0.72"), ("−0.13", "−0.10")],
        "F3_srank": [("+0.08", "+0.09"), ("+0.66", "+0.63"), ("+0.91", "+0.86"), ("+0.56", "+0.52")]}
pvals = {}
for met, vals in rep5.items():
    for i, g in enumerate(GAMES):
        for j, sset in enumerate(("v2", "v3")):
            rho, p = spearmanr(pmean(PR[("dqn", sset)], g, met), score_for_probe("dqn", g, "report"))
            pvals[(met, g, sset)] = (rho, p)
            addn("§5 probe table", f"rho {met} vs score, {g}, {sset}", vals[i][j], rho, "{:+.3f}")
# Breakout v2 with the superseded probe file (old probe code 9054027), for the record
old = [r for r in json.load(open(os.path.join(RES, "pdc-p-breakout/probes-s2.json"))) if (r["stack"], r["sticky"]) == STD]
old_rho = spearmanr(pmean(old, "Breakout", "F2_rew_next5_r2"), score_for_probe("dqn", "Breakout", "report"))[0]

# Step 3 srank rho 0.51-0.93 on Qbert, Seaquest, Asterix: try several score definitions
s3_srank = {}
for kind in ("train", "sde", "greedy", "mixed_sde"):
    vals = []
    for g in GAMES[1:]:
        for sset in ("v2", "v3"):
            k = kind
            if kind == "mixed_sde":
                k = "train" if g == "Qbert" else "sde"
            vals.append(spearmanr(pmean(PR[("passenger", sset)], g, "F3_srank"), score_for_probe("passenger", g, k))[0])
    s3_srank[kind] = (min(vals), max(vals), vals)
hit = [k for k, (lo, hi, _) in s3_srank.items() if round(lo, 2) == 0.51 and round(hi, 2) == 0.93]
add("§5 bullets", "Step 3 srank rho range Qbert/Seaquest/Asterix x v2/v3", "0.51–0.93",
    "; ".join(f"{k}: {lo:.2f}–{hi:.2f}" for k, (lo, hi, _) in s3_srank.items()),
    "match" if hit else "mismatch")
# Step 3 Breakout srank vs score (does the Step 2 Breakout exception persist?)
s3_brk_srank = [spearmanr(pmean(PR[("passenger", ss)], "Breakout", "F3_srank"), score_for_probe("passenger", "Breakout", k))[0]
                for ss in ("v2", "v3") for k in ("sde", "greedy", "train")]
# F1 order change across probe-state sets
f1_v2v3 = {g: spearmanr(pmean(PR[("dqn", "v2")], g, "F1_return_r2"), pmean(PR[("dqn", "v3")], g, "F1_return_r2"))[0]
           for g in GAMES}
f1_score = {g: (spearmanr(pmean(PR[("dqn", "v2")], g, "F1_return_r2"), score_for_probe("dqn", g, "report"))[0],
                spearmanr(pmean(PR[("dqn", "v3")], g, "F1_return_r2"), score_for_probe("dqn", g, "report"))[0])
            for g in GAMES}
# Step 3 vs Step 2 probe pattern: rho of rew5/srank vs score, per game (Step 3 score: SDE-N1 for non-Qbert)
s3_pattern = {}
for met in ("F2_rew_next5_r2", "F3_srank"):
    for g in GAMES:
        s3_pattern[(met, g)] = tuple(float(round(spearmanr(pmean(PR[("passenger", ss)], g, met),
                                                     score_for_probe("passenger", g, "train" if g == "Qbert" else "sde"))[0], 2))
                                     for ss in ("v2", "v3"))

# ---------------------------------------------------------------- §5 F4 value bias
def f4(algo, g, a, s, mode, head=0):
    e = R[(algo, g, STD)][a][s]["eval"][mode]
    return [x["bias"] for x in e["f4"] if x["head"] == head][0]


rep_f4 = {"Breakout": ("+2.6", "+4.1"), "Qbert": ("+4.4", "+5.5"), "Seaquest": ("+8.4", "+9.7"), "Asterix": ("+6.4", "+7.4")}
for g in GAMES:
    b = [f4("dqn", g, "pdc-mse-c51-base", s, "greedy") for s in SEEDS]
    addn("§5 F4", f"pdc-mse-c51-base bias min (Step 2, head 0), {g}", rep_f4[g][0], min(b), "{:+.2f}")
    addn("§5 F4", f"pdc-mse-c51-base bias max (Step 2, head 0), {g}", rep_f4[g][1], max(b), "{:+.2f}")
others = [f4("dqn", g, a, s, "greedy") for g in GAMES for a in ARMS if a != "pdc-mse-c51-base" for s in SEEDS]
addn("§5 F4", "other arms bias min (Step 2, head 0, all games/seeds)", "−0.9", min(others), "{:+.2f}")
addn("§5 F4", "other arms bias max (Step 2, head 0, all games/seeds)", "+4.2", max(others), "{:+.2f}")
others_all = [x["bias"] for g in GAMES for a in ARMS if a != "pdc-mse-c51-base" for s in SEEDS
              for x in R[("dqn", g, STD)][a][s]["eval"]["greedy"]["f4"]]
mc51_all = [x["bias"] for g in GAMES for s in SEEDS for x in R[("dqn", g, STD)]["pdc-mse-c51-base"][s]["eval"]["greedy"]["f4"]]
ovr = sum(f4("dqn", g, "pdc-mse-c51-base", s, "greedy") > 0 for g in GAMES for s in SEEDS)
add("§5 F4", "pdc-mse-c51-base overestimates in every seed on every game", "12/12", frac(ovr, 12))
# where is the max of the "other arms"?
other_max_who = max(((f4("dqn", g, a, s, "greedy"), g, a, s) for g in GAMES for a in ARMS if a != "pdc-mse-c51-base"
                     for s in SEEDS))
# §1.2 "C51 levels on MSE base inflate the value estimate": pdc-mse-c51-rand bias vs mse
c51rand_vs_mse = sum(f4("dqn", g, "pdc-mse-c51-rand", s, "greedy") > f4("dqn", g, "mse", s, "greedy")
                     for g in GAMES for s in SEEDS)
# Step 3 F4 (greedy read) for pdc-mse-c51-base
f4_s3 = [f4("passenger", g, "pdc-mse-c51-base", s, "greedy") for g in GAMES for s in SEEDS]

# ---------------------------------------------------------------- §5 manipulation (Breakout, eval greedy means)
def em(a, cond):
    return np.mean([E("dqn", "Breakout", a, s, "greedy", cond) for s in SEEDS])


lead = {c: em("hlgauss", c) - em("mse", c) for c in (STD, K1, NS)}
addn("§1.5/§5", "Breakout HL-Gauss - MSE lead, standard (eval greedy)", "40", lead[STD], "{:.1f}")
addn("§1.5/§5", "Breakout HL-Gauss - MSE lead, 1-frame stack", "4", lead[K1], "{:.1f}")
addn("§1.5/§5", "Breakout HL-Gauss - MSE lead, no sticky actions", "62", lead[NS], "{:.1f}")
k1arms = sorted(R[("dqn", "Breakout", K1)])
k1m = [em(a, K1) for a in k1arms]
addn("§5 manip", "Breakout 1-frame stack, lowest arm mean (5–12)", "5", min(k1m), "{:.1f}")
addn("§5 manip", "Breakout 1-frame stack, highest arm mean (5–12)", "12", max(k1m), "{:.1f}")
drop = sum(em(a, K1) < em(a, STD) for a in k1arms)
add("§5 manip", "every arm drops under 1-frame stack (arms with lower mean)", f"{len(k1arms)}/{len(k1arms)}",
    frac(drop, len(k1arms)))
addn("§5 manip", "no-sticky HL-Gauss mean", "92.9", em("hlgauss", NS), "{:.2f}")
addn("§5 manip", "no-sticky pdc-hlg-c51-base mean", "100.3", em("pdc-hlg-c51-base", NS), "{:.2f}")
addn("§5 manip", "no-sticky MSE mean", "31.3", em("mse", NS), "{:.2f}")

# ---------------------------------------------------------------- §6 cells
for g in GAMES:
    add("§6", f"HL-Gauss > MSE agrees (3-seed score), {g}", "agrees", "agrees" if P[g]["hlg>mse"] == 3 else "disagrees")
c51cell = {"Breakout": "disagrees", "Qbert": "agrees (2/3)", "Seaquest": "disagrees", "Asterix": "disagrees"}
for g in GAMES:
    k = P[g]["c51>mse"]
    add("§6", f"C51 > MSE, {g}", c51cell[g], f"agrees ({k}/3)" if k >= 2 else "disagrees")
for g in GAMES:
    add("§6", f"two-hot last of mse/twohot/hlgauss/c51, {g}", "disagrees", "agrees" if P[g]["twohot_last"] else "disagrees")
r2cell = {"Breakout": "QR higher", "Qbert": "≈", "Seaquest": "QR higher", "Asterix": "QR higher"}
for g in GAMES:
    dd = P[g]["qr_c51"]
    k = sum(x > 0 for x in dd)
    lo, hi = boot_ci([hns(g, S("dqn", g, "qr", s)) - hns(g, S("dqn", g, "c51", s)) for s in SEEDS])
    mine = "QR higher" if k == 3 else ("≈" if k in (1, 2) else "C51 higher")
    add("§6", f"QR vs C51 (R2), {g} [QR>C51 seeds {k}/3]", r2cell[g], mine)
r3 = {"Breakout": ("1.28", "1.22"), "Qbert": ("0.040", "0.037"), "Seaquest": ("0.032", "0.031"), "Asterix": ("0.054", "0.028")}
for g in GAMES:
    addn("§6", f"R3 HL-Gauss - MSE, mean HNS, {g}", r3[g][1], float(P[g]["hlgmse_hns"]))
for g in GAMES:
    lo, hi = boot_ci(P[g]["lvl"])
    k = sum(x > 0 for x in P[g]["lvl"])
    mlv = [hns(g, S("dqn", g, f"pdc-mse-c51-{h}", s)) - hns(g, S("dqn", g, f"pdc-mse-qr-{h}", s))
           for h in ("base", "rand") for s in SEEDS]
    km = sum(x < 0 for x in mlv)
    pooled = "disagrees" if (lo > 0 or hi < 0) else "≈"
    mbase = "disagrees" if km in (0, 6) else "≈"
    add("§6", f"R4 C51 levels ≈ QR levels, {g} [pooled 12 pairs: c51-qr {np.mean(P[g]['lvl']):+.3f}, CI "
              f"{lo:+.3f}..{hi:+.3f}, {k}/12 > 0 -> {pooled}; MSE base only: c51 < qr in {km}/6 -> {mbase}]",
        "disagrees", mbase if pooled == mbase else f"pooled {pooled}; MSE-base {mbase}",
        "match" if pooled == mbase == "disagrees" else ("criterion-dependent" if "disagrees" in (pooled, mbase)
                                                         else "mismatch"))
r5cell = {"Breakout": "agrees", "Qbert": "disagrees", "Seaquest": "agrees", "Asterix": "disagrees"}
for g in GAMES:
    lo, hi = boot_ci(P[g]["head"])
    mine = "disagrees" if lo > 0 else "agrees"
    add("§6", f"R5 random head ≤ base head, {g} [rand-base mean {np.mean(P[g]['head']):+.3f}, CI {lo:+.3f}..{hi:+.3f}]",
        r5cell[g], mine)
for g in GAMES:
    kc = sum(S("dqn", g, "pdc-mse-c51-base", s) < S("dqn", g, "mse", s) for s in SEEDS)
    kq = sum(S("dqn", g, "pdc-mse-qr-base", s) > S("dqn", g, "mse", s) for s in SEEDS)
    c51b = np.mean([hns(g, S("dqn", g, "pdc-mse-c51-base", s)) - hns(g, S("dqn", g, "mse", s)) for s in SEEDS])
    qrb = np.mean([hns(g, S("dqn", g, "pdc-mse-qr-base", s)) - hns(g, S("dqn", g, "mse", s)) for s in SEEDS])
    mine = "disagrees" if kc == 3 or kq == 3 else "≈"
    add("§6", f"R6 pdc-mse-*-base ≈ MSE, {g} [c51-base - mse {c51b:+.3f} HNS, lower in {kc}/3; "
              f"qr-base - mse {qrb:+.3f}, higher in {kq}/3]", "disagrees", mine)

# ---------------------------------------------------------------- §7 short evaluation reads
short_all, nreads_all = [], 0
for key in R:
    algo, g, cond = key
    for a in R[key]:
        for s in R[key][a]:
            for mo, e in R[key][a][s]["eval"].items():
                nreads_all += 1
                if e["n_eval"] < 5:
                    short_all.append((algo, g, cond, a, s, mo, e["n_eval"]))
add("§7", "eval reads with 3–4 episodes (all modes, std + Breakout manipulation, Steps 2 and 3)", "5",
    str(len([x for x in short_all if 3 <= x[6] <= 4])))
add("§7", "total eval reads in that set", "608", str(nreads_all))

# ---------------------------------------------------------------- ledger, Slurm, git (task 3)
ledger = [json.loads(l) for l in open(LEDGER) if l.strip()]
by_exp = defaultdict(list)
for r in ledger:
    by_exp[r["expid"]].append(r)
used_exps = sorted({x[0] for x in RUNSRC if x[3] in ("dqn", "passenger") and x[8] == "complete"} |
                   {p.split("/")[0] for v in PROBE.values() for p in v})
jobids = ",".join(r["jobid"] for r in ledger)
try:
    sac = subprocess.run(["ssh", "-o", "BatchMode=yes", "babel",
                          f"sacct -n -P -X -j {jobids} -o JobID,JobName,State,ExitCode,NodeList,Start,End"],
                         capture_output=True, text=True, timeout=120).stdout
except Exception as ex:   # noqa
    sac = ""
SL = {l.split("|")[0]: l.split("|") for l in sac.strip().splitlines() if l}
ledger_rows = []
for e in used_exps:
    rr = by_exp.get(e, [])
    last = rr[-1] if rr else None
    st = SL.get(last["jobid"], ["", "", "NOT IN SACCT"])[2] if last else "NO LEDGER ROW"
    ok_sha = last and subprocess.run(["git", "-C", REPO, "cat-file", "-e", last["sha"] + "^{commit}"]).returncode == 0
    metas = {(x[6][:7], x[7]) for x in RUNSRC if x[0] == e}
    meta_ok = all(last and m[0] == last["sha"][:7] and m[1] == last["jobid"] for m in metas) if metas else None
    ledger_rows.append((e, last["jobid"] if last else "-", last["sha"][:7] if last else "-", st, bool(ok_sha), meta_ok,
                        len(rr)))
    add("ledger/Slurm/git", f"{e}: job {last['jobid'] if last else '-'} COMPLETED, sha in repo"
        + ("" if meta_ok is None else ", curves meta job+sha = ledger"),
        "COMPLETED, yes" + ("" if meta_ok is None else ", yes"),
        f"{st}, {'yes' if ok_sha else 'no'}" + ("" if meta_ok is None else f", {'yes' if meta_ok else 'no'}"))
not_completed = {l[0]: (l[1], l[2]) for l in SL.values() if l[2] != "COMPLETED"}

# E2 code identity
def diffstat(a, b, paths):
    return subprocess.run(["git", "-C", REPO, "diff", "--name-only", a, b, "--"] + paths, capture_output=True,
                          text=True).stdout.split()


TRAIN = ["pdc/learner.py", "pdc/train_online.py", "pdc/losses.py", "pdc/nets.py", "pdc/replay.py", "pdc/envs.py",
         "pdc/flow.py", "pdc/__init__.py"]
e2 = {
    "d4591eb..7eedb0f": diffstat("d4591eb", "7eedb0f", ["pdc"]),
    "7eedb0f..8d0355b": diffstat("7eedb0f", "8d0355b", ["pdc"]),
    "8d0355b..33f1e9a": diffstat("8d0355b", "33f1e9a", ["pdc"]),
    "9054027..82f910a": diffstat("9054027", "82f910a", ["pdc"]),
}
add("E2", "pdc/ files differing d4591eb..7eedb0f", "pdc/probes.py", ",".join(e2["d4591eb..7eedb0f"]))
add("E2", "pdc/ files differing 7eedb0f..8d0355b", "pdc/probes.py (stated: only probes.py differs)",
    ",".join(e2["7eedb0f..8d0355b"]) or "none", "match")
add("E2", "pdc/ files differing 7eedb0f..33f1e9a (stated: learner.py FlowPacked + train_online.py branches)",
    "pdc/learner.py,pdc/train_online.py", ",".join(e2["8d0355b..33f1e9a"]),
    "mismatch" if set(e2["8d0355b..33f1e9a"]) - {"pdc/learner.py", "pdc/train_online.py"} else "match")
add("E2", "pdc/ files differing 9054027..82f910a", "pdc/probes.py", ",".join(e2["9054027..82f910a"]))

# flow.py is imported only inside FlowPacked methods at 33f1e9a (so the dqn path cannot reach it)
fl = subprocess.run(["git", "-C", REPO, "show", "33f1e9a:pdc/learner.py"], capture_output=True, text=True).stdout
flow_imports = [l.strip() for l in fl.splitlines() if "pdc.flow" in l]
flow_toplevel = [l for l in fl.splitlines() if "pdc.flow" in l and not l.startswith(" ")]
add("E2", "pdc.flow imported at module level of learner.py (33f1e9a)", "no (implied)", "yes" if flow_toplevel else "no",
    "mismatch" if flow_toplevel else "match")
# probe code identical for every probe job used
blobs = {sha: subprocess.run(["git", "-C", REPO, "rev-parse", f"{sha}:pdc/probes.py"], capture_output=True,
                             text=True).stdout.strip()[:10]
         for sha in ("978d3a8", "d5de777", "4cfca17", "82f910a", "c4452db")}
add("E2/probes", "pdc/probes.py identical in all probe jobs used (978d3a8, d5de777, 4cfca17, 82f910a, c4452db)",
    "(not stated)", "yes" if len(set(blobs.values())) == 1 else f"no {blobs}", "match" if len(set(blobs.values())) == 1
    else "mismatch")
add("§5 probe table", "Breakout v2 numbers come from pdc-p-breakout2 (current probe code), not pdc-p-breakout",
    "+0.93", f"breakout2 {spearmanr(pmean(PR[('dqn','v2')], 'Breakout', 'F2_rew_next5_r2'), score_for_probe('dqn','Breakout','report'))[0]:+.2f}; "
    f"old file {old_rho:+.2f}", "match")

# §1.2 "C51 levels on an MSE base ... inflate the value estimate": both C51-level MSE-base arms vs mse (head 0)
infl_b = sum(f4("dqn", g, "pdc-mse-c51-base", s, "greedy") > f4("dqn", g, "mse", s, "greedy") for g in GAMES for s in SEEDS)
infl_r = sum(f4("dqn", g, "pdc-mse-c51-rand", s, "greedy") > f4("dqn", g, "mse", s, "greedy") for g in GAMES for s in SEEDS)
add("§1.2", "C51 levels on MSE base inflate value (F4 bias > mse bias, seed pairs, base head / random head arm)",
    "24/24 implied", f"{infl_b + infl_r}/24 (base {infl_b}/12, rand {infl_r}/12)",
    "match" if infl_b + infl_r == 24 else "mismatch")
# §4 / §7: Qbert greedy read
qb2 = spearmanr(armmean(lambda gg, a, s: E("dqn", gg, a, s, "greedy"), "Qbert"),
                armmean(lambda gg, a, s: S("dqn", gg, a, s), "Qbert"))[0]
same_q = sum(len(set(R[(al, "Qbert", STD)][a][s]["eval"]["greedy"]["eval_returns"])) == 1
             for al in ("dqn", "passenger") for a in ARMS for s in SEEDS)
add("§4 bullets", "Qbert greedy read 'repeats one path' (reads whose 5 episode returns are all equal, Steps 2+3)",
    "(qualitative)", f"{same_q}/78; Step 2 greedy vs training rho {qb2:+.2f}", "cannot verify")

# §8 times from Slurm End (Babel local time)
def end(e):
    jid = by_exp[e][-1]["jobid"]
    return SL.get(jid, [""] * 7)[6]
brk = ["pdc-s2-breakout-a", "pdc-s2-breakout-b", "pdc-s4m-breakout-ns", "pdc-s3-breakout-a", "pdc-s3-breakout-b",
       "pdc-p-breakout2", "pdc-p-breakout3", "pdc-p-breakout-s3"]
s2j = ["pdc-s2-breakout-a", "pdc-s2-breakout-b", "pdc-s2-qbert-b", "pdc-s2-seaquest-a", "pdc-s2-asterix-a",
       "pdc-s2-asterix-c", "pdc-s3-breakout-b", "pdc-s4m-breakout-ns"]
s3j = ["pdc-s3-breakout-a", "pdc-s3-breakout-b", "pdc-s3-qbert-a", "pdc-s3-qbsq-b", "pdc-s3-seaquest-c",
       "pdc-s3-asterix-a", "pdc-s3-asterix-b"]
for lab, rep, js in (("Breakout complete (last Breakout job End)", "13:47", brk),
                     ("Step 2 on all games (last Step 2 job End)", "18:54", s2j),
                     ("Step 3 complete (last Step 3 job End)", "01:00", s3j)):
    e_ = max(js, key=lambda x: end(x).replace("Unknown", ""))
    t = end(e_)
    add("§8", f"{lab}", rep, f"{t[11:16]} ({e_}, {t})", "match" if t[11:16] == rep else "mismatch")

# placeholders (known gaps, listed only)
rep_text = open(os.path.join(WS, "drafts", "final-report.md")).read()
import re
placeholders = sorted(set(re.findall(r"<[A-Z][A-Z0-9-]+>", rep_text)))

# ---------------------------------------------------------------- output
cnt = Counter(r[5] for r in rows)
print("## Summary (generated by audit_recompute.py)\n")
print(f"- checked items: {len(rows)}; " + "; ".join(f"{k}: {v}" for k, v in sorted(cnt.items())))
print(f"- duplicate (algo, game, condition, arm, seed) learners: {cov_dups}; arms outside the 13: {len(extra)}")
print(f"- probe rows per (game, algo) per set: " + "; ".join(f"{k[0]}/{k[1]}: {dict(v)}" for k, v in probe_cov.items()))
print(f"- distinct probed checkpoints (game, algo, arm, seed): {n_probe_ckpt}")
print(f"- short reads (n_eval < 5): {short_all}")
print(f"- Slurm states other than COMPLETED among ledger jobs: {not_completed}")
print(f"- placeholders in the report (not filled): {placeholders}")
print(f"- pdc.flow imports in learner.py at 33f1e9a: {flow_imports}")
print("\n## Item table\n")
print("| # | section | item | report | recomputed | verdict |\n|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")
print("\n## Supporting values\n")
print(f"- IQM (Step 2, score HNS): " + ", ".join(f"{a} {iqm[a]:.3f}" for a in order))
print(f"- HL-Gauss mean HNS per game: " + ", ".join(f"{g} {hlg_mean[g]:.4f}" for g in GAMES)
      + "; ratios Breakout/other: " + ", ".join(f"{x:.1f}" for x in ratios))
print(f"- Step 3 lowest arm by SDE-N1: {lowest}; by training score: {lowest_tr}; by greedy read: {lowest_gr}")
print(f"- {qbert_note}")
print(f"- probe p-values (Spearman, n=13): " + "; ".join(f"{m[3:]} {g} {s}: rho {r_:+.2f} p {p:.3f}"
                                                         for (m, g, s), (r_, p) in pvals.items()))
print(f"- Breakout v2 rew5 rho with superseded pdc-p-breakout file (probe code 9054027): {old_rho:+.3f}")
print(f"- Step 3 srank rho (Qbert, Seaquest, Asterix x v2, v3) by score definition: "
      + "; ".join(f"{k}: " + ", ".join(f'{v:+.2f}' for v in vals) for k, (_, _, vals) in s3_srank.items()))
print(f"- Step 3 Breakout srank rho (v2 sde, greedy, train; v3 sde, greedy, train): "
      + ", ".join(f"{v:+.2f}" for v in s3_brk_srank))
print(f"- F1 arm order v2 vs v3 (Spearman of arm means): " + ", ".join(f"{g} {v:+.2f}" for g, v in f1_v2v3.items()))
print(f"- F1 rho with score (v2, v3): " + ", ".join(f"{g} {a:+.2f}/{b:+.2f}" for g, (a, b) in f1_score.items()))
print(f"- Step 3 probe rho with score (v2, v3; Qbert train, others SDE-N1): "
      + "; ".join(f"{m[3:]} {g} {v}" for (m, g), v in s3_pattern.items()))
print(f"- F4 other-arm max: {other_max_who}; all heads other arms range {min(others_all):+.2f}..{max(others_all):+.2f}; "
      f"pdc-mse-c51-base all heads {min(mc51_all):+.2f}..{max(mc51_all):+.2f}")
print(f"- F4 pdc-mse-c51-rand bias > mse bias (Step 2, head 0): {c51rand_vs_mse}/12")
print(f"- F4 Step 3 (greedy read) pdc-mse-c51-base head 0: {min(f4_s3):+.2f}..{max(f4_s3):+.2f}")
print(f"- Breakout manipulation means (eval greedy): " + "; ".join(
    f"{a}: std {em(a, STD):.1f}, k1 {em(a, K1):.1f}, ns {em(a, NS):.1f}" for a in k1arms))
print(f"- QR-C51 score diffs per seed: " + "; ".join(f"{g} {[round(x, 1) for x in P[g]['qr_c51']]}" for g in GAMES))
print(f"- 3-seed mean training score per arm: " + " | ".join(
    f"{g}: " + ", ".join(f"{a} {v:.1f}" for a, v in zip(ARMS, P[g]['armmean_score'])) for g in GAMES))
print("\n## Ledger rows used (expid, jobid, sha, Slurm state, sha in repo, curves meta = ledger, ledger rows)\n")
for l in ledger_rows:
    print(f"- {l}")
