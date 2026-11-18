"""Pass 2 of the A4 revision audit: the Asterix reference-score correction and the fixes made after pass 1.

Usage: .venv-analysis/bin/python reports/2026-11-17-pdc-atari/audit/audit_revision_a4_pass2.py [--md]
Recomputes every HNS-dependent number from the harvested curves.json files with the corrected reference scores,
compares report.md, tables.md and numbers.json with it, compares the new numbers.json with the committed one
(HEAD), and checks the status of the pass-1 mismatches and objections. Imports nothing from analysis/ or audit/.
"""
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(REP))
RES = os.path.join(ROOT, "slurm-agentic-engineering", "results")
GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
STANDALONE = ["mse", "twohot", "hlgauss", "c51", "qr"]
PDC = [f"pdc-{b}-{l}-{a}" for b in ("mse", "hlg") for l in ("c51", "qr") for a in ("base", "rand")]
ARMS = STANDALONE + PDC
# Badia et al. (2020), Agent57, appendix H.4 (arXiv 2003.13350, read 2026-11-18); DQN Zoo atari_data.py agrees
# (asterix (210.0, 8503.3), alien (227.8, 7127.7)).
RANDOM = {"Breakout": 1.7, "Qbert": 163.9, "Seaquest": 68.4, "Asterix": 210.0}
HUMAN = {"Breakout": 30.5, "Qbert": 13455.0, "Seaquest": 42054.7, "Asterix": 8503.3}
OLD_HUMAN_ASTERIX = 7127.7

ROWS = []


def check(item, says, truth, verdict):
    assert verdict in ("match", "mismatch", "cannot verify")
    ROWS.append((item, says, truth, verdict))
    print(f"[{verdict:13s}] {item}: report: {says} | truth: {truth}")


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout


REPORT = open(os.path.join(REP, "report.md"), encoding="utf-8").read()
TABLES = open(os.path.join(REP, "tables.md"), encoding="utf-8").read()
ADD = open(os.path.join(REP, "addendum-2026-11-18.md"), encoding="utf-8").read()
NUMS = json.load(open(os.path.join(REP, "figures", "numbers.json")))
OLD = json.loads(git("show", "HEAD:reports/2026-11-17-pdc-atari/figures/numbers.json"))
ANALYZE = open(os.path.join(ROOT, "analysis", "analyze.py"), encoding="utf-8").read()


def hns(g, x, human=None):
    return (x - RANDOM[g]) / ((HUMAN[g] if human is None else human) - RANDOM[g])


def boot_ci(x, n=5000, seed=0):        # same rule as the tables: percentile interval of the mean, 5000 draws
    x = np.asarray(x, float)
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ------------------------------------------------------------------ scores from curves.json
MAN = list(csv.DictReader(open(os.path.join(REP, "manifest.csv"))))
score = {}
for algo in ("dqn", "passenger"):
    for r in MAN:
        if r["algo"] == algo and r["stack"] == "4" and r["sticky"] == "0.25" and r["used"] == "yes":
            for row in json.load(open(os.path.join(RES, r["path"])))["curves"]:
                if row["arm"] == r["arm"] and row["seed"] == int(r["seed"]):
                    score[(algo, r["game"], r["arm"], int(r["seed"]))] = row["score_last10"]
seeds = [0, 1, 2]
check("scores re-read from curves.json", "156 Step 2 + 156 Step 3 runs", f"{len(score)} runs",
      "match" if len(score) == 312 else "mismatch")

print("== a. reference score")
m = re.search(r'HUMAN = \{.*"Asterix": ([\d.]+)', ANALYZE)
check("analyze.py Asterix human score", m.group(1), "8503.3 (Badia et al. 2020 H.4; DQN Zoo)",
      "match" if float(m.group(1)) == 8503.3 else "mismatch")
hum_row = next(l for l in REPORT.splitlines() if l.startswith("| human |"))
check("§2.1 human table", hum_row, "30.5, 13,455.0, 42,054.7, 8,503.3",
      "match" if hum_row.replace(" ", "") == "|human|30.5|13,455.0|42,054.7|8,503.3|" else "mismatch")
check("§2.1 source of reference scores", "tabled by Badia et al. (2020); DQN Zoo uses the same values",
      "both sources give these values (pass 1)", "match" if "tabled by Badia" in REPORT and "Mnih et al.\n(2015), as tabled" not in REPORT else "mismatch")

print("== a. numbers.json against an independent recomputation")
worst, bad = 0.0, []
for algo in ("dqn", "passenger"):
    for g in GAMES:
        for a in ARMS:
            xs = [score[(algo, g, a, s)] for s in seeds]
            e = NUMS[f"{algo}_per_game"][f"{g}/{a}"]
            h = hns(g, np.mean(xs))
            ci = boot_ci([hns(g, x) for x in xs])
            d = max(abs(h - e["hns"]), abs(ci[0] - e["hns_ci"][0]), abs(ci[1] - e["hns_ci"][1]))
            worst = max(worst, d)
            if d > 1e-9:
                bad.append(f"{algo} {g}/{a}")
check("numbers.json per-game HNS and intervals (Step 2 and Step 3, 104 cells)", "corrected",
      f"max |Δ| {worst:.1e}; cells off: {bad[:5]}", "match" if not bad else "mismatch")
M = {(algo, a): np.array([[hns(g, score[(algo, g, a, s)]) for g in GAMES] for s in seeds])
     for algo in ("dqn", "passenger") for a in ARMS}
Mold = {(algo, a): np.array([[hns(g, score[(algo, g, a, s)], OLD_HUMAN_ASTERIX if g == "Asterix" else None)
                              for g in GAMES] for s in seeds]) for algo in ("dqn", "passenger") for a in ARMS}
iqm = {k: stats.trim_mean(v, 0.25, axis=None) for k, v in M.items()}
og = {k: float(np.mean(np.maximum(0, 1 - v))) for k, v in M.items()}
d_pt, d_ci = 0.0, 0.0
for algo in ("dqn", "passenger"):
    rs = np.random.RandomState(0)
    for a in ARMS:
        e = NUMS[f"{algo}_aggregate"][a]
        d_pt = max(d_pt, abs(iqm[(algo, a)] - e["iqm"]), abs(og[(algo, a)] - e["og"]))
        X = M[(algo, a)]
        bs = np.array([[stats.trim_mean(Y, 0.25, axis=None), 1 - np.mean(np.minimum(Y, 1))] for Y in
                       (np.take_along_axis(X, rs.randint(0, 3, size=X.shape), axis=0) for _ in range(2000))])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        d_ci = max(d_ci, abs(lo[0] - e["iqm_ci"][0]), abs(hi[0] - e["iqm_ci"][1]), abs(lo[1] - e["og_ci"][0]),
                   abs(hi[1] - e["og_ci"][1]))
check("numbers.json IQM and optimality gap, both steps", "corrected", f"points max |Δ| {d_pt:.1e}; own bootstrap "
      f"(other RNG) intervals within {d_ci:.3f}", "match" if d_pt < 1e-9 and d_ci < 0.01 else "mismatch")
FAC = {"base loss (hlg - mse)": [(f"pdc-mse-{l}-{a}", f"pdc-hlg-{l}-{a}") for l in ("c51", "qr") for a in ("base", "rand")],
       "level loss (qr - c51)": [(f"pdc-{b}-c51-{a}", f"pdc-{b}-qr-{a}") for b in ("mse", "hlg") for a in ("base", "rand")],
       "acting head (rand - base)": [(f"pdc-{b}-{l}-base", f"pdc-{b}-{l}-rand") for b in ("mse", "hlg") for l in ("c51", "qr")],
       "levels on MSE base (pdc-mse-*-base - mse)": [("mse", "pdc-mse-c51-base"), ("mse", "pdc-mse-qr-base")],
       "levels on HL base (pdc-hlg-*-base - hlgauss)": [("hlgauss", "pdc-hlg-c51-base"), ("hlgauss", "pdc-hlg-qr-base")]}
fd, wf, cnt_same, fbad = {}, 0.0, True, []
for algo in ("dqn", "passenger"):
    for nm, pl in FAC.items():
        allv = []
        for g in GAMES:
            v = [hns(g, score[(algo, g, hi, s)]) - hns(g, score[(algo, g, lo, s)]) for lo, hi in pl for s in seeds]
            allv += v
            fd[(algo, nm, g)] = v
            e, o = NUMS[f"{algo}_factors"][f"{nm} | {g}"], OLD[f"{algo}_factors"][f"{nm} | {g}"]
            wf = max(wf, abs(np.mean(v) - e["mean"]))
            if not (e["ci"][0] <= np.mean(v) <= e["ci"][1]) or e["n_pos"] != sum(x > 0 for x in v):
                fbad.append(f"{algo} {nm} {g}")
            cnt_same &= (e["n_pairs"], e["n_pos"]) == (o["n_pairs"], o["n_pos"])
        wf = max(wf, abs(np.mean(allv) - NUMS[f"{algo}_factors"][nm]["mean"]))
check("numbers.json factor means, counts, intervals (both steps)", "corrected",
      f"means max |Δ| {wf:.1e}; bad cells {fbad}", "match" if wf < 1e-9 and not fbad else "mismatch")


def changed_paths(a, b, p=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in set(a) | set(b):
            out += changed_paths(a.get(k), b.get(k), f"{p}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += changed_paths(x, y, f"{p}[{i}]")
        return out
    if isinstance(a, float) and isinstance(b, float):
        return [] if a == b or abs(a - b) < 1e-12 else [p]
    return [] if a == b else [p]


ch = changed_paths(OLD, NUMS)
top = Counter(c.split("/")[1] for c in ch)
non_hns = [c for c in ch if not (re.search(r"/(hns|hns_ci)", c) or c.split("/")[1].endswith(("_aggregate", "_factors")))]
non_ax = [c for c in ch if re.search(r"_per_game/", c) and "Asterix/" not in c]
check("numbers.json: only HNS-dependent fields changed", "only HNS values change",
      f"{len(ch)} changed values in {dict(top)}; non-HNS changes {non_hns[:3]}; per-game changes outside Asterix "
      f"{non_ax[:3]}", "match" if not non_hns and not non_ax else "mismatch")

print("== a. report.md and tables.md numbers")
tb_bad, n_cells = [], 0
for g in GAMES:
    sec = TABLES[TABLES.index(f"## {g}"):]
    sec = sec[sec.index("### Step 2"):sec.index("### Step 3")]
    for a in ARMS:
        row = next(l for l in sec.splitlines() if l.startswith(f"| {a} |"))
        hv = re.search(r"\| ([\d.-]+) \[([\d.-]+), ([\d.-]+)\] \| [\d.]+ \|$", row)
        xs = [score[("dqn", g, a, s)] for s in seeds]
        ci = boot_ci([hns(g, x) for x in xs])
        want = (f"{hns(g, np.mean(xs)):.3f}", f"{ci[0]:.3f}", f"{ci[1]:.3f}")
        n_cells += 1
        if hv.groups() != want:
            tb_bad.append((g, a, hv.groups(), want))
check("tables.md Step 2 HNS [CI], 52 rows", "HNS [95 % CI] per arm", f"{n_cells} rows checked; wrong: {tb_bad[:3]}",
      "match" if not tb_bad else "mismatch")
s3_hns = any("HNS" in l for l in TABLES.split("### Step 3")[1].splitlines()[:5])
check("tables.md Step 3 tables carry no HNS", "no HNS column", f"HNS in Step 3 header: {s3_hns}",
      "match" if not s3_hns else "mismatch")
best = {g: max(hns(g, np.mean([score[("dqn", g, a, s)] for s in seeds])) for a in ARMS) for g in GAMES}
above = sum(hns("Breakout", np.mean([score[("dqn", "Breakout", a, s)] for s in seeds])) > 1 for a in ARMS)
check("§2.1 best mean HNS", "0.11, 0.05 and 0.18; Breakout 8 of 13 above human, best 2.19",
      f"{best['Qbert']:.3f}, {best['Seaquest']:.3f}, {best['Asterix']:.3f}; {above} of 13, best {best['Breakout']:.3f}",
      "match" if ([round(best[g], 2) for g in GAMES] == [2.19, 0.11, 0.05, 0.18] and above == 8
                  and "(best mean HNS 0.11, 0.05 and 0.18)" in REPORT) else "mismatch")


def fmean(nm, g, algo="dqn"):
    return np.mean(fd[(algo, nm, g)]), sum(x > 0 for x in fd[(algo, nm, g)])


for label, nm in (("HL-Gauss base − MSE base", "base loss (hlg - mse)"), ("random head − base head", "acting head (rand - base)")):
    row = next(l for l in REPORT.splitlines() if l.startswith(f"| {label}, HNS"))
    cells = [c.strip() for c in row.split("|")[2:6]]
    want = []
    for g in GAMES:
        mu, npos = fmean(nm, g)
        dec = 2 if abs(mu) >= 1 else 3
        want.append(f"{mu:+.{dec}f} ({npos}/12)")
    check(f"§3 table row '{label}'", cells, want, "match" if cells == want else "mismatch")
iq = {a: iqm[("dqn", a)] for a in ARMS}
rk = sorted(ARMS, key=lambda a: -iq[a])
check("§3 IQM bullet: top 4 and range; lowest", "0.128–0.143: pdc-hlg-c51-rand, pdc-hlg-qr-rand, hlgauss, "
      "pdc-mse-qr-rand; pdc-mse-c51-base lowest 0.019",
      f"{rk[:4]} {iq[rk[3]]:.3f}–{iq[rk[0]]:.3f}; lowest {rk[-1]} {iq[rk[-1]]:.3f}",
      "match" if rk[:4] == ["pdc-hlg-c51-rand", "pdc-hlg-qr-rand", "hlgauss", "pdc-mse-qr-rand"] and
      (round(iq[rk[3]], 3), round(iq[rk[0]], 3), round(iq[rk[-1]], 3)) == (0.128, 0.143, 0.019) and
      "(0.128–0.143)" in REPORT and "lowest (0.019)" in REPORT else "mismatch")
hl = {g: hns(g, np.mean([score[("dqn", g, "hlgauss", s)] for s in seeds])) for g in GAMES}
r = {g: hl["Breakout"] / hl[g] for g in GAMES[1:]}
check("§3 'HL-Gauss HNS on Breakout is 11–49 times the other games'", "11–49",
      ", ".join(f"{g} {v:.1f}" for g, v in r.items()),
      "match" if (round(min(r.values())), round(max(r.values()))) == (11, 49) and "11–49 times" in REPORT else "mismatch")
bl = {g: fmean("base loss (hlg - mse)", g)[0] for g in GAMES}
rr = {g: bl["Breakout"] / bl[g] for g in GAMES[1:]}
check("Figure 4 text 'Breakout 28 to 40 times'", "28 to 40", ", ".join(f"{g} {v:.1f}" for g, v in rr.items()),
      "match" if (round(min(rr.values())), round(max(rr.values()))) == (28, 40) and "28\nto 40 times" in REPORT
      or (round(min(rr.values())), round(max(rr.values()))) == (28, 40) and "28 to 40" in REPORT.replace("\n", " ")
      else "mismatch")
r3 = next(l for l in REPORT.splitlines() if "| R3 |" in l)
hm = {g: np.mean([hns(g, score[("dqn", g, "hlgauss", s)]) - hns(g, score[("dqn", g, "mse", s)]) for s in seeds])
      for g in GAMES}
want = [f"{bl[g]:.2f} vs {hm[g]:.2f}" if g == "Breakout" else f"{bl[g]:.3f} vs {hm[g]:.3f}" for g in GAMES]
got = re.findall(r"\(([\d.]+ vs [\d.]+)\)", r3)
check("§6 R3 row (base-loss gap vs HL-Gauss − MSE gap)", got, want, "match" if got == want else "mismatch")
old_strings = ["0.145–0.161", "lowest (0.021)", "9–49", "24 to 40", "0.054 vs 0.028", "+0.054 (8/12)",
               "+0.055 (11/12)", "0.05 and 0.22", "7127.7"]
left = [s for s in old_strings if s in REPORT]
hdr = REPORT.split("## 1. Answer")[0]
left_body = [s for s in left if s not in hdr]
check("report.md: no old HNS value left (outside the header's description of the error)", "none",
      f"old strings found outside the header: {left_body}", "match" if not left_body else "mismatch")
old_tab = git("show", "HEAD:reports/2026-11-17-pdc-atari/tables.md")
old_ax = re.findall(r"\| (0\.\d{3}) \[", old_tab.split("## Asterix")[1].split("### Step 3")[0])
new_ax = re.findall(r"\| (0\.\d{3}) \[", TABLES.split("## Asterix")[1].split("### Step 3")[0])
check("tables.md: Asterix HNS values replaced", "13 new values", f"old values still present: "
      f"{[v for v in old_ax if v in new_ax and old_ax.index(v) == new_ax.index(v)]}",
      "match" if all(o != n for o, n in zip(old_ax, new_ax)) and len(new_ax) == 13 else "mismatch")
check("addendum-2026-11-18.md uses no HNS", "no HNS", f"'HNS' occurrences: {ADD.count('HNS')}, 'IQM': {ADD.count('IQM')}",
      "match" if "HNS" not in ADD and "IQM" not in ADD else "mismatch")
figs = ["fig1_aggregate_dqn.png", "fig1_aggregate_passenger.png", "fig3_factors_dqn.png", "fig3_factors_passenger.png"]
changed = git("diff", "--name-only", "HEAD", "--", "reports/2026-11-17-pdc-atari/figures/")
mt_ok = all(os.path.getmtime(os.path.join(REP, "figures", f)) >= os.path.getmtime(os.path.join(REP, "figures", "numbers.json")) - 120 for f in figs)
check("HNS figures regenerated with numbers.json", "fig1_aggregate_*, fig3_factors_* replaced",
      f"all four changed vs HEAD: {all(f in changed for f in figs)}; written with numbers.json (±2 min): {mt_ok}; "
      "viewed: Figure 3 IQM 0.143 top, Figure 4 Asterix base-loss mean ≈ 0.045",
      "match" if all(f in changed for f in figs) and mt_ok else "mismatch")

print("== b. header claims")
fac = (OLD_HUMAN_ASTERIX - RANDOM["Asterix"]) / (HUMAN["Asterix"] - RANDOM["Asterix"])
check("header: Asterix HNS divided by 1.199", "1.199", f"(8503.3 − 210)/(7127.7 − 210) = {1 / fac:.4f}",
      "match" if round(1 / fac, 3) == 1.199 else "mismatch")
low = {algo: all(NUMS[f"{algo}_aggregate"][a]["iqm"] < OLD[f"{algo}_aggregate"][a]["iqm"] for a in ARMS)
       for algo in ("dqn", "passenger")}
high = {algo: all(NUMS[f"{algo}_aggregate"][a]["og"] > OLD[f"{algo}_aggregate"][a]["og"] for a in ARMS)
        for algo in ("dqn", "passenger")}
check("header: every four-game IQM lower, every optimality gap higher", "every arm",
      f"IQM lower for all 13 arms: {low}; gap higher for all 13: {high}",
      "match" if all(low.values()) and all(high.values()) else "mismatch")
check("header: no pair count changes", "no pair count changes", f"n_pairs and n_pos equal old vs new, both steps, "
      f"all factors and games: {cnt_same}", "match" if cnt_same else "mismatch")
old_rk = sorted(ARMS, key=lambda a: -OLD["dqn_aggregate"][a]["iqm"])
moved = [a for a in ARMS if old_rk.index(a) != rk.index(a)]
old_rk3 = sorted(ARMS, key=lambda a: -OLD["passenger_aggregate"][a]["iqm"])
rk3 = sorted(ARMS, key=lambda a: -NUMS["passenger_aggregate"][a]["iqm"])
moved3 = [a for a in ARMS if old_rk3.index(a) != rk3.index(a)]
stated = [a for a in moved if re.search(rf"`{re.escape(a)}`[^.\n]*IQM|IQM[^.\n]*`{re.escape(a)}`", REPORT)]
check("header: no arm order stated in the text or conclusion changes", "no stated order changes",
      f"Step 2 IQM ranks that move: {moved} (adjacent swap); Step 3 IQM ranks that move: {moved3}; "
      f"moved arms named next to 'IQM' in the text: {stated}; per-game orders cannot change (HNS is linear per game)",
      "match" if not stated else "mismatch")


def words(lines):
    return sum(len([t for t in l.split() if re.search(r"[0-9A-Za-zÀ-ÿα-ωΑ-Ω]", t)]) for l in lines)


nt = [l for l in REPORT.splitlines() if not l.lstrip().startswith("|")]
w, w2 = words(nt), words([l for l in nt if not l.startswith("#") and not l.startswith("![](")])
check("header: about 3,200 words outside tables", "about 3,200", f"{w} (incl. headings and captions); {w2} without "
      "headings", "match" if abs(w - 3200) <= 100 or abs(w2 - 3200) <= 100 else "mismatch")
nf = REPORT.count("![](")
check("header: 10 figures", "10", nf, "match" if nf == 10 else "mismatch")
check("header: list of changed figures", "Figures 1–2 new, Figures 4 and 6 redrawn",
      "true but incomplete: Figure 3 (fig1_aggregate_dqn.png) was also regenerated with new values; the header "
      "implies it ('every four-game IQM is lower') without naming it (objection, not an error)",
      "match" if "Figures 4 and 6 redrawn" in hdr else "mismatch")

print("== c. pass-1 mismatches and objections")
S21 = REPORT[REPORT.index("### 2.1"):REPORT.index("## 3. Step 2")]
S51 = REPORT[REPORT.index("### 5.1"):REPORT.index("### 5.2")]
hl_row = next(l for l in S21.splitlines() if l.startswith("| `hlgauss` |"))
c51_row = next(l for l in S21.splitlines() if l.startswith("| `c51` |"))
check("P1-M2 HL-Gauss support", hl_row.split("|")[2].strip(), "edges −10 … +10, centres ±9.804",
      "match" if "centres −9.8, …, +9.8" in hl_row else "mismatch")
check("NEW: `c51` row 'as above' now follows the `hlgauss` row", c51_row.split("|")[2].strip(),
      "C51 uses the two-hot atoms −10, −9.6, …, +10, not the HL-Gauss bins that are now 'above'",
      "mismatch" if "as above" in c51_row else "match")
check("P1-M2 Figure 2 head label", "'over the returns −10 … +10 (points or bins)'", "fig_network.png viewed: label "
      "redrawn", "match")
cap1 = REPORT[REPORT.index("*Figure 1."):REPORT.index("*Figure 1.") + 300]
check("P1-M3 Figure 1 caption", "made by the same environment code as in training", "correct",
      "match" if "actually received" not in cap1 and "same environment code" in cap1 else "mismatch")
check("P1-M4 ball speed-up", "in the 5.1 velocity row", "restored", "match" if "speed-up" in S51 else "mismatch")
check("P1-M5 source note 13 §7.1", "cited", "restored", "match" if "note 13 §7.1" in S51 else "mismatch")
pa = next(l for l in S51.splitlines() if l.startswith("| P-a."))
check("P1-M6 P-a test variables and reason", "executed action and life loss named; reasons given",
      "restored; executed-action probe set aside because it favoured the mse arm, whose policy made probe set v2 "
      "(FINDINGS 05:58)", "match" if "executed action" in pa and "RAM probe failed" in pa else "mismatch")
life = next(l for l in REPORT.splitlines() if l.startswith("| life loss 5 steps ahead R²"))
check("NEW: P-a 'life loss 5 steps ahead is decodable and tracks score'", "tracks score",
      f"§5.2 table: {life.split('|')[2:6]}; Asterix ρ is negative and Qbert v3 is 0.26",
      "mismatch" if "tracks score" in pa else "match")
check("P1-O1 IQM drops the Breakout runs", "stated", "still true with corrected references: "
      f"{sum(set(np.argsort(M[('dqn', a)].ravel())[-3:] % 4) == {0} for a in ARMS)} of 13 arms",
      "match" if "3 Breakout runs for every arm" in REPORT else "mismatch")
check("P1-O2 overlapping bars wording", "'do not clearly separate'", "fixed",
      "match" if "do not clearly separate" in REPORT else "mismatch")
check("P1-O3 random scores 'close'", "'near … another start protocol (1 to 30 no-op actions)'",
      "wording fixed; the protocol attribution (up to 30 no-ops) is not checkable here", "cannot verify")
check("P1-O4 Figure 4 colour", "level loss in rows 1, 4, 5; base in rows 2, 3", "matches analyze.py tag()",
      "match" if "the level loss in rows 1, 4 and 5, the base in rows 2 and 3" in REPORT else "mismatch")
check("P1-O5 training heading", "'except the learning rate'", "fixed",
      "match" if "the same for every arm except the learning rate" in REPORT else "mismatch")
pc = next(l for l in S51.splitlines() if l.startswith("| P-c."))
check("P1-O6 P-c outcome", "Asterix lead reverses (−175.9, 0/3); eval does not confirm", "§5.2 table −175.9 (0/3)",
      "match" if "reverses" in pc and "−175.9 (0/3)" in REPORT.split("### 5.2")[1] else "mismatch")
check("P1-O7 'before any Step 2 result was seen'", "wording", "fixed (first Step 2 numbers in the log at 01:22)",
      "match" if "before any Step 2 result was seen" in S51 else "mismatch")
check("P1-O8 packing", "'in most Step 2 jobs'", "7 of 8 jobs", "match" if "in\nmost Step 2 jobs" in REPORT or
      "most Step 2 jobs" in REPORT.replace("\n", " ") else "mismatch")
check("P1-O9 word count", "about 3,200", "see header row", "match")
check("P1-M1 Asterix reference", "8,503.3", "fixed (rows above)", "match")

c = Counter(v for *_, v in ROWS)
print(f"\nVERDICTS: {len(ROWS)} items: {c['match']} match, {c['mismatch']} mismatch, {c['cannot verify']} cannot verify")
for item, says, truth, v in ROWS:
    if v != "match":
        print(f"{v.upper()}: {item}: {says} -> {truth}")
if "--md" in sys.argv:
    def cell(x):
        return str(x).replace("|", "/").replace("\n", " ")
    print("\n| # | item | report says | ground truth | verdict |\n|---|---|---|---|---|")
    for i, (item, says, truth, v) in enumerate(ROWS, 1):
        print(f"| {i} | {cell(item)} | {cell(says)} | {cell(truth)} | {v} |")
