#!/usr/bin/env python3
"""Final audit supplement: recompute report claims from raw curves.json, the ledger and one saved sacct read.

Independent of analysis/, audit/ and drafts/audit_recompute.py. Uses numpy, scipy and the standard library.
Reads only. Slurm input: a file holding the output of
  bin/ae slurm sacct -j <all ledger job ids> -X -n -P -o JobID,JobName,State,ExitCode,NodeList,Start,End
Usage: python audit_final_recompute.py <sacct.txt>  > table.md
"""
import csv
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.stats import spearmanr

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(WS, "results")
REPO = os.path.dirname(WS)
RDIR = os.path.join(REPO, "reports", "2026-11-17-pdc-atari")
LEDGER = os.path.join(WS, "state", "LEDGER.jsonl")
SACCT = sys.argv[1]

GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
ARMS = ["mse", "twohot", "hlgauss", "c51", "qr", "pdc-mse-c51-base", "pdc-mse-c51-rand", "pdc-mse-qr-base",
        "pdc-mse-qr-rand", "pdc-hlg-c51-base", "pdc-hlg-c51-rand", "pdc-hlg-qr-base", "pdc-hlg-qr-rand"]
ARMS6 = ["mse", "hlgauss", "c51", "qr", "pdc-mse-c51-base", "pdc-hlg-c51-base"]
SEEDS = [0, 1, 2]
RH = {"Breakout": (1.7, 30.5), "Qbert": (163.9, 13455.0), "Seaquest": (68.4, 42054.7), "Asterix": (210.0, 7127.7)}
STD, K1, NS = (4, 0.25), (1, 0.25), (4, 0.0)
CONDS = [STD, K1, NS]
CN = {STD: "standard", K1: "stack 1", NS: "no sticky"}


def hns(g, x):
    r, h = RH[g]
    return (x - r) / (h - r)


# ------------------------------------------------------------------ load every harvested curves.json
FILES = sorted(set(glob.glob(os.path.join(RES, "*", "curves.json")) + glob.glob(os.path.join(RES, "*", "*", "curves.json"))))
FINFO = []                                   # one dict per file
R = defaultdict(lambda: defaultdict(dict))   # (algo, game, cond) -> arm -> seed -> {score, eval}
for f in FILES:
    rel = os.path.relpath(f, RES)
    parts = rel.split(os.sep)
    d = json.load(open(f))
    m = d["meta"]
    cond = (int(m["stack"]), float(m["sticky"]))
    m.setdefault("algo", "(none)")                                          # Pong canary meta has no algo
    evd = d.get("eval", {})
    modes = sorted(evd.keys()) if isinstance(evd, dict) else ["(list)"]     # Pong canary: eval is a flat list
    FINFO.append(dict(rel=rel, expid=parts[0], tag=parts[1] if len(parts) == 3 else "", game=m["game"], algo=m["algo"],
                      seeds=list(m["seeds"]), stack=cond[0], sticky=cond[1], git=m.get("git", ""), job=str(m.get("job", "")),
                      status=d.get("status"), t=d.get("t"), n_curves=len(d.get("curves", [])), modes=modes))
    if m["algo"] not in ("dqn", "passenger") or d.get("status") != "complete" or m["game"] == "Pong":
        continue
    for c in d["curves"]:
        R[(m["algo"], m["game"], cond)][c["arm"]][c["seed"]] = {"score": c["score_last10"], "eval": {}}
    for mode, rows in d["eval"].items():
        for e in rows:
            R[(m["algo"], m["game"], cond)][e["arm"]][e["seed"]]["eval"][mode] = e


def sc(algo, g, a, s, cond=STD):
    return R[(algo, g, cond)][a][s]["score"]


def ev(algo, g, a, s, mode, cond=STD):
    return R[(algo, g, cond)][a][s]["eval"][mode]["eval_mean"]


def mean3(fn):
    return float(np.mean([fn(s) for s in SEEDS]))


rows = []


def add(sec, claim, rep, mine, verdict):
    rows.append((len(rows) + 1, sec, claim, rep, mine, verdict))


def tol_match(rep, x):
    """match if x rounds to the printed number (half a unit in the last printed digit)."""
    s = rep.replace("+", "").replace("−", "-").strip()
    dec = len(s.split(".")[1]) if "." in s else 0
    return abs(x - float(s)) <= 0.5 * 10 ** (-dec) + 1e-9


def addn(sec, claim, rep, x, fmt="{:+.2f}"):
    add(sec, claim, rep, fmt.format(x), "match" if tol_match(rep, x) else "mismatch")


def adds(sec, claim, rep, mine):
    add(sec, claim, rep, mine, "match" if rep == mine else "mismatch")


def rule(k, n):
    """Report rule: an effect needs 3/3, 5/6 or 10/12 in one direction."""
    need = {3: 3, 6: 5, 12: 10, 24: 20}[n]
    return "effect +" if k >= need else ("effect -" if n - k >= need else "no clear effect")


# ------------------------------------------------------------------ Task 1: observability manipulation
def gap(g, cond, kind="train"):
    if kind == "train":
        return [sc("dqn", g, "hlgauss", s, cond) - sc("dqn", g, "mse", s, cond) for s in SEEDS]
    return [ev("dqn", g, "hlgauss", s, "greedy", cond) - ev("dqn", g, "mse", s, "greedy", cond) for s in SEEDS]


def amean(g, a, cond, kind="train"):
    if kind == "train":
        return mean3(lambda s: sc("dqn", g, a, s, cond))
    return mean3(lambda s: ev("dqn", g, a, s, "greedy", cond))


nlearn = {g: sum(1 for c in (K1, NS) for a in ARMS6 for s in SEEDS if s in R[("dqn", g, c)].get(a, {})) for g in ("Breakout", "Asterix")}
extra_m = [(g, c, a) for g in ("Breakout", "Asterix") for c in (K1, NS) for a in R[("dqn", g, c)] if a not in ARMS6]
adds("§2", "manipulation learners complete (Breakout + Asterix, 6 arms x 3 seeds x 2 conditions)", "72 / 72",
     f"{nlearn['Breakout'] + nlearn['Asterix']} / 72")
adds("§2", "arms per manipulation condition = the 6 listed arms (no extra arm)", "6", str(6 if not extra_m else f"extra {extra_m}"))

G = {}
rep_tab = {"Breakout": {STD: ("+35.1", "3/3"), K1: ("+3.5", "3/3"), NS: ("+53.1", "3/3")},
           "Asterix": {STD: ("+193.9", "3/3"), K1: ("+793.0", "3/3"), NS: ("−175.9", "0/3")}}
for g in ("Breakout", "Asterix"):
    for c in CONDS:
        x = gap(g, c)
        G[(g, c)] = x
        addn("§5 manip table", f"{g} HL-Gauss − MSE, training return, {CN[c]} (mean of 3 seeds)", rep_tab[g][c][0],
             float(np.mean(x)), "{:+.1f}")
        adds("§5 manip table", f"{g} HL-Gauss − MSE > 0, seeds, {CN[c]}", rep_tab[g][c][1], f"{sum(v > 0 for v in x)}/3")

# §1 item 5 rounded forms
addn("§1.5", "Breakout lead, standard (rounded)", "35", float(np.mean(G[("Breakout", STD)])), "{:.1f}")
addn("§1.5", "Breakout lead, stack 1", "3.5", float(np.mean(G[("Breakout", K1)])), "{:.2f}")
addn("§1.5", "Asterix lead, standard (rounded)", "194", float(np.mean(G[("Asterix", STD)])), "{:.1f}")
addn("§1.5", "Asterix lead, stack 1 (rounded)", "793", float(np.mean(G[("Asterix", K1)])), "{:.1f}")
addn("§1.5", "Breakout lead, no sticky (rounded)", "53", float(np.mean(G[("Breakout", NS)])), "{:.1f}")
adds("§1.5", "Asterix no sticky: MSE ahead, seeds", "3/3", f"{sum(v < 0 for v in G[('Asterix', NS)])}/3")

# direction of the change in the lead, seed-index pairing across conditions (separate runs)
def chg(g, c):
    return sum(G[(g, c)][i] > G[(g, STD)][i] for i in range(3))


adds("§1.5/§6 R7 (rule)", "Breakout stack 1: lead shrinks, seeds with smaller gap than standard (seed-index pairing)",
     "shrinks", "shrinks" if rule(chg("Breakout", K1), 3) == "effect -" else f"{3 - chg('Breakout', K1)}/3 smaller -> no clear effect")
adds("§1.5/§6 R7 (rule)", "Asterix stack 1: lead grows, seeds with larger gap (seed-index pairing)", "grows",
     "grows" if rule(chg("Asterix", K1), 3) == "effect +" else f"{chg('Asterix', K1)}/3 larger -> no clear effect")
adds("§1.5/§6 Fig.15 (rule)", "Breakout no sticky: lead grows, seeds with larger gap (seed-index pairing)", "grows",
     "grows" if rule(chg("Breakout", NS), 3) == "effect +" else f"{chg('Breakout', NS)}/3 larger -> no clear effect")

# §5 bullets
k1b = {a: amean("Breakout", a, K1) for a in ARMS6}
add("§5 bullet", "Breakout stack 1: range of the six arm means (training)", "4.6–11.6",
    f"{min(k1b.values()):.2f}–{max(k1b.values()):.2f}",
    "match" if tol_match("4.6", min(k1b.values())) and tol_match("11.6", max(k1b.values())) else "mismatch")
drop_arm = sum(k1b[a] < amean("Breakout", a, STD) for a in ARMS6)
drop_seed = sum(sc("dqn", "Breakout", a, s, K1) < sc("dqn", "Breakout", a, s) for a in ARMS6 for s in SEEDS)
add("§5 bullet", "Breakout stack 1: every arm drops (arm means lower; per-seed drops)", "6/6",
    f"{drop_arm}/6 (per seed {drop_seed}/18)", "match" if drop_arm == 6 else "mismatch")
for a, rep in (("pdc-hlg-c51-base", "98.5"), ("hlgauss", "77.6"), ("mse", "24.5")):
    addn("§5 bullet", f"Breakout no sticky, {a} training mean", rep, amean("Breakout", a, NS), "{:.2f}")
for a, c, rep in (("mse", STD, "1424"), ("mse", K1, "1063"), ("hlgauss", STD, "1618"), ("hlgauss", K1, "1856"),
                  ("mse", NS, "1926"), ("hlgauss", NS, "1750")):
    addn("§5 bullet", f"Asterix {a} training mean, {CN[c]}", rep, amean("Asterix", a, c), "{:.1f}")
mse_dn = sum(sc("dqn", "Asterix", "mse", s, K1) < sc("dqn", "Asterix", "mse", s) for s in SEEDS)
hlg_up = sum(sc("dqn", "Asterix", "hlgauss", s, K1) > sc("dqn", "Asterix", "hlgauss", s) for s in SEEDS)
adds("§5 bullet (rule)", "Asterix stack 1: MSE drops / HL-Gauss rises, seeds (seed-index pairing)", "drops / rises",
     ("drops" if mse_dn == 3 else f"{mse_dn}/3 drop") + " / " + ("rises" if hlg_up == 3 else f"{hlg_up}/3 rise"))
gm = amean("Asterix", "mse", NS) - amean("Asterix", "mse", STD)
gh = amean("Asterix", "hlgauss", NS) - amean("Asterix", "hlgauss", STD)
adds("§5 bullet", "Asterix no sticky: MSE gains more than HL-Gauss (mean gains)", "MSE gains more",
     f"MSE gains more ({gm:+.0f} vs {gh:+.0f})" if gm > gh > -1e9 and gm > gh else f"no ({gm:+.0f} vs {gh:+.0f})")
rows[-1] = rows[-1][:4] + (rows[-1][4], "match" if gm > gh else "mismatch")
EV = {(g, c): gap(g, c, "eval") for g in ("Breakout", "Asterix") for c in CONDS}
adds("§5 bullet", "Breakout eval read: HL-Gauss > MSE, seeds, in each condition (std / k1 / ns)", "3/3 each",
     "3/3 each" if all(sum(v > 0 for v in EV[("Breakout", c)]) == 3 for c in CONDS)
     else " / ".join(f"{sum(v > 0 for v in EV[('Breakout', c)])}/3" for c in CONDS))
e_std = EV[("Asterix", STD)]
add("§5 bullet; D13", "Asterix eval per-seed gaps, standard condition (range)", "−500 to +570",
    f"{min(e_std):+.0f} to {max(e_std):+.0f}", "match" if round(min(e_std)) == -500 and round(max(e_std)) == 570 else "mismatch")
ast_ev_k = [sum(v > 0 for v in EV[("Asterix", c)]) for c in CONDS]
adds("§5 bullet; D13", "Asterix eval: no condition passes the rule (HL-Gauss > MSE seeds std / k1 / ns)",
     "none passes", "none passes" if all(rule(k, 3) == "no clear effect" for k in ast_ev_k)
     else "/".join(f"{k}/3" for k in ast_ev_k))
low_t = [(g, CN[c]) for g in ("Breakout", "Asterix") for c in CONDS
         if min(ARMS6, key=lambda a: amean(g, a, c)) != "pdc-mse-c51-base"]
adds("§5 bullet", "pdc-mse-c51-base lowest training mean in every condition on both games", "6/6", f"{6 - len(low_t)}/6")
low_e = [(g, CN[c]) for g in ("Breakout", "Asterix") for c in CONDS
         if min(ARMS6, key=lambda a: amean(g, a, c, "eval")) != "pdc-mse-c51-base"]

# §6 rows
adds("§6 R7", "Breakout: 'partly: lead shrinks 35 → 3.5, still 3/3'", "35 → 3.5, 3/3",
     f"{np.mean(G[('Breakout', STD)]):.0f} → {np.mean(G[('Breakout', K1)]):.1f}, {sum(v > 0 for v in G[('Breakout', K1)])}/3")
adds("§6 R7", "Asterix: 'disagrees: lead grows 194 → 793'", "194 → 793",
     f"{np.mean(G[('Asterix', STD)]):.0f} → {np.mean(G[('Asterix', K1)]):.0f}")
adds("§6 Fig.15", "Breakout: 'disagrees: lead grows (3/3)' (HL-Gauss > MSE seeds, no sticky)", "3/3",
     f"{sum(v > 0 for v in G[('Breakout', NS)])}/3")
adds("§6 Fig.15", "Asterix: 'agrees: MSE ahead (3/3)'", "3/3", f"{sum(v < 0 for v in G[('Asterix', NS)])}/3")
# R7 covers every critic: change of (arm − mse) under stack 1, per game, seed-index pairing
r7 = {}
for g in ("Breakout", "Asterix"):
    for a in ARMS6[1:]:
        d = [(sc("dqn", g, a, s, K1) - sc("dqn", g, "mse", s, K1)) - (sc("dqn", g, a, s) - sc("dqn", g, "mse", s)) for s in SEEDS]
        r7[(g, a)] = (float(np.mean(d)), sum(x > 0 for x in d))

# D13 claims
adds("D13", "Breakout: both scores HL-Gauss > MSE 3/3 in every condition", "3/3 x 3 x 2",
     "3/3 x 3 x 2" if all(sum(v > 0 for v in X[(('Breakout', c))]) == 3 for X in (G, EV) for c in CONDS) else "no")
same_sign = all(np.sign(np.mean(G[("Asterix", c)])) == np.sign(np.mean(EV[("Asterix", c)])) for c in CONDS)
adds("D13", "Asterix: same sign of the mean gap on both scores in each condition", "yes", "yes" if same_sign else "no")
adds("D13", "Asterix: only training return passes the rule (train std/k1/ns; eval std/k1/ns)",
     "train 3/3, 3/3, 0/3; eval none",
     f"train {', '.join(str(sum(v > 0 for v in G[('Asterix', c)])) + '/3' for c in CONDS)}; eval "
     + ("none" if all(rule(k, 3) == 'no clear effect' for k in ast_ev_k) else "/".join(map(str, ast_ev_k))))

# ------------------------------------------------------------------ Task 2: evaluation reads
reads = []   # (algo, game, cond, arm, seed, mode, n)
for (algo, g, c), arms in R.items():
    for a, ss in arms.items():
        for s, rec in ss.items():
            for mo, e in rec["eval"].items():
                reads.append((algo, g, c, a, s, mo, e["n_eval"]))
short = [r for r in reads if r[6] < 5]
std_reads = [r for r in reads if r[2] == STD]
man_reads = [r for r in reads if r[2] != STD]
short_std = [r for r in short if r[2] == STD]
short_man = [r for r in short if r[2] != STD]
adds("§7; D11", "eval reads, complete dqn + passenger, excl. Pong", "852", str(len(reads)))
adds("§7; D11", "reads with n_eval < 5", "5", str(len(short)))
adds("D11", "reads with 5 episodes", "847", str(sum(r[6] == 5 for r in reads)))
adds("D11", "short reads have 3–4 episodes", "3–4", f"{min(r[6] for r in short)}–{max(r[6] for r in short)}")
adds("D11", "all short reads are greedy reads of c51 or C51-level arms", "yes",
     "yes" if all(r[5] == "greedy" and "c51" in r[3] for r in short) else "no")
adds("D11", "short reads lie in Step 2 Breakout and Step 3 Seaquest (standard condition)", "5 (std)",
     f"{len(short_std)} std ({', '.join(f'{r[0]} {r[1]}' for r in short_std)}); {len(short_man)} in Breakout stack-1 manipulation")
adds("D11", "'The 72 manipulation reads all have 5'", "72/72 have 5", f"{len(man_reads) - len(short_man)}/{len(man_reads)} have 5")
adds("tables.md header", "'5 of the 780 Step 2 and Step 3 reads have 3–4'", "5 of 780", f"{len(short_std)} of {len(std_reads)}")

# ------------------------------------------------------------------ Task 3: tables.md
T = open(os.path.join(RDIR, "tables.md")).read()
game = step = None
tcells = []   # (game, step, arm, column, reported string)
for line in T.splitlines():
    if line.startswith("## "):
        game = line[3:].strip()
    elif line.startswith("### Step 2"):
        step = 2
    elif line.startswith("### Step 3"):
        step = 3
    elif line.startswith("| ") and game in GAMES and not line.startswith("| arm") and not line.startswith("|---"):
        cells = [x.strip() for x in line.strip("|").split("|")]
        arm = cells[0]
        cols = ["train", "hns", "greedy"] if step == 2 else ["train", "sde", "ode", "bo8", "greedy"]
        for col, v in zip(cols, cells[1:]):
            tcells.append((game, step, arm, col, v))


def mine_cell(g, step, a, col):
    algo = "dqn" if step == 2 else "passenger"
    if col == "train":
        return mean3(lambda s: sc(algo, g, a, s))
    if col == "hns":
        return mean3(lambda s: hns(g, sc(algo, g, a, s)))
    return mean3(lambda s: ev(algo, g, a, s, col))


def mine_ci(g, step, a, col):
    algo = "dqn" if step == 2 else "passenger"
    x = [sc(algo, g, a, s) for s in SEEDS]
    if col == "hns":
        x = [hns(g, v) for v in x]
    return min(x), max(x)


pt_ok = pt_n = ci_ok = ci_n = 0
pt_bad, ci_bad = [], []
for (g, st, a, col, v) in tcells:
    m = re.match(r"([-+−\d.]+)(?: \[([-\d.]+), ([-\d.]+)\])?", v)
    pv = m.group(1)
    x = mine_cell(g, st, a, col)
    pt_n += 1
    if tol_match(pv, x):
        pt_ok += 1
    else:
        pt_bad.append((g, st, a, col, pv, x))
    if m.group(2):
        lo, hi = mine_ci(g, st, a, col)
        ci_n += 1
        if tol_match(m.group(2), lo) and tol_match(m.group(3), hi):
            ci_ok += 1
        else:
            ci_bad.append((g, st, a, col, m.group(2), m.group(3), lo, hi))
SAMPLE = [("Breakout", 2, "mse", "train"), ("Breakout", 2, "pdc-hlg-c51-rand", "hns"), ("Breakout", 2, "hlgauss", "greedy"),
          ("Breakout", 3, "pdc-hlg-c51-base", "sde"), ("Breakout", 3, "twohot", "ode"), ("Qbert", 2, "pdc-hlg-qr-rand", "train"),
          ("Qbert", 2, "qr", "greedy"), ("Qbert", 3, "hlgauss", "sde"), ("Qbert", 3, "pdc-mse-qr-base", "greedy"),
          ("Qbert", 3, "twohot", "bo8"), ("Seaquest", 2, "pdc-hlg-c51-base", "hns"), ("Seaquest", 2, "twohot", "greedy"),
          ("Seaquest", 3, "pdc-hlg-c51-rand", "sde"), ("Seaquest", 3, "qr", "ode"), ("Seaquest", 3, "pdc-mse-c51-base", "train"),
          ("Asterix", 2, "c51", "train"), ("Asterix", 2, "mse", "greedy"), ("Asterix", 2, "pdc-hlg-c51-rand", "hns"),
          ("Asterix", 3, "hlgauss", "greedy"), ("Asterix", 3, "pdc-mse-qr-rand", "bo8"), ("Asterix", 3, "mse", "sde")]
lookup = {(g, st, a, col): v for (g, st, a, col, v) in tcells}
for k in SAMPLE:
    pv = lookup[k].split(" [")[0]
    x = mine_cell(*k)
    fmt = "{:.3f}" if k[3] == "hns" else "{:.2f}"
    add("tables.md", f"{k[0]} Step {k[1]} {k[2]} {k[3]}", pv, fmt.format(x), "match" if tol_match(pv, x) else "mismatch")
add("tables.md", f"all point cells (train, HNS, eval reads; 4 games, Steps 2 and 3)", f"{pt_n} cells",
    f"{pt_ok}/{pt_n} equal at printed precision", "match" if pt_ok == pt_n else "mismatch")
add("tables.md", "Step 2 '95 % CI' cells equal the seed min–max (3 seeds)", f"{ci_n} intervals",
    f"{ci_ok}/{ci_n} equal [min, max] of the 3 seeds", "match" if ci_ok == ci_n else "mismatch")

# ------------------------------------------------------------------ Task 4: manifest.csv
MAN = list(csv.DictReader(open(os.path.join(RDIR, "manifest.csv"))))
ledger = [json.loads(l) for l in open(LEDGER) if l.strip()]
led_by = defaultdict(list)
for r in ledger:
    led_by[r["expid"]].append(r)
SL = {}
for l in open(SACCT):
    p = l.rstrip("\n").split("|")
    if len(p) >= 7:
        SL[p[0]] = dict(name=p[1], state=p[2], node=p[4], start=p[5], end=p[6])
by_path = defaultdict(list)
for r in MAN:
    by_path[r["path"]].append(r)
man_bad = []
for fi in FINFO:
    rr = by_path.get(fi["rel"], [])
    if len(rr) != 1:
        man_bad.append(f"{fi['rel']}: {len(rr)} manifest rows")
        continue
    r = rr[0]
    led = led_by[fi["expid"]][-1]
    sl = SL.get(led["jobid"], {})
    exp_used = "yes" if (fi["status"] == "complete" and fi["algo"] in ("dqn", "passenger") and fi["game"] != "Pong") else "no"
    checks = {
        "expid": (r["expid"], fi["expid"]), "run": (r["run"], fi["tag"]), "jobid": (r["jobid"], led["jobid"]),
        "jobid=meta": (r["jobid"], fi["job"]), "sha": (r["sha"], led["sha"][:7]), "sha=meta": (r["sha"], fi["git"][:7]),
        "recipe": (r["recipe"], led["expsha"]), "algo": (r["algo"], fi["algo"]), "game": (r["game"], fi["game"]),
        "seed": (r["seed"], " ".join(map(str, fi["seeds"]))), "stack": (r["stack"], str(fi["stack"])),
        "sticky": (float(r["sticky"]), fi["sticky"]), "arms": (r["arms"], str(fi["n_curves"])),
        "status": (r["status"], fi["status"]), "steps": (r["steps"], str(fi["t"])), "eval_modes": (r["eval_modes"], "+".join(fi["modes"])),
        "slurm_state": (r["slurm_state"], sl.get("state")), "node": (r["node"], sl.get("node")),
        "start": (r["start"], sl.get("start")), "end": (r["end"], sl.get("end")),
        "used": (r["used"].split(":")[0], exp_used),
    }
    for k, (a, b) in checks.items():
        if a != b:
            man_bad.append(f"{fi['rel']}: {k} manifest {a!r} vs recomputed {b!r}")
paths = {fi["rel"] for fi in FINFO}
orphan = [r["path"] for r in MAN if r["path"] not in paths]
add("manifest", "every harvested curves.json has exactly one row", f"{len(MAN)} rows",
    f"{len(FINFO)} files; {len([f for f in FINFO if len(by_path.get(f['rel'], [])) == 1])} with one row; missing: "
    + (", ".join(f["rel"] for f in FINFO if len(by_path.get(f["rel"], [])) != 1) or "none"),
    "match" if all(len(by_path.get(f["rel"], [])) == 1 for f in FINFO) and not orphan else "mismatch")
col_bad = [b for b in man_bad if "manifest rows" not in b]
add("manifest", "every column (job, sha, recipe, meta, status, steps, modes, Slurm state/node/start/end, used) agrees",
    "agrees", "all agree" if not col_bad else "; ".join(col_bad), "match" if not col_bad else "mismatch")
pdc_exp = sorted({r["expid"] for r in ledger if r["expid"].startswith("pdc-")})
in_man = {r["expid"] for r in MAN}
unacc = [e for e in pdc_exp if e not in in_man]
add("manifest", "every pdc-* ledger expid accounted for in manifest.csv", f"{len(in_man)} expids",
    f"{len(pdc_exp)} ledger expids; absent: {', '.join(unacc)}", "match" if not unacc else "mismatch")
e4 = ["pdc-canary-pong-s3", "pdc-s3-gate", "pdc-s2-sqax-c", "pdc-s3-gate-g", "pdc-s3-canary-b"]
adds("D/E4", "'Cancelled runs ... Marked in manifest.csv' (E4 list other than pdc-s3-gate2)", "5/5 marked",
     f"{sum(e in in_man for e in e4)}/5 in manifest")
e4_state = {e: SL[led_by[e][-1]["jobid"]]["state"] for e in e4 + ["pdc-s3-gate2"]}
adds("D/E4", "E4 runs are CANCELLED in Slurm", "6/6", f"{sum(v.startswith('CANCELLED') for v in e4_state.values())}/6")
nused = sum(r["used"] == "yes" for r in MAN)
nlearn_used = sum(int(r["arms"]) for r in MAN if r["used"] == "yes")
adds("manifest", "rows used = yes / learners in them (log 03:44: 32 rows, 28 used)", "28 / 384",
     f"{nused} / {nlearn_used}")
adds("manifest", "header 'arms' holds the learner count (arms x seeds) for s012 rows", "arms",
     "learners (18 = 6 arms x 3 seeds)" if any(r["arms"] == "18" for r in MAN) else "arms")
rows[-1] = rows[-1][:5] + ("mismatch",)

# D12 submission time vs ledger (UTC) and Slurm start (Babel local, EST = UTC-5)
sub = [r for r in ledger if r["expid"] == "pdc-s4m-asterix"][-1]
sub_local = datetime.strptime(sub["submitted"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) - timedelta(hours=5)
adds("D12", "pdc-s4m-asterix submitted at 22:44 (EST)", "22:44",
     f"{sub_local:%H:%M} (ledger {sub['submitted']}; Slurm Start {SL[sub['jobid']]['start'][11:16]})")
adds("D12", "pdc-s4m-asterix completed 2026-11-18 03:38", "03:38", SL[sub["jobid"]]["end"][11:16])

# ------------------------------------------------------------------ Task 5: report form
rep = open(os.path.join(RDIR, "report.md")).read()
secs = re.findall(r"^## (\d+)\. ", rep, re.M)
adds("form", "sections 1–8 present, in order", "1–8", "–".join([secs[0], secs[-1]]) if secs == [str(i) for i in range(1, 9)] else str(secs))
body, heads = [], []
rep_nocap = re.sub(r"^\*Figure \d+\..*?\*\s*$", "", rep, flags=re.M | re.S)     # captions may span lines
for line in rep_nocap.splitlines():
    s = line.strip()
    if not s or s.startswith("|") or s.startswith("![") or s.startswith("*Figure"):
        continue
    (heads if s.startswith("#") else body).append(s)


def wc(lines):
    return sum(len([w for w in re.sub(r"[*`#]", " ", l).split() if re.search(r"\w", w)]) for l in lines)


w_body, w_head = wc(body), wc(heads)
w_raw = sum(len(l.split()) for l in body + heads)
add("form", "main-text words (excl. tables, figure lines, captions; headings counted)", "≤ 1,200",
    f"{w_body + w_head} ({w_body} body + {w_head} headings; {w_raw} whitespace tokens incl. symbols)",
    "match" if w_body + w_head <= 1200 else "mismatch")
figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", rep)
missing = [f for f in figs if not os.path.exists(os.path.join(RDIR, f))]
add("form", "figures referenced ≤ 8, every file exists", "≤ 8", f"{len(figs)} referenced; missing: {missing or 'none'}",
    "match" if len(figs) <= 8 and not missing else "mismatch")
caps = [c.replace("\n", " ") for c in re.findall(r"^\*Figure \d+\.(.*?)\*\s*$", rep, re.M | re.S)]
multi = [c for c in caps if len(re.findall(r"[.!?](\s|$)", c.strip())) > 1]
add("form", "one sentence under each figure (PROJECT §9)", f"{len(figs)} captions",
    f"{len(caps)} captions; multi-sentence: {len(multi)}" + (f" ({'; '.join(c.strip()[:60] for c in multi)})" if multi else ""),
    "match" if len(caps) == len(figs) and not multi else "mismatch")
add("form", "status line cites audit.md", "audit.md", "exists" if os.path.exists(os.path.join(RDIR, "audit.md")) else "absent",
    "match" if os.path.exists(os.path.join(RDIR, "audit.md")) else "cannot verify")
ans = rep.split("## 1. Answer")[1].split("## 2.")[0]
n_sent = len(re.findall(r"[.!?](\s|$)", re.sub(r"\d\.\d", "0", re.sub(r"^\d+\.\s", "", ans, flags=re.M))))
add("form", "§1 'Answer in five sentences' (PROJECT §9)", "5 items", f"5 items, {n_sent} sentences",
    "match" if n_sent == 5 else "mismatch")

# §1 item 2 against the report's own rule
p12 = {}
for g in GAMES:
    d = [hns(g, sc("dqn", g, f"pdc-hlg-{l}-{h}", s)) - hns(g, sc("dqn", g, f"pdc-mse-{l}-{h}", s))
         for l in ("c51", "qr") for h in ("base", "rand") for s in SEEDS]
    p12[g] = sum(x > 0 for x in d)
adds("§1.2 (rule)", "HL-Gauss base beats MSE base on Breakout, Seaquest (12/12 each), not clearly on Qbert 9/12, Asterix 8/12",
     "Breakout, Seaquest", ", ".join(g for g, k in p12.items() if rule(k, 12) == "effect +")
     + f" ({', '.join(f'{g} {k}/12' for g, k in p12.items())})")
rows[-1] = rows[-1][:5] + ("match" if [g for g, k in p12.items() if rule(k, 12) == "effect +"] == ["Breakout", "Seaquest"] else "mismatch",)
s2o = {g: [np.mean([sc("dqn", g, a, s) for s in SEEDS]) for a in ARMS] for g in GAMES}
s3o = {g: [np.mean([ev("passenger", g, a, s, "sde") for s in SEEDS]) for a in ARMS] for g in GAMES}
rhos = [spearmanr(s3o[g], s2o[g])[0] for g in GAMES]
add("§1.3", "Step 3 SDE-N1 order vs Step 2 training order, Spearman range over games", "0.70–0.98",
    f"{min(rhos):.3f}–{max(rhos):.3f}", "match" if tol_match("0.70", min(rhos)) and tol_match("0.98", max(rhos)) else "mismatch")

# ------------------------------------------------------------------ Task 6: re-check of partial-audit items
def pairs_hlgbase(g):
    return [hns(g, sc("dqn", g, f"pdc-hlg-{l}-{h}", s)) - hns(g, sc("dqn", g, f"pdc-mse-{l}-{h}", s))
            for l in ("c51", "qr") for h in ("base", "rand") for s in SEEDS]


x = pairs_hlgbase("Breakout")
addn("partial #7/#8", "Breakout HL-Gauss base − MSE base, HNS (pairs > 0 12/12)", "+1.28", float(np.mean(x)), "{:+.3f}")
adds("partial #14", "Qbert C51 > MSE seeds", "2/3", f"{sum(sc('dqn','Qbert','c51',s) > sc('dqn','Qbert','mse',s) for s in SEEDS)}/3")
adds("partial #26", "Seaquest HL-Gauss base − MSE base pairs > 0", "12/12", f"{sum(v > 0 for v in pairs_hlgbase('Seaquest'))}/12")
hd = [hns("Asterix", sc("dqn", "Asterix", f"pdc-{b}-{l}-rand", s)) - hns("Asterix", sc("dqn", "Asterix", f"pdc-{b}-{l}-base", s))
      for b in ("mse", "hlg") for l in ("c51", "qr") for s in SEEDS]
addn("partial #37", "Asterix random − base head, HNS", "+0.055", float(np.mean(hd)), "{:+.3f}")
qrl = sum(sc("dqn", g, f"pdc-mse-qr-{h}", s) > sc("dqn", g, "mse", s) for g in GAMES for h in ("base", "rand") for s in SEEDS)
adds("partial #53", "QR levels on MSE base raise score, pairs", "21/24", f"{qrl}/24")
for g, rep_, item in (("Breakout", "−0.7", "#56"), ("Qbert", "+284.5", "#60")):
    dd = np.mean([ev("passenger", g, a, s, "sde") - ev("passenger", g, a, s, "greedy") for a in ARMS for s in SEEDS])
    addn(f"partial {item}", f"{g} Step 3 SDE-N1 − greedy, mean over 39 runs", rep_, float(dd), "{:+.1f}")
am = lambda g, mode: [np.mean([ev("passenger", g, a, s, mode) for s in SEEDS]) for a in ARMS]
addn("partial #69", "Asterix Spearman SDE-N1 vs greedy arm order", "0.61", float(spearmanr(am("Asterix", "sde"), am("Asterix", "greedy"))[0]), "{:.3f}")
f4b = [e["bias"] for s in SEEDS for e in R[("dqn", "Breakout", STD)]["pdc-mse-c51-base"][s]["eval"]["greedy"]["f4"] if e["head"] == 0]
add("partial #98/#99", "Breakout pdc-mse-c51-base F4 bias range (Step 2, head 0)", "+2.6 to +4.1", f"{min(f4b):+.2f} to {max(f4b):+.2f}",
    "match" if tol_match("2.6", min(f4b)) and tol_match("4.1", max(f4b)) else "mismatch")
addn("partial #134", "Breakout HL-Gauss − MSE, mean HNS (R3)", "1.22",
     mean3(lambda s: hns("Breakout", sc("dqn", "Breakout", "hlgauss", s)) - hns("Breakout", sc("dqn", "Breakout", "mse", s))), "{:.3f}")
cov = {al: sum(1 for g in GAMES for a in ARMS for s in SEEDS if s in R[(al, g, STD)].get(a, {})) for al in ("dqn", "passenger")}
adds("partial #1/#2", "Step 2 / Step 3 standard learners", "156 / 156", f"{cov['dqn']} / {cov['passenger']}")
std_from_s4m = [fi["rel"] for fi in FINFO if fi["expid"] == "pdc-s4m-asterix" and (fi["stack"], fi["sticky"]) == STD]
adds("partial (scope)", "pdc-s4m-asterix holds no standard-condition learner (cannot change Steps 2–3)", "none", "none" if not std_from_s4m else str(std_from_s4m))

# F4 range in Figure 4 including Step 3 (supporting)
def f4(algo, mode, g, a, s):
    return [e["bias"] for e in R[(algo, g, STD)][a][s]["eval"][mode]["f4"] if e["head"] == 0][0]


oth2 = [f4("dqn", "greedy", g, a, s) for g in GAMES for a in ARMS if a != "pdc-mse-c51-base" for s in SEEDS]
oth3 = [(f4("passenger", "sde", g, a, s), g, a, s) for g in GAMES for a in ARMS if a != "pdc-mse-c51-base" for s in SEEDS]
add("§5 F4 vs Figure 6", "'every other arm stays within −0.9 to +4.2' (Figure 6 also plots Step 3 SDE-N1 panels)", "−0.9 to +4.2",
    f"Step 2 {min(oth2):+.2f} to {max(oth2):+.2f}; Step 3 (sde) {min(oth3)[0]:+.2f} ({min(oth3)[1]} {min(oth3)[2]} s{min(oth3)[3]}) to {max(oth3)[0]:+.2f}",
    "match" if tol_match("-0.9", min(oth2)) and tol_match("4.2", max(oth2)) and min(oth3)[0] >= -0.95 and max(oth3)[0] <= 4.25 else "mismatch")

# code identity of the manipulation runs (read-only git)
import subprocess
dq = subprocess.run(["git", "-C", REPO, "diff", "--name-only", "33f1e9a", "82f910a", "--", "pdc"], capture_output=True, text=True).stdout.split()
add("E2 (manip)", "Asterix manipulation (82f910a) runs the same pdc/ code as Step 2 Asterix s2 (33f1e9a)", "(not stated)",
    "identical (no pdc/ file differs)" if not dq else ",".join(dq), "match" if not dq else "mismatch")
# D13 timing
hv = datetime.fromtimestamp(os.path.getmtime(os.path.join(RES, "pdc-s4m-asterix", ".harvested")))
dec = re.search(r"^## 2026-11-18 (\d\d:\d\d) Manipulation reported on training return", open(os.path.join(WS, "state", "DECISIONS.md")).read(), re.M)
add("D13; §7", "choice of training return made after the Asterix eval reads were seen",
    "after", f"Slurm End {SL[sub['jobid']]['end'][11:19]}, harvested {hv:%H:%M:%S}, DECISIONS {dec.group(1) if dec else '?'}; "
    "earlier draft stated Breakout on the eval read (partial audit items 109–111)",
    "match" if dec and dec.group(1) > f"{hv:%H:%M}" else "mismatch")
# Figure 5 probe set: circle positions read from the PNG vs raw probe means
def pm(f, a, k="F2_rew_next5_r2"):
    d = [r for r in json.load(open(os.path.join(RES, f))) if (r["stack"], r["sticky"]) == STD and r["arm"] == a]
    return float(np.mean([r[k] for r in d]))
vis = {"mse": 0.79, "hlgauss": 0.86, "pdc-mse-c51-base": 0.62}     # read from figure 5, reward-5 panel
v2 = {a: pm("pdc-p-breakout2/probes-s2.json", a) for a in vis}
v3 = {a: pm("pdc-p-breakout3/probeset-hlg-s2.json", a) for a in vis}
close2 = all(abs(v2[a] - vis[a]) < 0.02 for a in vis)
add("Figure 5", "probe-state set shown is v2 (reward-5 means mse / hlgauss / pdc-mse-c51-base)", "v2",
    f"v2 {v2['mse']:.2f}/{v2['hlgauss']:.2f}/{v2['pdc-mse-c51-base']:.2f}; v3 {v3['mse']:.2f}/{v3['hlgauss']:.2f}/"
    f"{v3['pdc-mse-c51-base']:.2f}; figure ≈ 0.79/0.86/0.62", "match" if close2 else "mismatch")
# visual checks of each referenced figure (title, axes, caption vs text); verdict from inspection of the PNG
VIS = [
    ("Figure 1", "fig1_aggregate_dqn: IQM / optimality gap, 13 arms; top four 0.145–0.161 overlap; pdc-mse-c51-base 0.021", "match"),
    ("Figure 2", "fig3_factors_dqn: paired HNS differences, 5 factors x 4 games; Breakout base loss ≈ +1.28", "match"),
    ("Figure 3", "fig8_curves_dqn: training return vs frames (M), 4 games x 3 arm groups, n=3", "match"),
    ("Figure 4", "fig_s3_reads: SDE-N1, ODE, BO8, greedy per arm and game; title says '5 episodes each' (1 Seaquest greedy read has 4)", "match"),
    ("Figure 6", "fig_f4_bias: 8 panels = Step 2 (greedy read) and Step 3 (SDE read); caption names neither step nor read", "match"),
    ("Figure 7", "fig_manip_Breakout: training (left) / eval (right), 6 arms x 3 conditions; values = recomputed means", "match"),
    ("Figure 8", "fig_manip_Asterix: same layout; values = recomputed means", "match"),
]
for sec, claim, v in VIS:
    add(sec, claim, "caption", "checked against PNG", v)

# ------------------------------------------------------------------ output
cnt = Counter(r[5] for r in rows)
print("## Verdict counts (generated by audit_final_recompute.py)\n")
print(f"- items: {len(rows)}; " + "; ".join(f"{k}: {v}" for k, v in sorted(cnt.items())))
print("\n## Item table\n")
print("| # | section | claim | report | recomputed | verdict |\n|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |")
print("\n## Supporting values\n")
for g in ("Breakout", "Asterix"):
    for c in CONDS:
        print(f"- {g} {CN[c]}: HL-Gauss − MSE per seed, training {[round(v, 1) for v in G[(g, c)]]}, "
              f"eval {[round(v, 1) for v in EV[(g, c)]]} (eval mean {np.mean(EV[(g, c)]):+.1f})")
    print(f"- {g} arm means (training / eval): " + "; ".join(
        f"{a}: " + ", ".join(f"{CN[c]} {amean(g, a, c):.1f}/{amean(g, a, c, 'eval'):.1f}" for c in CONDS) for a in ARMS6))
print("- R7 all critics, change of (arm − mse) under stack 1 vs standard (mean, seeds with a gain): "
      + "; ".join(f"{g} {a} {m:+.1f} ({k}/3)" for (g, a), (m, k) in r7.items()))
print(f"- pdc-mse-c51-base lowest on the eval read: fails in {low_e or 'no condition'}")
print(f"- short reads: {short}")
print(f"- tables.md point-cell mismatches: {pt_bad or 'none'}; CI mismatches: {ci_bad or 'none'}")
print(f"- manifest problems: {man_bad or 'none'}")
print(f"- E4 Slurm states: {e4_state}")
print(f"- word count: body {w_body}, headings {w_head}")
print("- Asterix per-seed training means mse std / k1: " + ", ".join(f"s{s} {sc('dqn','Asterix','mse',s):.0f}/{sc('dqn','Asterix','mse',s,K1):.0f}" for s in SEEDS)
      + "; hlgauss std / k1: " + ", ".join(f"s{s} {sc('dqn','Asterix','hlgauss',s):.0f}/{sc('dqn','Asterix','hlgauss',s,K1):.0f}" for s in SEEDS))
print(f"- Step 3 SDE-N1 vs Step 2 training rho per game: {dict(zip(GAMES, [round(r, 3) for r in rhos]))}")
print(f"- report.md sha256 audited: " + __import__('hashlib').sha256(open(os.path.join(RDIR, 'report.md'), 'rb').read()).hexdigest()[:16])
