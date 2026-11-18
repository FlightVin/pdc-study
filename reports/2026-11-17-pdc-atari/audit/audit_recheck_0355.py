#!/usr/bin/env python3
"""Re-check of the parts of the final report changed after 03:46 (report.md 03:54:58 and companions).

Independent of analysis/ and of the project code. numpy, scipy, standard library only. Read-only.
Slurm input: saved output of
  bin/ae slurm sacct -j <all ledger job IDs> -X -n -P -o JobID,JobName,State,Restarts,NodeList,Start,End,Eligible,Submit
Usage: python audit_recheck_0355.py <sacct2.txt>
"""
import csv
import glob
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import spearmanr

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(WS, "results")
RDIR = os.path.join(os.path.dirname(WS), "reports", "2026-11-17-pdc-atari")
GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
ARMS = ["mse", "twohot", "hlgauss", "c51", "qr", "pdc-mse-c51-base", "pdc-mse-c51-rand", "pdc-mse-qr-base",
        "pdc-mse-qr-rand", "pdc-hlg-c51-base", "pdc-hlg-c51-rand", "pdc-hlg-qr-base", "pdc-hlg-qr-rand"]
ARMS6 = ["mse", "hlgauss", "c51", "qr", "pdc-mse-c51-base", "pdc-hlg-c51-base"]
SEEDS = [0, 1, 2]
RH = {"Breakout": (1.7, 30.5), "Qbert": (163.9, 13455.0), "Seaquest": (68.4, 42054.7), "Asterix": (210.0, 7127.7)}
STD, K1, NS = (4, 0.25), (1, 0.25), (4, 0.0)
CONDS = [STD, K1, NS]
hns = lambda g, x: (x - RH[g][0]) / (RH[g][1] - RH[g][0])

# ---------------------------------------------------------------- load
FILES = sorted(set(glob.glob(os.path.join(RES, "*", "curves.json")) + glob.glob(os.path.join(RES, "*", "*", "curves.json"))))
R = defaultdict(lambda: defaultdict(dict))
LEARN = []     # (path, arm, seed, game, algo, stack, sticky, status)
for f in FILES:
    rel = os.path.relpath(f, RES)
    d = json.load(open(f))
    m = d["meta"]
    algo = m.get("algo", "dqn")          # Pong canary meta has no algo; its learner is a DQN-path run
    cond = (int(m["stack"]), float(m["sticky"]))
    for c in d["curves"]:
        LEARN.append((rel, c["arm"], c["seed"], m["game"], algo, cond[0], cond[1], d.get("status")))
    if algo not in ("dqn", "passenger") or d.get("status") != "complete" or m["game"] == "Pong":
        continue
    for c in d["curves"]:
        R[(algo, m["game"], cond)][c["arm"]][c["seed"]] = {"score": c["score_last10"], "eval": {}}
    for mode, rows_ in d["eval"].items():
        for e in rows_:
            R[(algo, m["game"], cond)][e["arm"]][e["seed"]]["eval"][mode] = e

sc = lambda al, g, a, s, c=STD: R[(al, g, c)][a][s]["score"]
ev = lambda al, g, a, s, mo, c=STD: R[(al, g, c)][a][s]["eval"][mo]["eval_mean"]
m3 = lambda fn: float(np.mean([fn(s) for s in SEEDS]))


def f4(al, mo, g, a, s):
    return [e["bias"] for e in R[(al, g, STD)][a][s]["eval"][mo]["f4"] if e["head"] == 0][0]


rows = []


def add(sec, claim, rep, mine, ok):
    rows.append((len(rows) + 1, sec, claim, rep, mine, ok if isinstance(ok, str) else ("match" if ok else "mismatch")))


def tm(rep, x):
    s = rep.replace("+", "").replace("−", "-").strip()
    dec = len(s.split(".")[1]) if "." in s else 0
    return abs(x - float(s)) <= 0.5 * 10 ** (-dec) + 1e-9


def rule(k, n):
    need = {3: 3, 6: 5, 12: 10, 24: 20}[n]
    return "+" if k >= need else ("-" if n - k >= need else "0")


rep = open(os.path.join(RDIR, "report.md")).read()
dev = open(os.path.join(RDIR, "deviations.md")).read()
tab = open(os.path.join(RDIR, "tables.md")).read()

# ---------------------------------------------------------------- 1. §1
s1 = rep.split("## 1. Answer")[1].split("## 2.")[0]
items = re.split(r"\n\d\. ", "\n" + s1.strip())[1:]
nsent = [len(re.findall(r"[.!?](?:\s|$)", re.sub(r"(\d)\.(\d)", r"\1\2", it.strip()))) for it in items]
add("§1 form", "five numbered items, one sentence each", "5 x 1", f"{len(items)} items, sentences {nsent}",
    len(items) == 5 and all(n == 1 for n in nsent))
hm = sum(sc("dqn", g, "hlgauss", s) > sc("dqn", g, "mse", s) for g in GAMES for s in SEEDS)
cm = sum(sc("dqn", g, "c51", s) > sc("dqn", g, "mse", s) for g in GAMES for s in SEEDS)
add("§1.1", "HL-Gauss > MSE pairs; C51 > MSE pairs (rule: 10/12)", "12/12; 2/12", f"{hm}/12; {cm}/12", hm == 12 and cm == 2)
pb = {g: sum(hns(g, sc("dqn", g, f"pdc-hlg-{l}-{h}", s)) > hns(g, sc("dqn", g, f"pdc-mse-{l}-{h}", s))
             for l in ("c51", "qr") for h in ("base", "rand") for s in SEEDS) for g in GAMES}
add("§1.2", "HL-Gauss base beats MSE base: Breakout 12/12, Seaquest 12/12; not clearly Qbert 9/12, Asterix 8/12",
    "B 12, S 12 beat; Q 9, A 8 unclear", ", ".join(f"{g[0]} {k}/12 ({rule(k, 12)})" for g, k in pb.items()),
    [pb[g] for g in GAMES] == [12, 9, 12, 8] and [rule(pb[g], 12) for g in GAMES] == ["+", "0", "+", "0"])
c51l = sum(sc("dqn", g, f"pdc-mse-c51-{h}", s) < sc("dqn", g, "mse", s) for g in GAMES for h in ("base", "rand") for s in SEEDS)
qrl = sum(sc("dqn", g, f"pdc-mse-qr-{h}", s) > sc("dqn", g, "mse", s) for g in GAMES for h in ("base", "rand") for s in SEEDS)
add("§1.2", "C51 levels on MSE base lower score / QR levels raise it, pairs", "24/24; 21/24", f"{c51l}/24; {qrl}/24",
    c51l == 24 and qrl == 21)
ov = sum(f4("dqn", "greedy", g, "pdc-mse-c51-base", s) > 0 for g in GAMES for s in SEEDS)
add("§1.2", "pdc-mse-c51-base overestimates value on every game (Step 2 F4 bias > 0, game-seeds)", "every game",
    f"{ov}/12", ov == 12)
s2o = {g: [m3(lambda s: sc("dqn", g, a, s)) for a in ARMS] for g in GAMES}
s3o = {g: [m3(lambda s: ev("passenger", g, a, s, "sde")) for a in ARMS] for g in GAMES}
rh = [spearmanr(s3o[g], s2o[g])[0] for g in GAMES]
add("§1.3", "Spearman ρ Step 3 SDE-N1 vs Step 2 order, range", "0.70–0.98", f"{min(rh):.3f}–{max(rh):.3f}",
    tm("0.70", min(rh)) and tm("0.98", max(rh)))
hs = sum(ev("passenger", g, "hlgauss", s, "sde") > ev("passenger", g, "mse", s, "sde") for g in GAMES for s in SEEDS)
low = sum(ARMS[int(np.argmin(s3o[g]))] == "pdc-mse-c51-base" for g in GAMES)
add("§1.3", "HL-Gauss > MSE on SDE-N1 pairs; pdc-mse-c51-base lowest SDE-N1 mean, games", "12/12; 4/4", f"{hs}/12; {low}/4",
    hs == 12 and low == 4)


def gap(g, c, kind):
    if kind == "t":
        return [sc("dqn", g, "hlgauss", s, c) - sc("dqn", g, "mse", s, c) for s in SEEDS]
    return [ev("dqn", g, "hlgauss", s, "greedy", c) - ev("dqn", g, "mse", s, "greedy", c) for s in SEEDS]


G = {(g, c, k): gap(g, c, k) for g in ("Breakout", "Asterix") for c in CONDS for k in "te"}
mg = lambda g, c, k: float(np.mean(G[(g, c, k)]))
add("§1.5", "leads (training): Breakout 35 → 3.5, Asterix 194 → 793, Breakout no sticky 53, Asterix no sticky MSE ahead 3/3",
    "35 → 3.5; 194 → 793; 53; 3/3",
    f"{mg('Breakout', STD, 't'):.1f} → {mg('Breakout', K1, 't'):.2f}; {mg('Asterix', STD, 't'):.1f} → {mg('Asterix', K1, 't'):.1f}; "
    f"{mg('Breakout', NS, 't'):.1f}; {sum(v < 0 for v in G[('Asterix', NS, 't')])}/3",
    tm("35", mg("Breakout", STD, "t")) and tm("3.5", mg("Breakout", K1, "t")) and tm("194", mg("Asterix", STD, "t"))
    and tm("793", mg("Asterix", K1, "t")) and tm("53", mg("Breakout", NS, "t")) and all(v < 0 for v in G[("Asterix", NS, "t")]))
wid_e = sum(G[("Asterix", K1, "e")][i] > G[("Asterix", STD, "e")][i] for i in range(3))
k1_e = sum(v > 0 for v in G[("Asterix", K1, "e")])
ns_e = sum(v < 0 for v in G[("Asterix", NS, "e")])
add("§1.5", "'the Asterix evaluation reads confirm neither Asterix change' (rule 3/3)", "neither confirmed",
    f"stack 1: eval lead widens {wid_e}/3 (seed index), HL-Gauss ahead {k1_e}/3, mean gap {mg('Asterix', STD, 'e'):+.1f} → "
    f"{mg('Asterix', K1, 'e'):+.1f}; no sticky: MSE ahead {ns_e}/3, mean gap {mg('Asterix', NS, 'e'):+.1f}",
    rule(wid_e, 3) != "+" and rule(k1_e, 3) != "+" and rule(ns_e, 3) != "+")

# ---------------------------------------------------------------- 2. figures and captions
figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", rep)
caps = [(n, c.replace("\n", " ").strip()) for n, c in re.findall(r"^\*Figure (\d+)\.(.*?)\*\s*$", rep, re.M | re.S)]
add("figures", "figures ≤ 8, all files exist, numbered 1–8 in order", "≤ 8",
    f"{len(figs)} figures; missing {[f for f in figs if not os.path.exists(os.path.join(RDIR, f))] or 'none'}; numbers {[n for n, _ in caps]}",
    len(figs) <= 8 and all(os.path.exists(os.path.join(RDIR, f)) for f in figs) and [n for n, _ in caps] == [str(i) for i in range(1, len(figs) + 1)])
multi = [n for n, c in caps if len(re.findall(r"[.!?](?:\s|$)", c)) != 1]
add("figures", "each caption is one sentence", f"{len(figs)} x 1", f"captions not one sentence: {multi or 'none'}", not multi)
# Figure 5: probe set v2 means vs circles read from the PNG (reward-5 panel)
def pmean(f, a, k="F2_rew_next5_r2"):
    d = [r for r in json.load(open(os.path.join(RES, f))) if (r["stack"], r["sticky"]) == STD and r["arm"] == a]
    return float(np.mean([r[k] for r in d]))
v2 = [pmean("pdc-p-breakout2/probes-s2.json", a) for a in ("mse", "hlgauss", "pdc-mse-c51-base")]
add("Figure 5", "caption 'Breakout Step 2 probe scores ... probe-state set v2, one dot per seed, circle = mean' vs PNG",
    "v2", f"v2 reward-5 means {', '.join(f'{x:.2f}' for x in v2)}; PNG circles ≈ 0.79, 0.86, 0.62; 3 dots per arm",
    all(abs(a - b) < 0.02 for a, b in zip(v2, (0.79, 0.86, 0.62))))
add("Figure 3", "caption 'Step 2 training return against frames, mean of 3 seeds, per game and arm group' vs PNG",
    "caption", "PNG: 4 games x 3 arm groups, training return vs frames (M), legends n=3 (visual)", "match")

# ---------------------------------------------------------------- 3. §5 bullets
o2 = [f4("dqn", "greedy", g, a, s) for g in GAMES for a in ARMS if a != "pdc-mse-c51-base" for s in SEEDS]
c2 = [f4("dqn", "greedy", g, "pdc-mse-c51-base", s) for g in GAMES for s in SEEDS]
o3 = [f4("passenger", "sde", g, a, s) for g in GAMES for a in ARMS if a != "pdc-mse-c51-base" for s in SEEDS]
c3 = [f4("passenger", "sde", g, "pdc-mse-c51-base", s) for g in GAMES for s in SEEDS]
add("§5 F4", "Step 2: other arms −0.9 to +4.2", "−0.9 to +4.2", f"{min(o2):+.2f} to {max(o2):+.2f}", tm("-0.9", min(o2)) and tm("4.2", max(o2)))
add("§5 F4", "Step 3 (actor's evaluation episodes = SDE read): pdc-mse-c51-base +1.9 to +9.2 vs others −2.4 to +4.2",
    "+1.9 to +9.2; −2.4 to +4.2", f"{min(c3):+.2f} to {max(c3):+.2f}; {min(o3):+.2f} to {max(o3):+.2f}",
    tm("1.9", min(c3)) and tm("9.2", max(c3)) and tm("-2.4", min(o3)) and tm("4.2", max(o3)))
sep = {}
for al, mo in (("dqn", "greedy"), ("passenger", "sde")):
    sep[al] = sum(min(f4(al, mo, g, "pdc-mse-c51-base", s) for s in SEEDS) >
                  max(f4(al, mo, g, a, s) for a in ARMS if a != "pdc-mse-c51-base" for s in SEEDS) for g in GAMES)
pos3 = sum(x > 0 for x in c3)
add("§5 F4", "Step 3 'shows the same pattern': c51-base overestimates in every seed; its range lies above all other arms per game",
    "same pattern", f"bias > 0 in {pos3}/12; separated per game: Step 2 {sep['dqn']}/4, Step 3 {sep['passenger']}/4",
    pos3 == 12 and sep["passenger"] == sep["dqn"])


def am(g, a, c):
    return m3(lambda s: sc("dqn", g, a, s, c))


md = sum(sc("dqn", "Asterix", "mse", s, K1) < sc("dqn", "Asterix", "mse", s) for s in SEEDS)
hu = sum(sc("dqn", "Asterix", "hlgauss", s, K1) > sc("dqn", "Asterix", "hlgauss", s) for s in SEEDS)
add("§5 Asterix", "stack 1: MSE drops 2/3 (1424 → 1063), HL-Gauss rises 3/3 (1618 → 1856)", "2/3, 1424 → 1063; 3/3, 1618 → 1856",
    f"{md}/3, {am('Asterix', 'mse', STD):.1f} → {am('Asterix', 'mse', K1):.1f}; {hu}/3, {am('Asterix', 'hlgauss', STD):.1f} → {am('Asterix', 'hlgauss', K1):.1f}",
    md == 2 and hu == 3 and tm("1424", am("Asterix", "mse", STD)) and tm("1063", am("Asterix", "mse", K1))
    and tm("1618", am("Asterix", "hlgauss", STD)) and tm("1856", am("Asterix", "hlgauss", K1)))
mu = sum(sc("dqn", "Asterix", "mse", s, NS) > sc("dqn", "Asterix", "mse", s) for s in SEEDS)
hu2 = sum(sc("dqn", "Asterix", "hlgauss", s, NS) > sc("dqn", "Asterix", "hlgauss", s) for s in SEEDS)
add("§5 Asterix", "no sticky: both rise 3/3 (seed index), MSE 1424 → 1926 more than HL-Gauss 1618 → 1750", "3/3 both; 1926; 1750",
    f"MSE {mu}/3, HL-Gauss {hu2}/3; {am('Asterix', 'mse', NS):.1f}; {am('Asterix', 'hlgauss', NS):.1f}",
    mu == 3 and hu2 == 3 and tm("1926", am("Asterix", "mse", NS)) and tm("1750", am("Asterix", "hlgauss", NS)))
be = [sum(v > 0 for v in G[("Breakout", c, "e")]) for c in CONDS]
he = sum(v > 0 for v in G[("Asterix", NS, "e")])
e_std = m3(lambda s: ev("dqn", "Asterix", "hlgauss", s, "greedy"))
e_k1 = m3(lambda s: ev("dqn", "Asterix", "hlgauss", s, "greedy", K1))
add("§5 eval", "Breakout eval 3/3 each condition; Asterix no sticky HL-Gauss leads eval 2/3; stack-1 HL-Gauss eval 1967 → 1517",
    "3/3 x3; 2/3; 1967 → 1517", f"{be}; {he}/3; {e_std:.1f} → {e_k1:.1f}",
    be == [3, 3, 3] and he == 2 and tm("1967", e_std) and tm("1517", e_k1))

# ---------------------------------------------------------------- 4. §6 R7 and Fig. 15
r7 = re.search(r"^\| under a 1-frame stack.*$", rep, re.M).group(0)
f15 = re.search(r"^\| HL-Gauss loses its lead.*$", rep, re.M).group(0)
bk1 = G[("Breakout", K1, "t")]
ak1 = G[("Asterix", K1, "t")]
add("§6 R7", "Breakout 'HL-Gauss still ahead 3/3 (+3.5, from +35)'; Asterix 'HL-Gauss ahead 3/3 (+793)'", "3/3 +3.5 from +35; 3/3 +793",
    f"{sum(v > 0 for v in bk1)}/3 {np.mean(bk1):+.2f} from {mg('Breakout', STD, 't'):+.1f}; {sum(v > 0 for v in ak1)}/3 {np.mean(ak1):+.1f}",
    sum(v > 0 for v in bk1) == 3 and sum(v > 0 for v in ak1) == 3 and tm("3.5", np.mean(bk1)) and tm("793", np.mean(ak1)))
# registered R7 (DECISIONS 2026-11-16 23:10): "Under frame stack 1 no critic gains relative to MSE";
# pomdp-analysis P-b: "no critic's advantage over mse should grow". Test that reading on every critic.
gain = {}
for g in ("Breakout", "Asterix"):
    for a in ARMS6[1:]:
        d = [(sc("dqn", g, a, s, K1) - sc("dqn", g, "mse", s, K1)) - (sc("dqn", g, a, s) - sc("dqn", g, "mse", s)) for s in SEEDS]
        gain[(g, a)] = sum(x > 0 for x in d)
dec = open(os.path.join(WS, "state", "DECISIONS.md")).read()
reg = re.search(r"Under frame stack 1\s+no critic gains relative to MSE", dec) is not None
add("§6 R7", "row restates R7 as 'no critic beats MSE'; registered text is 'no critic gains relative to MSE' "
    "(P-b: advantage should not grow)", "beats MSE",
    f"registered wording found: {reg}; under the registered reading HL-Gauss gain at stack 1: Breakout {gain[('Breakout', 'hlgauss')]}/3 "
    f"(agrees), Asterix {gain[('Asterix', 'hlgauss')]}/3 (disagrees); other critics gaining 3/3: "
    + ", ".join(f"{g} {a}" for (g, a), k in gain.items() if k == 3 and a != "hlgauss"),
    "mismatch" if reg else "cannot verify")
bns = G[("Breakout", NS, "t")]
grow = sum(bns[i] > G[("Breakout", STD, "t")][i] for i in range(3))
ans_t = sum(v < 0 for v in G[("Asterix", NS, "t")])
ans_e = sum(v < 0 for v in G[("Asterix", NS, "e")])
add("§6 Fig. 15", "Breakout 'lead grows (3/3)'; Asterix 'MSE ahead 3/3 training; evaluation 1/3'", "3/3; 3/3; 1/3",
    f"Breakout ahead {sum(v > 0 for v in bns)}/3, grows {grow}/3; Asterix MSE ahead training {ans_t}/3, eval {ans_e}/3",
    sum(v > 0 for v in bns) == 3 and grow == 3 and ans_t == 3 and ans_e == 1)

# ---------------------------------------------------------------- 5. §2, §7, §8 text; x-ctrl in Slurm
s2t = rep.split("## 2. What was run")[1].split("## 3.")[0].replace("Fig. ", "Fig ")     # "Fig." is not a sentence end
s7t = rep.split("## 7. Limits")[1].split("## 8.")[0].replace("Fig. ", "Fig ")
pat = r"[Oo]ffline learning[^.]*deferred on the owner's instruction \(A2\)[^.]*not run\."
add("§2, §7", "A2: one sentence in 'What was run' and in 'Limits' that offline learning was deferred and not run", "1 + 1",
    f"§2 {len(re.findall(pat, s2t))}, §7 {len(re.findall(pat, s7t))}", len(re.findall(pat, s2t)) == 1 and len(re.findall(pat, s7t)) == 1)
SL = {}
for l in open(sys.argv[1]):
    p = l.rstrip("\n").split("|")
    if len(p) >= 9:
        SL[p[0]] = dict(name=p[1], state=p[2], restarts=p[3], node=p[4], start=p[5], end=p[6], eligible=p[7], submit=p[8])
x = SL["11183210"]
add("§7, §8", "x-ctrl (11183210) 'released at 03:44', not part of this report", "released 03:44",
    f"Slurm {x['state']}, Eligible {x['eligible'][11:19]}, Start {x['start']}", x["eligible"][11:16] == "03:44" and x["state"] == "PENDING")

# ---------------------------------------------------------------- 6. word count
body = []
nocap = re.sub(r"^\*Figure \d+\..*?\*\s*$", "", rep, flags=re.M | re.S)
for line in nocap.splitlines():
    s = line.strip()
    if s and not s.startswith("|") and not s.startswith("!["):
        body.append(s)
wf = lambda l: len([w for w in re.sub(r"[*`#]", " ", l).split() if re.search(r"\w", w)])
wc = sum(wf(l) for l in body)
wh = sum(wf(l) for l in body if l.startswith("#"))
raw = sum(len(l.split()) for l in body if not l.startswith("#"))
add("form", "main-text words (excl. tables, figure lines, captions; headings and status lines counted)", "≤ 1,200",
    f"{wc} words incl. {wh} heading words; {wc - wh} without headings; {raw} whitespace tokens without headings", wc <= 1200)

# ---------------------------------------------------------------- 7. manifest (one row per run)
MAN = list(csv.DictReader(open(os.path.join(RDIR, "manifest.csv"))))
ledger = [json.loads(l) for l in open(os.path.join(WS, "state", "LEDGER.jsonl")) if l.strip()]
lexp = sorted({r["expid"] for r in ledger if r["expid"].startswith("pdc-")})
mexp = {r["expid"] for r in MAN}
add("manifest", "every pdc-* ledger expid has a row", f"{len(mexp)} expids", f"{len(lexp)} ledger expids; absent {[e for e in lexp if e not in mexp] or 'none'}",
    all(e in mexp for e in lexp))
lj = {r["jobid"] for r in ledger}
mj = {r["jobid"] for r in MAN}
add("manifest", "every ledger job ID has a row (pdc-p-breakout has 2 ledger rows)", f"{len(mj)} job IDs",
    f"{len(lj)} ledger job IDs; absent {sorted(lj - mj) or 'none'}" + (f" ({SL[sorted(lj - mj)[0]]['state']})" if lj - mj else ""),
    not (lj - mj))
key = Counter((r["path"], r["arm"], r["seed"]) for r in MAN if r["path"])
lk = Counter((p, a, str(s)) for (p, a, s, *_rest) in LEARN)
dup = [k for k, v in key.items() if v > 1]
miss = [k for k in lk if k not in key]
extra = [k for k in key if k not in lk]
add("manifest", "every curves.json learner exactly once", f"{sum(key.values())} learner rows",
    f"{len(LEARN)} learners in {len(FILES)} files; duplicates {len(dup)}; missing {len(miss)}; extra {len(extra)}",
    not dup and not miss and not extra and len(LEARN) == sum(key.values()))
bad_used, bad_meta = [], []
meta_by = {(p, a, str(s)): (g, al, st, sk, status) for (p, a, s, g, al, st, sk, status) in LEARN}
for r in MAN:
    if not r["path"]:
        if r["used"].startswith("yes"):
            bad_used.append(r["expid"])
        continue
    g, al, st, sk, status = meta_by[(r["path"], r["arm"], r["seed"])]
    exp = "yes" if (status == "complete" and al in ("dqn", "passenger") and g != "Pong") else "no"
    if r["used"].split(":")[0] != exp:
        bad_used.append((r["path"], r["arm"], r["seed"], r["used"], exp))
    if (r["game"], r["algo"], int(r["stack"]), float(r["sticky"]), r["status"]) != (g, al, st, sk, status):
        bad_meta.append((r["path"], r["arm"], r["seed"]))
nyes = sum(r["used"] == "yes" for r in MAN)
add("manifest", "'used' = yes exactly for complete dqn/passenger non-Pong learners", f"{nyes} yes",
    f"wrong: {len(bad_used)}; game/algo/condition/status disagreements: {len(bad_meta)}; yes = 156 + 156 + 72 = 384",
    not bad_used and not bad_meta and nyes == 384)
bad_sl = []
for r in MAN:
    s = SL.get(r["jobid"])
    if not s:
        bad_sl.append((r["expid"], r["jobid"], "not in sacct"))
        continue
    st = s["state"].split(" by ")[0]
    for k, a, b in (("state", r["slurm_state"], st), ("resumes", r["resumes"], s["restarts"]), ("node", r["node"], s["node"]),
                    ("start", r["start"], s["start"]), ("end", r["end"], s["end"])):
        if a != b:
            bad_sl.append((r["expid"], r["jobid"], k, a, b))
add("manifest", "slurm_state, resumes (= sacct Restarts), node, start, end agree with sacct", "agree",
    f"{len(bad_sl)} disagreements {sorted(set(bad_sl))[:4] if bad_sl else ''}; Restarts in sacct: {Counter(v['restarts'] for v in SL.values())}",
    not bad_sl)
lmap = {}
for r in ledger:
    lmap[r["jobid"]] = r
bad_led = [(r["expid"], r["jobid"]) for r in MAN if r["jobid"] in lmap and
           (lmap[r["jobid"]]["expid"] != r["expid"] or lmap[r["jobid"]]["sha"][:7] != r["sha"] or lmap[r["jobid"]]["expsha"] != r["recipe"])]
add("manifest", "expid, sha and recipe agree with the ledger row of the job ID", "agree", f"{len(bad_led)} disagreements", not bad_led)

# ---------------------------------------------------------------- 8. deviations and tables.md header
reads = [(al, g, c, a, s, mo, e["n_eval"]) for (al, g, c), arms in R.items() for a, ss in arms.items()
         for s, rec in ss.items() for mo, e in rec["eval"].items()]
short = [r for r in reads if r[6] < 5]
s_std = [r for r in short if r[2] == STD]
s_man = [r for r in short if r[2] != STD]
n_std = sum(r[2] == STD for r in reads)
n_man = len(reads) - n_std
d11 = re.search(r"\| D11 \|(.*?)\|", dev).group(1)
add("D11", "847 of 852 have 5; 2 of 780 std (Breakout Step 2, Seaquest Step 3); 3 of 72 manipulation (Breakout stack 1); all greedy c51/C51-level",
    "847/852; 2/780; 3/72",
    f"{len(reads) - len(short)}/{len(reads)}; {len(s_std)}/{n_std} ({', '.join(f'{r[1]} {r[0]}' for r in s_std)}); {len(s_man)}/{n_man} "
    f"({', '.join(sorted({f'{r[1]} stack {r[2][0]}' for r in s_man}))}); all greedy c51: {all(r[5] == 'greedy' and 'c51' in r[3] for r in short)}",
    "847 of 852" in d11 and "2 of the 780" in d11 and "3 of the 72" in d11 and len(reads) == 852 and len(s_std) == 2
    and len(s_man) == 3 and n_std == 780 and n_man == 72 and all(r[1] == "Breakout" and r[2] == K1 for r in s_man)
    and sorted((r[0], r[1]) for r in s_std) == [("dqn", "Breakout"), ("passenger", "Seaquest")])
sub = [r for r in ledger if r["expid"] == "pdc-s4m-asterix"][-1]
add("D12", "submitted 22:33 EST (ledger); completed 03:38", "22:33; 03:38",
    f"ledger {sub['submitted']} (= 22:33 EST); sacct Submit {SL[sub['jobid']]['submit'][11:16]}, End {SL[sub['jobid']]['end'][11:16]}",
    "22:33 EST" in dev and SL[sub["jobid"]]["submit"][11:16] == "22:33" and SL[sub["jobid"]]["end"][11:16] == "03:38")
e4 = ["pdc-s3-gate2", "pdc-canary-pong-s3", "pdc-s3-gate", "pdc-s2-sqax-c", "pdc-s3-gate-g", "pdc-s3-canary-b"]
e4ok = [e for e in e4 if any(r["expid"] == e for r in MAN) and all(r["used"].startswith("no:") and len(r["used"]) > 4 for r in MAN if r["expid"] == e)]
e4st = [SL[[r for r in ledger if r["expid"] == e][-1]["jobid"]]["state"].startswith("CANCELLED") for e in e4]
add("E4", "each cancelled run has a manifest row with used = no and a reason; all CANCELLED in Slurm", "6/6; 6/6",
    f"{len(e4ok)}/6; {sum(e4st)}/6", len(e4ok) == 6 and all(e4st))
d13 = re.search(r"\| D13 \|(.*?)\| DECISIONS", dev, re.S).group(1)
e_gaps = G[("Asterix", STD, "e")]
same = all(np.sign(mg("Asterix", c, "t")) == np.sign(mg("Asterix", c, "e")) for c in CONDS)
add("D13", "Figures 7–8; eval gaps −500 to +570; no condition passes on eval; same mean sign; after the eval reads were seen",
    "unchanged claims", f"figure refs ok: {'Figures 7–8' in d13}; gaps {min(e_gaps):+.0f} to {max(e_gaps):+.0f}; eval ahead "
    f"{[sum(v > 0 for v in G[('Asterix', c, 'e')]) for c in CONDS]}; same sign {same}",
    "Figures 7–8" in d13 and round(min(e_gaps)) == -500 and round(max(e_gaps)) == 570 and same
    and all(rule(sum(v > 0 for v in G[("Asterix", c, "e")]), 3) == "0" for c in CONDS))
add("tables.md header", "'2 of the 780 Step 2 and Step 3 reads have 3–4'", "2 of 780", f"{len(s_std)} of {n_std}",
    "2 of the 780" in tab and len(s_std) == 2 and n_std == 780)
# interval sentence: every Step 2 interval equals [min, max] of the seeds; and all point cells
ci_ok = ci_n = pt_ok = pt_n = 0
game = step = None
for line in tab.splitlines():
    if line.startswith("## "):
        game = line[3:].strip()
    elif line.startswith("### Step"):
        step = int(line.split()[2])
    elif line.startswith("| ") and game in GAMES and not line.startswith("| arm") and not line.startswith("|---"):
        c = [x.strip() for x in line.strip("|").split("|")]
        a = c[0]
        al = "dqn" if step == 2 else "passenger"
        cols = ["train", "hns", "greedy"] if step == 2 else ["train", "sde", "ode", "bo8", "greedy"]
        for col, v in zip(cols, c[1:]):
            mm = re.match(r"([-\d.]+)(?: \[([-\d.]+), ([-\d.]+)\])?", v)
            vals = [sc(al, game, a, s) for s in SEEDS] if col in ("train", "hns") else [ev(al, game, a, s, col) for s in SEEDS]
            if col == "hns":
                vals = [hns(game, x) for x in vals]
            pt_n += 1
            pt_ok += tm(mm.group(1), float(np.mean(vals)))
            if mm.group(2):
                ci_n += 1
                ci_ok += tm(mm.group(2), min(vals)) and tm(mm.group(3), max(vals))
add("tables.md header", "'with 3 seeds this interval equals the range of the seed values'", "range",
    f"{ci_ok}/{ci_n} intervals = seed [min, max]", ci_ok == ci_n and ci_n > 0)
add("tables.md", "all point cells recomputed (file regenerated 03:54)", f"{pt_n} cells", f"{pt_ok}/{pt_n} equal", pt_ok == pt_n)

# ---------------------------------------------------------------- output
cnt = Counter(r[5] for r in rows)
h = lambda f: hashlib.sha256(open(os.path.join(RDIR, f), "rb").read()).hexdigest()[:16]
print(f"Files re-checked: report.md {h('report.md')}, deviations.md {h('deviations.md')}, tables.md {h('tables.md')}, "
      f"manifest.csv {h('manifest.csv')}.\n")
print(f"Verdict counts (generated by audit_recheck_0355.py): items {len(rows)}; "
      + "; ".join(f"{k}: {v}" for k, v in sorted(cnt.items())) + "\n")
print("| # | section | claim | report | recomputed | verdict |\n|---|---|---|---|---|---|")
for r in rows:
    print("| R" + " | ".join(str(x).replace("|", "/") for x in r) + " |")
print(f"\nSupporting: Asterix eval gaps per seed std {[round(v) for v in G[('Asterix', STD, 'e')]]}, stack 1 "
      f"{[round(v) for v in G[('Asterix', K1, 'e')]]}, no sticky {[round(v) for v in G[('Asterix', NS, 'e')]]}; "
      f"R7 registered-reading gains (seeds with a gain on MSE, stack 1 vs standard): {gain}")
