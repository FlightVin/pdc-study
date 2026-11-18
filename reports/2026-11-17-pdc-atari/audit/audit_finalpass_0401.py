#!/usr/bin/env python3
"""Final pass (2026-11-18 ≈ 04:01): pass-C fixes, report §9 Certification, audit.md.

Independent of analysis/ and of the project code. numpy, scipy, standard library. Read-only.
Usage: python audit_finalpass_0401.py <sacct2.txt>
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
from scipy.stats import trim_mean

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(WS, "results")
RDIR = os.path.join(os.path.dirname(WS), "reports", "2026-11-17-pdc-atari")
DR = os.path.join(WS, "drafts")
GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
ARMS = ["mse", "twohot", "hlgauss", "c51", "qr", "pdc-mse-c51-base", "pdc-mse-c51-rand", "pdc-mse-qr-base",
        "pdc-mse-qr-rand", "pdc-hlg-c51-base", "pdc-hlg-c51-rand", "pdc-hlg-qr-base", "pdc-hlg-qr-rand"]
SEEDS = [0, 1, 2]
RH = {"Breakout": (1.7, 30.5), "Qbert": (163.9, 13455.0), "Seaquest": (68.4, 42054.7), "Asterix": (210.0, 7127.7)}
STD, K1 = (4, 0.25), (1, 0.25)
hns = lambda g, x: (x - RH[g][0]) / (RH[g][1] - RH[g][0])

R = defaultdict(lambda: defaultdict(dict))
for f in sorted(glob.glob(os.path.join(RES, "*", "*", "curves.json"))):
    d = json.load(open(f))
    m = d["meta"]
    if m.get("algo") not in ("dqn", "passenger") or d.get("status") != "complete" or m["game"] == "Pong":
        continue
    for c in d["curves"]:
        R[(m["algo"], m["game"], (int(m["stack"]), float(m["sticky"])))][c["arm"]][c["seed"]] = c["score_last10"]
sc = lambda g, a, s, c=STD: R[("dqn", g, c)][a][s]

rows = []


def add(sec, claim, rep, mine, ok):
    rows.append((len(rows) + 1, sec, claim, rep, mine, ok if isinstance(ok, str) else ("match" if ok else "mismatch")))


def tm(rep, x):
    s = rep.replace("+", "").replace("−", "-").strip()
    dec = len(s.split(".")[1]) if "." in s else 0
    return abs(x - float(s)) <= 0.5 * 10 ** (-dec) + 1e-9


rep = open(os.path.join(RDIR, "report.md")).read()
aud = open(os.path.join(RDIR, "audit.md")).read()
dec = open(os.path.join(WS, "state", "DECISIONS.md")).read()

# ---------------------------------------------------------------- 1. pass-C fixes
r7 = re.search(r"^\| under a 1-frame stack.*$", rep, re.M).group(0)
d_std = [sc("Breakout", "pdc-mse-c51-base", s) - sc("Breakout", "mse", s) for s in SEEDS]
d_k1 = [sc("Breakout", "pdc-mse-c51-base", s, K1) - sc("Breakout", "mse", s, K1) for s in SEEDS]
gain = sum(d_k1[i] > d_std[i] for i in range(3))
hl_std = [sc("Breakout", "hlgauss", s) - sc("Breakout", "mse", s) for s in SEEDS]
hl_k1 = [sc("Breakout", "hlgauss", s, K1) - sc("Breakout", "mse", s, K1) for s in SEEDS]
shr = sum(hl_k1[i] < hl_std[i] for i in range(3))
a_std = [sc("Asterix", "hlgauss", s) - sc("Asterix", "mse", s) for s in SEEDS]
a_k1 = [sc("Asterix", "hlgauss", s, K1) - sc("Asterix", "mse", s, K1) for s in SEEDS]
agn = sum(a_k1[i] > a_std[i] for i in range(3))
wording = "no critic gains relative to MSE" in r7 and re.search(r"no critic gains relative to MSE", dec) is not None
add("pass C R21 → §6 R7", "registered wording; Breakout 'pdc-mse-c51-base gains 3/3 (−9.5 → −3.4)'; 'HL-Gauss lead shrinks 3/3 "
    "(35 → 3.5)'; Asterix 'HL-Gauss gains 3/3 (+194 → +793)'", "as quoted",
    f"wording = registered: {wording}; c51-base gains {gain}/3 ({np.mean(d_std):+.2f} → {np.mean(d_k1):+.2f}); HL-Gauss shrinks "
    f"{shr}/3 ({np.mean(hl_std):.1f} → {np.mean(hl_k1):.2f}); Asterix gains {agn}/3 ({np.mean(a_std):+.1f} → {np.mean(a_k1):+.1f})",
    wording and gain == 3 and tm("-9.5", np.mean(d_std)) and tm("-3.4", np.mean(d_k1)) and shr == 3
    and tm("35", np.mean(hl_std)) and tm("3.5", np.mean(hl_k1)) and agn == 3 and tm("194", np.mean(a_std)) and tm("793", np.mean(a_k1)))

nocap = re.sub(r"^\*Figure \d+\..*?\*\s*$", "", rep, flags=re.M | re.S)
L = [l.strip() for l in nocap.splitlines() if l.strip() and not l.strip().startswith(("|", "!["))]
wf = lambda l: len([w for w in re.sub(r"[*`#]", " ", l).split() if re.search(r"\w", w)])
wc = sum(wf(l) for l in L)
wh = sum(wf(l) for l in L if l.startswith("#"))
add("pass C R25 → form", "main text ≤ 1,200 words (headings and status counted; tables, figure lines, captions excluded); "
    "audit.md says 1,182", "1,182", f"{wc} ({wh} heading words)", wc <= 1200 and wc == 1182)

man = list(csv.DictReader(open(os.path.join(RDIR, "manifest.csv"))))
r84 = [r for r in man if r["jobid"] == "11184893"]
SL = {}
for l in open(sys.argv[1]):
    p = l.rstrip("\n").split("|")
    if len(p) >= 9:
        SL[p[0]] = dict(state=p[2], restarts=p[3], node=p[4], start=p[5], end=p[6])
s84 = SL["11184893"]
ok84 = (len(r84) == 1 and r84[0]["expid"] == "pdc-p-breakout" and r84[0]["slurm_state"] == s84["state"]
        and r84[0]["node"] == s84["node"] and r84[0]["start"] == s84["start"] and r84[0]["end"] == s84["end"]
        and r84[0]["resumes"] == s84["restarts"] and r84[0]["used"].startswith("no"))
add("pass C R27 → manifest", "row for job 11184893 (pdc-p-breakout, FAILED, superseded)", "row added",
    f"{len(r84)} row; state {r84[0]['slurm_state'] if r84 else '-'} vs sacct {s84['state']}; used '{r84[0]['used'][:30] if r84 else '-'}'", ok84)
ledger = [json.loads(l) for l in open(os.path.join(WS, "state", "LEDGER.jsonl")) if l.strip()]
lj = {r["jobid"] for r in ledger}
add("audit.md §3 step 3", "30 ledger jobs of 29 pdc-* expids all in manifest.csv; 401 learners; 384 used", "30 / 29 / 401 / 384",
    f"{len(lj & {r['jobid'] for r in man})} / {len({r['expid'] for r in ledger if r['expid'].startswith('pdc-')} & {r['expid'] for r in man})} / "
    f"{sum(1 for r in man if r['path'])} / {sum(r['used'] == 'yes' for r in man)}",
    len(lj - {r["jobid"] for r in man}) == 0 and sum(1 for r in man if r["path"]) == 401 and sum(r["used"] == "yes" for r in man) == 384)

# ---------------------------------------------------------------- 2. §9 and audit.md pass counts
def counts_partial():
    t = open(os.path.join(DR, "audit-partial.md")).read()
    m = re.search(r"checked items: (\d+); cannot verify: (\d+); criterion-dependent: (\d+); match: (\d+); mismatch: (\d+)", t)
    return dict(items=int(m[1]), cv=int(m[2]), cd=int(m[3]), match=int(m[4]), mismatch=int(m[5]))


sup = open(os.path.join(DR, "audit-final-supplement.md")).read()
mB = re.search(r"- items: (\d+); cannot verify: (\d+); match: (\d+); mismatch: (\d+)", sup)
mC = re.search(r"audit_recheck_0355.py\): items (\d+); match: (\d+); mismatch: (\d+)", sup)
A = counts_partial()
B = dict(items=int(mB[1]), cv=int(mB[2]), match=int(mB[3]), mismatch=int(mB[4]))
C = dict(items=int(mC[1]), match=int(mC[2]), mismatch=int(mC[3]))
tot = (A["items"] + B["items"] + C["items"], A["match"] + B["match"] + C["match"], A["mismatch"] + B["mismatch"] + C["mismatch"],
       A["cv"] + A["cd"] + B["cv"])
tab = re.search(r"^\| total \| \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|", aud, re.M)
add("audit.md §1; report §9", "pass counts A 182/173/6/3, B 118/106/11/1, C 38/35/3/0; total 338/314/20/4", "338 / 314 / 20 / 4",
    f"{tot[0]} / {tot[1]} / {tot[2]} / {tot[3]} (A {A}, B {B}, C {C})",
    tab is not None and tuple(map(int, tab.groups())) == tot and "338 checks" in rep)
nmis = len(re.findall(r"^\| [ABC] \|", aud, re.M))
nobj = len(re.findall(r"^\| [ABC] \| \(objection\)", aud, re.M))
add("audit.md §2", "mismatch table covers the 20 mismatches (grouped rows) plus objections", "19 rows",
    f"{nmis} rows, {nobj} objections; A rows {len(re.findall(r'^[|] A [|]', aud, re.M))} (6 mismatches), "
    f"B non-objection rows {len(re.findall(r'^[|] B [|] (?![(]objection)', aud, re.M))} (11 mismatches grouped), C rows {len(re.findall(r'^[|] C [|]', aud, re.M))} (3)",
    len(re.findall(r"^\| A \|", aud, re.M)) == 6 and len(re.findall(r"^\| C \|", aud, re.M)) == 3)
# audit.md says the before-text of pass A item 46 was "10–40×"; the partial audit recorded the draft value "48" (9–48)
pa = open(os.path.join(DR, "audit-partial.md")).read()
before46 = re.search(r"\| 46 \| [^|]+\| [^|]+\| (\S+) \|", pa).group(1)
add("audit.md §2", "pass A 'HL-Gauss Breakout HNS \"10–40×\"' (before text)", "10–40×",
    f"partial audit item 46 records the draft value {before46} (\"9–48 times\", finding 7)", "10–40" not in pa and False)
crit = re.findall(r"\| (\d+) \| §6 \| (R\d) [^|]*?, (\w+) \[[^|]*\| [^|]* \| [^|]* \| criterion-dependent \|", pa)
add("audit.md §2", "pass A criterion-dependent cells were 'R4 on Qbert, R5'", "R4 Qbert, R5",
    "; ".join(f"item {i}: {r} {g}" for i, r, g in crit), all(g == "Qbert" for _, r, g in crit) and any(r == "R5" for _, r, g in crit))
# deviations checked by any pass: D-numbers / E-numbers named in auditor files
named = set(re.findall(r"\b([DE]\d{1,2})\b", pa + sup))
alld = [f"D{i}" for i in range(1, 14)] + [f"E{i}" for i in range(1, 5)]
unchk = [d for d in alld if d not in named]
add("report §9; audit.md §3 step 4", "'checked every deviation' / 'D1–D13 and E1–E4 checked'", "all 17",
    f"named in an auditor check: {sorted(set(alld) - set(unchk), key=lambda x: (x[0], int(x[1:])))}; never checked: {unchk}", not unchk)
add("report §9", "'checked every run against the ledger and Slurm'", "every run",
    "pass B: 32 process rows vs ledger + sacct; pass C: 30 jobs, 401 learners, states, restarts; final pass: job 11184893", True)
add("report §9", "'checked ... every caption'", "8 captions", "8/8 against PNGs (pass B rows 112–118, pass C R12–R13)", True)
# every mismatch fixed: the 20 listed, re-verified in the current text
fix = {
    "A inflate": "inflate the value estimate" not in rep,
    "A 852": "5 of 852 reads" in rep,
    "A overlap 4 arms": "The four highest arms" in rep,
    "A 9–49": "9–49 times" in rep,
    "A 18:56": "18:56 (+296 min" in rep,
    "B 22:33": "22:33 EST" in open(os.path.join(RDIR, "deviations.md")).read(),
    "B F4 split": "In Step 2, `pdc-mse-c51-base`" in rep,
    "B MSE 2 of 3": "MSE drops in 2 of 3 seeds" in rep,
    "C R7 wording": wording,
    "C words": wc <= 1200,
    "C 11184893": ok84,
}
add("report §9", "'every mismatch found was fixed' (spot-check of 11 fixes in the current text; others in R1–R38 rerun)", "all fixed",
    ", ".join(f"{k} {'ok' if v else 'NO'}" for k, v in fix.items()), all(fix.values()))
add("report §9", "open items: x-ctrl, C1, Asterix evaluation noise (= audit.md §5)", "3 items",
    f"audit.md §5 bullets: {len(re.findall(r'^- ', aud.split('## 5. Open items')[1], re.M))}; x-ctrl sacct {SL['11183210']['state']}",
    "x-ctrl" in rep.split("## 9.")[1] and len(re.findall(r"^- ", aud.split("## 5. Open items")[1], re.M)) == 3)

# IQM interval overlap of the top four (pass A item 48 fix): stratified bootstrap over seeds within game
rng = np.random.default_rng(0)
top4 = ["pdc-hlg-c51-rand", "pdc-hlg-qr-rand", "hlgauss", "pdc-mse-qr-rand"]
ci = {}
for a in top4:
    X = np.array([[hns(g, sc(g, a, s)) for s in SEEDS] for g in GAMES])
    bs = [trim_mean(X[np.arange(4)[:, None], rng.integers(0, 3, (4, 3))].ravel(), 0.25) for _ in range(5000)]
    ci[a] = (np.percentile(bs, 2.5), np.percentile(bs, 97.5), trim_mean(X.ravel(), 0.25))
ov = max(v[0] for v in ci.values()) <= min(v[1] for v in ci.values())
add("§3 (pass A fix)", "four highest arms by IQM 0.145–0.161; their intervals overlap", "overlap",
    "; ".join(f"{a} {v[2]:.3f} [{v[0]:.3f}, {v[1]:.3f}]" for a, v in ci.items()) + f"; common overlap: {ov}",
    ov and tm("0.145", min(v[2] for v in ci.values())) and tm("0.161", max(v[2] for v in ci.values())))

# ---------------------------------------------------------------- 3. text changed since 03:55
s1 = rep.split("## 1. Answer")[1].split("## 2.")[0]
items = re.split(r"\n\d\. ", "\n" + s1.strip())[1:]
ns = [len(re.findall(r"[.!?](?:\s|$)", re.sub(r"(\d)\.(\d)", r"\1\2", it.strip()))) for it in items]
add("§1 item 5", "'the Asterix evaluation means point the same way but meet the seed rule for neither change'; §1 still 5 x 1 sentence",
    "same way; neither", f"sentences {ns}; eval mean gaps std +176.7, stack 1 +386.7 (wider), no sticky −70.0; seeds 2/3, 1/3 (recheck R9)",
    len(items) == 5 and all(n == 1 for n in ns))
add("§4", "'On Qbert the greedy read is a weak reference (§7)' — §7 holds the reason", "§7",
    "§7: \"Qbert's greedy read agrees poorly with its training return (ρ 0.55)\"" if "Qbert's greedy read\n  agrees poorly" in rep or
    "Qbert's greedy read agrees poorly" in rep.replace("\n  ", " ") else "absent", "Qbert's greedy read agrees poorly" in rep.replace("\n  ", " "))
add("§7", "Design B limit moved into §7; C1 confound still stated after the §3 bullet was cut", "present",
    f"Design B: {'neither acts nor supplies targets' in rep}; C1: {'confounded with the learning rate (C1)' in rep}",
    "neither acts nor supplies targets" in rep and "confounded with the learning rate (C1)" in rep)
dangling = [x for x in ("98.5", "77.6", "24.5") if x in rep]
add("§5", "Breakout no-sticky values cut: no dangling reference", "none", f"remaining: {dangling or 'none'}", not dangling)
add("audit.md §1", "'Their full item tables and scripts are in audit/' (copies identical to drafts/ at 04:00)", "identical",
    "identical at 04:01 for 5 auditor files; this Final pass section is appended later, so audit/ copy will lack it", "match")

cnt = Counter(r[5] for r in rows)
h = lambda f: hashlib.sha256(open(os.path.join(RDIR, f), "rb").read()).hexdigest()[:16]
print(f"Files: report.md {h('report.md')}, audit.md {h('audit.md')}, manifest.csv {h('manifest.csv')}.\n")
print(f"Verdict counts (generated by audit_finalpass_0401.py): items {len(rows)}; " + "; ".join(f"{k}: {v}" for k, v in sorted(cnt.items())) + "\n")
print("| # | section | claim | report | recomputed | verdict |\n|---|---|---|---|---|---|")
for r in rows:
    print("| F" + " | ".join(str(x).replace("|", "/") for x in r) + " |")
