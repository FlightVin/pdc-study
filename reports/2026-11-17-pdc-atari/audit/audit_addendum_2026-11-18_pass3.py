#!/usr/bin/env python3
"""Pass 3: independent audit of the parts of addendum-2026-11-18.md that changed since pass 2
(A6, the four new A1 rows and A1 text, Purpose / Main point, last A4 bullet, 48 new manifest rows).
Stdlib + numpy only. Reads raw curves.json, both manifests, LEDGER.jsonl, DECISIONS.md, job tail.log,
git (read-only) and Slurm (read-only sacct / sinfo through `ae slurm`).
Prints a markdown item table and the verdict counts on stdout; supporting numbers on stderr."""
import csv, glob, json, os, re, subprocess, sys
from datetime import datetime, timedelta, timezone
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
WS = os.path.join(ROOT, "slurm-agentic-engineering")
RES = os.path.join(WS, "results")
REP = os.path.join(ROOT, "reports/2026-11-17-pdc-atari")
GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
LEV = ["c51", "qr"]
JOBS = {"pdc-x-lrp-breakout": "11199408", "pdc-x-lrp-qbert": "11199429",
        "pdc-x-lrp-seaquest": "11199430", "pdc-x-lrp-asterix": "11199431"}
NEW_ARMS = ["pdc-mse-c51-base-tb2", "pdc-mse-qr-base-tb2", "pdc-hlg-c51-base-tb1", "pdc-hlg-qr-base-tb1"]
REF_ARMS = ["pdc-mse-c51-base", "pdc-mse-qr-base", "pdc-hlg-c51-base", "pdc-hlg-qr-base"]
EST = timezone(timedelta(hours=-5))
rows = []


def add(cid, claim, rec, ok):
    rows.append((cid, claim, rec, {True: "match", False: "mismatch", None: "cannot verify"}[ok]))


def eq(c, v, nd):
    return abs(c - v) <= 0.5 * 10 ** (-nd) + 1e-9


def sh(cmd, cwd=WS):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True).stdout


def git(*a):
    return subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout


def info(*a):
    print("#", *a, file=sys.stderr)


def f(x, nd=1):
    return f"{x:+.{nd}f}"


# ------------------------------------------------------------ load all dqn curves.json by meta
step2 = {}   # (arm, game, seed) -> run, Step 2 setting (non pdc-x folders, dqn, stack 4, sticky 0.25)
ctrl = {}    # (arm, game, seed) -> run, pdc-x-* folders
dup2, dupx = [], []
files = {}
for p in sorted(glob.glob(os.path.join(RES, "*", "*", "curves.json"))):
    rel = os.path.relpath(p, RES)
    d = json.load(open(p))
    m = d.get("meta", {})
    if m.get("algo") != "dqn" or m.get("game") not in GAMES:
        continue
    files[rel] = d
    tr = {(c["arm"], c["seed"]): c for c in d["curves"]}
    is_x = rel.startswith("pdc-x-")
    if not is_x and not (m.get("stack") == 4 and m.get("sticky") == 0.25):
        continue
    for e in d["eval"]["greedy"]:
        k = (e["arm"], m["game"], e["seed"])
        r = dict(train=tr[(e["arm"], e["seed"])]["score_last10"], eval=e["eval_mean"], n_eval=e["n_eval"],
                 nret=len(e["eval_returns"]), bias=e["f4"][0]["bias"], head0=e["f4"][0]["head"],
                 src=rel.split("/")[0], proc=rel.split("/")[1], rel=rel, sha=m.get("git", "")[:7],
                 job=str(m.get("job", "")), status=d.get("status"), steps=m.get("agent_steps"),
                 frames=m.get("frames"), stack=m.get("stack"), sticky=m.get("sticky"), arms=m.get("arms"))
        tgt, dl = (ctrl, dupx) if is_x else (step2, dup2)
        if k in tgt:
            dl.append((k, rel, tgt[k]["rel"]))
        tgt[k] = r

# ------------------------------------------------------------ references
refkeys = [(a, g, s) for a in REF_ARMS for g in GAMES for s in range(3)]
newkeys = [(a, g, s) for a in NEW_ARMS for g in GAMES for s in range(3)]
miss_ref = [k for k in refkeys if k not in step2]
miss_new = [k for k in newkeys if k not in ctrl]
dref = [x for x in dup2 if x[0][0] in REF_ARMS]
dnew = [x for x in dupx if x[0][0] in NEW_ARMS]
add("R-refs", "each reference (arm, game, seed) once: dqn, stack 4, sticky 0.25 PDC base runs (48)",
    f"found {sum(k in step2 for k in refkeys)}/48, missing {miss_ref}, duplicates {dref}", not miss_ref and not dref)
add("R-new", "each new (arm, game, seed) once among pdc-x-lrp runs (48)",
    f"found {sum(k in ctrl for k in newkeys)}/48, missing {miss_new}, duplicates {dnew}", not miss_new and not dnew)
qs0 = step2.get(("pdc-mse-c51-base", "Qbert", 0), {}).get("src")
info("reference folders:", sorted({(k[1], k[2], step2[k]["src"]) for k in refkeys if k in step2}))
add("R-qbert-s0", "Qbert seed 0 reference sits in pdc-s4m-breakout-ns (meta, not folder)", str(qs0),
    qs0 == "pdc-s4m-breakout-ns")
ok = all(step2[k]["status"] == "complete" and step2[k]["steps"] == 1250000 for k in refkeys) and \
    all(ctrl[k]["status"] == "complete" and ctrl[k]["steps"] == 1250000 and ctrl[k]["frames"] == 5e6
        and ctrl[k]["stack"] == 4 and ctrl[k]["sticky"] == 0.25 for k in newkeys)
add("R-setting", "references and new runs complete; new runs stack 4, sticky 0.25, 5M frames", str(ok), ok)
ok = all(step2[k]["head0"] == 0 for k in refkeys) and all(ctrl[k]["head0"] == 0 for k in newkeys)
add("R-f4head", "value bias read from f4[0] (head 0 = base head)", str(ok), ok)

# ------------------------------------------------------------ A6 numbers
def gaps(hl, ms, g, L, m="train"):
    return [step2_or_ctrl(hl.format(L=L), g, s)[m] - step2_or_ctrl(ms.format(L=L), g, s)[m] for s in range(3)]


def step2_or_ctrl(a, g, s):
    return ctrl[(a, g, s)] if a.endswith(("-tb1", "-tb2")) else step2[(a, g, s)]


CMP = {"rep": ("pdc-hlg-{L}-base", "pdc-mse-{L}-base"),
       "lo": ("pdc-hlg-{L}-base-tb1", "pdc-mse-{L}-base"),
       "hi": ("pdc-hlg-{L}-base", "pdc-mse-{L}-base-tb2")}
G = {}   # (cmp, game, L, metric) -> list of 3 gaps
for c, (hl, ms) in CMP.items():
    for g in GAMES:
        for L in LEV:
            for m in ("train", "eval"):
                G[(c, g, L, m)] = gaps(hl, ms, g, L, m)


def pool(c, g, m="train"):
    return G[(c, g, "c51", m)] + G[(c, g, "qr", m)]


def npos(x):
    return int(sum(v > 0 for v in x))


for g in GAMES:
    for c in CMP:
        info(g, c, "C51", [round(v, 1) for v in G[(c, g, "c51", "train")]], "QR",
             [round(v, 1) for v in G[(c, g, "qr", "train")]])

# addendum table values
T = {"Breakout": dict(rep=(6, 40.2), lo=(3, 3, 0, 5.3, 13), hi=(6, 18.7, 47), lab="dep"),
     "Qbert": dict(rep=(4, 391.7), lo=(4, 3, 1, -38.2, -10), hi=(5, 365.3, 93), lab="dep"),
     "Seaquest": dict(rep=(6, 1324.3), lo=(5, 3, 2, 76.0, 6), hi=(6, 1370.9, 104), lab="gain"),
     "Asterix": dict(rep=(3, 430.5), lo=(3, 3, 0, 129.9, 30), hi=(6, 578.0, 134), lab="dep")}
LABEL = {"gain": "gain at equal lr", "dep": "depends on the lr", "none": "no clear effect"}


def label(nlo, nhi, k):
    a, b = nlo >= k, nhi >= k
    return "gain" if a and b else ("dep" if a or b else "none")


tot = {c: 0 for c in CMP}
for g in GAMES:
    t = T[g]
    rp, lo, hi = pool("rep", g), pool("lo", g), pool("hi", g)
    mr, ml, mh = np.mean(rp), np.mean(lo), np.mean(hi)
    for c, x in (("rep", rp), ("lo", lo), ("hi", hi)):
        tot[c] += npos(x)
    add(f"A6-{g}-rep", f"{g} as reported {t['rep'][0]}/6, {f(t['rep'][1])}", f"{npos(rp)}/6, {f(mr, 2)}",
        npos(rp) == t["rep"][0] and eq(mr, t["rep"][1], 1))
    nc, nq = npos(G[("lo", g, "c51", "train")]), npos(G[("lo", g, "qr", "train")])
    add(f"A6-{g}-lo-n", f"{g} at lr 6.25e-5 {t['lo'][0]}/6 (C51 {t['lo'][1]}, QR {t['lo'][2]})",
        f"{npos(lo)}/6 (C51 {nc}, QR {nq})", (npos(lo), nc, nq) == t["lo"][:3])
    add(f"A6-{g}-lo-mean", f"{g} at lr 6.25e-5 mean {f(t['lo'][3])}", f(ml, 2), eq(ml, t["lo"][3], 1))
    sl = 100 * ml / mr
    add(f"A6-{g}-lo-share", f"{g} at lr 6.25e-5 share {t['lo'][4]} %", f"{sl:+.1f} %", eq(sl, t["lo"][4], 0))
    add(f"A6-{g}-hi-n", f"{g} at lr 2.5e-4 {t['hi'][0]}/6", f"{npos(hi)}/6", npos(hi) == t["hi"][0])
    add(f"A6-{g}-hi-mean", f"{g} at lr 2.5e-4 mean {f(t['hi'][1])}", f(mh, 2), eq(mh, t["hi"][1], 1))
    shh = 100 * mh / mr
    add(f"A6-{g}-hi-share", f"{g} at lr 2.5e-4 share {t['hi'][2]} %", f"{shh:+.1f} %", eq(shh, t["hi"][2], 0))
    lab = label(npos(lo), npos(hi), 5)
    add(f"A6-{g}-label", f"{g} rule label '{LABEL[t['lab']]}' (5/6 rule)", LABEL[lab], lab == t["lab"])
add("A6-all-rep", "all: as reported 19/24", f"{tot['rep']}/24", tot["rep"] == 19)
add("A6-all-lo", "all: at lr 6.25e-5 15/24", f"{tot['lo']}/24", tot["lo"] == 15)
add("A6-all-hi", "all: at lr 2.5e-4 23/24", f"{tot['hi']}/24", tot["hi"] == 23)
lab_all = label(tot["lo"], tot["hi"], 20)
add("A6-all-label", "all: rule label 'depends on the lr' (20/24 rule)", LABEL[lab_all], lab_all == "dep")

# bullets
both = [g for g in GAMES if label(npos(pool("lo", g)), npos(pool("hi", g)), 5) == "gain"]
add("A6-b-only-sea", "only Seaquest meets the rule at both rates", str(both), both == ["Seaquest"])
s_sea = 100 * np.mean(pool("lo", "Seaquest")) / np.mean(pool("rep", "Seaquest"))
add("A6-b-sea-6", "Seaquest gap at MSE's lr is 6 % of the reported gap", f"{s_sea:.1f} %", eq(s_sea, 6, 0))
nc = sum(npos(G[("lo", g, "c51", "train")]) for g in GAMES)
nq = sum(npos(G[("lo", g, "qr", "train")]) for g in GAMES)
add("A6-b-c51qr", "at MSE's lr HL-Gauss base wins 12/12 C51 pairs, 3/12 QR pairs", f"C51 {nc}/12, QR {nq}/12",
    (nc, nq) == (12, 3))
# pdc-mse-c51-base lowest (Step 2, mean training return over 3 seeds, 13 arms) and overestimates (bias > 0, 12 runs)
ARMS13 = ["mse", "twohot", "hlgauss", "c51", "qr"] + [f"pdc-{b}-{l}-{a}" for b in ("mse", "hlg") for l in LEV
                                                      for a in ("base", "rand")]
low = {}
for g in GAMES:
    means = {a: np.mean([step2[(a, g, s)]["train"] for s in range(3)]) for a in ARMS13 if all(
        (a, g, s) in step2 for s in range(3))}
    low[g] = (min(means, key=means.get), len(means))
lowest_ok = all(v == ("pdc-mse-c51-base", 13) for v in low.values())
add("A6-b-lowest", "pdc-mse-c51-base scores lowest on all four games (Step 2)", str(low), lowest_ok)
b0 = [step2[("pdc-mse-c51-base", g, s)]["bias"] for g in GAMES for s in range(3)]
add("A6-b-overest", "pdc-mse-c51-base overestimates value on all four games (bias > 0, 12 runs)",
    f"min {min(b0):+.2f}, {sum(b > 0 for b in b0)}/12 > 0", all(b > 0 for b in b0))
bt = [ctrl[("pdc-mse-c51-base-tb2", g, s)]["bias"] for g in GAMES for s in range(3)]
add("A6-b-tb2-bias", "pdc-mse-c51-base-tb2 value bias +1.8 to +10.8 (12 runs)",
    f"{min(bt):+.3f} to {max(bt):+.3f} ({len(bt)} runs, {sum(b > 0 for b in bt)} > 0)",
    len(bt) == 12 and eq(min(bt), 1.8, 1) and eq(max(bt), 10.8, 1))
info("tb2 bias per game:", {g: [round(ctrl[('pdc-mse-c51-base-tb2', g, s)]['bias'], 2) for s in range(3)]
                            for g in GAMES})
info("ref c51-base bias per game:", {g: [round(step2[('pdc-mse-c51-base', g, s)]['bias'], 2) for s in range(3)]
                                     for g in GAMES})
aq = np.mean(G[("rep", "Asterix", "qr", "train")])
ac = np.mean(G[("rep", "Asterix", "c51", "train")])
add("A6-b-ast-qr", "Asterix reported QR gap negative (-257.4)", f"{aq:+.2f} (C51 {ac:+.2f})", eq(aq, -257.4, 1))
ev = {c: sum(npos(pool(c, g, "eval")) for g in GAMES) for c in CMP}
add("A6-b-eval", "eval reads: as reported 19/24, lr 6.25e-5 17/24, lr 2.5e-4 19/24",
    f"{ev['rep']}/24, {ev['lo']}/24, {ev['hi']}/24", (ev["rep"], ev["lo"], ev["hi"]) == (19, 17, 19))
ndep = sum(label(npos(pool("lo", g)), npos(pool("hi", g)), 5) == "dep" for g in GAMES)
add("A6-b-3of4", "joint effect (label 'depends on the lr') on three of four games", f"{ndep}/4", ndep == 3)
rep_ok = {g: npos(pool("rep", g)) >= 5 for g in GAMES}
info("reported 6-pair base gain meets 5/6 rule:", rep_ok)

# report §1 item 2 numbers (12 pairs incl. -rand arms), to check the 'as reported' column is a subset
rep12 = {}
for g in GAMES:
    x = []
    for L in LEV:
        for a in ("base", "rand"):
            x += [step2[(f"pdc-hlg-{L}-{a}", g, s)]["train"] - step2[(f"pdc-mse-{L}-{a}", g, s)]["train"]
                  for s in range(3)]
    rep12[g] = npos(x)
add("A6-rep12", "report §1 item 2: 12/12 Breakout and Seaquest, 9/12 Qbert, 8/12 Asterix (12 pairs incl. -rand)",
    str(rep12), rep12 == {"Breakout": 12, "Qbert": 9, "Seaquest": 12, "Asterix": 8})

# intro: lr pairing in code at the Step 2 commits and new arms at 624ffe0
ref_shas = sorted({step2[k]["sha"] for k in refkeys})
pair_line = 'b, (lr, eps) = (B_MSE, TB1) if base == "mse" else (B_HL, TB2)'
tb = {}
for c in ref_shas + ["624ffe0"]:
    src = git("show", f"{c}:pdc/learner.py")
    t1 = re.search(r"^TB1 = \(([^)]*)\)", src, re.M)
    t2 = re.search(r"^TB2 = \(([^)]*)\)", src, re.M)
    tb[c] = (pair_line in src, t1 and t1.group(1), t2 and t2.group(1))
info("lr pairing per commit:", tb)
pair_ok = all(v == (True, "6.25e-5, 1.5e-4", "2.5e-4, 3.125e-4") for v in tb.values())
add("A6-pairing", "each PDC base used its own lr: MSE base 6.25e-5/1.5e-4 (TB1), HL-Gauss base 2.5e-4/3.125e-4 (TB2)",
    f"commits {ref_shas}+624ffe0: pairing line and TB1/TB2 identical = {pair_ok}", pair_ok)
src = git("show", "624ffe0:pdc/learner.py")
new_ok = ('[_pdc("mse", l, "base", "-tb2", tb=TB2) for l in ("c51", "qr")]' in src and
          '[_pdc("hlg", l, "base", "-tb1", tb=TB1) for l in ("c51", "qr")]' in src and
          "if tb is not None:" in src and "lr, eps = tb" in src)
add("A6-newarms", "new arms: pdc-mse-L-base-tb2 at TB2, pdc-hlg-L-base-tb1 at TB1", f"code at 624ffe0: {new_ok}", new_ok)
add("A4-last", "A4 last bullet: PDC base factor has the same lr pairing as mse/hlgauss; A6 tests it",
    f"mse=TB1, hlgauss=TB2 and PDC pairing line present: "
    f"{'Arm(\"mse\", \"C\", B_MSE, 0, *TB1)' in src and 'Arm(\"hlgauss\", \"C\", B_HL, 0, *TB2)' in src and pair_ok}",
    'Arm("mse", "C", B_MSE, 0, *TB1)' in src and 'Arm("hlgauss", "C", B_HL, 0, *TB2)' in src and pair_ok)
arms_set = {tuple(files[r]["meta"]["arms"]) for r in files if r.startswith("pdc-x-lrp-")}
add("A6-norand", "the -rand arms were not re-run (lrp jobs hold only the four new arms)", str(arms_set),
    arms_set == {tuple(NEW_ARMS)})

# rule registration text
dec = open(os.path.join(WS, "state/DECISIONS.md")).read()
m = re.search(r"^## 2026-11-18 09:23 .*?(?=^## |\Z)", dec, re.M | re.S)
body = m.group(0) if m else ""
rule_ok = "rule 5/6" in body and "rule 20/24" in body and "each at the rule's count" in body
add("A6-rule", "registered rule DECISIONS 09:23: 5/6 per game, 20/24 overall, both comparisons", f"entry found={bool(m)}, "
    f"text has 5/6, 20/24, both={rule_ok}", bool(m) and rule_ok)
lab_ok = all(s in body for s in ("base-loss gain at equal lr", "the base-loss gain depends on the lr", "no clear effect"))
add("A6-rule-labels", "labels in A6 follow the registered wording", f"three labels in entry={lab_ok}", lab_ok)
add("A6-share-reg", "per-game share of the reported base gap registered with the rule",
    f"'share of the reported base gap' in entry={'share of the reported base gap' in body}",
    "share of the reported base gap" in body)

# ------------------------------------------------------------ Slurm truth, ledger, nodes
sacct = {}
for line in sh(["bin/ae", "slurm", "sacct", "-n", "-P", "-X", "-j", ",".join(JOBS.values()),
                "-o", "JobID,State,NodeList,Start,End,Restarts"]).splitlines():
    p = line.strip().split("|")
    if len(p) == 6:
        sacct[p[0]] = dict(state=p[1], node=p[2], start=p[3], end=p[4], restarts=p[5])
info("sacct:", sacct)
led = {}
for l in open(os.path.join(WS, "state/LEDGER.jsonl")):
    if l.strip():
        j = json.loads(l)
        led.setdefault(j["expid"], []).append(j)
A1 = {"pdc-x-lrp-breakout": ("11199408", "624ffe0", "12:19"), "pdc-x-lrp-qbert": ("11199429", "624ffe0", "12:24"),
      "pdc-x-lrp-seaquest": ("11199430", "624ffe0", "12:44"), "pdc-x-lrp-asterix": ("11199431", "624ffe0", "12:28")}
for e, (job, sha, end) in A1.items():
    L = led.get(e, [])
    mjobs = {ctrl[k]["job"] for k in newkeys if ctrl[k]["src"] == e}
    msha = {ctrl[k]["sha"] for k in newkeys if ctrl[k]["src"] == e}
    lj = [x["jobid"] for x in L]
    add(f"A1-{e}-job", f"{e} job {job}", f"ledger {lj}, meta {sorted(mjobs)}", lj == [job] and mjobs == {job})
    add(f"A1-{e}-sha", f"{e} commit {sha}", f"ledger {[x['sha'][:7] for x in L]}, meta {sorted(msha)}",
        [x["sha"][:7] for x in L] == [sha] and msha == {sha})
    se = sacct.get(job, {}).get("end", "")
    add(f"A1-{e}-end", f"{e} ended {end}", se, se[11:16] == end and sacct[job]["state"] == "COMPLETED")
    ar = [tuple(files[r]["meta"]["arms"]) for r in files if r.split("/")[0] == e]
    sd = [tuple(files[r]["meta"]["seeds"]) for r in files if r.split("/")[0] == e]
    add(f"A1-{e}-arms", f"{e} arms pdc-mse-{{c51,qr}}-base-tb2, pdc-hlg-{{c51,qr}}-base-tb1; seeds 0, 1, 2",
        f"{ar} {sd}", ar == [tuple(NEW_ARMS)] and sd == [(0, 1, 2)])
    tl = open(os.path.join(RES, e, "tail.log")).read()
    add(f"A1-{e}-pool", f"{e} `general` pool", "part=general" if "part=general" in tl else "not found",
        "part=general" in tl and "part=preempt" not in tl)

# all 78 control reads have 5 episodes
reads = [(k, v["n_eval"], v["nret"]) for k, v in ctrl.items()]
nset = {(n, r) for _, n, r in reads}
add("A1-78reads", "all 78 reads have 5 episodes", f"{len(reads)} control reads, (n_eval, len) set {nset}",
    len(reads) == 78 and nset == {(5, 5)})
# reference commits
add("A1-refsha", "paired Step 2 runs at d4591eb, 7eedb0f, 8d0355b, 33f1e9a (PDC base references)", str(ref_shas),
    ref_shas == sorted(["d4591eb", "7eedb0f", "8d0355b", "33f1e9a"]))
# diffs 8dc18cf -> 624ffe0 on code touch only the new arm entries
dstat = git("diff", "--stat", "8dc18cf", "624ffe0", "--", "pdc", "scripts", "train_online.py").strip().splitlines()
dpdc = git("diff", "-U0", "8dc18cf", "624ffe0", "--", "pdc")
chg = [l for l in dpdc.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))]
code_files = [l.split("|")[0].strip() for l in dstat if "|" in l]
arm_only = code_files == ["pdc/learner.py"] and all(
    ("_pdc(" in l or "tb" in l or l.strip() in ("-]}", "+]")) for l in chg)
info("624ffe0 code diff lines:", chg)
add("A1-dqnpath-624", "dqn path unchanged at 624ffe0; diff touches only new arm entries", f"code files {code_files}; "
    f"{len(chg)} changed lines, all in _pdc/ARMS = {arm_only}", arm_only)
# registration time
hd = re.findall(r"^## (2026-11-18 \d\d:\d\d) Learning-rate swap control for the PDC base", dec, re.M)
sub = [datetime.fromisoformat(x["submitted"].replace("Z", "+00:00")).astimezone(EST) for e in JOBS for x in led[e]]
first_sub = min(sub)
starts = sorted(sacct[j]["start"] for j in JOBS.values())
commit_t = git("log", "-1", "--format=%ci", "624ffe0").strip()
add("A1-reg-0923", "A6 rule registered at DECISIONS 09:23", f"heading {hd}", hd == ["2026-11-18 09:23"])
add("A1-reg-before-start", "rule registered before the runs started", f"heading 09:23 < first start {starts[0]}",
    hd == ["2026-11-18 09:23"] and starts[0][11:16] > "09:23")
same_min = first_sub.strftime("%H:%M") == "09:23"
add("A1-reg-before-submit", "rule predates the first submission",
    f"first submit {first_sub.strftime('%H:%M:%S')} EST, commit {commit_t}; heading has minute precision; "
    f"log/2026-11.md 09:24 cites 'DECISIONS 09:24'", None if same_min else first_sub.strftime("%H:%M") > "09:23")

# ------------------------------------------------------------ manifest
man = list(csv.DictReader(open(os.path.join(REP, "addendum-2026-11-18-manifest.csv"))))
old_committed = list(csv.DictReader(git("show", "624ffe0:reports/2026-11-17-pdc-atari/addendum-2026-11-18-manifest.csv")
                                    .splitlines()))
new_rows = [r for r in man if r["expid"].startswith("pdc-x-lrp-")]
old_rows = [r for r in man if not r["expid"].startswith("pdc-x-lrp-")]
add("M-count", "manifest: 78 rows = 30 older + 48 new", f"{len(man)} = {len(old_rows)} + {len(new_rows)}",
    (len(man), len(old_rows), len(new_rows)) == (78, 30, 48))
add("M-old-same", "the 30 older rows unchanged (vs. manifest committed in 624ffe0)",
    f"committed {len(old_committed)} rows; identical={old_rows == old_committed}", old_rows == old_committed)
mkeys = [(r["arm"], r["game"], int(r["seed"])) for r in man]
dupm = sorted({k for k in mkeys if mkeys.count(k) > 1})
add("M-nodup", "one row per run, no duplicate (arm, game, seed)", f"duplicates {dupm}", not dupm)
nk = {(r["arm"], r["game"], int(r["seed"])) for r in new_rows}
add("M-new-keys", "new rows cover exactly the 48 new runs", f"missing {sorted(set(newkeys) - nk)}, extra "
    f"{sorted(nk - set(newkeys))}", nk == set(newkeys))
bad = []
for r in new_rows:
    k = (r["arm"], r["game"], int(r["seed"]))
    c = ctrl.get(k)
    if c is None:
        bad.append((k, "no run"))
        continue
    j = r["jobid"]
    s = sacct.get(j, {})
    L = led.get(r["expid"], [{}])[0]
    exp = dict(algo="dqn", stack="4", sticky="0.25", expid=c["src"], process=c["proc"], jobid=c["job"], sha=c["sha"],
               recipe=L.get("expsha"), status=c["status"], steps=str(c["steps"]),
               eval_modes="greedy", slurm_state=s.get("state"), resumes=s.get("restarts"), node=s.get("node"),
               start=s.get("start"), end=s.get("end"), path=c["rel"], used="yes")
    for fld, v in exp.items():
        if r[fld] != v:
            bad.append((k, fld, r[fld], v))
    if L.get("jobid") != j:
        bad.append((k, "ledger jobid", L.get("jobid"), j))
    eval_modes = set(files[c["rel"]]["eval"].keys())
    if eval_modes != {"greedy"}:
        bad.append((k, "eval modes", eval_modes))
add("M-new-fields", "48 new rows agree with curves.json, ledger and sacct (state, node, start, end, restarts)",
    f"{48 - len({b[0] for b in bad})}/48 rows clean; problems {bad[:6]}", not bad)

# ------------------------------------------------------------ nodes
ref_man = {}
for r in csv.DictReader(open(os.path.join(REP, "manifest.csv"))):
    if r["algo"] == "dqn" and r["stack"] == "4" and r["sticky"] == "0.25" and r["used"] == "yes":
        k = (r["arm"], r["game"], int(r["seed"]))
        if k in ref_man:
            ref_man[k] = ("DUP", r["node"])
        else:
            ref_man[k] = r["node"]
ref_node_ok = all(k in ref_man and ref_man[k] != "DUP" for k in refkeys)
nodes = sorted({r["node"] for r in new_rows} | {ref_man[k] for k in refkeys if k in ref_man})
feat = {}
for line in sh(["bin/ae", "slurm", "sinfo", "-N", "-n", ",".join(nodes), "-o", "%N %f"]).splitlines()[1:]:
    p = line.split()
    if len(p) == 2:
        feat[p[0]] = p[1].split(",")
info("node features:", feat)
new_nodes = sorted({r["node"] for r in new_rows})
avx = all("avx512f" in feat.get(n, []) for n in new_nodes)
add("A6-avx", "all 48 runs ran on nodes with avx512f", f"{new_nodes}: {[n for n in new_nodes if 'avx512f' in feat.get(n, [])]}",
    avx and len(new_nodes) > 0)
same = []
for r in new_rows:
    a, g, s = r["arm"], r["game"], int(r["seed"])
    L = "c51" if "-c51-" in a else "qr"
    pair = f"pdc-mse-{L}-base" if a.startswith("pdc-hlg") else f"pdc-hlg-{L}-base"
    # pair partner in the A6 comparison, and also the same-arm reference (both are 'Step 2 pairs')
    for ref in (pair, a.rsplit("-", 1)[0]):
        if ref_man.get((ref, g, s)) == r["node"]:
            same.append((a, g, s, ref))
add("A6-othernode", "each new run on another node than its Step 2 pair (manifest node)",
    f"reference nodes resolved={ref_node_ok}; same-node pairs {same}", ref_node_ok and not same)
noavx_refs = sorted({(k[1], k[2], ref_man[k]) for k in refkeys if "avx512f" not in feat.get(ref_man[k], [])})
info("reference runs on nodes without avx512f:", noavx_refs)
# sanity: reference nodes in manifest agree with sacct of their jobs
ref_jobs = sorted({step2[k]["job"] for k in refkeys})
rs = {}
for line in sh(["bin/ae", "slurm", "sacct", "-n", "-P", "-X", "-j", ",".join(ref_jobs), "-o", "JobID,NodeList"]
               ).splitlines():
    p = line.strip().split("|")
    if len(p) == 2:
        rs[p[0]] = p[1]
mm = [(k, ref_man.get(k), rs.get(step2[k]["job"])) for k in refkeys if rs.get(step2[k]["job"]) != ref_man.get(k)]
add("R-refnodes-sacct", "reference manifest nodes agree with sacct of their jobs", f"disagreements {mm}", not mm)

# ------------------------------------------------------------ Main point, purpose
add("MP-15-23", "Main point: HL-Gauss base wins 15/24 at MSE's lr, 23/24 at its own", f"{tot['lo']}/24, {tot['hi']}/24",
    (tot["lo"], tot["hi"]) == (15, 23))
add("P-a6-games", "Purpose: A6 covers all four games", str(sorted({k[1] for k in newkeys if k in ctrl})),
    all(k in ctrl for k in newkeys))

# ------------------------------------------------------------ output
print("| id | addendum | recomputed | verdict |")
print("|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |")
cnt = {v: sum(r[3] == v for r in rows) for v in ("match", "mismatch", "cannot verify")}
print(f"\nCounts: items {len(rows)}, match {cnt['match']}, mismatch {cnt['mismatch']}, "
      f"cannot verify {cnt['cannot verify']}")
