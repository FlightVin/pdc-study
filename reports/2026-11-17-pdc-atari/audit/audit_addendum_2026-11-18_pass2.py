#!/usr/bin/env python3
"""Pass 2: independent audit of the four-game version of addendum-2026-11-18.md.
Stdlib + numpy only. Reads raw curves.json, manifests, ledger, DECISIONS.md, job tail.log and git.
Prints a markdown item table, the verdict counts, and supporting numbers on stderr."""
import csv, glob, json, os, subprocess, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
WS = os.path.join(ROOT, "slurm-agentic-engineering")
RES = os.path.join(WS, "results")
REP = os.path.join(ROOT, "reports/2026-11-17-pdc-atari")
GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
rows = []


def add(cid, claim, rec, ok):
    rows.append((cid, claim, rec, {True: "match", False: "mismatch", None: "cannot verify"}[ok]))


def eq(c, v, nd):
    return abs(c - v) <= 0.5 * 10 ** (-nd) + 1e-9


def git(*a):
    return subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()


def info(*a):
    print("#", *a, file=sys.stderr)


# ------------------------------------------------------------ load: references (Step 2) and controls
V = {}            # (arm, game, seed) -> dict(train, eval, n_eval, nret, src, sha)
refsrc = {}
dups = []
for p in sorted(glob.glob(os.path.join(RES, "*", "**", "curves.json"), recursive=True)):
    rel = os.path.relpath(p, RES)
    d = json.load(open(p))
    m = d.get("meta", {})
    is_x = rel.startswith("pdc-x-")
    if m.get("game") not in GAMES or m.get("stack") != 4 or m.get("sticky") != 0.25:
        continue
    if m.get("algo", "dqn") != "dqn":
        continue
    if is_x:
        if not rel.startswith("pdc-x-lr-"):
            continue
    elif not ("mse" in m.get("arms", []) and "hlgauss" in m.get("arms", [])):
        continue
    tr = {(c["arm"], c["seed"]): c for c in d["curves"]}
    for e in d["eval"]["greedy"]:
        arm, s = e["arm"], e["seed"]
        if not is_x and arm not in ("mse", "hlgauss"):
            continue
        key = (arm, m["game"], s)
        if key in V:
            dups.append((key, rel, V[key]["src"]))
        V[key] = dict(train=tr[(arm, s)]["score_last10"], eval=e["eval_mean"], n_eval=e["n_eval"],
                      nret=len(e["eval_returns"]), src=rel.split("/")[0], sha=m.get("git", "")[:7],
                      status=d.get("status"), t=d.get("t"), frames=m.get("frames"))
need = [(a, g, s) for a in ("mse", "hlgauss", "mse-tb2", "hlgauss-tb1") for g in GAMES for s in range(3)]
missing = [k for k in need if k not in V]
add("R-refs", "each (arm, game, seed) once among references and controls", f"missing {missing}, duplicates {dups}",
    not missing and not dups)
for k in need:
    if k in V and k[0] in ("mse", "hlgauss"):
        refsrc.setdefault(k[1:], set()).add(V[k]["src"])
info("reference folders per (game, seed):", {f"{g}{s}": sorted(v) for (g, s), v in sorted(refsrc.items())})
ok_setting = all(V[k]["status"] == "complete" and V[k]["t"] == 1250000 and V[k]["frames"] == 5e6 for k in need)
add("R-setting", "all runs complete, 5M frames (1.25M agent steps)", str(ok_setting), ok_setting)

# ------------------------------------------------------------ A1
man = list(csv.DictReader(open(os.path.join(REP, "addendum-2026-11-18-manifest.csv"))))
cert = list(csv.DictReader(open(os.path.join(REP, "manifest.csv"))))
led = {}
for l in open(os.path.join(WS, "state/LEDGER.jsonl")):
    if l.strip():
        j = json.loads(l)
        led[j["expid"]] = j
add("A1-manifest-rows", "manifest has 30 rows", str(len(man)), len(man) == 30)
A1 = [("pdc-x-ctrl-breakout", "11183210", "3043ca5", "06:05"), ("pdc-x-lr-breakout", "11198573", "8dc18cf", "07:19"),
      ("pdc-x-lr-qbert", "11198959", "8dc18cf", "08:44"), ("pdc-x-lr-seaquest", "11198960", "8dc18cf", "08:52"),
      ("pdc-x-lr-asterix", "11198961", "8dc18cf", "09:04")]
for exp, job, sha, end in A1:
    mr = [r for r in man if r["expid"] == exp]
    cj = glob.glob(os.path.join(RES, exp, "*", "curves.json"))
    meta = json.load(open(cj[0]))["meta"]
    jobs = {r["jobid"] for r in mr} | {led[exp]["jobid"], meta["job"]}
    shas = {r["sha"] for r in mr} | {led[exp]["sha"][:7], meta["git"][:7]}
    ends = {r["end"][11:16] for r in mr}
    add(f"A1-{exp}-job", f"{exp} job {job}", ",".join(sorted(jobs)), jobs == {job})
    add(f"A1-{exp}-sha", f"{exp} commit {sha}", ",".join(sorted(shas)), shas == {sha})
    add(f"A1-{exp}-end", f"{exp} ended {end}", ",".join(sorted(ends)), ends == {end})
    want_arms = ["pdc-mse-c51-base-sg", "pdc-mse-c51-base-l1x4"] if "ctrl" in exp else ["mse-tb2", "hlgauss-tb1"]
    add(f"A1-{exp}-arms", f"{exp} arms {want_arms}, seeds 0-2", f"{meta['arms']} {meta['seeds']}",
        meta["arms"] == want_arms and meta["seeds"] == [0, 1, 2] and meta["stack"] == 4 and meta["sticky"] == 0.25)
    tail = open(os.path.join(RES, exp, "tail.log")).read()
    add(f"A1-{exp}-pool", f"{exp} `general` pool", "part=general" if "part=general" in tail else "not found",
        "part=general" in tail)
# all 30 reads have 5: the 30 control rows (6 ctrl + 24 lr)
reads = []
for exp, *_ in A1:
    for p in glob.glob(os.path.join(RES, exp, "*", "curves.json")):
        for e in json.load(open(p))["eval"]["greedy"]:
            reads.append((e["n_eval"], len(e["eval_returns"])))
add("A1-30reads", "all 30 control reads have 5 episodes", f"{len(reads)} reads, set {set(reads)}",
    len(reads) == 30 and set(reads) == {(5, 5)})
refreads = {(V[k]["n_eval"], V[k]["nret"]) for k in need if k[0] in ("mse", "hlgauss")}
info("reference reads (n_eval, len):", refreads)
refsha = sorted({V[k]["sha"] for k in need if k[0] in ("mse", "hlgauss")})
add("A1-refsha", "reference commits d4591eb, 7eedb0f, 8d0355b, 33f1e9a", ",".join(refsha),
    set(refsha) == {"d4591eb", "7eedb0f", "8d0355b", "33f1e9a"})

# dqn path identical at all reference commits and 8dc18cf
F = ["pdc/nets.py", "pdc/losses.py", "pdc/replay.py"]
commits = ["d4591eb", "7eedb0f", "8d0355b", "33f1e9a", "3043ca5", "8dc18cf"]


def section(sha, a, b):
    s = git("show", f"{sha}:pdc/learner.py")
    i = s.index(a)
    return s[i:s.index(b, i)]


def dqn_lines(sha):
    s = git("show", f"{sha}:pdc/train_online.py")
    return tuple(l for l in s.splitlines() if "Packed(learners, A, stack=args.stack)" in l
                 or "agent.act(jnp.asarray(obs), jnp.asarray(heads)))" in l)


same_aux = all(git("diff", "--name-only", c, "8dc18cf", "--", *F) == "" for c in commits)
same_packed = len({section(c, "def head_means", "class FlowPacked") for c in commits}) == 1
same_tr = len({dqn_lines(c) for c in commits}) == 1
NEW3 = ("    # control for confound C1 (lr follows the base loss): each base loss with the other base's lr and eps\n"
        '    Arm("mse-tb2", "C", B_MSE, 0, *TB2),\n    Arm("hlgauss-tb1", "C", B_HL, 0, *TB1),\n')
arms_same = len({section(c, 'Arm("mse"', "REQUIRED_ARMS").replace(NEW3, "") for c in commits}) == 1
add("A1-dqnpath", "dqn path same in d4591eb/7eedb0f/8d0355b/33f1e9a/3043ca5/8dc18cf",
    f"nets/losses/replay no diff={same_aux}; head_means..Packed identical={same_packed}; dqn branch lines identical={same_tr}; "
    f"pre-existing ARMS identical={arms_same}", same_aux and same_packed and same_tr and arms_same)
# train_online.py: other diffs touching non-flow code?
for c in ("7eedb0f", "33f1e9a"):
    info(f"train_online diff {c}..8dc18cf:", git("diff", "--stat", c, "8dc18cf", "--", "pdc/train_online.py", "pdc/envs.py",
                                                  "pdc/atari.py").replace("\n", " | "))

# registration times
dec = open(os.path.join(WS, "state/DECISIONS.md")).read()
h0525 = "## 2026-11-18 05:25 Run the learning-rate swap control" in dec
h0725 = "## 2026-11-18 07:25" in dec
h0724 = "## 2026-11-18 07:24 Run the learning-rate swap control on Qbert, Seaquest and Asterix" in dec
subs = {e: led[e]["submitted"] for e in ("pdc-x-lr-qbert", "pdc-x-lr-seaquest", "pdc-x-lr-asterix")}
add("A1-reg-0525", "Breakout rule at DECISIONS 05:25", f"heading present={h0525}", h0525)
add("A1-reg-0725", "four-game rule at DECISIONS 07:25", f"07:25 heading present={h0725}; heading is 07:24={h0724}", h0725)
add("A1-reg-before", "four-game rule registered before the runs",
    f"heading 07:24; ledger submits (UTC) {sorted(subs.values())} = 07:25:10-07:25:29 EST", h0724)

# ------------------------------------------------------------ A2 / A3 reworded numbers (Breakout)
cj = json.load(open(os.path.join(RES, "pdc-x-ctrl-breakout/dqn-Breakout-s012-k4-st0.25/curves.json")))
C = {}
for c in cj["curves"]:
    C[(c["arm"], c["seed"], "train")] = c["score_last10"]
for e in cj["eval"]["greedy"]:
    C[(e["arm"], e["seed"], "eval")] = e["eval_mean"]
base = {}
for s, f in enumerate(["pdc-s2-breakout-a/dqn-Breakout-s0-k4-st0.25", "pdc-s2-breakout-a/dqn-Breakout-s1-k4-st0.25",
                       "pdc-s2-breakout-b/dqn-Breakout-s2-k4-st0.25"]):
    d = json.load(open(os.path.join(RES, f, "curves.json")))
    for c in d["curves"]:
        if c["seed"] == s:
            base[(c["arm"], s, "train")] = c["score_last10"]
    for e in d["eval"]["greedy"]:
        if e["seed"] == s:
            base[(e["arm"], s, "eval")] = e["eval_mean"]
add("A2-tab-base-s1", "pdc-mse-c51-base s1 training 10.7 (fixed)", f"{base[('pdc-mse-c51-base', 1, 'train')]:.3f}",
    eq(10.7, base[("pdc-mse-c51-base", 1, "train")], 1))
for m, lo, hi in (("train", 8.6, 10.1), ("eval", 12.0, 18.2)):
    g = [C[("pdc-mse-c51-base-sg", s, m)] - base[("pdc-mse-c51-base", s, m)] for s in range(3)]
    add(f"A2-sg-margin-{m}", f"-sg beats base by {lo} to {hi} ({m})", f"{min(g):.2f} to {max(g):.2f}; per seed {[round(x, 2) for x in g]}",
        eq(lo, min(g), 1) and eq(hi, max(g), 1) and min(g) > 0)
for m, want in (("train", [-2.5, -0.3, 2.0]), ("eval", [-3.0, -3.8, 6.2])):
    g = [C[("pdc-mse-c51-base-sg", s, m)] - base[("mse", s, m)] for s in range(3)]
    add(f"A2-noise-{m}", f"-sg - mse noise ({m}) {want}", str([round(x, 2) for x in g]), all(eq(w, x, 1) for w, x in zip(want, g)))
# unit test claim: look for the test in the repo at 3043ca5
tests = git("grep", "-l", "level_sg", "3043ca5", "--", "tests")
add("A2-unittest", "-sg base head follows mse step for step in float32 (unit test)",
    f"tests referencing level_sg at 3043ca5: {tests.replace(chr(10), ', ') or 'none'} (test not run)", None if tests else False)


# ------------------------------------------------------------ A3/A4 gaps
def gap(a, b, g, m):
    return [V[(a, g, s)][m] - V[(b, g, s)][m] for s in range(3)]


CMP = [("rep", "hlgauss", "mse"), ("loss_lo", "hlgauss-tb1", "mse"), ("loss_hi", "hlgauss", "mse-tb2"),
       ("lr_mse", "mse-tb2", "mse"), ("lr_hl", "hlgauss", "hlgauss-tb1")]
GP = {(c, g, m): gap(a, b, g, m) for c, a, b in CMP for g in GAMES for m in ("train", "eval")}
A3fix = GP[("lr_hl", "Breakout", "train")][1]
add("A3-fix-s1", "Breakout hlgauss - hlgauss-tb1 s1 training +34.6 (fixed)", f"{A3fix:+.3f}", eq(34.6, A3fix, 1))
add("A3-noise", "lr 6.25e-5 gap +1.1 to +2.4 vs noise -2.5 to +2.0",
    f"{min(GP[('loss_lo','Breakout','train')]):+.2f} to {max(GP[('loss_lo','Breakout','train')]):+.2f}",
    eq(1.1, min(GP[("loss_lo", "Breakout", "train")]), 1) and eq(2.4, max(GP[("loss_lo", "Breakout", "train")]), 1))
inter = np.mean(GP[("lr_hl", "Breakout", "train")]) - np.mean(GP[("lr_mse", "Breakout", "train")])
add("A3-interaction", "HL-Gauss gains more from higher lr than MSE, by about 19 (Breakout training)", f"{inter:+.2f}",
    abs(inter - 19) < 1)

A4 = {
    "Breakout": [(35.1, 3), (1.7, 3), (20.8, 3), (14.4, 3), (33.4, 3)],
    "Qbert": [(486.9, 3), (-410.6, 0), (490.6, 3), (-3.7, 2), (897.5, 3)],
    "Seaquest": [(1299.4, 3), (39.7, 2), (972.6, 3), (326.8, 3), (1259.7, 3)],
    "Asterix": [(193.9, 3), (-232.5, 0), (358.2, 3), (-164.3, 1), (426.4, 3)],
}
tot_claim = [12, 5, 12, 9, 12]
for g, cells in A4.items():
    for (c, *_), (mean, npos) in zip(CMP, cells):
        x = GP[(c, g, "train")]
        add(f"A4-{g}-{c}-mean", f"{g} {c} mean {mean:+.1f}", f"{np.mean(x):+.2f}", eq(mean, np.mean(x), 1))
        add(f"A4-{g}-{c}-n", f"{g} {c} {npos}/3", f"{sum(v > 0 for v in x)}/3", sum(v > 0 for v in x) == npos)
for (c, *_), t in zip(CMP, tot_claim):
    n = sum(v > 0 for g in GAMES for v in GP[(c, g, "train")])
    add(f"A4-total-{c}", f"{c} pairs > 0: {t}/12", f"{n}/12", n == t)
for g in GAMES:
    info(f"{g} train gaps:", {c: [round(v, 1) for v in GP[(c, g, 'train')]] for c, *_ in CMP})
    info(f"{g} eval gaps:", {c: [round(v, 1) for v in GP[(c, g, 'eval')]] for c, *_ in CMP})


# per-game 05:25 rule and four-game 07:24 rule
def rule0525(g, m):
    pos = lambda c: sum(v > 0 for v in GP[(c, g, m)])
    if pos("loss_lo") == 3 and pos("loss_hi") == 3:
        return "loss"
    if pos("lr_mse") == 3 and pos("lr_hl") == 3 and not (pos("loss_lo") == 3 or pos("loss_hi") == 3):
        return "lr"
    return "mixed"


want = {"Breakout": "loss", "Qbert": "mixed", "Seaquest": "mixed", "Asterix": "mixed"}
for g in GAMES:
    r = rule0525(g, "train")
    add(f"A4-rule-{g}", f"{g} 05:25 rule (training): {want[g]}", r, r == want[g])
info("05:25 rule on eval:", {g: rule0525(g, "eval") for g in GAMES})
n_lo = sum(v > 0 for g in GAMES for v in GP[("loss_lo", g, "train")])
n_hi = sum(v > 0 for g in GAMES for v in GP[("loss_hi", g, "train")])
four = n_lo >= 10 and n_hi >= 10
add("A4-rule4", "four-game rule (>=10/12 both loss comparisons) fails", f"{n_lo}/12 and {n_hi}/12 -> {'holds' if four else 'fails'}", not four)
# lr helps HL-Gauss 12/12, MSE 9/12; Asterix lowers MSE in 2/3
n_lrhl = sum(v > 0 for g in GAMES for v in GP[("lr_hl", g, "train")])
n_lrm = sum(v > 0 for g in GAMES for v in GP[("lr_mse", g, "train")])
ast_neg = sum(v < 0 for v in GP[("lr_mse", "Asterix", "train")])
add("A4-b-lr", "higher lr helps HL-Gauss 12/12, MSE 9/12; lowers MSE on Asterix 2/3",
    f"{n_lrhl}/12, {n_lrm}/12, Asterix {ast_neg}/3", (n_lrhl, n_lrm, ast_neg) == (12, 9, 2))
qa = [sum(v < 0 for v in GP[("loss_lo", g, "train")]) for g in ("Qbert", "Asterix")]
add("A4-b-lose", "at MSE lr, HL-Gauss loses 3/3 on Qbert and Asterix", f"Qbert {qa[0]}/3, Asterix {qa[1]}/3", qa == [3, 3])
best = sum(V[("hlgauss", g, s)]["train"] > max(V[("mse", g, s)]["train"], V[("mse-tb2", g, s)]["train"])
           for g in GAMES for s in range(3))
add("A4-b-best", "HL-Gauss (own lr) beats MSE at better of two lr 12/12 (unregistered)", f"{best}/12", best == 12)
for (c, *_), t in zip(CMP[:3], (8, 4, 10)):
    n = sum(v > 0 for g in GAMES for v in GP[(c, g, "eval")])
    add(f"A4-eval-{c}", f"eval {c} {t}/12", f"{n}/12", n == t)
qb = [V[("mse-tb2", "Qbert", s)]["eval"] for s in range(3)]
add("A4-qbert-eval", "Qbert mse-tb2 eval 75 (s1), 2,825 (s2)", str([round(x, 1) for x in qb]), eq(75, qb[1], 0) and eq(2825, qb[2], 0))
# "share of the reported gap left at each equal lr is stated per game" (07:24 rule)
for g in GAMES:
    rep = np.mean(GP[("rep", g, "train")])
    info(f"{g} share left: lr 6.25e-5 {np.mean(GP[('loss_lo', g, 'train')]) / rep:+.2f}, lr 2.5e-4 {np.mean(GP[('loss_hi', g, 'train')]) / rep:+.2f}")

add_txt = open(os.path.join(REP, "addendum-2026-11-18.md")).read()
shares = {g: (np.mean(GP[("loss_lo", g, "train")]) / np.mean(GP[("rep", g, "train")]),
              np.mean(GP[("loss_hi", g, "train")]) / np.mean(GP[("rep", g, "train")])) for g in GAMES}
stated = "share" in add_txt.split("## A4")[1].split("## A5")[0].lower()
add("A4-rule4-share", "07:24 rule: share of reported gap left at each equal lr stated per game",
    "addendum A4 states shares: " + str(stated) + "; recomputed " +
    ", ".join(f"{g} {a:+.0%}/{b:+.0%}" for g, (a, b) in shares.items()), stated)
p1 = open(os.path.join(REP, "audit/audit-addendum-2026-11-18.md")).read()
p1ok = "Counts: items 114, match 112, mismatch 2, cannot verify 0" in p1 and p1.count("\n1. **") + p1.count("\n2. **") >= 2
nobj = sum(1 for l in p1.split("## Objections to interpretation")[1].split("## Item table")[0].splitlines() if l[:2] in ("1.", "2.", "3.", "4.", "5."))
add("A5-audit-ref", "first audit: 114 items, 112 match, 2 rounding mismatches, 5 objections",
    f"pass-1 counts line present={'Counts: items 114, match 112, mismatch 2, cannot verify 0' in p1}; objections {nobj}",
    "Counts: items 114, match 112, mismatch 2, cannot verify 0" in p1 and nobj == 5)

# ------------------------------------------------------------ A5 nodes
xnode = {}
for r in man:
    xnode[(r["arm"], r["game"], int(r["seed"]))] = r["node"]
crow = {}
for r in cert:
    if r["stack"] == "4" and r["sticky"] == "0.25" and r["arm"] in ("mse", "hlgauss") and r["algo"] == "dqn":
        crow.setdefault((r["arm"], r["game"], int(r["seed"])), []).append(r)
same, missing_ref = [], []
for (arm, g, s), n in xnode.items():
    pairs = [("mse", g, s), ("hlgauss", g, s)]
    for p in pairs:
        rr = [r for r in crow.get(p, []) if r["expid"] == V[p]["src"]]
        if len(rr) != 1:
            missing_ref.append((p, len(rr)))
            continue
        if rr[0]["node"] == n:
            same.append((arm, g, s, n))
add("A5-nodes", "every control run on another node than its Step 2 pairs",
    f"same-node pairs {sorted(set(same))}; unresolved {missing_ref}", not same and not missing_ref)
info("ref nodes:", {f"{k[0]}-{k[1]}{k[2]}": [r["node"] for r in v if r["expid"] == V[k]["src"]] for k, v in sorted(crow.items()) if k in V})
info("control nodes:", sorted(set((r["expid"], r["node"]) for r in man)))

# ------------------------------------------------------------ output
print("| id | claim | recomputed | verdict |\n|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |")
cnt = {k: sum(r[3] == k for r in rows) for k in ("match", "mismatch", "cannot verify")}
print(f"\nCounts (pass 2): items {len(rows)}, match {cnt['match']}, mismatch {cnt['mismatch']}, cannot verify {cnt['cannot verify']}")
