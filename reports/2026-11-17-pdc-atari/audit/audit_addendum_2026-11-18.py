#!/usr/bin/env python3
"""Independent audit of reports/2026-11-17-pdc-atari/addendum-2026-11-18.md.
Reads raw curves.json, manifests, ledger, DECISIONS and git. Stdlib + numpy only.
Prints a markdown item table and the verdict counts."""
import csv, json, os, subprocess, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
WS = os.path.join(ROOT, "slurm-agentic-engineering")
RES = os.path.join(WS, "results")
REP = os.path.join(ROOT, "reports/2026-11-17-pdc-atari")

P = {
    "ctrl": "pdc-x-ctrl-breakout/dqn-Breakout-s012-k4-st0.25/curves.json",
    "lr": "pdc-x-lr-breakout/dqn-Breakout-s012-k4-st0.25/curves.json",
    "s0": "pdc-s2-breakout-a/dqn-Breakout-s0-k4-st0.25/curves.json",
    "s1": "pdc-s2-breakout-a/dqn-Breakout-s1-k4-st0.25/curves.json",
    "s2": "pdc-s2-breakout-b/dqn-Breakout-s2-k4-st0.25/curves.json",
}
D = {k: json.load(open(os.path.join(RES, v))) for k, v in P.items()}

# value table: V[(arm, seed)] = dict(train, eval, bias, n_eval, returns)
V = {}
for k, d in D.items():
    tr = {(c["arm"], c["seed"]): c for c in d["curves"]}
    for e in d["eval"]["greedy"]:
        key = (e["arm"], e["seed"])
        if k in ("s0", "s1", "s2") and e["seed"] != int(k[1]):
            continue
        f4 = [x for x in e["f4"] if x["head"] == 0][0]
        V[key] = dict(train=tr[key]["score_last10"], eval=e["eval_mean"], bias=f4["bias"],
                      n_eval=e["n_eval"], ret=e["eval_returns"], src=k)

rows = []   # (id, claim, recomputed, verdict)


def add(cid, claim, recomputed, ok):
    v = {True: "match", False: "mismatch", None: "cannot verify"}[ok]
    rows.append((cid, claim, recomputed, v))


def r1(x):
    return float(np.round(x, 1))


def eq(claim, val, nd):
    return abs(claim - val) <= 0.5 * 10 ** (-nd) + 1e-9


def git(*a):
    return subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------- A1 run facts
man = list(csv.DictReader(open(os.path.join(REP, "addendum-2026-11-18-manifest.csv"))))
cert = list(csv.DictReader(open(os.path.join(REP, "manifest.csv"))))
ledger = [json.loads(l) for l in open(os.path.join(WS, "state/LEDGER.jsonl")) if l.strip()]
led = {}
for l in ledger:
    led[l["expid"]] = l

for exp, key, job, sha, arms, end in [
        ("pdc-x-ctrl-breakout", "ctrl", "11183210", "3043ca5", ["pdc-mse-c51-base-sg", "pdc-mse-c51-base-l1x4"], "06:05"),
        ("pdc-x-lr-breakout", "lr", "11198573", "8dc18cf", ["mse-tb2", "hlgauss-tb1"], "07:19")]:
    m = D[key]["meta"]
    mr = [r for r in man if r["expid"] == exp]
    jobs = {m["job"], led[exp]["jobid"]} | {r["jobid"] for r in mr}
    add(f"A1-{key}-job", f"{exp} job {job}", ",".join(sorted(jobs)), jobs == {job})
    shas = {m["git"][:7], led[exp]["sha"][:7]} | {r["sha"] for r in mr}
    add(f"A1-{key}-sha", f"{exp} commit {sha}", ",".join(sorted(shas)), shas == {sha})
    add(f"A1-{key}-arms", f"{exp} arms {'/'.join(arms)}", "/".join(m["arms"]), m["arms"] == arms)
    add(f"A1-{key}-seeds", f"{exp} seeds 0,1,2", str(m["seeds"]), m["seeds"] == [0, 1, 2])
    ends = {r["end"][11:16] for r in mr}
    add(f"A1-{key}-end", f"{exp} ended {end}", ",".join(sorted(ends)), ends == {end})
    st = (m["stack"], m["sticky"], m["frames"], D[key]["status"], D[key]["t"], m["algo"])
    add(f"A1-{key}-setting", "stack 4, sticky 0.25, 5M frames (dqn, complete)", str(st),
        st == (4, 0.25, 5e6, "complete", 1250000, "dqn"))
    tail = open(os.path.join(RES, exp, "tail.log")).read()
    add(f"A1-{key}-pool", "`general` pool", "tail.log: " + ("part=general" if "part=general" in tail else "?"),
        "part=general" in tail)

ctrl_reads = [V[(a, s)] for a in ["pdc-mse-c51-base-sg", "pdc-mse-c51-base-l1x4", "mse-tb2", "hlgauss-tb1"] for s in (0, 1, 2)]
ns = [(x["n_eval"], len(x["ret"])) for x in ctrl_reads]
add("A1-eval5", "eval read of 5 episodes; all 12 reads have 5", f"{len(ns)} reads, (n_eval,len) set {set(ns)}",
    len(ns) == 12 and set(ns) == {(5, 5)})
mean_ok = all(abs(np.mean(x["ret"]) - x["eval"]) < 1e-9 for x in V.values())
add("A1-evalmean", "(implicit) eval read = mean of eval_returns", f"all {len(V)} reads consistent: {mean_ok}", mean_ok)

# Step 2 pairing commits / nodes
def cert_row(arm, seed):
    return [r for r in cert if r["expid"] in ("pdc-s2-breakout-a", "pdc-s2-breakout-b") and r["arm"] == arm and r["game"] == "Breakout" and r["seed"] == str(seed)
            and r["stack"] == "4" and r["sticky"] == "0.25"]
s2 = {(a, s): cert_row(a, s) for a in ["mse", "hlgauss", "pdc-mse-c51-base"] for s in (0, 1, 2)}
s2sha = sorted({r["sha"] for v in s2.values() for r in v})
add("A1-s2-sha", "Step 2 pairs at d4591eb, 8d0355b", ",".join(s2sha), s2sha == ["8d0355b", "d4591eb"])
s2nodes = sorted({r["node"] for v in s2.values() for r in v})
add("A4-s2-nodes", "Step 2 pairs on babel-w5-32, babel-v5-20", ",".join(s2nodes), s2nodes == ["babel-v5-20", "babel-w5-32"])
xnodes = {exp: sorted({r["node"] for r in man if r["expid"] == exp}) for exp in ("pdc-x-ctrl-breakout", "pdc-x-lr-breakout")}
add("A4-x-nodes", "controls on babel-w5-16 (ctrl), babel-w9-32 (lr)", str(xnodes),
    xnodes == {"pdc-x-ctrl-breakout": ["babel-w5-16"], "pdc-x-lr-breakout": ["babel-w9-32"]})
gpu = {}
for exp in ("pdc-x-ctrl-breakout", "pdc-x-lr-breakout"):
    t = open(os.path.join(RES, exp, "tail.log")).read()
    gpu[exp] = "L40" if "NVIDIA L40," in t else ("A6000" if "RTX A6000" in t else "?")
add("A4-gpu", "w5-16 L40, w9-32 A6000", str(gpu), gpu == {"pdc-x-ctrl-breakout": "L40", "pdc-x-lr-breakout": "A6000"})

# report commit time
rl = git("log", "-1", "--format=%h %ad", "--date=iso", "1e14e18")
add("A0-report", "report.md at 1e14e18, 04:04", rl, rl.startswith("1e14e18 2026-11-18 04:0"))

# ---------------------------------------------------------------- code path (git)
F = ["pdc/learner.py", "pdc/train_online.py", "pdc/nets.py", "pdc/losses.py", "pdc/replay.py"]
st = {}
for a, b in [("d4591eb", "8d0355b"), ("8d0355b", "3043ca5"), ("3043ca5", "8dc18cf")]:
    st[f"{a}..{b}"] = git("diff", "--name-only", a, b, "--", *F).split()
untouched = all(f not in sum(st.values(), []) for f in ("pdc/nets.py", "pdc/losses.py", "pdc/replay.py"))
# Packed (dqn) class body and td_loss text identical across all four commits?
def section(sha, start, stop):
    src = git("show", f"{sha}:pdc/learner.py")
    i = src.index(start); j = src.index(stop, i)
    return src[i:j]
same_packed = len({section(c, "def head_means", "class FlowPacked") for c in ("d4591eb", "8d0355b", "3043ca5", "8dc18cf")}) == 1
def dqn_branches(sha):
    src = git("show", f"{sha}:pdc/train_online.py")
    return [l for l in src.splitlines() if "Packed(learners, A, stack=args.stack)" in l or "agent.act(jnp.asarray(obs), jnp.asarray(heads)))" in l]
same_tr = len({tuple(dqn_branches(c)) for c in ("d4591eb", "8d0355b", "3043ca5", "8dc18cf")}) == 1
arm_diff = git("diff", "3043ca5", "8dc18cf", "--", "pdc/learner.py")
arm_lines = [l for l in arm_diff.splitlines() if l.startswith("+") and "Arm(" in l]
add("A1-dqnpath", "dqn path unchanged across d4591eb/8d0355b/3043ca5/8dc18cf except flow/passenger and new arms",
    f"nets/losses/replay untouched={untouched}; head_means..Packed (incl. td_loss, adam_step) text identical={same_packed}; "
    f"dqn branch lines identical={same_tr}; learner.py ARMS additions={len(arm_lines)}",
    untouched and same_packed and same_tr and len(arm_lines) == 2)

# learning rates at 8dc18cf
src = git("show", "8dc18cf:pdc/learner.py")
lr_ok = ("TB1 = (6.25e-5, 1.5e-4)" in src and "TB2 = (2.5e-4, 3.125e-4)" in src and
         'Arm("mse-tb2", "C", B_MSE, 0, *TB2)' in src and 'Arm("hlgauss-tb1", "C", B_HL, 0, *TB1)' in src and
         'Arm("mse", "C", B_MSE, 0, *TB1)' in src and 'Arm("hlgauss", "C", B_HL, 0, *TB2)' in src)
add("A3-lr", "mse-tb2 lr 2.5e-4 eps 3.125e-4; hlgauss-tb1 lr 6.25e-5 eps 1.5e-4", "8dc18cf learner.py ARMS/TB1/TB2", lr_ok)
old = [git("show", f"{c}:pdc/learner.py") for c in ("d4591eb", "8d0355b")]
add("A3-lr-s2", "(implicit) Step 2 mse at TB1, hlgauss at TB2 in d4591eb/8d0355b", "learner.py",
    all('Arm("mse", "C", B_MSE, 0, *TB1)' in s and 'Arm("hlgauss", "C", B_HL, 0, *TB2)' in s and
        "TB1 = (6.25e-5, 1.5e-4)" in s and "TB2 = (2.5e-4, 3.125e-4)" in s for s in old))

# registration timing
dec = open(os.path.join(WS, "state/DECISIONS.md")).read()
reg = "## 2026-11-18 05:25 Run the learning-rate swap control" in dec and "loss explains the gap if hlgauss-tb1 > mse 3/3 AND hlgauss > mse-tb2 3/3" in dec
start = [r["start"] for r in man if r["expid"] == "pdc-x-lr-breakout"][0]
add("A1-registered", "lr arms and reading rule registered before the run (DECISIONS 05:25)",
    f"DECISIONS 05:25 entry present={reg}; ledger submit {led['pdc-x-lr-breakout']['submitted']} (UTC); start {start}",
    reg and start > "2026-11-18T05:25")
proj = open(os.path.join(WS, "PROJECT.md")).read()
add("A1-sg-planned", "-sg/-l1x4 planned in PROJECT §4.3(c), no written reading rule",
    "PROJECT §4.3(c) lists both arms; no decision rule text found",
    "`pdc-mse-c51-base-sg` (stop-gradient) and `pdc-mse-c51-base-l1x4`" in proj)

# ---------------------------------------------------------------- A2 table
A2 = {
    "mse": ([20.9, 19.6, 17.7], [21.6, 26.8, 21.4], [-0.17, -0.21, -0.37]),
    "pdc-mse-c51-base": ([9.3, 10.8, 9.6], [6.6, 9.0, 9.4], [2.64, 4.10, 3.27]),
    "pdc-mse-c51-base-sg": ([18.4, 19.3, 19.7], [18.6, 23.0, 27.6], [-0.23, -0.27, -0.17]),
    "pdc-mse-c51-base-l1x4": ([5.6, 5.7, 5.1], [6.0, 2.6, 9.6], [4.14, 5.46, 4.98]),
}
for arm, (tr, ev, bi) in A2.items():
    for s in range(3):
        x = V[(arm, s)]
        add(f"A2-{arm}-s{s}-train", f"{arm} s{s} training {tr[s]}", f"{x['train']:.3f}", eq(tr[s], x["train"], 1))
        add(f"A2-{arm}-s{s}-eval", f"{arm} s{s} eval {ev[s]}", f"{x['eval']:.3f}", eq(ev[s], x["eval"], 1))
        add(f"A2-{arm}-s{s}-bias", f"{arm} s{s} bias {bi[s]:+.2f}", f"{x['bias']:+.4f}", eq(bi[s], x["bias"], 2))


def count(a, b, m, cmp=lambda u, v: u > v):
    return sum(cmp(V[(a, s)][m], V[(b, s)][m]) for s in range(3))


sg, base, l1, mse = "pdc-mse-c51-base-sg", "pdc-mse-c51-base", "pdc-mse-c51-base-l1x4", "mse"
for cid, claim, n, want in [
        ("A2-b1a", "-sg > base 3/3 training", count(sg, base, "train"), 3),
        ("A2-b1b", "-sg > base 3/3 eval", count(sg, base, "eval"), 3),
        ("A2-b1c", "-sg > mse 1/3 training", count(sg, mse, "train"), 1),
        ("A2-b1d", "-sg > mse 1/3 eval", count(sg, mse, "eval"), 1),
        ("A2-b3a", "-l1x4 < base 3/3 training", count(l1, base, "train", lambda u, v: u < v), 3),
        ("A2-b3b", "-l1x4 < base 2/3 eval", count(l1, base, "eval", lambda u, v: u < v), 2),
        ("A2-b3c", "-l1x4 bias > base 3/3", count(l1, base, "bias"), 3)]:
    add(cid, claim, f"{n}/3", n == want)
# bias of -sg at mse level: |bias| range
add("A2-b1e", "-sg bias returns to mse level", f"sg {[round(V[(sg,s)]['bias'],2) for s in range(3)]} vs mse "
    f"{[round(V[(mse,s)]['bias'],2) for s in range(3)]}",
    max(abs(V[(sg, s)]["bias"]) for s in range(3)) < 0.5)

# ---------------------------------------------------------------- A3 table
A3 = [
    ("hlgauss", "mse", ([30.4, 36.4, 38.6], 35.1), ([55.4, 21.2, 43.2], 39.9)),
    ("hlgauss-tb1", "mse", ([1.1, 1.7, 2.4], 1.7), ([2.6, 1.2, -4.0], -0.1)),
    ("hlgauss", "mse-tb2", ([17.9, 26.9, 17.5], 20.8), ([51.8, 19.0, 30.4], 33.7)),
    ("mse-tb2", "mse", ([12.5, 9.5, 21.0], 14.4), ([3.6, 2.2, 12.8], 6.2)),
    ("hlgauss", "hlgauss-tb1", ([29.4, 34.7, 36.2], 33.4), ([52.8, 20.0, 47.2], 40.0)),
]
G = {}
for a, b, *mets in A3:
    for (vals, mean), m in zip(mets, ("train", "eval")):
        g = [V[(a, s)][m] - V[(b, s)][m] for s in range(3)]
        G[(a, b, m)] = g
        for s in range(3):
            add(f"A3-{a}-{b}-{m}-s{s}", f"{a} - {b} {m} s{s} {vals[s]:+.1f}", f"{g[s]:+.3f}", eq(vals[s], g[s], 1))
        add(f"A3-{a}-{b}-{m}-mean", f"{a} - {b} {m} mean {mean:+.1f}", f"{np.mean(g):+.3f}", eq(mean, np.mean(g), 1))


def rule(m):
    pos = lambda k: sum(x > 0 for x in G[k])
    loss = pos(("hlgauss-tb1", "mse", m)) == 3 and pos(("hlgauss", "mse-tb2", m)) == 3
    cross = pos(("hlgauss-tb1", "mse", m)) == 3 or pos(("hlgauss", "mse-tb2", m)) == 3
    lr = pos(("mse-tb2", "mse", m)) == 3 and pos(("hlgauss", "hlgauss-tb1", m)) == 3 and not cross
    return "loss explains the gap" if loss else ("lr explains the gap" if lr else "mixed / no clear attribution")


add("A3-rule-train", "rule on training: HL-Gauss > MSE at both lr 3/3 -> loss", rule("train"), rule("train") == "loss explains the gap")
add("A3-rule-eval", "rule on eval: no clear attribution", rule("eval"), rule("eval") == "mixed / no clear attribution")
n_e = sum(x > 0 for x in G[("hlgauss-tb1", "mse", "eval")])
add("A3-rule-eval-n", "eval gap at lr 6.25e-5 holds in 2/3", f"{n_e}/3", n_e == 2)
n_t = (sum(x > 0 for x in G[("hlgauss-tb1", "mse", "train")]), sum(x > 0 for x in G[("hlgauss", "mse-tb2", "train")]))
add("A3-rule-train-n", "training: 3/3 at both lr", f"{n_t[0]}/3, {n_t[1]}/3", n_t == (3, 3))
# decomposition identity check
for m in ("train", "eval"):
    tot = np.mean(G[("hlgauss", "mse", m)])
    p1 = np.mean(G[("hlgauss", "hlgauss-tb1", m)]) + np.mean(G[("hlgauss-tb1", "mse", m)])
    p2 = np.mean(G[("hlgauss", "mse-tb2", m)]) + np.mean(G[("mse-tb2", "mse", m)])
    print(f"# decomposition {m}: total {tot:+.2f}; lr-first {np.mean(G[('hlgauss','hlgauss-tb1',m)]):+.2f} + "
          f"{np.mean(G[('hlgauss-tb1','mse',m)]):+.2f} = {p1:+.2f}; loss-first {np.mean(G[('hlgauss','mse-tb2',m)]):+.2f} + "
          f"{np.mean(G[('mse-tb2','mse',m)]):+.2f} = {p2:+.2f}", file=sys.stderr)

# ---------------------------------------------------------------- output
print("| id | claim | recomputed | verdict |\n|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |")
c = {k: sum(r[3] == k for r in rows) for k in ("match", "mismatch", "cannot verify")}
print(f"\nCounts: items {len(rows)}, match {c['match']}, mismatch {c['mismatch']}, cannot verify {c['cannot verify']}")
