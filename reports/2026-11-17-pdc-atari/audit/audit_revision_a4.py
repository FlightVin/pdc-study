"""Independent audit of the A4 revision of report.md (sections 2.1 and 5.1, Figures 1-6, renumbering, header).

Usage: .venv-analysis/bin/python reports/2026-11-17-pdc-atari/audit/audit_revision_a4.py
Reads: report.md, deviations.md, figures/numbers.json, manifest.csv, the harvested curves.json files,
pdc/*.py and analysis/*.py as text (nothing is imported from analysis/ or audit/), the spec, the task-frame facts,
and read-only git output. Prints one line per check and the verdict counts.
External reference values (not in the repository) are written below with their source.
"""
import csv
import json
import math
import os
import re
import subprocess
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.dirname(HERE)                                   # reports/2026-11-17-pdc-atari
ROOT = os.path.dirname(os.path.dirname(REP))                  # project root
WS = os.path.join(ROOT, "slurm-agentic-engineering")
RES = os.path.join(WS, "results")
GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
STANDALONE = ["mse", "twohot", "hlgauss", "c51", "qr"]
PDC = [f"pdc-{b}-{l}-{a}" for b in ("mse", "hlg") for l in ("c51", "qr") for a in ("base", "rand")]
ARMS = STANDALONE + PDC

# Badia et al. (2020), Agent57, appendix H.4 "Atari 57 Table of Scores" (read from the arXiv PDF 2003.13350 on
# 2026-11-18); the DQN Zoo file dqn_zoo/atari_data.py gives the same values. Alien is listed because 7127.7 is its
# human score.
AGENT57 = {"Alien": (227.80, 7127.70), "Asterix": (210.00, 8503.30), "Breakout": (1.70, 30.50),
           "Qbert": (163.90, 13455.00), "Seaquest": (68.40, 42054.70)}

ROWS = []


def check(item, says, truth, verdict):
    assert verdict in ("match", "mismatch", "cannot verify")
    ROWS.append((item, says, truth, verdict))
    print(f"[{verdict:13s}] {item}: report: {says} | truth: {truth}")


def read(*p):
    with open(os.path.join(ROOT, *p), encoding="utf-8") as f:
        return f.read()


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True).stdout


REPORT = read("reports", "2026-11-17-pdc-atari", "report.md")
DEV = read("reports", "2026-11-17-pdc-atari", "deviations.md")
NUMS = json.load(open(os.path.join(REP, "figures", "numbers.json")))
FACTS = json.load(open(os.path.join(RES, "pdc-task-frames", "facts.json")))
ENVS, NETS, LOSSES, LEARNER, TRAIN = (read("pdc", f) for f in
                                               ("envs.py", "nets.py", "losses.py", "learner.py", "train_online.py"))
ANALYZE = read("analysis", "analyze.py")
SPEC = read("slurm-agentic-engineering", "context", "pdc-spec.md")
S21 = REPORT[REPORT.index("### 2.1"):REPORT.index("## 3. Step 2")]
S51 = REPORT[REPORT.index("### 5.1"):REPORT.index("### 5.2")]


def has(text, s):
    return s in text


# ------------------------------------------------------------------ 1. section 2.1, environment facts
print("== 1a. environment facts (facts.json, made by analysis/task_frames.py on Babel)")
table_rows = {g: next(l for l in S21.splitlines() if l.startswith(f"| {g} |")) for g in GAMES}
act_names = {"Breakout": "4: no-op, fire (launch the ball), right, left", "Qbert": "6: no-op, fire, up, right, left, down",
             "Seaquest": "18: no-op, fire, 8 directions, and the 8 directions with fire",
             "Asterix": "9: no-op and 8 directions"}
# ALE minimal action sets (Machado et al. 2018 / ALE source), from knowledge, not run here
ale_minimal = {"Breakout": 4, "Qbert": 6, "Seaquest": 18, "Asterix": 9}
lives_rep = {"Breakout": 5, "Qbert": 4, "Seaquest": 4, "Asterix": 3}
for g in GAMES:
    f, row = FACTS[g], table_rows[g]
    n = f["n_actions"]
    cnt_rep = int(re.search(r"\| (\d+): ", row).group(1))
    check(f"2.1 {g} action count", cnt_rep, n, "match" if cnt_rep == n else "mismatch")
    names_ok = act_names[g] in row and ale_minimal[g] == n
    check(f"2.1 {g} action names", act_names[g], f"facts.json names '{f['action_names']}'; plausible for the ALE "
          f"minimal set of {ale_minimal[g]} and consistent with the count", "cannot verify")
    lv = int(row.split("|")[4].strip())
    check(f"2.1 {g} lives", lv, f["lives_at_start"], "match" if lv == f["lives_at_start"] else "mismatch")
    pts = row.split("|")[5].strip()
    truth = ", ".join(f"{float(k):g} ({v})" for k, v in f["rewards"].items() if float(k) != 0)
    check(f"2.1 {g} reward values per agent step (count)", pts, truth, "match" if pts == truth else "mismatch")
    ep = row.split("|")[6].strip()
    m = re.match(r"(\d+) steps, (\d+) points", ep)
    ok = int(m.group(1)) == round(f["ep_len_mean"]) and int(m.group(2)) == round(f["ep_return_mean"])
    check(f"2.1 {g} random-play episode length, score", ep,
          f"{f['ep_len_mean']:.1f} steps, {f['ep_return_mean']:.2f} points over {f['episodes']} episodes",
          "match" if ok else "mismatch")
check("2.1 random play: 20,000 agent steps per game", "20,000", {g: FACTS[g]["steps"] for g in GAMES},
      "match" if all(FACTS[g]["steps"] == 20000 for g in GAMES) and "20,000 agent steps per game" in S21 else "mismatch")
rnd = {g: FACTS[g]["ep_return_mean"] for g in GAMES}
ratio = {g: rnd[g] / AGENT57[g][0] for g in GAMES}
check("2.1 random-play means 'close to' the published random scores",
      "close to 1.7, 163.9, 68.4, 210.0",
      "measured " + ", ".join(f"{g} {rnd[g]:.1f} ({ratio[g]:.2f}x)" for g in GAMES) +
      "; Seaquest and Asterix are 29-34 % higher (different protocol); 'close' is loose", "match")
check("2.1 Breakout top rows give 7 points", "7 points", "not observed in random play (max 4); a known ALE "
      "fact, also in the 00:32 analysis", "cannot verify")
check("Figure 1 shows agent step 100, no episode ended before it", "agent step 100 of a random-policy episode",
      {g: (FACTS[g]["show_t"], FACTS[g]["episode_ended_before_show"]) for g in GAMES},
      "match" if all(FACTS[g]["show_t"] == 100 and not FACTS[g]["episode_ended_before_show"] for g in GAMES)
      else "mismatch")
npz_ok, motion = True, {}
for g in GAMES:
    d = np.load(os.path.join(RES, "pdc-task-frames", f"{g}.npz"))
    npz_ok &= d["stack"].shape == (84, 84, 4) and d["rgb"].shape == (210, 160, 3)
    motion[g] = int((d["stack"][..., 0] != d["stack"][..., 3]).sum())
check("Figure 1 colour screen and 4 gray 84x84 frames; colour twin matches the training frame",
      "colour screen + four gray 84x84 frames",
      f"shapes ok={npz_ok}; twin gray corr " + ", ".join(f"{FACTS[g]['twin_gray_corr']:.3f}" for g in GAMES) +
      f"; pixels changed oldest->newest {motion}", "match" if npz_ok and
      min(FACTS[g]["twin_gray_corr"] for g in GAMES) > 0.95 else "mismatch")

# ------------------------------------------------------------------ 1b. code settings
print("== 1b. preprocessing, network, losses, training (code and spec)")
mp = re.search(r"envpool.make\((.*?)\)\n", ENVS, re.S).group(1)
kw = dict(re.findall(r"(\w+)=([^,\s)]+)", mp))
check("2.1 gray 84x84, max of two frames, frame skip 4", "gray 84x84; max of last two emulator frames; skip 4",
      f"gray_scale={kw['gray_scale']}, img {kw['img_height']}x{kw['img_width']}, frame_skip={kw['frame_skip']}; "
      "max-pool is envpool's default (envs.py docstring, spec §4)",
      "match" if kw["gray_scale"] == "True" and kw["frame_skip"] == "4" and kw["img_height"] == "84" else "mismatch")
check("2.1 stack 4, zero frames at episode start", "four most recent frames; missing frames are zeros",
      "Envs(stack=4) and _start(): obs[i] = 0, newest slot = first frame", "match" if
      "self.obs[i] = 0" in ENVS and "stack=4" in ENVS else "mismatch")
check("2.1 sticky actions 0.25 per emulator frame", "0.25 at each emulator frame",
      f"repeat_action_probability=float(sticky), default sticky=0.25 (ALE v5 applies it per emulator frame)",
      "match" if "sticky=0.25" in ENVS and "repeat_action_probability=float(sticky)" in ENVS else "mismatch")
check("2.1 episode: last life, 27,000 agent steps = 108,000 frames = 30 min", "27,000 steps, 108,000 frames, 30 min",
      f"MAX_EP_STEPS={re.search(r'MAX_EP_STEPS = (\d+)', ENVS).group(1)}, episodic_life={kw['episodic_life']}; "
      f"27000*4={27000*4}; /60 fps = {27000*4/60/60:.0f} min",
      "match" if "MAX_EP_STEPS = 27000" in ENVS and kw["episodic_life"] == "False" else "mismatch")
check("2.1 reward clipped to [-1, 1] for learning; scores unclipped", "clipped for learning; scores raw",
      "train_online writes np.clip(rew, -1, 1) to replay; reward_clip=False in env; ep_ret sums raw reward",
      "match" if "np.clip(rew, -1, 1)" in TRAIN and kw["reward_clip"] == "False" else "mismatch")
gamma = float(re.search(r"GAMMA = ([\d.]+)", LEARNER).group(1))
check("2.1 discount", "γ = 0.99", gamma, "match" if gamma == 0.99 else "mismatch")


def same(n, k, s):
    return math.ceil(n / s)


h1, h2, h3 = same(84, 8, 4), same(same(84, 8, 4), 4, 2), same(same(same(84, 8, 4), 4, 2), 3, 1)
convs = re.findall(r'Conv\((\d+), \((\d+), \d+\), \((\d+), \d+\)', NETS)
dense = re.search(r"nn.Dense\((\d+), kernel_init=INIT, name=\"Dense_0\"", NETS).group(1)
check("2.1/Fig 2 trunk: 3 conv + dense 512; diagram sizes 21, 11, 11, 7,744", "conv 32·8/4, 64·4/2, 64·3/1, dense 512",
      f"nets.py convs {convs}, dense {dense}, SAME padding -> {h1}, {h2}, {h3}, flatten {h3*h3*64}",
      "match" if convs == [("32", "8", "4"), ("64", "4", "2"), ("64", "3", "1")] and dense == "512"
      and (h1, h2, h3, h3 * h3 * 64) == (21, 11, 11, 7744) else "mismatch")
vmin, vmax, nat = re.search(r"VMIN, VMAX, NATOMS = (\S+), (\S+), (\d+)", LOSSES).groups()
atoms = np.linspace(float(vmin), float(vmax), int(nat))
edges = np.linspace(float(vmin), float(vmax), int(nat) + 1)
centres = (edges[:-1] + edges[1:]) / 2
check("2.1 two-hot/C51 support", "51 points −10, −9.6, …, +10", f"{len(atoms)} atoms {atoms[0]:g}, {atoms[1]:g} … "
      f"{atoms[-1]:g}", "match" if len(atoms) == 51 and abs(atoms[1] + 9.6) < 1e-9 else "mismatch")
check("2.1 HL-Gauss support 'as above' (and Fig 2: 'fixed points −10 … +10')", "51 probabilities on −10, −9.6, …, +10",
      f"51 bins with centres {centres[0]:.3f}, {centres[1]:.3f} … {centres[-1]:.3f} (edges −10 … +10; spec O1)",
      "mismatch")
sig = re.search(r"HL_SIGMA = ([\d.]+) \*", LOSSES).group(1)
check("2.1 HL-Gauss sigma", "σ = 0.75 bin widths", f"HL_SIGMA = {sig} * (VMAX-VMIN)/NATOMS",
      "match" if sig == "0.75" else "mismatch")
nq, kap = re.search(r"NQUANT = (\d+)", LOSSES).group(1), re.search(r"KAPPA = ([\d.]+)", LOSSES).group(1)
check("2.1 QR head and loss", "200 quantiles; Huber κ = 1; 200 target samples",
      f"NQUANT={nq}, KAPPA={kap}; targets r + disc*θ̄ (200 samples) in learner.td_loss",
      "match" if nq == "200" and float(kap) == 1 else "mismatch")
check("2.1 C51 loss", "CE to next-state distribution scaled by γ, shifted by r, projected",
      "c51_target = project(r + disc * ATOMS, p_next)", "match" if "project(r + disc * ATOMS, p_next)" in LOSSES
      else "mismatch")
check("2.1 PDC levels", "level 1 fitted to the base's target; higher levels to the level below",
      "learner: level 1 = twohot(y) (C51) or sample y (QR); level k from target level k−1",
      "match" if "level 1: sharp encoding of the base target" in LEARNER and "tlev[:, k - 1]" in LEARNER else "mismatch")
check("2.1 acting rule; rand draws among base + 4 levels per episode", "mean of acting head; draw at each episode start",
      "head_means; heads[i] = hrng.integers(0, H) at each done; spec §3 'U{base, L1..L4}'",
      "match" if "heads[i] = hrng[i].integers(0, H[i])" in TRAIN and "U{base, L1, L2, L3, L4}" in SPEC else "mismatch")
tb = {m[0]: float(m[1]) for m in re.findall(r"(TB1|TB2|QR1) = \(([\d.e-]+),", LEARNER)}
arm_lr = {"mse": "TB1", "twohot": "TB2", "hlgauss": "TB2", "c51": "TB2", "qr": "QR1"}
arm_ok = all(re.search(rf'Arm\("{a}", "[CQ]", B_\w+, 0, \*{t}\)', LEARNER) for a, t in arm_lr.items())
pdc_ok = '(B_MSE, TB1) if base == "mse" else (B_HL, TB2)' in LEARNER
check("2.1 learning rates", "6.25e-5 MSE bases; 2.5e-4 HL-Gauss, two-hot, C51; 5e-5 QR",
      f"TB1={tb['TB1']}, TB2={tb['TB2']}, QR1={tb['QR1']}; standalone mapping ok={arm_ok}; PDC by base ok={pdc_ok}",
      "match" if arm_ok and pdc_ok and tb == {"TB1": 6.25e-5, "TB2": 2.5e-4, "QR1": 5e-5} else "mismatch")


def eps_at(t, warmup=20000, decay=250000, final=0.01):        # re-implemented from train_online.py
    return final + np.clip((1.0 - final) * (decay + warmup - t) / decay, 0.0, 1.0 - final)


check("2.1 ε schedule", "1.0 for 20,000 steps, linear to 0.01 at 270,000",
      f"eps(0)={eps_at(0):.3f}, eps(20000)={eps_at(20000):.3f}, eps(145000)={eps_at(145000):.3f}, "
      f"eps(270000)={eps_at(270000):.3f}, eps(1e6)={eps_at(1e6):.3f}",
      "match" if "def eps_at(t, warmup=20000, decay=250000, final=0.01)" in TRAIN and
      abs(eps_at(20000) - 1) < 1e-12 and abs(eps_at(270000) - 0.01) < 1e-12 else "mismatch")
recipes = [os.path.join(WS, "exp", f) for f in os.listdir(os.path.join(WS, "exp")) if f.startswith("pdc-s2-")]
cap_override = [r for r in recipes if "--capacity" in open(r).read()]
check("2.1 replay 1,000,000; learning starts 20,000; update every 4 steps, batch 32; target every 8,000",
      "1M; 20k; every 4, batch 32; target 8,000",
      f"capacity default 1_000_000 (overrides in Step 2 recipes: {len(cap_override)}); warmup 20000; "
      "'t % 4 == 0' and sample_idx(32); 't % 8000 == 0' sync",
      "match" if "default=1_000_000" in TRAIN and "t % 4 == 0" in TRAIN and "sample_idx(32)" in TRAIN and
      "t % 8000 == 0" in TRAIN and not cap_override else "mismatch")
check("2.1 run length", "1.25M agent steps (5M frames), 1/40 of 200M", f"frames default 5e6, T = frames // 4 = "
      f"{int(5e6 // 4)}; 5/200 = 1/{200 / 5:.0f}", "match" if 'default=5e6' in TRAIN else "mismatch")

# manifest: Step 2 runs, steps, packing
MAN = list(csv.DictReader(open(os.path.join(REP, "manifest.csv"))))
S2 = [r for r in MAN if r["algo"] == "dqn" and r["stack"] == "4" and r["sticky"] == "0.25" and r["used"] == "yes"]
steps_ok = all(r["steps"] == "1250000" for r in S2)
proc_arms = defaultdict(set)
for r in S2:
    proc_arms[(r["jobid"], r["process"])].add((r["arm"], r["seed"]))
per_proc = Counter((len(v), len({s for _, s in v})) for v in proc_arms.values())
procs_by_job = defaultdict(set)
for r in MAN:
    if r["jobid"] in {j for j, _ in proc_arms} and r["process"]:
        procs_by_job[r["jobid"]].add(r["process"])
npj = Counter(len(v) for v in procs_by_job.values())
check("2.1 packing", "13 arms of one seed per process, two processes per GPU",
      f"{len(proc_arms)} Step 2 processes, (arms, seeds) per process {dict(per_proc)}; processes per 1-GPU job "
      f"{dict(npj)} (pdc-s2-asterix-c ran one; three jobs paired a Step 2 process with another study process)",
      "match" if per_proc == Counter({(13, 1): 12}) and steps_ok else "mismatch")
pair_ok = "arms with the same seed see the same environment stream" in ENVS.lower() or "(paired)" in ENVS
check("2.1 pairing by seed", "same environment random stream per seed", "envs.py: env seed = ENV_SEED0 + s in every "
      "pool; train_online shares exploration draws per seed", "match" if pair_ok else "mismatch")

# scoring
check("2.1 score = training return of episodes in the last 10 % (ε 0.01)", "last 10 %, ε = 0.01",
      "score_last10 = mean return of episodes ending after 0.9 T; ε = 0.01 from step 270,000",
      "match" if "e[:, 0] > 0.9 * T" in TRAIN else "mismatch")
check("2.1 evaluation read: 5 episodes, ε 0.001", "5 episodes, ε = 0.001",
      "run_eval: rng.random(n) < 0.001; 5 episodes (D11: 5 of 852 reads have 3-4)",
      "match" if "< 0.001" in TRAIN else "mismatch")

# HNS references
RANDOM = {g: float(v) for g, v in re.findall(r'"(\w+)": ([-\d.]+)', re.search(r"RANDOM = \{(.*?)\}", ANALYZE).group(1))}
HUMAN = {g: float(v) for g, v in re.findall(r'"(\w+)": ([-\d.]+)', re.search(r"HUMAN = \{(.*?)\}", ANALYZE).group(1))}
tr = [l for l in S21.splitlines() if l.startswith("| random |") or l.startswith("| human |")]
rep_rand = [float(x.replace(",", "")) for x in tr[0].split("|")[2:6]]
rep_hum = [float(x.replace(",", "")) for x in tr[1].split("|")[2:6]]
check("2.1 HNS table equals analyze.py", f"random {rep_rand}, human {rep_hum}",
      f"analyze.py random {[RANDOM[g] for g in GAMES]}, human {[HUMAN[g] for g in GAMES]}",
      "match" if rep_rand == [RANDOM[g] for g in GAMES] and rep_hum == [HUMAN[g] for g in GAMES] else "mismatch")
for i, g in enumerate(GAMES):
    r0, h0 = AGENT57[g]
    ok = abs(rep_rand[i] - r0) < 0.05 and abs(rep_hum[i] - h0) < 0.05
    check(f"2.1 HNS reference {g} vs Badia et al. 2020 (H.4)", f"random {rep_rand[i]}, human {rep_hum[i]}",
          f"random {r0}, human {h0}" + (f" (7127.7 is Alien's human score)" if g == "Asterix" else ""),
          "match" if ok else "mismatch")
check("2.1 'reference scores are those of Mnih et al. (2015)'", "Mnih et al. 2015 values",
      "not checkable here; Badia's human values for Breakout (30.5) and Seaquest (42,054.7) are not the Nature DQN "
      "table values as the auditor recalls them (31.8, 20,182)", "cannot verify")

# Step 2 scores from curves.json (independent of analyze.py)
score = {}
for r in S2:
    c = json.load(open(os.path.join(RES, r["path"])))
    for row in c["curves"]:
        if row["arm"] == r["arm"] and row["seed"] == int(r["seed"]):
            score[(r["game"], r["arm"], int(r["seed"]))] = row["score_last10"]
check("Step 2 scores re-read from curves.json", "156 runs", f"{len(score)} (game, arm, seed) scores",
      "match" if len(score) == 156 else "mismatch")
seeds = sorted({k[2] for k in score})


def hns(g, x, human=None):
    h = HUMAN[g] if human is None else human
    return (x - RANDOM[g]) / (h - RANDOM[g])


mean_hns = {g: {a: hns(g, np.mean([score[(g, a, s)] for s in seeds])) for a in ARMS} for g in GAMES}
best = {g: max(mean_hns[g].values()) for g in GAMES}
above = sum(v > 1 for v in mean_hns["Breakout"].values())
check("2.1 best mean HNS Qbert, Seaquest, Asterix", "0.11, 0.05, 0.22",
      ", ".join(f"{best[g]:.3f}" for g in GAMES[1:]),
      "match" if [round(best[g], 2) for g in GAMES[1:]] == [0.11, 0.05, 0.22] else "mismatch")
check("2.1 Breakout arms above human; best", "8 of 13; best 2.19", f"{above} of 13; best {best['Breakout']:.3f}",
      "match" if above == 8 and round(best["Breakout"], 2) == 2.19 else "mismatch")
best_ax_corr = max(hns("Asterix", np.mean([score[("Asterix", a, s)] for s in seeds]), AGENT57["Asterix"][1])
                   for a in ARMS)
print(f"   note: with Asterix human = 8503.3 the best Asterix mean HNS is {best_ax_corr:.3f} (report 0.22)")
lo_sq = min(np.mean([score[("Seaquest", a, s)] for s in seeds]) for a in ARMS)
hi_sq = max(np.mean([score[("Seaquest", a, s)] for s in seeds]) for a in ARMS)
hi_bo = max(np.mean([score[("Breakout", a, s)] for s in seeds]) for a in ARMS)
check("2.1 score scales", "Breakout tens of points; Seaquest hundreds to thousands",
      f"Breakout arm means up to {hi_bo:.1f}; Seaquest arm means {lo_sq:.0f}-{hi_sq:.0f}", "match")

# ------------------------------------------------------------------ 3. Figure 3 explanation
print("== 3. IQM, optimality gap, stratified bootstrap")
M = {a: np.array([[hns(g, score[(g, a, s)]) for g in GAMES] for s in seeds]) for a in ARMS}
agg = NUMS["dqn_aggregate"]
d_iqm = max(abs(stats.trim_mean(M[a], 0.25, axis=None) - agg[a]["iqm"]) for a in ARMS)
d_og = max(abs(np.mean(np.maximum(0, 1 - M[a])) - agg[a]["og"]) for a in ARMS)
check("Fig 3: IQM = mean of the middle 6 of 12 HNS; OG = mean of max(0, 1 − HNS)", "definitions",
      f"recomputed from curves.json; max |Δ| vs numbers.json IQM {d_iqm:.1e}, OG {d_og:.1e}; rliable "
      "aggregate_iqm = trim_mean(0.25), aggregate_optimality_gap = 1 − mean(min(x, 1))",
      "match" if d_iqm < 1e-9 and d_og < 1e-9 else "mismatch")
rs = np.random.RandomState(0)
d_ci = 0.0
for a in ARMS:
    bs = []
    for _ in range(2000):
        idx = rs.randint(0, len(seeds), size=M[a].shape)          # stratified: rows redrawn within each game
        X = np.take_along_axis(M[a], idx, axis=0)
        bs.append(stats.trim_mean(X, 0.25, axis=None))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    d_ci = max(d_ci, abs(lo - agg[a]["iqm_ci"][0]), abs(hi - agg[a]["iqm_ci"][1]))
check("Fig 3: stratified bootstrap, 2,000 resamples, middle 95 %", "redraw 3 seeds per game 2,000 times",
      f"analyze.py reps=2000, rliable StratifiedBootstrap resamples runs within each task, method 'percentile'; own "
      f"bootstrap (other RNG) reproduces the IQM intervals within {d_ci:.3f} HNS",
      "match" if "reps=2000" in ANALYZE and d_ci < 0.01 else "mismatch")
top3_breakout = sum(set(np.argsort(M[a].ravel())[-3:] % 4) == {0} for a in ARMS)
print(f"   note: for {top3_breakout} of 13 arms the 3 runs that the IQM drops at the top are the 3 Breakout runs")
HC = {g: (AGENT57[g][1] if g == "Asterix" else HUMAN[g]) for g in GAMES}
Mc = {a: np.array([[hns(g, score[(g, a, s)], HC[g]) for g in GAMES] for s in seeds]) for a in ARMS}
iq = {a: stats.trim_mean(M[a], 0.25, axis=None) for a in ARMS}
iqc = {a: stats.trim_mean(Mc[a], 0.25, axis=None) for a in ARMS}
rk, rkc = sorted(ARMS, key=lambda a: -iq[a]), sorted(ARMS, key=lambda a: -iqc[a])
print(f"   note: Asterix human 8503.3 instead of 7127.7: IQM range {min(iq.values()):.3f}-{max(iq.values()):.3f} -> "
      f"{min(iqc.values()):.3f}-{max(iqc.values()):.3f}; top 4 {rk[:4]} -> {rkc[:4]}; "
      f"arms whose rank changes: {sum(rk.index(a) != rkc.index(a) for a in ARMS)}")

# ------------------------------------------------------------------ 4. Figure 4
print("== 4. Figure 4")
FAC = {"base loss (hlg - mse)": [(f"pdc-mse-{l}-{a}", f"pdc-hlg-{l}-{a}") for l in ("c51", "qr") for a in ("base", "rand")],
       "level loss (qr - c51)": [(f"pdc-{b}-c51-{a}", f"pdc-{b}-qr-{a}") for b in ("mse", "hlg") for a in ("base", "rand")],
       "acting head (rand - base)": [(f"pdc-{b}-{l}-base", f"pdc-{b}-{l}-rand") for b in ("mse", "hlg") for l in ("c51", "qr")],
       "levels on MSE base (pdc-mse-*-base - mse)": [("mse", "pdc-mse-c51-base"), ("mse", "pdc-mse-qr-base")],
       "levels on HL base (pdc-hlg-*-base - hlgauss)": [("hlgauss", "pdc-hlg-c51-base"), ("hlgauss", "pdc-hlg-qr-base")]}
pairs = {}
worst = 0.0
cnt_ok = True
for nm, pl in FAC.items():
    for g in GAMES:
        d = [(hns(g, score[(g, hi, s)]) - hns(g, score[(g, lo, s)]), lo, hi) for lo, hi in pl for s in seeds]
        pairs[(nm, g)] = d
        f = NUMS["dqn_factors"][f"{nm} | {g}"]
        v = [x for x, _, _ in d]
        worst = max(worst, abs(np.mean(v) - f["mean"]))
        cnt_ok &= len(v) == f["n_pairs"] and sum(x > 0 for x in v) == f["n_pos"]
        ci_inside = f["ci"][0] <= np.mean(v) <= f["ci"][1]
        cnt_ok &= ci_inside
n_ok = all(len(pairs[(nm, g)]) == (12 if i < 3 else 6) for i, nm in enumerate(FAC) for g in GAMES)
check("Fig 4 pair counts", "12 per game for base loss (and level loss, head); 6 for the last two rows",
      {nm.split(" (")[0]: len(pairs[(nm, 'Breakout')]) for nm in FAC}, "match" if n_ok else "mismatch")
check("Fig 4 plotted means, counts and intervals vs numbers.json dqn_factors", "per-row labels and means",
      f"recomputed means max |Δ| {worst:.1e}; n_pairs and n_pos equal, mean inside its interval: {cnt_ok}",
      "match" if worst < 1e-9 and cnt_ok else "mismatch")
col_ok = re.search(r'"pair on an MSE base \(rows 2-3\)": COL\["mse"\], "pair on an HL-Gauss base \(rows 2-3\)": "#eb6834"',
                   ANALYZE) and '"mse": "#2a78d6"' in ANALYZE
check("Fig 4 colour meaning", "colour shows the pooled choice; MSE base blue, HL-Gauss base orange",
      "rows 2-3 coloured by base (#2a78d6 blue, #eb6834 orange); rows 1, 4, 5 by level loss (green C51, purple QR); "
      "rows 1-3 pool two choices but colour shows one", "match" if col_ok else "mismatch")
ex = {}
for g in ("Breakout", "Seaquest"):
    d = pairs[("level loss (qr - c51)", g)]
    ex[g] = (sum(x > 0 for x, lo, hi in d if "-mse-" in hi), sum(x < 0 for x, lo, hi in d if "-hlg-" in hi))
check("Fig 4 example: QR beats C51 on MSE base, loses on HL-Gauss base (Breakout, Seaquest)",
      "QR > C51 on MSE base; QR < C51 on HL-Gauss base", f"(MSE-base pairs > 0, HL-base pairs < 0) of 6 each: {ex}",
      "match" if all(v == (6, 6) for v in ex.values()) else "mismatch")
bl = {g: np.mean([x for x, _, _ in pairs[("base loss (hlg - mse)", g)]]) for g in GAMES}
rat = {g: bl["Breakout"] / bl[g] for g in GAMES[1:]}
check("Fig 4 'Breakout base-loss mean is 24 to 40 times the other games'", "24 to 40",
      ", ".join(f"{g} {rat[g]:.1f}" for g in rat), "match" if round(min(rat.values())) == 24 and
      round(max(rat.values())) == 40 else "mismatch")
ax_corr = (HUMAN["Asterix"] - RANDOM["Asterix"]) / (AGENT57["Asterix"][1] - RANDOM["Asterix"])
print(f"   note: with Asterix human = 8503.3 the Asterix ratio becomes {rat['Asterix'] / ax_corr:.1f}")
rule_bullet = "at least 3 of 3 seeds, 5 of 6 or 10 of 12 pairs in one\n  direction"
check("Fig 4 rule statement vs the report's rule bullet", "10 of 12 (or 5 of 6) pairs on one side of zero",
      "rule bullet: 3 of 3 seeds, 5 of 6 or 10 of 12 pairs in one direction",
      "match" if rule_bullet in REPORT and "at least 10 of 12 (or 5 of 6) pairs fall on one side" in REPORT else "mismatch")

# ------------------------------------------------------------------ 5. Figure 6 caption
print("== 5. Figure 6")
check("Fig 6 caption: SDE-N1, ODE, best-of-8, greedy", "one noisy sample; no noise; critic picks best of 8; critic greedy",
      "learner._act_impl: sde = sample_chain(sigma); ode = sigma 0; bo8 = a8[argmax q_h(a8)] over 8 SDE samples; "
      "greedy = argmax q_h; spec §5 reads SDE-N1, ODE (σ = 0), BO8 (argmax_h over 8 SDE samples), greedy-Q",
      "match" if 'a8[jnp.argmax(q[a8])]' in LEARNER and "ODE (σ = 0)" in SPEC else "mismatch")
check("Fig 6 markers and layout", "filled circle SDE-N1, square ODE, triangle BO8, cross greedy; two games per row",
      "analyze.fig_reads markers o, s, ^, x; only SDE filled; subplots(nr, 2)",
      "match" if 'zip(modes, ("o", "s", "^", "x"))' in ANALYZE and "plt.subplots(nr, 2" in ANALYZE else "mismatch")
pg = NUMS["passenger_per_game"]
spot = {k: round(pg[k]["reads"]["sde"]["mean"], 1) for k in ("Breakout/pdc-hlg-c51-base", "Qbert/hlgauss",
                                                              "Asterix/pdc-mse-c51-base")}
print(f"   spot values for Figure 6 (SDE-N1 means, compare with the image): {spot}")

# ------------------------------------------------------------------ 6. section 5.1
print("== 6. section 5.1")
OLD = git("show", "HEAD:reports/2026-11-17-pdc-atari/pomdp-analysis.md")
cdate = git("show", "-s", "--format=%ci", "8d0355b").strip()
added = git("show", "--name-status", "--format=", "8d0355b")
same_as_commit = git("diff", "8d0355b", "HEAD", "--", "reports/2026-11-17-pdc-atari/pomdp-analysis.md") == ""
s2_starts = sorted(r["start"] for r in MAN if r["algo"] == "dqn" and r["game"] in GAMES and r["start"])
check("5.1 'committed 2026-11-17 00:32, 8d0355b'", "00:32, 8d0355b",
      f"commit time {cdate}; adds {added.split()}; HEAD file identical to 8d0355b: {same_as_commit}",
      "match" if cdate.startswith("2026-11-17 00:32") and "pomdp-analysis.md" in added and same_as_commit else "mismatch")
check("5.1 'written before any Step 2 result on the four games'", "before any Step 2 result",
      f"first Step 2 job (11182546) started {s2_starts[0]} (9 min before the commit); log 00:22 'No results yet'; "
      "first Step 2 numbers in the log at 01:22. Supported for results, not for 'before any Step 2 job ran'. "
      "The old file's own header says 00:40, after its commit time.",
      "match" if s2_starts[0] < "2026-11-17T00:32:26" else "mismatch")
claims = [  # (old claim, evidence string expected in 5.1 or 2.1, verdict, note)
    ("velocity over the last 12 emulator frames; Breakout", "last 12 emulator frames", "match", ""),
    ("stack 1 hides the ball's direction", "giving the agent one frame instead of four", "match", "now in 2.1"),
    ("sticky 0.25 per emulator frame; executed action unobserved; only its effect appears", "only its effect", "match", ""),
    ("return varies with an unobserved coin flip at every step", "Sticky actions add real randomness", "match",
     "reworded in 2.1"),
    ("flicker removed by max over two frames", "Flicker matters little", "match", ""),
    ("hidden timers and RNG for spawns in Seaquest, Asterix", "Seaquest, Asterix", "match", ""),
    ("Breakout ball speed-up shown only through motion", "speed-up", "mismatch", "dropped"),
    ("RAM probes (F2) measure linear RAM encoding", "RAM probe failed", "match", "updated with the outcome"),
    ("27,000-step limit unobserved; bootstrap kept at truncation", "not treated as a terminal", "match", ""),
    ("limit binds only for agents that stall (never launching the ball)", "agents that stall", "match",
     "example dropped"),
    ("clipping: Breakout 1/4/7 and Seaquest/Asterix event rewards all become +1", "1-, 4- and 7-point", "match",
     "Seaquest/Asterix example dropped"),
    ("critic can rank actions differently from the score", "the critic values clipped reward", "match",
     "consequence shortened"),
    ("Breakout: velocity and sticky actions strongly", "Breakout (ball direction and speed)", "match",
     "'strongly' for sticky actions lost; table says 'all'"),
    ("Qbert: sticky and clipping; discrete hops, single frame carries more state", "discrete hops", "match", ""),
    ("source: vault note 13 §7 / §7.1 case 2 (fixed insufficient input)", "note 13", "mismatch",
     "attribution dropped; the conclusion is kept without its source"),
    ("every critic fits the same targets as functions of the same input", "not what information is available",
     "match", "reworded"),
    ("distributional critic represents spread; mean-acting agent reads one number", "reads one\nnumber", "match", ""),
    ("P-a incl. F2 targets: executed action, future life loss", "P-a. No critic makes a variable outside the window",
     "mismatch", "named F2 targets dropped; the reason given (RAM probe failed) omits that the executed-action probe "
     "ran but was set aside as biased (FINDINGS line 81) and that the life-loss probe is reported in 5.2"),
    ("P-b stack 1: equal loss; no critic's advantage over mse grows (R7)", "no critic gains on `mse` (R7)", "match", ""),
    ("P-c: paper Fig. 15: HL-Gauss ≈ MSE without sticky, both beat C51", "lead over MSE disappears (paper Fig. 15)",
     "match", "'both beat C51' and the reasoning (less randomness to fit) dropped"),
]
TXT51 = S51 + S21
for old, ev, v, note in claims:
    present = ev in TXT51
    vv = v if (present or v == "mismatch") else "mismatch"
    check(f"5.1 merge: {old}", "present" if present else "absent", note or "kept", vv)
s6 = REPORT[REPORT.index("## 6."):REPORT.index("## 7.")]
r7 = next(l for l in s6.splitlines() if "| R7 |" in l and "1-frame" in l)
f15 = next(l for l in s6.splitlines() if "sticky actions | paper Fig. 15" in l)
check("5.1 P-b outcome vs §6", "disagrees on both games tested",
      "§6 R7 row: Breakout 'disagrees', Asterix 'disagrees'", "match" if r7.count("disagrees") == 2 else "mismatch")
check("5.1 P-c outcome vs §6", "Breakout disagrees; Asterix agrees on training return only",
      "§6 Fig. 15 row: Breakout 'disagrees: lead grows (3/3)', Asterix 'agrees on training return (MSE ahead 3/3); "
      "evaluation 1/3'; §5.2 table: Asterix −175.9 (0/3), a reversal, not a disappearance",
      "match" if "disagrees" in f15 and "agrees on training return" in f15 else "mismatch")
check("5.1 P-a outcome", "not tested directly; RAM probe failed", "FINDINGS: RAM probe unusable (negative held-out R²) "
      "on Breakout and Qbert; life-loss-5-ahead probe was run (§5.2 table)", "match")

# ------------------------------------------------------------------ 7. figure numbering
print("== 7. figure numbering")
imgs = re.findall(r"!\[\]\(figures/([^)]+)\)\n\*Figure (\d+)\.", REPORT)
expect = ["fig_tasks.png", "fig_network.png", "fig1_aggregate_dqn.png", "fig3_factors_dqn.png", "fig8_curves_dqn.png",
          "fig_s3_reads.png", "fig_probes_Breakout-dqn-k4-st0.25.png", "fig_f4_bias.png", "fig_manip_Breakout.png",
          "fig_manip_Asterix.png"]
seq_ok = [f for f, _ in imgs] == expect and [int(n) for _, n in imgs] == list(range(1, 11))
check("Figure captions numbered 1-10 in order, each under its image", "Figures 1-10",
      [f"{n}:{f}" for f, n in imgs], "match" if seq_ok else "mismatch")
num2file = {int(n): f for f, n in imgs}
refs = []
for m in re.finditer(r"Figures? (\d+)(?:[–-](\d+))?", REPORT):
    ctx = REPORT[max(0, m.start() - 60):m.end() + 40].replace("\n", " ")
    refs.append((m.group(0), ctx))
bad = []
for r, c in refs:
    if "How to read Figure 3" in c and r == "Figure 3":
        ok = num2file[3] == "fig1_aggregate_dqn.png"
    elif "How to read Figure 4" in c and r == "Figure 4":
        ok = num2file[4] == "fig3_factors_dqn.png"
    elif "same layout as Figure 9" in c and r == "Figure 9":
        ok = num2file[9] == "fig_manip_Breakout.png"
    else:
        ok = True
    if not ok:
        bad.append(r)
hdr = REPORT.split("## 1. Answer")[0]
hdr_ok = "Figures 1–2 new, Figures 4 and 6 redrawn" in hdr and num2file[1] == "fig_tasks.png" and \
    num2file[2] == "fig_network.png" and num2file[4] == "fig3_factors_dqn.png" and num2file[6] == "fig_s3_reads.png"
check("Text references in report.md (How to read Figure 3/4; same layout as Figure 9; header)", "point to the "
      "right figure", f"{len(refs)} references; wrong: {bad}; header names ok: {hdr_ok}",
      "match" if not bad and hdr_ok else "mismatch")
d13 = re.search(r"shown beside it in Figures (\d+)[–-](\d+)", DEV)
check("deviations.md D13 'Figures 9–10'", "Figures 9–10", f"{num2file[int(d13.group(1))]}, {num2file[int(d13.group(2))]}",
      "match" if (num2file[int(d13.group(1))], num2file[int(d13.group(2))]) ==
      ("fig_manip_Breakout.png", "fig_manip_Asterix.png") else "mismatch")
other_refs = re.findall(r"Figures? \d+", DEV)
print(f"   all 'Figure N' strings in deviations.md: {other_refs}")

# ------------------------------------------------------------------ 8. header
print("== 8. header")
nfig = REPORT.count("![](")
check("Header: 10 figures", "10 figures", nfig, "match" if nfig == 10 and "now 10 figures" in hdr else "mismatch")


def words(lines):
    return sum(len([t for t in l.split() if re.search(r"[0-9A-Za-zÀ-ÿα-ωΑ-Ω]", t)]) for l in lines)


L = REPORT.splitlines()
non_table = [l for l in L if not l.lstrip().startswith("|")]
w_all = words(non_table)
w_noimg = words([l for l in non_table if not l.startswith("![](") and not l.startswith("#")])
check("Header: about 3,100 words outside tables", "about 3,100",
      f"{w_all} words in non-table lines (incl. headings and captions); {w_noimg} without headings",
      "match" if abs(w_all - 3100) <= 150 or abs(w_noimg - 3100) <= 150 else "mismatch")
num_same = subprocess.run(["git", "-C", ROOT, "diff", "--quiet", "HEAD", "--",
                           "reports/2026-11-17-pdc-atari/figures/numbers.json"]).returncode == 0
diff = git("diff", "-U0", "HEAD", "--", "reports/2026-11-17-pdc-atari/report.md")
removed = [l[1:] for l in diff.splitlines() if l.startswith("-") and not l.startswith("---")]
non_caption = [l for l in removed if not (l.startswith("*Figure") or l.startswith("action — mean") or
                                          l.startswith("Status:") or l.startswith("Reduced-scale") or
                                          l.startswith("`audit.md`"))]
check("Header: 'no result changed'", "no result changed",
      f"numbers.json unchanged: {num_same}; {len(removed)} removed report lines, all header or captions: "
      f"{not non_caption}; deviations.md: one figure reference; tables unchanged",
      "match" if num_same and not non_caption else "mismatch")
print(f"   note: fig3_factors_passenger.png was also redrawn (not used by report.md)")

# ------------------------------------------------------------------ manual figure readings (images viewed)
print("== 2. figures viewed")
check("Figure 1 image vs caption", "4 games at step 100; colour screen, then 4 gray frames oldest first",
      "image shows that layout; frames labelled t−12 … t (newest); screens agree with their newest gray frame",
      "match")
check("Figure 1 caption '(the frames the network actually received)'", "frames the network received",
      "frames from the training environment code under a random policy; no trained network saw them", "mismatch")
check("Figure 2 image vs caption and nets.py", "shared trunk to 512 features; one head per arm",
      "conv sizes, 7,744 → 512, |A|, |A|×51, |A|×200, 4 level heads match nets.py; 'fixed points −10 … +10' is not "
      "exact for HL-Gauss (separate row)", "match")
check("Figure 4 image vs caption", "dot per pair, open circle mean, grey bar interval, label pairs > 0",
      "image shows that; per-game x scale; legend explains colours", "match")
check("Figure 6 image vs caption", "two games per row; four marker types", "image shows that", "match")
check("Figure 3 image vs new caption", "IQM left, optimality gap right", "image shows that (figure not redrawn)",
      "match")

# ------------------------------------------------------------------ counts
c = Counter(v for *_, v in ROWS)
print(f"\nVERDICTS: {len(ROWS)} items: {c['match']} match, {c['mismatch']} mismatch, {c['cannot verify']} cannot verify")
for item, says, truth, v in ROWS:
    if v == "mismatch":
        print(f"MISMATCH: {item}: {says} -> {truth}")

if "--md" in __import__("sys").argv:                # markdown item table for the audit write-up
    def cell(x):
        return str(x).replace("|", "/").replace("\n", " ")
    print("\n| # | item | report says | ground truth | verdict |\n|---|---|---|---|---|")
    for i, (item, says, truth, v) in enumerate(ROWS, 1):
        print(f"| {i} | {cell(item)} | {cell(says)} | {cell(truth)} | {v} |")
