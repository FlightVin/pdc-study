#!/usr/bin/env python3
"""Generate the study-3 run recipes (project.md §4; DECISIONS D6–D8) and the run manifest skeleton.

Writes slurm-agentic-engineering/exp/<expid>.sh (what `ae submit` reads) and a copy in this folder, plus
../runs.csv (one row per run: run, expid, group, network, critic, game, seed, pool, attempt).

Usage (from the project root): python3 reports/2026-11-26-debugging-multi-and-single-task-atari/research-artifacts/exp/make_dms.py
"""
import csv
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
EXP = os.path.join(ROOT, "slurm-agentic-engineering", "exp")

GAMES = ("Breakout", "Qbert", "Seaquest", "Asterix")
SEEDS = (1, 2)
ANCHOR = {"hl": "hl", "c51": "c51", "pdc": "pdc_hl_c51"}
NET = {"a": "impala", "b": "nature"}
EXCLUDE = ("babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32,"
           "babel-m5-32,babel-o9-28")
GPU_TYPES = "L40S|6000Ada|A100_80GB|L40|A6000|H100"
ATTEMPT = 1
# Amendment A4 (2026-11-26 17:22): Group A (incl. PDC) 250k steps; Group B (incl. PDC) 10M steps.
STEPS = {"a": 250_000, "b": 10_000_000}
N_EVAL = {"a": 10, "b": 70}


def run_name(g, crit, game, seed):
    return f"dms-{g}-{crit}-{game.lower()}-s{seed}"


def run_args(g, crit, game, seed):
    a = (f"--games {game} --net {NET[g]} --anchor {ANCHOR[crit]} --seed {seed} --lr 1e-4 --steps {STEPS[g]} "
         f"--eval-schedule dms --ckpt-replay --diag-module pdc_mta.diag3 --attempt {ATTEMPT} "
         f"--group dms --setting dms-{g}-{crit} --wandb online")
    if g == "b":
        a += " --conv-impl lax"
    return a


def recipe(expid, runs, part, time, cpus, mem, hyp):
    pairs = " \\\\\n        ".join(f"{n} \\\"{a}\\\"" for n, a in runs)
    return f"""#!/usr/bin/env bash
#EXP gpus=1 cpus={cpus} time={time} part={part} constraint={GPU_TYPES} mem={mem} exclude={EXCLUDE}
# HYPOTHESIS: {hyp}
# Study 3 (reports/2026-11-26-debugging-multi-and-single-task-atari): {len(runs)} independent learner(s), one process
# each (scripts/study3/run_group.sh); targets and evaluation points per amendment A4; 2 sticky conditions x 10
# episodes per point (A2).
phase train "test -f \\$AE_RESULTS/ALLDONE" "
    source scripts/study3/env.sh
    export DMS_DIAG_NPZ_ROOT=\\$S3/diag3
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    bash scripts/study3/run_group.sh \\\\
        {pairs} || rc=\\$?
    echo \\"run_group exit \\$rc\\"
    if [ \\$rc -eq 143 ]; then scontrol requeue \\$SLURM_JOB_ID || true; sleep 900; fi
    [ \\$rc -eq 0 ] && touch \\$AE_RESULTS/ALLDONE
    exit \\$rc
"
"""


def main():
    os.makedirs(EXP, exist_ok=True)
    jobs, rows = [], []
    # D10 (2026-11-26 18:4x): one learner per GPU for every family (4 Nature processes on one GPU ran at 36-45 steps/s
    # each, no aggregate gain over 191 steps/s for one). Listed in submission order (preempt priority: PDC first).
    def single(g, crit, game, s, part, time, hyp):
        n = run_name(g, crit, game, s)
        jobs.append((n, [(n, run_args(g, crit, game, s))], part, time, 8, "64G", hyp))
    for game in GAMES:                                   # A main seed 1: general (canaries first)
        for c in ("hl", "c51"):
            single("a", c, game, 1, "general", "48:00:00", f"Group A (IMPALA) main run: {c} on {game}, seed 1.")
    for game in GAMES:                                   # A PDC: preempt, first priority
        for s in SEEDS:
            single("a", "pdc", game, s, "preempt", "120:00:00",
                   f"PDC (HL-Gauss base + 8 C51 levels), Group A network, {game}, seed {s}.")
    for game in GAMES:                                   # B PDC: preempt, second priority
        for s in SEEDS:
            single("b", "pdc", game, s, "preempt", "120:00:00",
                   f"PDC (HL-Gauss base + 8 C51 levels), Group B network, {game}, seed {s}; 10M steps (A4).")
    for game in GAMES:                                   # A main seed 2: spare preempt (A3)
        for c in ("hl", "c51"):
            single("a", c, game, 2, "preempt", "120:00:00", f"Group A (IMPALA) main run: {c} on {game}, seed 2.")
    for game in GAMES:                                   # B main seed 1: general after A seed 1; seed 2: preempt (A3)
        for c in ("hl", "c51"):
            single("b", c, game, 1, "general", "48:00:00", f"Group B (Nature-DQN) main run: {c} on {game}, seed 1; 10M (A4).")
    for game in GAMES:
        for c in ("hl", "c51"):
            single("b", c, game, 2, "preempt", "120:00:00", f"Group B (Nature-DQN) main run: {c} on {game}, seed 2; 10M (A4).")
    for expid, runs, part, time, cpus, mem, hyp in jobs:
        text = recipe(expid, runs, part, time, cpus, mem, hyp)
        for d in (EXP, HERE):
            with open(os.path.join(d, f"{expid}.sh"), "w") as f:
                f.write(text)
        for n, _ in runs:
            _, g, crit, game, seed = n.split("-")
            rows.append(dict(run=n, expid=expid, group=g.upper(), network=NET[g], critic=ANCHOR[crit],
                             game=game, seed=seed[1:], pool=part, attempt=ATTEMPT, target_steps=STEPS[g],
                             eval_points=N_EVAL[g], eval_conditions=2, episodes_per_condition=10))
    with open(os.path.join(HERE, "..", "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(jobs)} jobs, {len(rows)} runs")


if __name__ == "__main__":
    main()
