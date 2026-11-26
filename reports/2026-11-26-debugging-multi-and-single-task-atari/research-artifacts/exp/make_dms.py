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
    # Group B main: one general job per game, 4 learners (hl s1, s2, c51 s1, s2) as separate processes.
    for game in GAMES:
        runs = [(run_name("b", c, game, s), run_args("b", c, game, s)) for c in ("hl", "c51") for s in SEEDS]
        jobs.append((f"dms-b-main-{game.lower()}", runs, "preempt", "120:00:00", 16, "96G",
                     f"Group B (Nature-DQN) main runs on {game}: HL-Gauss and C51, seeds 1-2."))
    # Group A main: one learner per GPU; seed 1 on general, seed 2 on preempt (owner A3).
    for game in GAMES:
        for c in ("hl", "c51"):
            for s in SEEDS:
                n = run_name("a", c, game, s)
                part, time = ("general", "48:00:00") if s == 1 else ("preempt", "96:00:00")
                jobs.append((n, [(n, run_args("a", c, game, s))], part, time, 8, "64G",
                             f"Group A (IMPALA) main run: {c} on {game}, seed {s}."))
    # PDC Group A: one learner per GPU on preempt (first priority).
    for game in GAMES:
        for s in SEEDS:
            n = run_name("a", "pdc", game, s)
            jobs.append((n, [(n, run_args("a", "pdc", game, s))], "preempt", "120:00:00", 8, "64G",
                         f"PDC (HL-Gauss base + 8 C51 levels), Group A network, {game}, seed {s}."))
    # PDC Group B: two preempt jobs, 4 learners each (2 games x 2 seeds).
    for pair in (("Breakout", "Qbert"), ("Seaquest", "Asterix")):
        runs = [(run_name("b", "pdc", g, s), run_args("b", "pdc", g, s)) for g in pair for s in SEEDS]
        jobs.append((f"dms-b-pdc-{pair[0].lower()}-{pair[1].lower()}", runs, "preempt", "120:00:00", 16, "96G",
                     f"PDC, Group B network, {pair[0]} and {pair[1]}, seeds 1-2."))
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
