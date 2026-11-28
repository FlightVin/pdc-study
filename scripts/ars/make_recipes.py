"""Write the production job recipes (one job per game/seed, both methods packed on one GPU; decision D10).

Usage: python3 scripts/ars/make_recipes.py <exp_dir> [<copy_dir>]
"""
import os
import sys

GAMES = ("Breakout", "Qbert", "Seaquest", "Asterix")
TEMPLATE = """#!/usr/bin/env bash
#EXP gpus=1 cpus=8 time=48:00:00 part=general gtype=L40S mem=96G exclude={exclude}
# HYPOTHESIS: production runs ars-c51-{g}-s{s} and ars-hlgauss-{g}-s{s} (study "ars", project.md): 10M agent steps
# each, dynamically rescaled raw rewards, evaluated with sticky 0.25 and 0. Two independent learner processes and their
# evaluation workers share one GPU (packing measured in optimization_log.md).
phase train "test -f /data/user_data/\\$USER/pdc-study/ars/runs/ars-c51-{g}-s{s}/EVAL_DONE -a -f /data/user_data/\\$USER/pdc-study/ars/runs/ars-hlgauss-{g}-s{s}/EVAL_DONE" "
    source scripts/ars/env.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python scripts/ars/run_pack.py --run-root \\$ARS/runs --label ars-pack-{g}-s{s} --runs {G}:c51:{s},{G}:hlgauss:{s} \\
        --impl {impl} --git-commit \\$ARS_GIT_COMMIT || rc=\\$?
    echo \\"run_pack exit \\$rc\\"
    if [ \\$rc -eq 143 ]; then scontrol requeue \\$SLURM_JOB_ID || true; sleep 900; fi
    exit \\$rc
"
"""


def main():
    out = sys.argv[1]
    copies = sys.argv[2:]
    impl = os.environ.get("ARS_IMPL", "fused")
    exclude = os.environ.get("ARS_EXCLUDE", "babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,"
                                            "babel-n9-28,babel-x5-32,babel-m5-32,babel-o9-28")
    for G in GAMES:
        for s in (1, 2):
            g = G.lower()
            txt = TEMPLATE.format(g=g, G=G, s=s, impl=impl, exclude=exclude)
            for d in [out] + copies:
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"ars-pack-{g}-s{s}.sh"), "w") as fh:
                    fh.write(txt)
    print("wrote 8 recipes")


if __name__ == "__main__":
    main()
