#!/usr/bin/env bash
#EXP gpus=1 cpus=12 time=48:00:00 part=general gtype=L40S mem=96G exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32,babel-m5-32,babel-o9-28
# HYPOTHESIS: production runs ars-c51-spaceinvaders-s1, ars-hlgauss-spaceinvaders-s1, ars-pdc-spaceinvaders-s1 (study "arx": ARS 50M extension + scope amendment; project.md §0). 50M total
# agent steps each, dynamically rescaled raw rewards, evaluated with sticky 0.25 and 0. 3 independent learner
# processes and their evaluation workers share one GPU (decisions D-X9, D-X14, D-X18). Continuations restore their verified
# checkpoint through the explicit 10M->50M migration (CONTINUATION.json).
phase train "test -f /data/user_data/\$USER/pdc-study/arx/runs/ars-c51-spaceinvaders-s1/EVAL_DONE -a -f /data/user_data/\$USER/pdc-study/arx/runs/ars-hlgauss-spaceinvaders-s1/EVAL_DONE -a -f /data/user_data/\$USER/pdc-study/arx/runs/ars-pdc-spaceinvaders-s1/EVAL_DONE" "
    source scripts/ars/env.sh
    export ARS_TRAIN_MEM_FRACTION=0.25
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python scripts/ars/run_pack.py --run-root \$ARX/runs --label arx-p2-plain-spaceinvaders-s1 --runs SpaceInvaders:c51:plain:1,SpaceInvaders:hlgauss:plain:1,SpaceInvaders:pdc:plain:1 \
        --impl fused --git-commit \$ARS_GIT_COMMIT || rc=\$?
    echo \"run_pack exit \$rc\"
    if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID || true; sleep 900; fi
    exit \$rc
"
