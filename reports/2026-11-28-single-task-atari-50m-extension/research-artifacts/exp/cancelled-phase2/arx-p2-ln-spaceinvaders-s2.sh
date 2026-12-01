#!/usr/bin/env bash
#EXP gpus=1 cpus=8 time=7-00:00:00 part=preempt mem=80G constraint=VRAM_48GB|VRAM_80GB|VRAM_96GB|VRAM_141GB exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32,babel-m5-32,babel-o9-28
# HYPOTHESIS: production runs ars-c51-ln-spaceinvaders-s2, ars-hlgauss-ln-spaceinvaders-s2, ars-pdc-ln-spaceinvaders-s2 (study "arx": ARS 50M extension + scope amendment; project.md §0). 50M total
# agent steps each, dynamically rescaled raw rewards, evaluated with sticky 0.25 and 0. 3 independent learner
# processes and their evaluation workers share one GPU (decisions D-X9, D-X14, D-X18). Continuations restore their verified
# checkpoint through the explicit 10M->50M migration (CONTINUATION.json).
phase train "test -f /data/user_data/\$USER/pdc-study/arx/runs/ars-c51-ln-spaceinvaders-s2/EVAL_DONE -a -f /data/user_data/\$USER/pdc-study/arx/runs/ars-hlgauss-ln-spaceinvaders-s2/EVAL_DONE -a -f /data/user_data/\$USER/pdc-study/arx/runs/ars-pdc-ln-spaceinvaders-s2/EVAL_DONE" "
    source scripts/ars/env.sh
    export ARS_TRAIN_MEM_FRACTION=0.25
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python scripts/ars/run_pack.py --run-root \$ARX/runs --label arx-p2-ln-spaceinvaders-s2 --runs SpaceInvaders:c51:layernorm:2,SpaceInvaders:hlgauss:layernorm:2,SpaceInvaders:pdc:layernorm:2 \
        --impl fused --git-commit \$ARS_GIT_COMMIT || rc=\$?
    echo \"run_pack exit \$rc\"
    if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID || true; sleep 900; fi
    exit \$rc
"
