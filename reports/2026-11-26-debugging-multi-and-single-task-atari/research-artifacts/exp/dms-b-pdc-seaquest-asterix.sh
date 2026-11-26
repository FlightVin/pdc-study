#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=120:00:00 part=preempt constraint=L40S|6000Ada|A100_80GB|L40|A6000|H100 mem=96G exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32,babel-m5-32,babel-o9-28
# HYPOTHESIS: PDC, Group B network, Seaquest and Asterix, seeds 1-2.
# Study 3 (reports/2026-11-26-debugging-multi-and-single-task-atari): 4 independent learner(s), one process
# each (scripts/study3/run_group.sh); targets and evaluation points per amendment A4; 2 sticky conditions x 10
# episodes per point (A2).
phase train "test -f \$AE_RESULTS/ALLDONE" "
    source scripts/study3/env.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    bash scripts/study3/run_group.sh \\
        dms-b-pdc-seaquest-s1 \"--games Seaquest --net nature --anchor pdc_hl_c51 --seed 1 --lr 1e-4 --steps 10000000 --eval-schedule dms --ckpt-replay --diag-module pdc_mta.diag3 --attempt 1 --group dms --setting dms-b-pdc --wandb online --conv-impl lax\" \\
        dms-b-pdc-seaquest-s2 \"--games Seaquest --net nature --anchor pdc_hl_c51 --seed 2 --lr 1e-4 --steps 10000000 --eval-schedule dms --ckpt-replay --diag-module pdc_mta.diag3 --attempt 1 --group dms --setting dms-b-pdc --wandb online --conv-impl lax\" \\
        dms-b-pdc-asterix-s1 \"--games Asterix --net nature --anchor pdc_hl_c51 --seed 1 --lr 1e-4 --steps 10000000 --eval-schedule dms --ckpt-replay --diag-module pdc_mta.diag3 --attempt 1 --group dms --setting dms-b-pdc --wandb online --conv-impl lax\" \\
        dms-b-pdc-asterix-s2 \"--games Asterix --net nature --anchor pdc_hl_c51 --seed 2 --lr 1e-4 --steps 10000000 --eval-schedule dms --ckpt-replay --diag-module pdc_mta.diag3 --attempt 1 --group dms --setting dms-b-pdc --wandb online --conv-impl lax\" || rc=\$?
    echo \"run_group exit \$rc\"
    if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID || true; sleep 900; fi
    [ \$rc -eq 0 ] && touch \$AE_RESULTS/ALLDONE
    exit \$rc
"
