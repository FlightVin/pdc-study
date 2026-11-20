#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=01:45:00 part=general gtype=L40S mem=96G exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32
# HYPOTHESIS: canary of the multi-task run family for anchor c51_precond (project.md §6.3 step 3): runs end to end; measures
# joint steps/s in the learning phase, GPU and host memory, compressed replay checkpoint size, eval + horizon-check
# cost; W&B online logging works. 6,000 joint steps (learning from 1,600), lr 1e-4, seed 0. Not a result.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase canary "test -f $AE_RESULTS/DONE" "
    source scripts/env_study2.sh
    mkdir -p \$S2/pmt/ckpt/$AE_EXPID
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python -m pdc_mta.train --anchor c51_precond --seed 0 --lr 1e-4 --steps 6000 --eval-every 3000 --eval-games 2 \\
        --eval-max-steps 3000 --probe-windows 200 --ckpt \$S2/pmt/ckpt/$AE_EXPID --ckpt-replay --ckpt-every 2000 \\
        --group pmt-canary --expid $AE_EXPID --out $AE_RESULTS --wandb online || rc=\$?
    du -sh \$S2/pmt/ckpt/$AE_EXPID 2>&1 | sed s/\$USER/USER/g > $AE_RESULTS/ckpt_size.txt || true
    if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID; sleep 900; fi
    [ \$rc -eq 0 ] && touch $AE_RESULTS/DONE
    exit \$rc
"
