#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=47:50:00 part=general constraint=L40S|6000Ada|A100_80GB mem=96G exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32
# HYPOTHESIS: owner H7 control: anchor c51, lr 1e-4, seed 1, from scratch with sticky actions OFF and up to 30 random
# no-ops at reset (training and evaluation), to 400000 joint steps or the 48 h wall; evaluation every 50,000 steps. Does
# c51 stay clearly above hl without stochastic dynamics? (readings fixed in DECISIONS 2026-11-23 13:00).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase train "test -f \$AE_RESULTS/DONE" "
    source scripts/env_study2.sh
    mkdir -p \$S2/pmt/ckpt/\$AE_EXPID
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python -m pdc_mta.train --anchor c51 --seed 1 --lr 1e-4 --steps 400000 --eval-every 50000 --sticky 0 --noop-max 30 \\
        --ckpt \$S2/pmt/ckpt/\$AE_EXPID --ckpt-replay --ckpt-every 10000 --group pmt-h7 --expid \$AE_EXPID \\
        --setting nosticky-lr1e-4 --out \$AE_RESULTS --wandb online || rc=\$?
    if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID; sleep 900; fi
    [ \$rc -eq 0 ] && touch \$AE_RESULTS/DONE
    exit \$rc
"
