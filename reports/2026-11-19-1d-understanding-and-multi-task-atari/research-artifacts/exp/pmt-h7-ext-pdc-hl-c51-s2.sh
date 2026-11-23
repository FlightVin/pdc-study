#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=47:50:00 part=general constraint=L40S|6000Ada|A100_80GB mem=96G exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32
# HYPOTHESIS: owner H7: continue pmt-final-pdc-hl-c51-s2 (anchor pdc_hl_c51, lr 1e-4, seed 2) from its 100k checkpoint to 300000 joint steps, sticky
# actions 0.25 as before; evaluation every 50,000 steps. Tests whether the 100k ranking (c51 − hl +0.166; pdc-hl-c51 − hl
# +0.101) narrows, holds or grows with more data (readings fixed in DECISIONS 2026-11-23 13:00).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase copy "test -f \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s2/LATEST" "
    grep -q '^ckpt-000100000$' \$S2/pmt/ckpt/pmt-final-pdc-hl-c51-s2/LATEST
    rm -rf \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s2.tmp
    cp -a \$S2/pmt/ckpt/pmt-final-pdc-hl-c51-s2 \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s2.tmp
    mv \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s2.tmp \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s2
    du -sh \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s2
"
phase train "test -f \$AE_RESULTS/DONE" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python -m pdc_mta.train --anchor pdc_hl_c51 --seed 2 --lr 1e-4 --steps 300000 --eval-every 50000 --eval-all-heads \\
        --ckpt \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s2 --ckpt-replay --ckpt-every 10000 --group pmt-h7 --expid \$AE_EXPID \\
        --setting ext-lr1e-4 --out \$AE_RESULTS --wandb online || rc=\$?
    if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID; sleep 900; fi
    [ \$rc -eq 0 ] && touch \$AE_RESULTS/DONE
    exit \$rc
"
