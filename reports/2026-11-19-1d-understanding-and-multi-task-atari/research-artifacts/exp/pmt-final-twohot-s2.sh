#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=17:00:00 part=general constraint=L40S|6000Ada|A100_80GB mem=96G exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32
# HYPOTHESIS: final run (project.md §6.6; H1 C1): anchor twohot (owner H6 ablation: C51 atoms and CE, scalar 3-step target two-hot encoded) at the shared lr 1e-4, seed 2, 100000 steps. Reported
# metric: IQM of HNS on the final seeds with a stratified-bootstrap 95 % interval; per-game wins. Evaluations every
# 25,000 steps (value bias)).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase train "test -f $AE_RESULTS/DONE" "
    source scripts/env_study2.sh
    mkdir -p \$S2/pmt/ckpt/$AE_EXPID
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python -m pdc_mta.train --anchor twohot --seed 2 --lr 1e-4 --steps 100000 --eval-every 25000  \\
        --ckpt \$S2/pmt/ckpt/$AE_EXPID  --ckpt-every 10000 --group pmt-final --expid $AE_EXPID \\
        --setting lr1e-4 --out $AE_RESULTS --wandb online || rc=\$?
    if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID; sleep 900; fi
    [ \$rc -eq 0 ] && touch $AE_RESULTS/DONE
    exit \$rc
"
