#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=03:00:00 part=preempt constraint=L40S|6000Ada|A100_80GB mem=64G
# HYPOTHESIS: owner H6 Q2. In pmt-qa-pdc-hl-c51-s1 a level head's one-step choice at base states is as good as the
# base's. If a level head acting for the whole rollout (30 states, K = 8, horizon 500 or first life loss) returns less
# than the base from the same states, its weakness builds up over several steps; if equal, the evaluation gap needs
# longer horizons. Network pmt-final-pdc-hl-c51-s3 (anchor 5).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase follow "test -f $AE_RESULTS/follow/follow.json" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    grep -q '^ckpt-000100000$' \$S2/pmt/ckpt/pmt-final-pdc-hl-c51-s3/LATEST
    python -m pdc_mta.diag.run_follow --ckpt \$S2/pmt/ckpt/pmt-final-pdc-hl-c51-s3 --anchor 5 --games all --n-states 30 --K 8 \\
        --states-dir \$S2/pmt/diag/pmt-final-pdc-hl-c51-s3/states --out \$AE_RESULTS/follow --raw \$S2/pmt/follow/pmt-final-pdc-hl-c51-s3
"
