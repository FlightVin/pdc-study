#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=04:00:00 part=general constraint=L40S|6000Ada|A100_80GB mem=64G
# HYPOTHESIS: owner H6 action-value diagnostic of pmt-final-pdc-hl-c51-s2 (anchor pdc_hl_c51, id 5): per game, Q^pi(s, a) for all 18 actions
# (pi = acting head greedy; 30 states, K = 6) against every head's means: argmax agreement, regret vs the acting head,
# action-dependent error, rank correlation; plus torso-feature srank and dormant units. Tests why pdc-hl-c51 level heads
# act worse than the base, and whether c51 ranks actions better than hl.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase qa "test -f $AE_RESULTS/qa/qa.json" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    grep -q '^ckpt-000100000$' \$S2/pmt/ckpt/pmt-final-pdc-hl-c51-s2/LATEST
    python -m pdc_mta.diag.run_qa --ckpt \$S2/pmt/ckpt/pmt-final-pdc-hl-c51-s2 --anchor 5 --games all --n-states 30 --K 6 \\
        --states-dir \$S2/pmt/diag/pmt-final-pdc-hl-c51-s2/states --out $AE_RESULTS/qa --raw \$S2/pmt/qa/pmt-final-pdc-hl-c51-s2
"
