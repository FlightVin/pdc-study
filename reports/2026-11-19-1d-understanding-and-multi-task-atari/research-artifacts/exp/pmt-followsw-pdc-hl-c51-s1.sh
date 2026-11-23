#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=03:00:00 part=preempt constraint=L40S|6000Ada|A100_80GB mem=64G
# HYPOTHESIS: owner H6 Q2 mechanism. pmt-follow-pdc-hl-c51-s1 shows level heads lose return and lives when they act for
# the whole rollout, though each single choice is as good as the base's (pmt-qa), and their predicted action gaps are
# ~60 % of the base's. If level heads dither (change action more often per step than the base), the switch rate
# separates them from the base and is highest for L1. Same states and settings as pmt-follow-pdc-hl-c51-s1, plus the
# per-rollout count of action changes. Phase tests: the rollout tests incl. the new switch-count test (CPU).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase tests "test -f \$AE_RESULTS/tests/pytest.txt" "
    source scripts/env_study2.sh
    mkdir -p \$AE_RESULTS/tests
    rc=0
    env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -m pytest -q -x tests/pmt/diag/test_diag_rollouts.py > \$AE_RESULTS/tests/pytest.tmp 2>&1 || rc=\$?
    tail -15 \$AE_RESULTS/tests/pytest.tmp
    [ \$rc -eq 0 ] || exit 1
    mv \$AE_RESULTS/tests/pytest.tmp \$AE_RESULTS/tests/pytest.txt
"
phase follow "test -f \$AE_RESULTS/follow/follow.json" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    grep -q '^ckpt-000100000$' \$S2/pmt/ckpt/pmt-final-pdc-hl-c51-s1/LATEST
    python -m pdc_mta.diag.run_follow --ckpt \$S2/pmt/ckpt/pmt-final-pdc-hl-c51-s1 --anchor 5 --games all --n-states 30 --K 8 \\
        --states-dir \$S2/pmt/diag/pmt-final-pdc-hl-c51-s1/states --out \$AE_RESULTS/follow --raw \$S2/pmt/followsw/pmt-final-pdc-hl-c51-s1
"
