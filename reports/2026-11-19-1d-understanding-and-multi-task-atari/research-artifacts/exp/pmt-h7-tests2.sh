#!/usr/bin/env bash
#EXP gpus=0 cpus=8 time=01:00:00 mem=32G
# HYPOTHESIS: owner H7 code check for 3-step PDC levels (level_n): the six anchors still match the loop reference
# (level_n = 1 unchanged); with level_n = 3 every PDC level matches the reference on the 3-step window and differs from
# the 1-step targets while the base is unchanged; level_n survives the Config -> AnchorConfig conversion.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase tests "test -f $AE_RESULTS/pytest.txt" "
    source scripts/env_study2.sh
    rc=0
    env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -m pytest -q -x tests/pmt/test_anchors.py -k 'not gpu_update_time' \\
        > $AE_RESULTS/pytest.tmp 2>&1 || rc=\$?
    tail -25 $AE_RESULTS/pytest.tmp
    [ \$rc -eq 0 ] || exit 1
    mv $AE_RESULTS/pytest.tmp $AE_RESULTS/pytest.txt
"
