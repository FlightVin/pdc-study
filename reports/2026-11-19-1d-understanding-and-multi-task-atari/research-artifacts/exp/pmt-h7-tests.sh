#!/usr/bin/env bash
#EXP gpus=0 cpus=8 time=01:00:00 mem=32G
# HYPOTHESIS: owner H7 code check: --sticky / --noop-max reach the generated Config and the real envpool pools
# (training and evaluation), defaults unchanged; environment tests and the checkpoint / identical-resume test pass.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase tests "test -f $AE_RESULTS/pytest.txt" "
    source scripts/env_study2.sh
    rc=0
    env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -m pytest -q -x tests/pmt/test_envs.py \\
        'tests/pmt/test_train_smoke.py::test_sticky_and_noop_flags_reach_the_real_env_pools' \\
        'tests/pmt/test_train_smoke.py::test_smoke_2000_steps_files_checkpoint_and_identical_resume' > $AE_RESULTS/pytest.tmp 2>&1 || rc=\$?
    tail -25 $AE_RESULTS/pytest.tmp
    [ \$rc -eq 0 ] || exit 1
    mv $AE_RESULTS/pytest.tmp $AE_RESULTS/pytest.txt
"
