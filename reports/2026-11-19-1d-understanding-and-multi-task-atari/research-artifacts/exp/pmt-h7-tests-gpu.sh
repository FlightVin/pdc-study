#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=01:00:00 part=general constraint=L40S|6000Ada|A100_80GB mem=64G
# HYPOTHESIS: owner H7 code check on a GPU (the training loop requires one): the 2,000-step smoke run writes its files and
# a checkpoint, and a resumed run is identical; plus the new --sticky / --noop-max test.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase tests "test -f $AE_RESULTS/pytest.txt" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python -m pytest -q -x 'tests/pmt/test_train_smoke.py::test_smoke_2000_steps_files_checkpoint_and_identical_resume' \\
        'tests/pmt/test_train_smoke.py::test_sticky_and_noop_flags_reach_the_real_env_pools' > $AE_RESULTS/pytest.tmp 2>&1 || rc=\$?
    tail -15 $AE_RESULTS/pytest.tmp
    [ \$rc -eq 0 ] || exit 1
    mv $AE_RESULTS/pytest.tmp $AE_RESULTS/pytest.txt
"
