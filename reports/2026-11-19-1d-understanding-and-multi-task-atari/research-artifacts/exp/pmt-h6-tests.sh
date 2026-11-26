#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=01:30:00 part=general constraint=L40S|6000Ada|A100_80GB mem=64G
# HYPOTHESIS: owner H6 code checks before the H6 runs: (1) the twohot ablation anchor matches the loop reference and the
# real generated configuration; (2) the forced-first-action rollouts match a sequential reference; (3) run_qa runs end
# to end on a real final network (pdc-hl-c51 s1, 2 games, 4 states, K 2); (4) a real twohot training run reaches its
# first updates (tiny TEST-ONLY learning start).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase tests "test -f $AE_RESULTS/h6/pytest.txt" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/h6
    rc=0
    env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -m pytest -q -x tests/pmt/test_anchors.py tests/pmt/test_net.py \\
        tests/pmt/diag/test_diag_rollouts.py > $AE_RESULTS/h6/pytest.tmp 2>&1 || rc=\$?
    tail -30 $AE_RESULTS/h6/pytest.tmp
    [ \$rc -eq 0 ] || exit 1
    mv $AE_RESULTS/h6/pytest.tmp $AE_RESULTS/h6/pytest.txt
"
phase qa "test -f $AE_RESULTS/h6/qa/qa.json" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rm -rf \$S2/pmt/qa-smoke
    python -m pdc_mta.diag.run_qa --ckpt \$S2/pmt/ckpt/pmt-final-pdc-hl-c51-s1 --anchor 5 --games Breakout Pong \\
        --states-dir \$S2/pmt/diag/pmt-final-pdc-hl-c51-s1/states --n-states 4 --K 2 --out $AE_RESULTS/h6/qa \\
        --raw \$S2/pmt/qa-smoke
    python -c \"import json;d=json.load(open('$AE_RESULTS/h6/qa/qa.json'));print(json.dumps(d['games']['Pong']['L1']));print(d['rep_pooled'])\"
"
phase twohot "test -f $AE_RESULTS/h6/twohot_ok" "
    source scripts/env_study2.sh
    python -m pdc_mta.train --anchor twohot --seed 9 --lr 1e-4 --steps 100000 --learning-starts 200 --stop-after 400 \\
        --eval-every 1000000 --wandb disabled --out $AE_RESULTS/h6/twohot --log-every 100 --diag-every 0
    ls $AE_RESULTS/h6/twohot
    touch $AE_RESULTS/h6/twohot_ok
"
