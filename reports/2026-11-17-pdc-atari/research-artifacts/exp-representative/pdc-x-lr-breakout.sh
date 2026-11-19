#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=08:00:00 part=general mem=55G exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32
# HYPOTHESIS: C1 control: lr swap between base losses (DECISIONS 2026-11-18 05:4x). Processes in this job:
#   dqn:Breakout:0,1,2:mse-tb2+hlgauss-tb1:4:0.25:5e6
export PROJ_DATA="/data/user_data/$USER/pdc-study"
phase train "test -f $AE_RESULTS/DONE" "
    source scripts_env.sh
    ( export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu; python -m pytest -q tests/test_learner.py -k lr_swap 2>&1 ) || { echo 'lr-swap test failed'; exit 1; }
    echo 'lr-swap test passed'
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    free -g | head -2
    pids=''
    if [ ! -f \$AE_RESULTS/dqn-Breakout-s012-k4-st0.25/DONE ]; then
      ( python -m pdc.train_online --algo dqn --game Breakout --seeds 0,1,2 --arms mse-tb2,hlgauss-tb1 --stack 4 \\
          --sticky 0.25 --frames 5e6  --out \$AE_RESULTS/dqn-Breakout-s012-k4-st0.25 --ckpt \$PROJ_DATA/ckpt/\$AE_EXPID/dqn-Breakout-s012-k4-st0.25 \\
          > \$AE_RESULTS/dqn-Breakout-s012-k4-st0.25.log 2>&1 && touch \$AE_RESULTS/dqn-Breakout-s012-k4-st0.25/DONE ) &
      pids=\"\$pids \$!\"
    fi
    rc=0; for p in \$pids; do wait \$p || rc=1; done
    [ \$rc -eq 0 ] && touch \$AE_RESULTS/DONE
    exit \$rc
"
