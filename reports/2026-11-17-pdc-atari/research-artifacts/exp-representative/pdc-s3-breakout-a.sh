#!/usr/bin/env bash
#EXP gpus=1 cpus=32 time=12:00:00 part=general mem=213G exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32
# HYPOTHESIS: production online runs (PROJECT §4, spec context/pdc-spec.md). Processes in this job:
#   passenger:Breakout:0:required:4:0.25:5e6:--sigma=0.5
#   passenger:Breakout:1:required:4:0.25:5e6:--sigma=0.5
export PROJ_DATA="/data/user_data/$USER/pdc-study"
phase train "test -f $AE_RESULTS/DONE" "
    source scripts_env.sh
    python -m pytest -q tests/test_flow.py 2>&1 | tail -3
    python -m pytest -q tests/test_flow.py > /dev/null 2>&1 || { echo 'tests failed'; exit 1; }
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    free -g | head -2
    pids=''
    if [ ! -f \$AE_RESULTS/passenger-Breakout-s0-k4-st0.25-sigma0.5/DONE ]; then
      ( python -m pdc.train_online --algo passenger --game Breakout --seeds 0 --arms required --stack 4 \\
          --sticky 0.25 --frames 5e6 --sigma=0.5 --out \$AE_RESULTS/passenger-Breakout-s0-k4-st0.25-sigma0.5 --ckpt \$PROJ_DATA/ckpt/\$AE_EXPID/passenger-Breakout-s0-k4-st0.25-sigma0.5 \\
          > \$AE_RESULTS/passenger-Breakout-s0-k4-st0.25-sigma0.5.log 2>&1 && touch \$AE_RESULTS/passenger-Breakout-s0-k4-st0.25-sigma0.5/DONE ) &
      pids=\"\$pids \$!\"
    fi
    if [ ! -f \$AE_RESULTS/passenger-Breakout-s1-k4-st0.25-sigma0.5/DONE ]; then
      ( python -m pdc.train_online --algo passenger --game Breakout --seeds 1 --arms required --stack 4 \\
          --sticky 0.25 --frames 5e6 --sigma=0.5 --out \$AE_RESULTS/passenger-Breakout-s1-k4-st0.25-sigma0.5 --ckpt \$PROJ_DATA/ckpt/\$AE_EXPID/passenger-Breakout-s1-k4-st0.25-sigma0.5 \\
          > \$AE_RESULTS/passenger-Breakout-s1-k4-st0.25-sigma0.5.log 2>&1 && touch \$AE_RESULTS/passenger-Breakout-s1-k4-st0.25-sigma0.5/DONE ) &
      pids=\"\$pids \$!\"
    fi
    rc=0; for p in \$pids; do wait \$p || rc=1; done
    [ \$rc -eq 0 ] && touch \$AE_RESULTS/DONE
    exit \$rc
"
