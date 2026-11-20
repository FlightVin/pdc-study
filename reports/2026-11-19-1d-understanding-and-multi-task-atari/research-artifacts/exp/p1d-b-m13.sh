#!/usr/bin/env bash
#EXP gpus=0 cpus=3 time=08:00:00 mem=12G
# HYPOTHESIS: Part B measurements 1 and 3 (project.md §5.3; predictions B1, B4): m1 spread check on task B (fixed pi,
# p in {0.5, 0.7, 0.9, 0.99}, N {10, 20}, 10 seeds, 20,000 episodes, exploring starts; first reproduces §4.5 to
# 3 decimals); m3 choice-or-luck on B2a/B2b (level explorers learned/oracle/oracle_model and actions-only at
# k {1, 2, 4}, exploiter; T 0.05; 30 seeds; 200-episode warm-up, R15).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
phase m13 "test -f $AE_RESULTS/m1/DONE -a -f $AE_RESULTS/m3/DONE" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/m1 $AE_RESULTS/m3 \$S2/p1d/raw/partB/m1 \$S2/p1d/raw/partB/m3
    ( [ -f $AE_RESULTS/m1/DONE ] || { python -m pdc_toy1d.explore.run_partB --measure 1 --N 10 --out $AE_RESULTS/m1 --raw \$S2/p1d/raw/partB/m1 > $AE_RESULTS/m1/log_N10.txt 2>&1; } ) & p1=\$!
    ( [ -f $AE_RESULTS/m1/DONE ] || { python -m pdc_toy1d.explore.run_partB --measure 1 --N 20 --out $AE_RESULTS/m1 --raw \$S2/p1d/raw/partB/m1 > $AE_RESULTS/m1/log_N20.txt 2>&1; } ) & p2=\$!
    ( [ -f $AE_RESULTS/m3/DONE ] || { python -m pdc_toy1d.explore.run_partB --measure 3 --out $AE_RESULTS/m3 --raw \$S2/p1d/raw/partB/m3 > $AE_RESULTS/m3/log.txt 2>&1 && touch $AE_RESULTS/m3/DONE; } ) & p3=\$!
    rc=0; wait \$p1 || rc=1; wait \$p2 || rc=1; [ \$rc -eq 0 ] && touch $AE_RESULTS/m1/DONE; wait \$p3 || rc=1
    exit \$rc
"
