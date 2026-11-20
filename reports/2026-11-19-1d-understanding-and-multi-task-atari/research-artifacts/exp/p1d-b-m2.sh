#!/usr/bin/env bash
#EXP gpus=0 cpus=6 time=08:00:00 mem=16G
# HYPOTHESIS: Part B measurement 2 (project.md §5.3; predictions B2, B3): task B, 6 arm types (16 configurations)
# x N {10, 20, 40} x T {0.02, 0.05, 0.2} x 30 seeds, 2,000 episodes each; one process per arm type. Timing on the
# standby (N 20, T 0.05, 2 seeds): 1–4 s per arm, so about 1 h per arm at full size.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
phase m2 "test -f $AE_RESULTS/m2/DONE" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/m2 \$S2/p1d/raw/partB/m2
    pids=''
    for A in exploiter egreedy count learned oracle actions; do
        ( python -m pdc_toy1d.explore.run_partB --measure 2 --arms \$A --out $AE_RESULTS/m2 --raw \$S2/p1d/raw/partB/m2 \
            > $AE_RESULTS/m2/log_\$A.txt 2>&1 ) & pids=\"\$pids \$!\"
    done
    rc=0; for p in \$pids; do wait \$p || rc=1; done
    [ \$rc -eq 0 ] && touch $AE_RESULTS/m2/DONE
    exit \$rc
"
