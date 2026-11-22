#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=08:00:00 part=preempt constraint=L40S|6000Ada|A100_80GB mem=64G
# HYPOTHESIS: upside item 4 — diagnostic (project.md §6.7) of anchor c51_precond (id 4) on its final network pmt-final-c51-precond-s1 (seed 1, final
# checkpoint): per game 100 greedy-policy states, K = 100 rollouts, per-state W1/W2/mean/sd/quantiles of every head
# against the full-return GT and, for PDC levels, against the level-k GT. Tests whether report 01 §9 (seed-0 grid
# networks) holds across seeds. The six grid-network diagnostics took 1 h 56 min – 2 h 08 min each.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase diag "test -f $AE_RESULTS/diag/DONE" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    test -f \$S2/pmt/ckpt/pmt-final-c51-precond-s1/LATEST
    grep -q '^ckpt-000100000$' \$S2/pmt/ckpt/pmt-final-c51-precond-s1/LATEST   # the final (100k) network, not a periodic one
    cat \$S2/pmt/ckpt/pmt-final-c51-precond-s1/LATEST; echo
    python -m pdc_mta.diag.run_diag --ckpt \$S2/pmt/ckpt/pmt-final-c51-precond-s1 --anchor 4 --games all --states 100 --K 100 \\
        --horizon 500 --out $AE_RESULTS/diag --raw \$S2/pmt/diag/pmt-final-c51-precond-s1
    test \$(ls \$S2/pmt/diag/pmt-final-c51-precond-s1/*.npz | wc -l) -eq 26
    touch $AE_RESULTS/diag/DONE
"
