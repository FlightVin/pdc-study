#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=08:00:00 part=preempt constraint=L40S|6000Ada|A100_80GB mem=64G
# HYPOTHESIS: diagnostic (project.md §6.7; H1 C3) of anchor c51_precond (id 4) on its selected grid network pmt-grid-c51-precond-lr1e-4 (seed 0, final
# checkpoint): per game 100 greedy-policy states, K = 100 rollouts, per-state W1/W2/mean/sd/quantiles of every head
# against the full-return GT and, for PDC levels, against the level-k GT. Canary pmt-diag-canary (11224087): ≈ 9,100–
# 9,400 agent steps/s with 16 workers; 2–2.5 min per game there, ≤ 9 min per game if every rollout reaches 500 steps.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase diag "test -f $AE_RESULTS/diag/DONE" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    test -f \$S2/pmt/ckpt/pmt-grid-c51-precond-lr1e-4/LATEST
    grep -q '^ckpt-000100000$' \$S2/pmt/ckpt/pmt-grid-c51-precond-lr1e-4/LATEST   # the final (100k) network, not a periodic one
    cat \$S2/pmt/ckpt/pmt-grid-c51-precond-lr1e-4/LATEST; echo
    python -m pdc_mta.diag.run_diag --ckpt \$S2/pmt/ckpt/pmt-grid-c51-precond-lr1e-4 --anchor 4 --games all --states 100 --K 100 \\
        --horizon 500 --out $AE_RESULTS/diag --raw \$S2/pmt/diag/pmt-grid-c51-precond-lr1e-4
    test \$(ls \$S2/pmt/diag/pmt-grid-c51-precond-lr1e-4/*.npz | wc -l) -eq 26
    touch $AE_RESULTS/diag/DONE
"
