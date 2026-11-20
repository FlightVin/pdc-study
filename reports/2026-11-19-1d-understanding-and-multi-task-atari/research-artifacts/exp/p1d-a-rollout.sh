#!/usr/bin/env bash
#EXP gpus=1 cpus=4 time=01:00:00 part=general mem=24G
# HYPOTHESIS: [E3: general GPU allocation, CPU only: CUDA hidden, JAX_PLATFORMS=cpu] Part A rollout check P1.7
# (project.md §5.2 "Rollout check", sketch §3): per variant and state, W1/W2 of the empirical law of K Monte Carlo
# rollouts against the exact GT, K in {25, 100, 400}, 10 seeds each; T W1 only, clipped to the grid range (R3).
# The K = 100 error is the estimation error the Atari diagnostic (§6.7) carries.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
phase rollout "test -f $AE_RESULTS/rollout/rollout_check.md" "
    source scripts/env_study2.sh
    mkdir -p \$S2/p1d/rollout $AE_RESULTS/rollout
    python scripts/study2/rollout_check.py --out \$S2/p1d/rollout --K 25,100,400 --seeds 10
    cp \$S2/p1d/rollout/rollout_check.json \$S2/p1d/rollout/rollout_check.md $AE_RESULTS/rollout/
"
