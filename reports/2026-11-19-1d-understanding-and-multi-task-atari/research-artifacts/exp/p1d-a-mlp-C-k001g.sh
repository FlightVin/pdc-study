#!/usr/bin/env bash
#EXP gpus=1 cpus=8 time=02:00:00 part=general mem=48G
# HYPOTHESIS: [GPU rerun of p1d-a-mlp-C-k001, cancelled 05:18: on CPU (JAX_PLATFORMS=cpu) it was > 30x slower than
# p1d-a-mlp-C on the GPU; JAX uses the GPU here, as in p1d-a-mlp-C (same numerics path).] Part A MLP stage, variant C: the kappa = 0.01 control for the QR learners (qr, pdc_mseqr L4/L8), as for
# the tabular stage (DECISIONS 01:00). Reason (DECISIONS 03:00): MLP QR at kappa 1 sits at W1 ≈ 0.27 for every step
# size, as tabular QR at kappa 1 (0.26) vs 0.054 at kappa 0.01. Sweep and report at 200,000 updates (as p1d-a-mlp-C).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
export OMP_NUM_THREADS=8
phase sweep "test -f $AE_RESULTS/mlp200k_k001/SWEEP_DONE" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/mlp200k_k001 \$S2/p1d/raw/mlp200k_C_k001g
    python -m pdc_toy1d.run_partA --variant C --stage mlp --phase sweep --updates 200000 --kappa 0.01 \
        --learners qr,pdc_mseqr_L4,pdc_mseqr_L8 --gt \$S2/p1d/gtmlp/gt_C.npz \
        --out $AE_RESULTS/mlp200k_k001 --raw \$S2/p1d/raw/mlp200k_C_k001g && touch $AE_RESULTS/mlp200k_k001/SWEEP_DONE
"
phase report "test -f $AE_RESULTS/mlp200k_k001/REPORT_DONE" "
    source scripts/env_study2.sh
    python -m pdc_toy1d.run_partA --variant C --stage mlp --phase report --updates 200000 --kappa 0.01 \
        --learners qr,pdc_mseqr_L4,pdc_mseqr_L8 --gt \$S2/p1d/gtmlp/gt_C.npz \
        --out $AE_RESULTS/mlp200k_k001 --raw \$S2/p1d/raw/mlp200k_C_k001g && touch $AE_RESULTS/mlp200k_k001/REPORT_DONE
"
