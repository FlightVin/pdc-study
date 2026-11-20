#!/usr/bin/env bash
#EXP gpus=1 cpus=8 time=06:00:00 part=general mem=48G
# HYPOTHESIS: [E3: general GPU allocation; JAX may use the GPU] Part A small-network stage, variant C only (H1 C7;
# project.md §5.2 stage 2): MLP 2×64 + LayerNorm, Adam, batch 64, target copy every 100 updates, 9 learners.
# Budget check (DECISIONS 02:17): sweep at the registered 20,000 updates (R7 extension rule on) AND at 200,000 updates
# (as the tabular stage); report seeds 100–109 at 200,000. The budget used in report 00 is chosen from these curves
# and recorded; both are kept.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase gt "test -f $AE_RESULTS/gt/gt_C.json" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/gt \$S2/p1d/gtmlp
    python -m pdc_toy1d.gt_run --variant C --out \$S2/p1d/gtmlp --n-episodes 1000000 && cp \$S2/p1d/gtmlp/gt_C.json $AE_RESULTS/gt/
"
phase sweep20k "test -f $AE_RESULTS/mlp20k/SWEEP_DONE" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/mlp20k \$S2/p1d/raw/mlp20k_C
    python -m pdc_toy1d.run_partA --variant C --stage mlp --phase sweep --updates 20000 --gt \$S2/p1d/gtmlp/gt_C.npz \
        --out $AE_RESULTS/mlp20k --raw \$S2/p1d/raw/mlp20k_C && touch $AE_RESULTS/mlp20k/SWEEP_DONE
"
phase sweep200k "test -f $AE_RESULTS/mlp200k/SWEEP_DONE" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/mlp200k \$S2/p1d/raw/mlp200k_C
    python -m pdc_toy1d.run_partA --variant C --stage mlp --phase sweep --updates 200000 --gt \$S2/p1d/gtmlp/gt_C.npz \
        --out $AE_RESULTS/mlp200k --raw \$S2/p1d/raw/mlp200k_C && touch $AE_RESULTS/mlp200k/SWEEP_DONE
"
phase report200k "test -f $AE_RESULTS/mlp200k/REPORT_DONE" "
    source scripts/env_study2.sh
    python -m pdc_toy1d.run_partA --variant C --stage mlp --phase report --updates 200000 --gt \$S2/p1d/gtmlp/gt_C.npz \
        --out $AE_RESULTS/mlp200k --raw \$S2/p1d/raw/mlp200k_C && touch $AE_RESULTS/mlp200k/REPORT_DONE
"
