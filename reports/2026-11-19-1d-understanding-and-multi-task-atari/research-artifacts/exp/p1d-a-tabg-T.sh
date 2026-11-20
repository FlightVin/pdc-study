#!/usr/bin/env bash
#EXP gpus=1 cpus=8 time=04:00:00 part=general mem=48G
# HYPOTHESIS: [E3 fallback: general GPU allocation, CUDA unused] Part A tabular, variant T (project.md §5.2; predictions A1–A6): exact GT (10^6-episode MC check),
# step-size sweep on seeds 0–2 and report on seeds 100–109 for the 9 learners (random init, DECISIONS 01:00), plus the
# pure-quantile control (kappa 0.01) for qr, pdc_mseqr_L4, pdc_mseqr_L8.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
export V=T
phase gt "test -f $AE_RESULTS/gt/gt_${V}.json" "
    source scripts/env_study2.sh
    mkdir -p \$S2/p1d/gt $AE_RESULTS/gt
    JAX_PLATFORMS=cpu python -m pdc_toy1d.gt_run --variant $V --out \$S2/p1d/gt --n-episodes 1000000
    cp \$S2/p1d/gt/gt_${V}.json $AE_RESULTS/gt/
"
phase sweep "test -f $AE_RESULTS/partA/SWEEP_DONE" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/partA \$S2/p1d/raw/tab_${V}
    JAX_PLATFORMS=cpu python -m pdc_toy1d.run_partA --variant $V --stage tabular --phase sweep --init random \\
        --gt \$S2/p1d/gt/gt_${V}.npz --out $AE_RESULTS/partA --raw \$S2/p1d/raw/tab_${V}
    touch $AE_RESULTS/partA/SWEEP_DONE
"
phase report "test -f $AE_RESULTS/partA/REPORT_DONE" "
    source scripts/env_study2.sh
    JAX_PLATFORMS=cpu python -m pdc_toy1d.run_partA --variant $V --stage tabular --phase report --init random \\
        --gt \$S2/p1d/gt/gt_${V}.npz --out $AE_RESULTS/partA --raw \$S2/p1d/raw/tab_${V}
    touch $AE_RESULTS/partA/REPORT_DONE
"
phase sweep_k001 "test -f $AE_RESULTS/partA_k001/SWEEP_DONE" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/partA_k001 \$S2/p1d/raw/tab_${V}_k001
    JAX_PLATFORMS=cpu python -m pdc_toy1d.run_partA --variant $V --stage tabular --phase sweep --init random --kappa 0.01 \\
        --learners qr,pdc_mseqr_L4,pdc_mseqr_L8 --gt \$S2/p1d/gt/gt_${V}.npz --out $AE_RESULTS/partA_k001 --raw \$S2/p1d/raw/tab_${V}_k001
    touch $AE_RESULTS/partA_k001/SWEEP_DONE
"
phase report_k001 "test -f $AE_RESULTS/partA_k001/REPORT_DONE" "
    source scripts/env_study2.sh
    JAX_PLATFORMS=cpu python -m pdc_toy1d.run_partA --variant $V --stage tabular --phase report --init random --kappa 0.01 \\
        --learners qr,pdc_mseqr_L4,pdc_mseqr_L8 --gt \$S2/p1d/gt/gt_${V}.npz --out $AE_RESULTS/partA_k001 --raw \$S2/p1d/raw/tab_${V}_k001
    touch $AE_RESULTS/partA_k001/REPORT_DONE
"
