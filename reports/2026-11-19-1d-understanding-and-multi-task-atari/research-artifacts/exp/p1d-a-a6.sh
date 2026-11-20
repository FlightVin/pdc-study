#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=03:00:00 part=preempt mem=48G
# HYPOTHESIS: [preempt GPU allocation used as a CPU host, CUDA hidden; DECISIONS 2026-11-20 07:28] A6 control (DECISIONS 2026-11-20 05:35). A6 compares QR, C51 and
# preconditioned C51 with MSE in MEAN error at each method's own best step size (the literature's protocol); R5 picks
# C51/QR step sizes on W1, and the mean-error optimum sits at the low edge of the main grid. Here: tabular, variants
# C, S, G, T; sweep a lower range (8 log-spaced values, seeds 0–2, 200,000 updates, no edge/extension rule), choose by
# mean error (a6_select.py), then report seeds 100–109 at that step size. Learners: mse, c51, pc51, qr (κ 1), qr (κ 0.01).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
a6_one() {   # variant learner kappa lo hi
    V=$1; L=$2; K=$3; LO=$4; HI=$5; T=${L}_k$K
    O=$AE_RESULTS/a6/$V/$T; R=$S2/p1d/raw/a6/$V/$T; mkdir -p $O $R
    [ -f $O/report_tabular_${V}_$L.json ] && return 0
    python -m pdc_toy1d.run_partA --variant $V --stage tabular --phase sweep --init random --updates 200000 \
        --learners $L --kappa $K --lr-range $LO $HI --no-edge-rule --no-extension-rule \
        --gt $S2/p1d/gt200/gt_$V.npz --out $O --raw $R > $O/log_sweep.txt 2>&1 || return 1
    LR=$(python scripts/study2/a6_select.py --variant $V --learner $L --raw $R --gt $S2/p1d/gt200/gt_$V.npz | sed -n 's/^lr=\([^ ]*\).*/\1/p')
    cp $R/a6_select_${V}_$L.json $O/
    python -m pdc_toy1d.run_partA --variant $V --stage tabular --phase report --init random --learners $L --kappa $K \
        --lr $LR --gt $S2/p1d/gt200/gt_$V.npz --out $O --raw $R > $O/log_report.txt 2>&1 || return 1
    mv $O/report_tabular_${V}_$L.npz $R/agg_report_tabular_${V}_$L.npz
}
export -f a6_one
phase a6 "test -f $AE_RESULTS/a6/DONE" "
    source scripts/env_study2.sh
    pids=''
    for V in C S G T; do
        ( a6_one \$V mse 1 1e-4 0.03 && a6_one \$V c51 1 3e-3 1.0 && a6_one \$V pc51 1 0.01 3.0 \
          && a6_one \$V qr 1 3e-4 0.1 && a6_one \$V qr 0.01 3e-4 0.1 ) & pids=\"\$pids \$!\"
    done
    rc=0; for p in \$pids; do wait \$p || rc=1; done
    [ \$rc -eq 0 ] && touch $AE_RESULTS/a6/DONE
    exit \$rc
"
