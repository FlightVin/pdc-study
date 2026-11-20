#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=08:00:00 part=general mem=48G
# HYPOTHESIS: [E3 fallback: general GPU allocation, CUDA unused] Part A tabular at 200,000 updates (DECISIONS 02:17), variants C, D, S, G, T in parallel (one
# process per variant, about 1 core each: the C pilot used 1 core and 1 GB), same commands as p1d-a-tab-<V> (project.md §5.2; predictions A1–A6): exact GT with
# the 10^6-episode MC check, sweep (seeds 0–2), report (seeds 100–109), kappa-0.01 control for the QR learners.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
run_variant() {
    V=$1; O=$AE_RESULTS/$V; mkdir -p $O/gt $O/partA $O/partA_k001 $S2/p1d/gt200 $S2/p1d/raw/tab200_$V $S2/p1d/raw/tab200_${V}_k001
    export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 JAX_PLATFORMS=cpu
    [ -f $O/gt/gt_$V.json ] || { python -m pdc_toy1d.gt_run --variant $V --out $S2/p1d/gt200 --n-episodes 1000000 && cp $S2/p1d/gt200/gt_$V.json $O/gt/; } || return 1
    [ -f $O/partA/SWEEP_DONE ] || { python -m pdc_toy1d.run_partA --variant $V --stage tabular --phase sweep --init random --updates 200000 --gt $S2/p1d/gt200/gt_$V.npz --out $O/partA --raw $S2/p1d/raw/tab200_$V && touch $O/partA/SWEEP_DONE; } || return 1
    [ -f $O/partA/REPORT_DONE ] || { python -m pdc_toy1d.run_partA --variant $V --stage tabular --phase report --init random --updates 200000 --gt $S2/p1d/gt200/gt_$V.npz --out $O/partA --raw $S2/p1d/raw/tab200_$V && touch $O/partA/REPORT_DONE; } || return 1
    [ -f $O/partA_k001/SWEEP_DONE ] || { python -m pdc_toy1d.run_partA --variant $V --stage tabular --phase sweep --init random --updates 200000 --kappa 0.01 --learners qr,pdc_mseqr_L4,pdc_mseqr_L8 --gt $S2/p1d/gt200/gt_$V.npz --out $O/partA_k001 --raw $S2/p1d/raw/tab200_${V}_k001 && touch $O/partA_k001/SWEEP_DONE; } || return 1
    [ -f $O/partA_k001/REPORT_DONE ] || { python -m pdc_toy1d.run_partA --variant $V --stage tabular --phase report --init random --updates 200000 --kappa 0.01 --learners qr,pdc_mseqr_L4,pdc_mseqr_L8 --gt $S2/p1d/gt200/gt_$V.npz --out $O/partA_k001 --raw $S2/p1d/raw/tab200_${V}_k001 && touch $O/partA_k001/REPORT_DONE; } || return 1
}
export -f run_variant
phase all "test -f $AE_RESULTS/DONE" "
    source scripts/env_study2.sh
    pids=''
    for V in C D S G T; do ( run_variant \$V > $AE_RESULTS/log_\$V.txt 2>&1 ) & pids=\"\$pids \$!\"; done
    rc=0; for p in \$pids; do wait \$p || rc=1; done
    [ \$rc -eq 0 ] && touch $AE_RESULTS/DONE
    exit \$rc
"
