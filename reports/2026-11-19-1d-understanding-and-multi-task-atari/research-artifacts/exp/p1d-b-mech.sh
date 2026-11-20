#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=03:00:00 part=preempt mem=48G
# HYPOTHESIS: [owner amendment H2; design and predictions DECISIONS 2026-11-20 13:30 + correction; preempt GPU used as a
# CPU host, CUDA hidden, as for A6] Part B mechanism checks, part 1: tests; reproduction of the registered m1/m2/m3 files with
# the new code at default options (exact equality checked by analyze_mech.py); C1 lock-in (m3, Q0 step 1/n); C2 re-ranking
# (m2 task B N 10 at T 0.05/0.2 and m3, 16 candidates); the m3 k = 8 baseline at the registered 200-episode warm-up (C3b).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
rb() {   # name outdir run_partB-args...   one call; skipped when its .done marker exists
    N=$1; D=$2; shift 2
    O=$AE_RESULTS/$D; R=$S2/p1d/raw/partB/mech/$D; mkdir -p $O $R
    [ -f $O/$N.done ] && return 0
    python -m pdc_toy1d.explore.run_partB "$@" --out $O --raw $R > $O/log_$N.txt 2>&1 || { tail -20 $O/log_$N.txt; return 1; }
    touch $O/$N.done
}
export -f rb
phase tests "test -f $AE_RESULTS/tests/PASS" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/tests
    python -m pytest -q tests/p1d/test_explore.py tests/p1d/test_mech.py > $AE_RESULTS/tests/pytest.txt 2>&1 || { tail -40 $AE_RESULTS/tests/pytest.txt; exit 1; }
    tail -3 $AE_RESULTS/tests/pytest.txt
    touch $AE_RESULTS/tests/PASS
"
phase runs "test -f $AE_RESULTS/DONE_RUNS" "
    source scripts/env_study2.sh
    pids=''
    ( rb m1N10 repro/m1 --measure 1 --N 10 ) & pids=\"\$pids \$!\"
    ( rb m1N20 repro/m1 --measure 1 --N 20 ) & pids=\"\$pids \$!\"
    ( rb m2 repro/m2 --measure 2 --N 10 --T 0.05 0.2 --arms exploiter learned oracle ) & pids=\"\$pids \$!\"
    ( rb m3 repro/m3 --measure 3 --arms3 exploiter learned oracle ) & pids=\"\$pids \$!\"
    ( rb m3k8 repro/m3 --measure 3 --arms3 learned oracle --k 8 --tag k8 ) & pids=\"\$pids \$!\"
    ( rb c1 c1 --measure 3 --arms3 exploiter oracle learned --k 1 4 --q-step 1/n --tag qn ) & pids=\"\$pids \$!\"
    ( rb c2m2 c2/m2 --measure 2 --N 10 --T 0.05 0.2 --arms exploiter learned oracle --n-cand 16 --tag nc16 ) & pids=\"\$pids \$!\"
    ( rb c2m3 c2/m3 --measure 3 --arms3 exploiter oracle learned --k 1 4 --n-cand 16 --tag nc16 ) & pids=\"\$pids \$!\"
    rc=0; for p in \$pids; do wait \$p || rc=1; done
    [ \$rc -eq 0 ] && touch $AE_RESULTS/DONE_RUNS
    exit \$rc
"
