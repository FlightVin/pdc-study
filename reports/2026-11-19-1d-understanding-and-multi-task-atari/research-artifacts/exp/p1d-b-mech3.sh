#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=03:00:00 part=preempt mem=48G
# HYPOTHESIS: [owner amendment H2; design and predictions DECISIONS 2026-11-20 13:30 + correction; preempt GPU used as a
# CPU host, CUDA hidden, as for A6] Part B mechanism checks, part 2: tests; C3a spread (m1 with the Q0 target frozen at the exact
# Q^pi, level step 0.1; and level step 0.01 with 200,000 episodes, one process per (N, p)); C3b lag (m3 with a 1,000-episode
# warm-up, exploiter, learned and oracle at k 1/2/4/8).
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
    ( rb c3b c3b --measure 3 --warmup 1000 --arms3 exploiter learned oracle --k 1 2 4 8 --tag w1000 ) & pids=\"\$pids \$!\"
    ( rb fzN10 c3a --measure 1 --N 10 --fixed-q-target exact --tag fz ) & pids=\"\$pids \$!\"
    ( rb fzN20 c3a --measure 1 --N 20 --fixed-q-target exact --tag fz ) & pids=\"\$pids \$!\"
    ( rb fz001N10p0p5 c3a --measure 1 --N 10 --p 0.5 --episodes 200000 --fixed-q-target exact --level-step 0.01 --tag fz001-p0p5 ) & pids=\"\$pids \$!\"
    ( rb fz001N10p0p7 c3a --measure 1 --N 10 --p 0.7 --episodes 200000 --fixed-q-target exact --level-step 0.01 --tag fz001-p0p7 ) & pids=\"\$pids \$!\"
    ( rb fz001N10p0p9 c3a --measure 1 --N 10 --p 0.9 --episodes 200000 --fixed-q-target exact --level-step 0.01 --tag fz001-p0p9 ) & pids=\"\$pids \$!\"
    ( rb fz001N10p0p99 c3a --measure 1 --N 10 --p 0.99 --episodes 200000 --fixed-q-target exact --level-step 0.01 --tag fz001-p0p99 ) & pids=\"\$pids \$!\"
    ( rb fz001N20p0p5 c3a --measure 1 --N 20 --p 0.5 --episodes 200000 --fixed-q-target exact --level-step 0.01 --tag fz001-p0p5 ) & pids=\"\$pids \$!\"
    ( rb fz001N20p0p7 c3a --measure 1 --N 20 --p 0.7 --episodes 200000 --fixed-q-target exact --level-step 0.01 --tag fz001-p0p7 ) & pids=\"\$pids \$!\"
    ( rb fz001N20p0p9 c3a --measure 1 --N 20 --p 0.9 --episodes 200000 --fixed-q-target exact --level-step 0.01 --tag fz001-p0p9 ) & pids=\"\$pids \$!\"
    ( rb fz001N20p0p99 c3a --measure 1 --N 20 --p 0.99 --episodes 200000 --fixed-q-target exact --level-step 0.01 --tag fz001-p0p99 ) & pids=\"\$pids \$!\"
    rc=0; for p in \$pids; do wait \$p || rc=1; done
    [ \$rc -eq 0 ] && touch $AE_RESULTS/DONE_RUNS
    exit \$rc
"
