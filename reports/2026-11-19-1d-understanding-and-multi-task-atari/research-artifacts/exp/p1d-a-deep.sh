#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=05:00:00 part=preempt constraint=L40S|6000Ada|A100_80GB mem=64G exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32
# HYPOTHESIS: owner amendment H3, Part A deep check (DECISIONS 2026-11-20 19:19; brief RA/briefs/p1d-deepA.md).
# Phases: V2 tests (gate) -> D error decomposition against exact fixed points + V1 independent W1 + V4 per-state
# tables -> S representation sensitivity (fixed points only) -> V3 bit-identical rerun of two report runs -> N runs
# at step size alpha/4 for 4x the updates (C51, PDC HL+C51 L8, QR k 0.01 on C) -> M MLP PDC MSE+QR L4 k 0.01, seeds
# 100-139 at R5 and its lower neighbour (JAX on the GPU). CPU work uses the GPU allocation's cores (rule E3).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
export TAB="$S2/p1d/tab200_results/7447e41-2626ec558803"
export SW0="$HOME/ae-pdc/results/p1d-a-mlp-C-k001g/31c30f0-8b62938af04b/mlp200k_k001"
phase tests "test -f $AE_RESULTS/deepA/v2_pytest.txt" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/deepA
    rc=0
    env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -m pytest -q tests/p1d/test_chain_gt.py tests/p1d/test_heads_learn.py \\
        tests/p1d/test_wdist.py tests/p1d/test_fixedpoint.py > $AE_RESULTS/deepA/v2_pytest.tmp 2>&1 || rc=\$?
    tail -40 $AE_RESULTS/deepA/v2_pytest.tmp
    [ \$rc -eq 0 ] || exit 1
    mv $AE_RESULTS/deepA/v2_pytest.tmp $AE_RESULTS/deepA/v2_pytest.txt
"
phase decompose "test -f $AE_RESULTS/deepA/D_DONE" "
    source scripts/env_study2.sh
    mkdir -p \$S2/p1d/raw/deepA
    env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pdc_toy1d.deep_partA --decompose --verify-w1 --per-state \\
        --gt-dir \$S2/p1d/gt200 --tables \"\$S2/p1d/raw/tab200_{V}{K}/report_tabular_{V}_{L}.npz\" \\
        --meta \"\$TAB/{V}/partA{K}/report_tabular_{V}_{L}.json\" --out $AE_RESULTS/deepA --raw \$S2/p1d/raw/deepA \\
        --tag main --workers 16 || exit 1
    touch $AE_RESULTS/deepA/D_DONE
"
phase sensitivity "test -f $AE_RESULTS/deepA/S_DONE" "
    source scripts/env_study2.sh
    env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pdc_toy1d.deep_partA --sensitivity \\
        --gt-dir \$S2/p1d/gt200 --out $AE_RESULTS/deepA --raw \$S2/p1d/raw/deepA --tag main --workers 16 || exit 1
    touch $AE_RESULTS/deepA/S_DONE
"
phase v3 "test -f $AE_RESULTS/deepA/V3_DONE" "
    source scripts/env_study2.sh
    for VL in C:c51 G:pdc_mseqr_L8; do
        V=\${VL%%:*}; L=\${VL#*:}
        O=\$S2/p1d/deepA/v3/\${V}_\${L}; R=\$S2/p1d/raw/deepA_v3/\${V}_\${L}; mkdir -p \$O \$R
        cp \$TAB/\$V/partA/sweep_tabular_\${V}_\${L}.json \$O/
        [ -f \$O/report_tabular_\${V}_\${L}.json ] || env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m pdc_toy1d.run_partA \\
            --variant \$V --stage tabular --phase report --init random --updates 200000 --learners \$L \\
            --gt \$S2/p1d/gt200/gt_\$V.npz --out \$O --raw \$R || exit 1
        python -m pdc_toy1d.deep_partA --compare \$S2/p1d/raw/tab200_\$V/report_tabular_\${V}_\${L}.npz \\
            \$R/report_tabular_\${V}_\${L}.npz --out $AE_RESULTS/deepA --tag v3_\${V}_\${L} || exit 1
    done
    touch $AE_RESULTS/deepA/V3_DONE
"
phase nruns "test -f $AE_RESULTS/deepA/N_DONE" "
    source scripts/env_study2.sh
    for LK in c51:1 pdc_hlc51_L8:1 qr:0.01; do
        L=\${LK%%:*}; K=\${LK#*:}; if [ \$K = 1 ]; then S=; else S=_k001; fi
        M=\$TAB/C/partA\$S/report_tabular_C_\$L.json
        LR=\$(python -c \"import json,sys; print(repr(json.load(open(sys.argv[1]))['lr'] / 4))\" \$M)
        UP=\$(python -c \"import json,sys; print(4 * int(json.load(open(sys.argv[1]))['updates']))\" \$M)
        O=\$S2/p1d/deepA/N/out\$S; R=\$S2/p1d/raw/deepA_N\$S; mkdir -p \$O \$R
        cp \$TAB/C/partA\$S/sweep_tabular_C_\$L.json \$O/
        echo \"N: \$L kappa \$K lr \$LR updates \$UP\"
        [ -f \$O/report_tabular_C_\$L.json ] || env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m pdc_toy1d.run_partA \\
            --variant C --stage tabular --phase report --init random --kappa \$K --learners \$L --lr \$LR \\
            --report-updates \$UP --gt \$S2/p1d/gt200/gt_C.npz --out \$O --raw \$R || exit 1
        cp \$O/report_tabular_C_\$L.json $AE_RESULTS/deepA/N_report_tabular_C_\${L}\$S.json
    done
    env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pdc_toy1d.deep_partA --decompose --variants C \\
        --runs c51,pdc_hlc51_L8,qr@0.01 --gt-dir \$S2/p1d/gt200 \\
        --tables \"\$S2/p1d/raw/deepA_N{K}/report_tabular_{V}_{L}.npz\" \\
        --meta \"\$S2/p1d/deepA/N/out{K}/report_tabular_{V}_{L}.json\" --out $AE_RESULTS/deepA --raw \$S2/p1d/raw/deepA \\
        --tag N --workers 16 || exit 1
    touch $AE_RESULTS/deepA/N_DONE
"
phase mlp "test -f $AE_RESULTS/deepA/M_DONE" "
    source scripts/env_study2.sh
    L=pdc_mseqr_L4; J=\$SW0/sweep_mlp_C_\$L.json
    R5=\$(python -c \"import json,sys; print(repr(json.load(open(sys.argv[1]))['chosen_lr']))\" \$J)
    LO=\$(python scripts/study2/lr_neighbours.py \$J | tr ' ' '\\n' | grep '^lo=' | cut -d= -f2)
    SEEDS=\$(python -c 'print(\",\".join(str(s) for s in range(100, 140)))')
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    for side in r5 lower; do
        if [ \$side = r5 ]; then lr=\$R5; else lr=\$LO; fi
        echo \"M: \$side lr \$lr\"
        O=$AE_RESULTS/deepA/m_\$side; R=\$S2/p1d/raw/deepA_M/\$side; mkdir -p \$O \$R
        cp \$J \$O/
        [ -f \$O/report_mlp_C_\$L.json ] || python -m pdc_toy1d.run_partA --variant C --stage mlp --phase report \\
            --learners \$L --kappa 0.01 --lr \$lr --rep-seeds \$SEEDS --gt \$S2/p1d/gtmlp/gt_C.npz --out \$O --raw \$R || exit 1
        if [ -f \$O/report_mlp_C_\$L.npz ]; then mv \$O/report_mlp_C_\$L.npz \$R/agg_report_mlp_C_\$L.npz; fi
        python -m pdc_toy1d.deep_partA --seed-profile \$R/report_mlp_C_\$L.npz --runs \$L@0.01 --out $AE_RESULTS/deepA \\
            --tag \$side || exit 1
    done
    du -sk $AE_RESULTS
    touch $AE_RESULTS/deepA/M_DONE
"
