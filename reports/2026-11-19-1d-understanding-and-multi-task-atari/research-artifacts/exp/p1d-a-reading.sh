#!/usr/bin/env bash
#EXP gpus=1 cpus=8 time=02:00:00 part=general mem=48G
# HYPOTHESIS: [E3: general GPU allocation] Part A reading checks and the MLP selection-robustness control
# (report 00 §6.3–§6.5; DECISIONS 2026-11-20 02:59 "MLP selection noise", 05:31).
#  1. reading (CPU only): A2 per-state form on C; A4 W1 = MAD for MSE; A6 base mean error per swept step size.
#  2. mlpnbr (JAX on the GPU, as p1d-a-mlp-C): for every MLP learner (κ 1 and the κ 0.01 control), the 10 reporting
#     seeds at the two swept step sizes next to the R5 choice, same budget and seeds as the reported run. Reason: the
#     end-point metric is noisy (chosen lr often a one-point dip; PDC MSE+QR L4 at κ 0.01 is bimodal: 4/10 seeds at
#     0.15, 6/10 at 0.003–0.008), so the report shows how much each result depends on the step-size choice.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
export TAB="$S2/p1d/tab200_results/7447e41-2626ec558803"
export SW1="$HOME/ae-pdc/results/p1d-a-mlp-C/8ff0f05-f08b89ed0d6f/mlp200k"
export SW0="$HOME/ae-pdc/results/p1d-a-mlp-C-k001g/31c30f0-8b62938af04b/mlp200k_k001"
phase reading "test -f $AE_RESULTS/reading/partA_reading.md" "
    source scripts/env_study2.sh
    mkdir -p \$S2/p1d/analysis/reading $AE_RESULTS/reading
    env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python scripts/study2/partA_reading.py \
        --tab \$TAB --raw \$S2/p1d/raw --gt \$S2/p1d/gt200 --out \$S2/p1d/analysis/reading
    cp \$S2/p1d/analysis/reading/partA_reading.md \$S2/p1d/analysis/reading/partA_reading_a6.json $AE_RESULTS/reading/
"
phase mlpnbr "test -f $AE_RESULTS/mlpnbr/DONE" "
    source scripts/env_study2.sh
    mkdir -p $AE_RESULTS/mlpnbr
    for K in 1 0.01; do
        if [ \$K = 1 ]; then SW=\$SW1; LS='mse hlgauss c51 pc51 qr pdc_hlc51_L4 pdc_hlc51_L8 pdc_mseqr_L4 pdc_mseqr_L8';
        else SW=\$SW0; LS='qr pdc_mseqr_L4 pdc_mseqr_L8'; fi
        for L in \$LS; do
            NB=\$(python scripts/study2/lr_neighbours.py \$SW/sweep_mlp_C_\$L.json)
            for kv in \$NB; do
                side=\${kv%%=*}; lr=\${kv#*=}
                O=$AE_RESULTS/mlpnbr/k\${K}_\${L}_\${side}
                if [ -f \$O/report_mlp_C_\$L.json ]; then continue; fi
                mkdir -p \$O \$S2/p1d/raw/mlpnbr/k\${K}_\${L}_\${side}
                cp \$SW/sweep_mlp_C_\$L.json \$O/
                python -m pdc_toy1d.run_partA --variant C --stage mlp --phase report --learners \$L --kappa \$K --lr \$lr \
                    --gt \$S2/p1d/gtmlp/gt_C.npz --out \$O --raw \$S2/p1d/raw/mlpnbr/k\${K}_\${L}_\${side}
                mv \$O/report_mlp_C_\$L.npz \$S2/p1d/raw/mlpnbr/k\${K}_\${L}_\${side}/agg_report_mlp_C_\$L.npz
            done
        done
    done
    touch $AE_RESULTS/mlpnbr/DONE
"
