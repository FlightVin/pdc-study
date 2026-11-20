#!/usr/bin/env bash
#EXP gpus=1 cpus=1 time=00:20:00 part=preempt mem=4G
# HYPOTHESIS: none (data movement). Bring report 00's figures home under the harvest cap (G1 audit row R04): the
# variant-C PDC ladder heat maps (tabular κ = 1 and κ = 0.01, MLP) and the Part B figures of measurements 1–3, copied
# from $S2/p1d/analysis (written by p1d-ab-analyze). About 0.7 MB. The GPU is unused.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export A="$PROJ_DATA/study2/p1d/analysis"
phase figs "test -f $AE_RESULTS/figs/DONE" "
    mkdir -p $AE_RESULTS/figs
    for f in partA/tab_k1/ladder_tabular_C_pdc_hlc51_L8.png partA/tab_k1/ladder_tabular_C_pdc_mseqr_L8.png \\
             partA/tab_k001/ladder_tabular_C_pdc_mseqr_L8.png partA/mlpC200k/ladder_mlp_C_pdc_hlc51_L8.png \\
             partB/m1_gap_N10.png partB/m1_gap_N20.png partB/m2_disc.png partB/m2_commit.png partB/m3_coin.png; do
        cp \$A/\$f $AE_RESULTS/figs/\$(echo \$f | tr / _)
    done
    du -sk $AE_RESULTS/figs
    touch $AE_RESULTS/figs/DONE
"
