#!/usr/bin/env bash
#EXP gpus=1 cpus=4 time=01:30:00 part=general mem=24G
# HYPOTHESIS: [E3: general GPU allocation, CPU only: CUDA hidden, JAX_PLATFORMS=cpu] Phase 1 analysis of the finished
# Part A and Part B runs (project.md §5.2 "Figures", §5.3; DECISIONS 2026-11-20 04:28, 04:29, 04:36):
#  1. analyze_partA figures/tables: tabular κ 1 (5 variants), tabular κ 0.01 control, MLP stage on C (200k);
#  2. R7 convergence at the final budget (0.9 T → T) for every reported run, incl. the 40k pilot on C, with a
#     self-check against each run's selection_metric_final;
#  3. variant T Monte Carlo check on the [-10, 10] bulk (registered rule, DECISIONS 2026-11-19 23:53), 10^6 episodes;
#  4. analyze_partB on measurements 1-3 (KM medians, censored shares, §4.5 reproduction, coin-path shares).
# All outputs go to $S2/p1d/analysis/; tables and figures are copied to $AE_RESULTS up to 1,800 KB (harvest cap).
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
export TAB="$S2/p1d/tab200_results/7447e41-2626ec558803"
export AN="$S2/p1d/analysis"

phase stage "test -f $AN/inputs/STAGED" "
    mkdir -p \$AN/inputs/mlpC200k \$AN/inputs/pilotC40k \$AN/inputs/partB
    rsync -a \$HOME/ae-pdc/results/p1d-a-mlp-C/8ff0f05-f08b89ed0d6f/mlp200k/ \$AN/inputs/mlpC200k/
    rsync -a \$HOME/ae-pdc/results/p1d-a-tabg-C/*/ \$AN/inputs/pilotC40k/
    rsync -a \$HOME/ae-pdc/results/p1d-b-m2/8ff0f05-c4863fee54a4/m2/ \$AN/inputs/partB/
    for d in \$HOME/ae-pdc/results/p1d-b-m13/*/m1 \$HOME/ae-pdc/results/p1d-b-m13/*/m3; do
        if [ -d \"\$d\" ]; then rsync -a \"\$d\"/ \$AN/inputs/partB/; fi
    done
    ls -R \$AN/inputs > \$AN/inputs/LISTING.txt
    touch \$AN/inputs/STAGED
"

phase partA "test -f $AN/partA/DONE" "
    source scripts/env_study2.sh
    mkdir -p \$AN/partA
    python -m pdc_toy1d.analyze_partA --stage tabular --figs \$AN/partA/tab_k1 \
        --in \$TAB/D/partA \$TAB/C/partA \$TAB/S/partA \$TAB/G/partA \$TAB/T/partA
    python -m pdc_toy1d.analyze_partA --stage tabular --figs \$AN/partA/tab_k001 \
        --in \$TAB/D/partA_k001 \$TAB/C/partA_k001 \$TAB/S/partA_k001 \$TAB/G/partA_k001 \$TAB/T/partA_k001
    python -m pdc_toy1d.analyze_partA --stage mlp --figs \$AN/partA/mlpC200k --in \$AN/inputs/mlpC200k
    touch \$AN/partA/DONE
"

phase conv "test -f $AN/convergence/DONE" "
    source scripts/env_study2.sh
    mkdir -p \$AN/convergence
    { echo '## Tabular, κ 1 (200k, one extension to 400k)'; \
      python scripts/study2/partA_convergence.py \$TAB/D/partA \$TAB/C/partA \$TAB/S/partA \$TAB/G/partA \$TAB/T/partA; \
      echo; echo '## Tabular, κ 0.01 control'; \
      python scripts/study2/partA_convergence.py \$TAB/D/partA_k001 \$TAB/C/partA_k001 \$TAB/S/partA_k001 \$TAB/G/partA_k001 \$TAB/T/partA_k001; \
      echo; echo '## Tabular pilot, variant C (20k, one extension to 40k)'; \
      python scripts/study2/partA_convergence.py \$(find \$AN/inputs/pilotC40k -name 'report_tabular_C_*.json' -printf '%h\n' | sort -u); \
      echo; echo '## MLP stage, variant C (200k)'; \
      python scripts/study2/partA_convergence.py --stage mlp \$AN/inputs/mlpC200k; } > \$AN/convergence/convergence.md
    touch \$AN/convergence/DONE
"

phase tclip "test -f $AN/tclip/DONE" "
    source scripts/env_study2.sh
    mkdir -p \$AN/tclip
    python scripts/study2/t_mc_check.py 10 1000000 > \$AN/tclip/t_clip10_1e6.txt
    touch \$AN/tclip/DONE
"

phase partB "test -f $AN/partB/DONE" "
    source scripts/env_study2.sh
    mkdir -p \$AN/partB
    python -m pdc_toy1d.explore.analyze_partB --in \$AN/inputs/partB --report \$AN/partB --boot 2000
    touch \$AN/partB/DONE
"

phase collect "test -f $AE_RESULTS/COLLECTED" "
    cd \$AN
    find . -type f \\( -name '*.md' -o -name '*.json' -o -name '*.txt' \\) ! -path './inputs/*' -printf '%P\n' | sort > \$AN/text.lst
    { find . -type f -name 'distance_vs_state_*.png' -printf '%P\n'; find partB -type f -name '*.png' -printf '%P\n'; \
      find . -type f -name 'ladder_*_C_*.png' -printf '%P\n'; find . -type f -name '*.png' -printf '%P\n'; } \
      | awk '!seen[\$0]++' > \$AN/png.lst
    tot=0
    while read -r f; do mkdir -p $AE_RESULTS/\$(dirname \"\$f\"); cp \"\$f\" $AE_RESULTS/\"\$f\"; \
        tot=\$((tot + \$(du -k --apparent-size \"\$f\" | cut -f1))); done < \$AN/text.lst
    : > $AE_RESULTS/NOT_COPIED.txt
    while read -r f; do s=\$(du -k --apparent-size \"\$f\" | cut -f1)
        if [ \$((tot + s)) -le 1800 ]; then mkdir -p $AE_RESULTS/\$(dirname \"\$f\"); cp \"\$f\" $AE_RESULTS/\"\$f\"; tot=\$((tot + s));
        else echo \"\$s KB \$f\" >> $AE_RESULTS/NOT_COPIED.txt; fi
    done < \$AN/png.lst
    echo \"copied \$tot KB; the rest stays in \\\$S2/p1d/analysis\" >> $AE_RESULTS/NOT_COPIED.txt
    touch $AE_RESULTS/COLLECTED
"
