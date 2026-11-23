#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=01:00:00 mem=8G
# HYPOTHESIS: owner H6 Q2 check. In pmt-qa-pdc-hl-c51-s1 every head (base too) has rank correlation ~0.02 with the
# rollout Q over 18 actions. If rollout noise (K = 6) makes up most of the measured spread over actions, the
# reliability (signal / measured variance) is low and the split-half GT rank correlation is near 0, so the check
# cannot rank actions; otherwise the heads truly do not rank actions. Reads the raw npz of every run_qa network so far.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase noise "test -f $AE_RESULTS/qa_noise.json" "
    source scripts/env_study2.sh
    nets=\$(cd \$S2/pmt/qa && ls -d pmt-final-* | tr '\n' ' ')
    echo nets: \$nets
    python -m pdc_mta.diag.qa_noise --raw-root \$S2/pmt/qa --nets \$nets --out $AE_RESULTS/qa_noise.json
"
