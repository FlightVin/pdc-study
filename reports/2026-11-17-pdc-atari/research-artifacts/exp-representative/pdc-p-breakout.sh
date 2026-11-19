#!/usr/bin/env bash
#EXP gpus=0 cpus=16 time=06:00:00 part=preempt mem=64G
# HYPOTHESIS: Step 4 probes F1–F3 on Breakout Step 2 checkpoints (PROJECT §4.3, CHECKLIST §6). Probe set: 20
# episodes of the mse seed-0 policy (eps 0.05, sticky 0.25), 6000 states, the same states for every arm.
# Runs after pdc-s2-breakout-a (afterany); each phase checks its own inputs.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export CK="$PROJ_DATA/ckpt"
export PROBE="$PROJ_DATA/probes/breakout-mse-s0.pkl"
phase build "test -f $PROBE" "
    source scripts_env.sh
    export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu
    test -f \$CK/pdc-s2-breakout-a/dqn-Breakout-s0-k4-st0.25/params.pkl || { echo 'missing ref ckpt'; exit 1; }
    mkdir -p \$(dirname \$PROBE)
    python -m pdc.probes build --game Breakout --ref-ckpt \$CK/pdc-s2-breakout-a/dqn-Breakout-s0-k4-st0.25/params.pkl \
        --ref-arm mse --ref-seed 0 --episodes 20 --n-states 6000 --out \$PROBE.tmp && mv \$PROBE.tmp \$PROBE
"
phase eval "test -f $AE_RESULTS/probes-s2.json" "
    source scripts_env.sh
    export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu
    cks=''
    for t in pdc-s2-breakout-a/dqn-Breakout-s0-k4-st0.25 pdc-s2-breakout-a/dqn-Breakout-s1-k4-st0.25 \
             pdc-s2-breakout-b/dqn-Breakout-s2-k4-st0.25 pdc-s2-breakout-b/dqn-Breakout-s012-k1-st0.25; do
      test -f \$CK/\$t/params.pkl || { echo \"missing \$t\"; exit 1; }
      cks=\"\$cks \$CK/\$t/params.pkl\"
    done
    python -m pdc.probes eval --probe \$PROBE --ckpts \$cks --out \$AE_RESULTS/probes-s2.json.tmp \
        > \$AE_RESULTS/probes-s2.log 2>&1 && mv \$AE_RESULTS/probes-s2.json.tmp \$AE_RESULTS/probes-s2.json
"
