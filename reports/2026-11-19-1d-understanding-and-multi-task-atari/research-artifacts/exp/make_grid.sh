#!/usr/bin/env bash
# Generate the grid recipes (project.md §6.5, H1 C5): 6 anchors × lr {3e-5, 1e-4, 3e-4}, seed 0.
# Usage: exp/make_grid.sh <steps> <pool: general|preempt> <anchor> [<anchor> ...]
set -euo pipefail
STEPS=$1; POOL=$2; shift 2
EXC=$(grep '^AE_DBG_EXCLUDE' "$(dirname "$0")/../config.sh" | cut -d'"' -f2)
for A in "$@"; do
  case $A in pdc_*) T=22:00:00;; *) T=17:00:00;; esac
  for LR in 3e-5 1e-4 3e-4; do
    E=pmt-grid-${A//_/-}-lr${LR}
    if [ "$POOL" = general ]; then HDR="gpus=1 cpus=16 time=$T part=general constraint=L40S|6000Ada|A100_80GB mem=96G exclude=$EXC"; CKR=""
    else HDR="gpus=1 cpus=16 time=$T part=preempt constraint=L40S|6000Ada|A100_80GB mem=96G exclude=$EXC"; CKR="--ckpt-replay"; fi
    cat > "$(dirname "$0")/$E.sh" <<EOF
#!/usr/bin/env bash
#EXP $HDR
# HYPOTHESIS: grid point (project.md §6.5; H1 C5): anchor $A, lr $LR, seed 0, $STEPS steps; selection by IQM of HNS
# (training return, last 10 %) with the tie rule (margin 0.0087). Evaluations every 25,000 steps (value bias).
export PROJ_DATA="/data/user_data/\$USER/pdc-study"
export S2="\$PROJ_DATA/study2"
phase train "test -f \$AE_RESULTS/DONE" "
    source scripts/env_study2.sh
    mkdir -p \\\$S2/pmt/ckpt/\$AE_EXPID
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python -m pdc_mta.train --anchor $A --seed 0 --lr $LR --steps $STEPS --eval-every 25000 \\\\
        --ckpt \\\$S2/pmt/ckpt/\$AE_EXPID $CKR --ckpt-every 10000 --group pmt-grid --expid \$AE_EXPID \\\\
        --setting lr$LR --out \$AE_RESULTS --wandb online || rc=\\\$?
    if [ \\\$rc -eq 143 ]; then scontrol requeue \\\$SLURM_JOB_ID; sleep 900; fi
    [ \\\$rc -eq 0 ] && touch \$AE_RESULTS/DONE
    exit \\\$rc
"
EOF
    echo "$E ($POOL)"
  done
done
