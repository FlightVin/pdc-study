#!/usr/bin/env bash
# Generate the final-run recipes (project.md §6.6; H1 C1, C8): one anchor, its selected lr, seeds 1–3 (or given), 100k.
# Usage: [TAG=<suffix>] exp/make_finals.sh <steps> <general|preempt> <anchor> <lr> [seed ...]  (TAG adds -<suffix> to the expid; 2026-11-22 owner H5)
# PDC anchors also evaluate every level head at the FINAL evaluation point only (--eval-all-heads; audit 1
# resolution; train.py evaluate(); comment corrected 2026-11-21 06:27: it said "at each evaluation point").
set -euo pipefail
STEPS=$1; POOL=$2; A=$3; LR=$4; shift 4
SEEDS=${*:-1 2 3}
EXC=$(grep '^AE_DBG_EXCLUDE' "$(dirname "$0")/../config.sh" | cut -d'"' -f2)
case $A in pdc_*) T=30:00:00; EXTRA="--eval-all-heads";; *) T=17:00:00; EXTRA="";; esac
for S in $SEEDS; do
  E=pmt-final-${A//_/-}${TAG:+-$TAG}-s$S
  if [ "$POOL" = general ]; then CKR=""; else CKR="--ckpt-replay"; fi
  cat > "$(dirname "$0")/$E.sh" <<EOT
#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=$T part=$POOL constraint=L40S|6000Ada|A100_80GB mem=96G exclude=$EXC
# HYPOTHESIS: final run (project.md §6.6; H1 C1): anchor $A at its selected lr $LR, seed $S, $STEPS steps. Reported
# metric: IQM of HNS on the final seeds with a stratified-bootstrap 95 % interval; per-game wins. Evaluations every
# 25,000 steps (value bias$( [ -n "$EXTRA" ] && echo "; every head evaluated"))).
export PROJ_DATA="/data/user_data/\$USER/pdc-study"
export S2="\$PROJ_DATA/study2"
phase train "test -f \$AE_RESULTS/DONE" "
    source scripts/env_study2.sh
    mkdir -p \\\$S2/pmt/ckpt/\$AE_EXPID
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python -m pdc_mta.train --anchor $A --seed $S --lr $LR --steps $STEPS --eval-every 25000 $EXTRA \\\\
        --ckpt \\\$S2/pmt/ckpt/\$AE_EXPID $CKR --ckpt-every 10000 --group pmt-final --expid \$AE_EXPID \\\\
        --setting lr$LR --out \$AE_RESULTS --wandb online || rc=\\\$?
    if [ \\\$rc -eq 143 ]; then scontrol requeue \\\$SLURM_JOB_ID; sleep 900; fi
    [ \\\$rc -eq 0 ] && touch \$AE_RESULTS/DONE
    exit \\\$rc
"
EOT
  echo "$E ($POOL)"
done
