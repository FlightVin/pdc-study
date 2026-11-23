#!/usr/bin/env bash
# Owner H7 recipes (2026-11-23). Resume: copy the 100k checkpoint folder (kept untouched) and continue training.
# Usage: exp/make_h7.sh resume <anchor key: c51|hl|pdc_hl_c51> <seed> <steps>
#        exp/make_h7.sh nosticky <anchor key: c51|hl> <seed> <steps>
set -euo pipefail
MODE=$1; A=$2; S=$3; N=$4
EXCL="babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32"
AH=""; [ "$A" = pdc_hl_c51 ] && AH="--eval-all-heads"
D=${A//_/-}
if [ "$MODE" = resume ]; then
  SRCN=pmt-final-$D${A/#c51/-lr1e-4}-s$S; [ "$A" = c51 ] || SRCN=pmt-final-$D-s$S
  E=pmt-h7-ext-$D-s$S
  cat > "$(dirname "$0")/$E.sh" <<EOT
#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=47:50:00 part=general constraint=L40S|6000Ada|A100_80GB mem=96G exclude=$EXCL
# HYPOTHESIS: owner H7: continue $SRCN (anchor $A, lr 1e-4, seed $S) from its 100k checkpoint to $N joint steps, sticky
# actions 0.25 as before; evaluation every 50,000 steps. Tests whether the 100k ranking (c51 − hl +0.166; pdc-hl-c51 − hl
# +0.101) narrows, holds or grows with more data (readings fixed in DECISIONS 2026-11-23 13:00).
export PROJ_DATA="/data/user_data/\$USER/pdc-study"
export S2="\$PROJ_DATA/study2"
phase copy "test -f \\\$S2/pmt/ckpt/$E/LATEST" "
    grep -q '^ckpt-000100000\$' \\\$S2/pmt/ckpt/$SRCN/LATEST
    rm -rf \\\$S2/pmt/ckpt/$E.tmp
    cp -a \\\$S2/pmt/ckpt/$SRCN \\\$S2/pmt/ckpt/$E.tmp
    mv \\\$S2/pmt/ckpt/$E.tmp \\\$S2/pmt/ckpt/$E
    du -sh \\\$S2/pmt/ckpt/$E
"
phase train "test -f \\\$AE_RESULTS/DONE" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python -m pdc_mta.train --anchor $A --seed $S --lr 1e-4 --steps $N --eval-every 50000 $AH \\\\
        --ckpt \\\$S2/pmt/ckpt/$E --ckpt-replay --ckpt-every 10000 --group pmt-h7 --expid \\\$AE_EXPID \\\\
        --setting ext-lr1e-4 --out \\\$AE_RESULTS --wandb online || rc=\\\$?
    if [ \\\$rc -eq 143 ]; then scontrol requeue \\\$SLURM_JOB_ID; sleep 900; fi
    [ \\\$rc -eq 0 ] && touch \\\$AE_RESULTS/DONE
    exit \\\$rc
"
EOT
else
  E=pmt-h7-nosticky-$D-s$S
  cat > "$(dirname "$0")/$E.sh" <<EOT
#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=47:50:00 part=general constraint=L40S|6000Ada|A100_80GB mem=96G exclude=$EXCL
# HYPOTHESIS: owner H7 control: anchor $A, lr 1e-4, seed $S, from scratch with sticky actions OFF and up to 30 random
# no-ops at reset (training and evaluation), to $N joint steps or the 48 h wall; evaluation every 50,000 steps. Does
# c51 stay clearly above hl without stochastic dynamics? (readings fixed in DECISIONS 2026-11-23 13:00).
export PROJ_DATA="/data/user_data/\$USER/pdc-study"
export S2="\$PROJ_DATA/study2"
phase train "test -f \\\$AE_RESULTS/DONE" "
    source scripts/env_study2.sh
    mkdir -p \\\$S2/pmt/ckpt/\\\$AE_EXPID
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python -m pdc_mta.train --anchor $A --seed $S --lr 1e-4 --steps $N --eval-every 50000 --sticky 0 --noop-max 30 \\\\
        --ckpt \\\$S2/pmt/ckpt/\\\$AE_EXPID --ckpt-replay --ckpt-every 10000 --group pmt-h7 --expid \\\$AE_EXPID \\\\
        --setting nosticky-lr1e-4 --out \\\$AE_RESULTS --wandb online || rc=\\\$?
    if [ \\\$rc -eq 143 ]; then scontrol requeue \\\$SLURM_JOB_ID; sleep 900; fi
    [ \\\$rc -eq 0 ] && touch \\\$AE_RESULTS/DONE
    exit \\\$rc
"
EOT
fi
echo "$E"
