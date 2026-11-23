#!/usr/bin/env bash
# Owner H7 recipes (2026-11-23, revised 13:50: no step cap; each run trains until a deadline 47 h after its first start,
# then checkpoints and stops cleanly; Slurm wall 48 h as a backstop).
# Usage: exp/make_h7.sh resume   <anchor: c51|hl|pdc_hl_c51> <seed>   (continue from a copy of the 100k final checkpoint)
#        exp/make_h7.sh nosticky <anchor: c51|hl> <seed>              (fresh, sticky 0, up to 30 no-ops)
#        exp/make_h7.sh pdc3     <seed>                               (fresh pdc_hl_c51 with 3-step levels, level_n 3)
set -euo pipefail
MODE=$1; A=${2:-}; S=${3:-}
EXCL="babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32,babel-m5-32"
STEPS=10000000
case $MODE in
  resume) D=${A//_/-}; if [ "$A" = c51 ]; then SRCN=pmt-final-c51-lr1e-4-s$S; else SRCN=pmt-final-$D-s$S; fi
          E=pmt-h7-ext-$D-s$S; EXTRA=""; CK="\\\$S2/pmt/ckpt/$E"
          HYP="continue $SRCN (anchor $A, lr 1e-4, seed $S) from a copy of its 100k checkpoint, sticky actions 0.25 as before";;
  nosticky) D=${A//_/-}; E=pmt-h7-nosticky-$D-s$S; EXTRA="--sticky 0 --noop-max 30"; CK="\\\$S2/pmt/ckpt/\\\$AE_EXPID"
          HYP="anchor $A, lr 1e-4, seed $S, from scratch with sticky actions OFF and up to 30 random no-ops (training and evaluation)";;
  pdc3)   S=$A; A=pdc_hl_c51; E=pmt-h7-pdc3step-s$S; EXTRA="--level-n 3"; CK="\\\$S2/pmt/ckpt/\\\$AE_EXPID"
          HYP="anchor pdc_hl_c51, lr 1e-4, seed $S, from scratch with 3-step PDC levels (level k = 3 rewards + gamma^3 x level k-1 at s_3), sticky 0.25";;
  *) echo "unknown mode $MODE" >&2; exit 2;;
esac
{
cat <<EOT
#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=48:00:00 part=general constraint=L40S|6000Ada|A100_80GB mem=96G exclude=$EXCL
# HYPOTHESIS: owner H7: $HYP. Trains until 47 h after its first start (no step cap), evaluation every 50,000 steps;
# readings fixed in DECISIONS 2026-11-23 13:00 and 13:50.
export PROJ_DATA="/data/user_data/\$USER/pdc-study"
export S2="\$PROJ_DATA/study2"
EOT
if [ "$MODE" = resume ]; then
cat <<EOT
phase copy "test -f \\\$S2/pmt/ckpt/$E/LATEST" "
    grep -q '^ckpt-000100000\$' \\\$S2/pmt/ckpt/$SRCN/LATEST
    rm -rf \\\$S2/pmt/ckpt/$E.tmp
    cp -a \\\$S2/pmt/ckpt/$SRCN \\\$S2/pmt/ckpt/$E.tmp
    mv \\\$S2/pmt/ckpt/$E.tmp \\\$S2/pmt/ckpt/$E
    du -sh \\\$S2/pmt/ckpt/$E
"
EOT
fi
cat <<EOT
phase train "test -f \\\$AE_RESULTS/DONE" "
    source scripts/env_study2.sh
    mkdir -p $CK
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    DL=\\\$AE_RESULTS/deadline_epoch
    [ -f \\\$DL ] || echo \\\$(( \\\$(date +%s) + 169200 )) > \\\$DL
    left=\\\$(( \\\$(cat \\\$DL) - \\\$(date +%s) ))
    echo \"deadline \\\$(date -d @\\\$(cat \\\$DL)); \\\$left s left\"
    if [ \\\$left -le 600 ]; then touch \\\$AE_RESULTS/DONE; exit 0; fi
    rc=0
    timeout --preserve-status -s USR1 -k 1800 \\\$left python -m pdc_mta.train --anchor $A --seed $S --lr 1e-4 --steps $STEPS \\\\
        --eval-every 50000 $EXTRA --ckpt $CK --ckpt-replay --ckpt-every 10000 --group pmt-h7 --expid \\\$AE_EXPID \\\\
        --setting h7-lr1e-4 --out \\\$AE_RESULTS --wandb online || rc=\\\$?
    if [ \\\$rc -eq 143 ] && [ \\\$(date +%s) -ge \\\$(( \\\$(cat \\\$DL) - 600 )) ]; then
        echo 'deadline reached: checkpoint written, run complete'; touch \\\$AE_RESULTS/DONE; exit 0
    fi
    if [ \\\$rc -eq 143 ]; then scontrol requeue \\\$SLURM_JOB_ID; sleep 900; fi
    [ \\\$rc -eq 0 ] && touch \\\$AE_RESULTS/DONE
    exit \\\$rc
"
EOT
} > "$(dirname "$0")/$E.sh"
echo "$E"
