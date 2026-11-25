#!/usr/bin/env bash
# Owner H7 recipes (2026-11-23; revised 18:10: every run trains to 400,000 steps and runs its final evaluation there
# (PDC: every level head too). Safety: a deadline 47 h after first start checkpoints and stops; Slurm wall 48 h).
# A resubmission resumes from the run's checkpoint; the train phase first carries curve/episodes/eval logs over from
# the previous results directory of the same expid, so the curves stay continuous.
# Usage: exp/make_h7.sh resume   <anchor: c51|hl|pdc_hl_c51> <seed>   (continue from a copy of the 100k final checkpoint)
#        exp/make_h7.sh nosticky <anchor: c51|hl> <seed>              (fresh, sticky 0, up to 30 no-ops)
#        exp/make_h7.sh pdc3     <seed>                               (fresh pdc_hl_c51 with 3-step levels, level_n 3)
set -euo pipefail
MODE=$1; A=${2:-}; S=${3:-}
EXCL="babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32,babel-m5-32"
STEPS=${H7_STEPS:-400000}
# Owner 2026-11-25 11:00: extend every run to H7_STEPS (500k), safety deadline at the fixed epoch H7_DEADLINE (Thu 09:00).
DLEXPR=${H7_DEADLINE:-"\\\$(( \\\$(date +%s) + 169200 ))"}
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
[ "$A" = pdc_hl_c51 ] && EXTRA="$EXTRA --eval-all-heads"
{
cat <<EOT
#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=48:00:00 part=general constraint=L40S|6000Ada|A100_80GB mem=96G exclude=$EXCL
# HYPOTHESIS: owner H7: $HYP. Trains to $STEPS steps (owner 18:10; 500k: owner 2026-11-25 11:00), evaluation every 50,000 steps and a final
# evaluation at $STEPS; readings fixed in DECISIONS 2026-11-23 13:00, 13:45 and 18:10.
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
    if ! ls \\\$AE_RESULTS/*/curve.jsonl >/dev/null 2>&1; then
        prev=\\\$(for d in \\\$(ls -td \\\$(dirname \\\$AE_RESULTS)/*/); do [ \\\$d = \\\$AE_RESULTS/ ] && continue; if ls \\\$d*/curve.jsonl >/dev/null 2>&1; then echo \\\$d; break; fi; done) || true
        if [ \\\${#prev} -gt 0 ]; then for f in \\\$prev*/curve.jsonl \\\$prev*/episodes.jsonl \\\$prev*/eval.jsonl; do if [ -f \\\$f ]; then s=\\\$(basename \\\$(dirname \\\$f)); mkdir -p \\\$AE_RESULTS/\\\$s; cp \\\$f \\\$AE_RESULTS/\\\$s/; fi; done; echo carried logs from \\\$prev; fi
    fi
    DL=\\\$AE_RESULTS/deadline_epoch
    [ -f \\\$DL ] || echo $DLEXPR > \\\$DL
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
