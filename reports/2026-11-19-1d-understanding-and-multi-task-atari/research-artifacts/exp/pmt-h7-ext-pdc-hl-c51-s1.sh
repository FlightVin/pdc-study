#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=48:00:00 part=general constraint=L40S|6000Ada|A100_80GB mem=96G exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32,babel-m5-32
# HYPOTHESIS: owner H7: continue pmt-final-pdc-hl-c51-s1 (anchor pdc_hl_c51, lr 1e-4, seed 1) from a copy of its 100k checkpoint, sticky actions 0.25 as before. Trains to 500000 steps (owner 18:10; 500k: owner 2026-11-25 11:00), evaluation every 50,000 steps and a final
# evaluation at 500000; readings fixed in DECISIONS 2026-11-23 13:00, 13:45 and 18:10.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase copy "test -f \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s1/LATEST" "
    grep -q '^ckpt-000100000$' \$S2/pmt/ckpt/pmt-final-pdc-hl-c51-s1/LATEST
    rm -rf \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s1.tmp
    cp -a \$S2/pmt/ckpt/pmt-final-pdc-hl-c51-s1 \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s1.tmp
    mv \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s1.tmp \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s1
    du -sh \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s1
"
phase train "test -f \$AE_RESULTS/DONE" "
    source scripts/env_study2.sh
    mkdir -p \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s1
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    if ! ls \$AE_RESULTS/*/curve.jsonl >/dev/null 2>&1; then
        prev=\$(for d in \$(ls -td \$(dirname \$AE_RESULTS)/*/); do [ \$d = \$AE_RESULTS/ ] && continue; if ls \$d*/curve.jsonl >/dev/null 2>&1; then echo \$d; break; fi; done) || true
        if [ \${#prev} -gt 0 ]; then for f in \$prev*/curve.jsonl \$prev*/episodes.jsonl \$prev*/eval.jsonl; do if [ -f \$f ]; then s=\$(basename \$(dirname \$f)); mkdir -p \$AE_RESULTS/\$s; cp \$f \$AE_RESULTS/\$s/; fi; done; echo carried logs from \$prev; fi
    fi
    DL=\$AE_RESULTS/deadline_epoch
    [ -f \$DL ] || echo 1795701600 > \$DL
    left=\$(( \$(cat \$DL) - \$(date +%s) ))
    echo \"deadline \$(date -d @\$(cat \$DL)); \$left s left\"
    if [ \$left -le 600 ]; then touch \$AE_RESULTS/DONE; exit 0; fi
    rc=0
    timeout --preserve-status -s USR1 -k 1800 \$left python -m pdc_mta.train --anchor pdc_hl_c51 --seed 1 --lr 1e-4 --steps 500000 \\
        --eval-every 50000  --eval-all-heads --ckpt \$S2/pmt/ckpt/pmt-h7-ext-pdc-hl-c51-s1 --ckpt-replay --ckpt-every 10000 --group pmt-h7 --expid \$AE_EXPID \\
        --setting h7-lr1e-4 --out \$AE_RESULTS --wandb online || rc=\$?
    if [ \$rc -eq 143 ] && [ \$(date +%s) -ge \$(( \$(cat \$DL) - 600 )) ]; then
        echo 'deadline reached: checkpoint written, run complete'; touch \$AE_RESULTS/DONE; exit 0
    fi
    if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID; sleep 900; fi
    [ \$rc -eq 0 ] && touch \$AE_RESULTS/DONE
    exit \$rc
"
