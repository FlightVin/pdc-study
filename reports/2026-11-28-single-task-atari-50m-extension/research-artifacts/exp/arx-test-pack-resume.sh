#!/usr/bin/env bash
#EXP gpus=1 cpus=8 time=06:00:00 part=preempt mem=80G constraint=VRAM_48GB|VRAM_80GB|VRAM_96GB|VRAM_141GB exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32,babel-m5-32,babel-o9-28
# HYPOTHESIS: TEST (not production; study "arx" preflight Pass 3). Three packed runs covering the new run families
# (Breakout pdc plain, c51 layernorm, pdc layernorm; seed 1) with the production configuration and the production
# memory policy, stopped at 600k steps, in a separate test root that holds a copy of the common Breakout probe (so
# probes and evaluations run). The orchestrator interrupts the job twice: (1) a USR1 notice (graceful path: signal
# checkpoints, exit 143, self-requeue) and (2) a hard requeue (no checkpoint: restart from the last scheduled
# generation; outputs beyond it quarantined). The job must finish with consistent counters and no duplicated records.
phase train "test -f /data/user_data/\$USER/pdc-study/arx-validation/resume-pack/DONE" "
    source scripts/ars/env.sh
    T=/data/user_data/\$USER/pdc-study/arx-validation/resume-pack
    mkdir -p \$T/probes
    test -f \$T/probes/Breakout.npz || cp \$ARX/runs/probes/Breakout.npz \$T/probes/Breakout.npz
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python scripts/ars/run_pack.py --run-root \$T --label arx-test-pack-resume \
        --runs Breakout:pdc:plain:1,Breakout:c51:layernorm:1,Breakout:pdc:layernorm:1 \
        --impl fused --git-commit \$ARS_GIT_COMMIT --test-env-steps 600000 || rc=\$?
    echo \"run_pack exit \$rc\"
    if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID || true; sleep 900; fi
    [ \$rc -eq 0 ] && touch \$T/DONE
    exit \$rc
"
