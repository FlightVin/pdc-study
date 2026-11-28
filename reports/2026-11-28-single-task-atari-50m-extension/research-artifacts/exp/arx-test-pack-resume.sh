#!/usr/bin/env bash
#EXP gpus=1 cpus=8 time=06:00:00 part=preempt mem=80G constraint=VRAM_48GB|VRAM_80GB|VRAM_96GB|VRAM_141GB exclude=babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32,babel-m5-32,babel-o9-28
# HYPOTHESIS: TEST (not production; study "arx" preflight Pass 3/4). Three packed runs covering the new run families
# (Pong pdc plain, Pong c51 layernorm, Pong pdc layernorm; seed 1) with the production configuration, stopped at 600k
# steps, in a separate test root. The orchestrator forces a requeue after the 250k checkpoints; the job must resume
# from its checkpoint with identical counters and no duplicated records. Also measures packed throughput.
phase train "test -f /data/user_data/\$USER/pdc-study/arx-validation/resume-pack/DONE" "
    source scripts/ars/env.sh
    mkdir -p /data/user_data/\$USER/pdc-study/arx-validation/resume-pack
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python scripts/ars/run_pack.py --run-root /data/user_data/\$USER/pdc-study/arx-validation/resume-pack \
        --label arx-test-pack-resume --runs Pong:pdc:plain:1,Pong:c51:layernorm:1,Pong:pdc:layernorm:1 \
        --impl fused --git-commit \$ARS_GIT_COMMIT --test-env-steps 600000 || rc=\$?
    echo \"run_pack exit \$rc\"
    if [ \$rc -eq 143 ]; then scontrol requeue \$SLURM_JOB_ID || true; sleep 900; fi
    [ \$rc -eq 0 ] && touch /data/user_data/\$USER/pdc-study/arx-validation/resume-pack/DONE
    exit \$rc
"
