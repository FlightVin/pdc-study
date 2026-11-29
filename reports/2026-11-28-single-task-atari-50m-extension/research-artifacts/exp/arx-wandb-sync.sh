#!/usr/bin/env bash
#EXP gpus=0 cpus=2 time=7-00:00:00 mem=8G
# HYPOTHESIS: NOT an experiment (study "arx", incident I-X5). Sidecar W&B uploader: mirrors the phase-1 runs' final
# metric records to W&B project RL-experiments/pdc-study, group arx, every 15 minutes. Read-only on run directories
# and the 10M milestone; state in $ARX/wandb_sync/. Uses the existing venv2 (wandb 0.31.1); the production venv is not
# touched. Stop it by creating $ARX/wandb_sync/STOP. Phase 2 is added (--phases 1,2) only after phase 2 launches.
phase sync "test -f /data/user_data/\$USER/pdc-study/arx/wandb_sync/STOP" "
    source scripts/ars/env.sh
    /data/user_data/\$USER/pdc-study/venv2/bin/python -I scripts/ars/wandb_sync.py \
        --manifest reports/2026-11-28-single-task-atari-50m-extension/research-artifacts/run_manifest.json \
        --arx \$ARX --ars \$ARS --phases 1 --loop-minutes 15 --max-hours 166
"
