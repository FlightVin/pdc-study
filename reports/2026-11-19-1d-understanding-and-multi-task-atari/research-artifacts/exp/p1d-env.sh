#!/usr/bin/env bash
#EXP gpus=0 cpus=8 time=03:00:00 mem=32G
# HYPOTHESIS: start-up checks (project.md §2.4, P1.0): PROJ_DATA inventory, build venv2, envpool/ale-py for the 26
# games, W&B login. No research result; infrastructure only.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
phase inventory "test -f $AE_RESULTS/proj_data_inventory.txt" "
    { date; df -h /data/user_data/\$USER | tail -1; echo '--- size per top-level entry';
      du -sh \$PROJ_DATA/* 2>&1; echo '--- file count per top-level entry';
      for d in \$PROJ_DATA/*; do printf '%s %s\n' \"\$(find \"\$d\" -type f 2>/dev/null | wc -l)\" \"\$d\"; done;
      echo '--- ckpt subfolders'; ls \$PROJ_DATA/ckpt 2>&1 | head -60; } 2>&1 | sed s/\$USER/USER/g > $AE_RESULTS/proj_data_inventory.txt
"
phase venv2 "test -f $AE_RESULTS/venv2_versions.txt" "
    bash scripts/study2/build_venv2.sh > $AE_RESULTS/venv2_build.log 2>&1
    cp \$PROJ_DATA/study2/venv2-freeze.txt $AE_RESULTS/venv2_freeze.txt
    tail -3 $AE_RESULTS/venv2_build.log | grep '^python ' > $AE_RESULTS/venv2_versions.txt || grep 'python 3' $AE_RESULTS/venv2_build.log | tail -1 > $AE_RESULTS/venv2_versions.txt
"
phase checks "test -f $AE_RESULTS/startup_checks.json" "
    source scripts/env_study2.sh
    python scripts/study2/startup_checks.py $AE_RESULTS/startup_checks.json
"
