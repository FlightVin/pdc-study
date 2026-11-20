#!/usr/bin/env bash
#EXP gpus=0 cpus=1 time=90:00:00 mem=2G
# HYPOTHESIS: none (infrastructure). project.md §6.8 item 3: log /data/user_data usage every 3 h until Mon 11:00.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
phase dulog "test -f $AE_RESULTS/DONE" "
    mkdir -p \$PROJ_DATA/study2/du-log
    end=\$(date -d '2026-11-23 11:30' +%s)
    while [ \$(date +%s) -lt \$end ]; do
      { date '+%Y-%m-%d %H:%M'; df -h /data/user_data/\$USER | tail -1; du -sh \$PROJ_DATA/* 2>/dev/null; } 2>&1 | sed s/\$USER/USER/g >> \$PROJ_DATA/study2/du-log/du.log
      cp \$PROJ_DATA/study2/du-log/du.log $AE_RESULTS/du.log
      sleep 10800
    done
    touch $AE_RESULTS/DONE
"
