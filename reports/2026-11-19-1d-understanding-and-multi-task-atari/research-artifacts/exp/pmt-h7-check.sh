#!/usr/bin/env bash
#EXP gpus=0 cpus=1 time=00:20:00 mem=2G
# HYPOTHESIS: none (pre-flight for owner H7). Read-only: for the six 100k checkpoints to be resumed, print LATEST, the
# manifest's has_replay and count, the folder size, and the free space on /data/user_data.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase check "test -f $AE_RESULTS/check.txt" "
    {
    df -h /data/user_data/\$USER | tail -1
    for e in c51-lr1e-4 hl pdc-hl-c51; do for s in 1 2; do
      d=\$S2/pmt/ckpt/pmt-final-\$e-s\$s
      L=\$(cat \$d/LATEST 2>/dev/null || echo MISSING)
      m=\$d/\$L/manifest.json
      hr=\$(python3 -c \"import json;d=json.load(open('\$m'));print(d.get('has_replay'),d.get('count'),d.get('step', d.get('host',{}).get('step','?')))\" 2>&1 | tail -1)
      echo \"pmt-final-\$e-s\$s LATEST=\$L has_replay,count,step=\$hr size=\$(du -sh \$d 2>/dev/null | cut -f1) chunks=\$(ls \$d | grep -c frames-)\"
    done; done
    } 2>&1 | sed \"s/\$USER/USER/g\" > $AE_RESULTS/check.txt
    cat $AE_RESULTS/check.txt
"
