#!/usr/bin/env bash
# Study 3: run one or more independent learners in ONE Slurm job, each as its own process (no vmap packing:
# the dms-core bench showed vmap packing lowers aggregate throughput). Each learner resumes from its own checkpoint.
#
# Usage (inside an ae phase, with scripts/study3/env.sh sourced and $AE_RESULTS, $S3 set):
#   scripts/study3/run_group.sh NAME1 "ARGS1" [NAME2 "ARGS2" ...]
# NAME is the run name (e.g. dms-a-hl-breakout-s1); ARGS are the extra pdc_mta.train arguments of that run.
# Per run: --out $AE_RESULTS/NAME, --ckpt $S3/ckpt/NAME, --expid NAME; full log in $S3/logs/NAME.log (compute
# storage); the last 200 lines are copied to $AE_RESULTS/NAME/train.tail.log at exit. $AE_RESULTS/NAME/DONE marks a
# finished run, which is skipped on a requeue.
# Preemption: the ae preamble writes $AE_PREEMPT_FLAG on USR1; every trainer polls it, saves and exits 143.
# Exit status: 0 when every run is DONE; 143 when any run was preempted (caller requeues); otherwise the first
# other non-zero status (a real failure: the caller does NOT requeue).
set -u
[ $(( $# % 2 )) -eq 0 ] || { echo "run_group: need NAME ARGS pairs" >&2; exit 2; }
mkdir -p "$S3/logs"
# Foreign-process check once, before any learner starts (each trainer's own check would see its siblings' memory).
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${used:-0}" -gt 2048 ]; then echo "run_group: GPU already holds ${used} MiB before start; refusing" >&2; exit 3; fi
names=(); pids=()
while [ $# -gt 0 ]; do
    name=$1; args=$2; shift 2
    mkdir -p "$AE_RESULTS/$name" "$S3/ckpt/$name"
    if [ -f "$AE_RESULTS/$name/DONE" ]; then echo "run_group: $name already DONE"; continue; fi
    echo "run_group: start $name ($(date '+%F %T')) restart=${SLURM_RESTART_COUNT:-0}"
    # shellcheck disable=SC2086
    python -m pdc_mta.train $args --max-gpu-used-gb 1000000 --out "$AE_RESULTS/$name" --ckpt "$S3/ckpt/$name" --expid "$name" \
        >> "$S3/logs/$name.log" 2>&1 &
    names+=("$name"); pids+=($!)
done
status=0; preempted=0
for i in "${!pids[@]}"; do
    rc=0; wait "${pids[$i]}" || rc=$?
    n=${names[$i]}
    tail -n 200 "$S3/logs/$n.log" > "$AE_RESULTS/$n/train.tail.log" 2>/dev/null || true
    echo "run_group: $n exited $rc ($(date '+%F %T'))"
    if [ $rc -eq 0 ]; then touch "$AE_RESULTS/$n/DONE"
    elif [ $rc -eq 143 ]; then preempted=1
    elif [ $status -eq 0 ]; then status=$rc; fi
done
[ $status -ne 0 ] && exit $status
[ $preempted -eq 1 ] && exit 143
exit 0
