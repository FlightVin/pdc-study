#!/bin/bash
# Development and tests only (production runs use `ae submit`).
# Usage: scripts/study2/devrun.sh <name> '<command>'
# Syncs the local working tree to Babel ~/ae-pdc/work/dev-<name>/ and runs <command> there on the running
# ae-pdc-dbg-gen standby (srun --overlap), with the study-2 environment sourced. Set AE_DEV_CPUS (default 4).
set -euo pipefail
name=$1; cmd=$2
JOB=${AE_DEV_JOB:-$(ssh -n babel "squeue -u \$USER -h -n ae-pdc-dbg-gen -t R -o %i | sort -n | head -1")}
[ -n "$JOB" ] || { echo "devrun: no running ae-pdc-dbg-gen standby" >&2; exit 2; }
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rsync -az --delete --exclude .git --exclude slurm-agentic-engineering --exclude reports \
      --exclude __pycache__ --exclude .pytest_cache "$ROOT"/ "babel:ae-pdc/work/dev-$name/"
printf '%s\n' "$cmd" | ssh babel "cat > ae-pdc/work/dev-$name/.devcmd.sh"
ssh -n babel "srun --jobid=$JOB --overlap -n1 -c ${AE_DEV_CPUS:-4} bash -c 'cd ~/ae-pdc/work/dev-$name && if [ -f /data/user_data/\$USER/pdc-study/venv2/bin/activate ]; then source scripts/env_study2.sh; fi && bash .devcmd.sh'"
