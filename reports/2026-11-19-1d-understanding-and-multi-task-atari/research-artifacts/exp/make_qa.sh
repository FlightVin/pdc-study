#!/usr/bin/env bash
# Generate the action-value diagnostic recipe (owner H6, 2026-11-22; src/pdc_mta/diag/run_qa.py) for one final network.
# 26 games x 30 states x 18 actions x K = 6 rollouts (first action forced, then the acting head's greedy policy).
# States: those of the earlier final-network diagnostic when it ran (pdc-hl-c51 s1-s3), else collected fresh.
# Usage: exp/make_qa.sh <anchor key: hl|c51|pdc_hl_c51|twohot> <seed> [network expid suffix, e.g. lr1e-4]
set -euo pipefail
A=$1; S=$2; TAGN=${3:-}
case $A in hl) N=1;; c51) N=2;; pdc_hl_c51) N=5;; twohot) N=7;; *) echo "unknown anchor $A" >&2; exit 2;; esac
G=pmt-final-${A//_/-}${TAGN:+-$TAGN}-s$S
E=pmt-qa-${A//_/-}${TAGN:+-$TAGN}-s$S
cat > "$(dirname "$0")/$E.sh" <<EOT
#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=04:00:00 part=general constraint=L40S|6000Ada|A100_80GB mem=64G
# HYPOTHESIS: owner H6 action-value diagnostic of $G (anchor $A, id $N): per game, Q^pi(s, a) for all 18 actions
# (pi = acting head greedy; 30 states, K = 6) against every head's means: argmax agreement, regret vs the acting head,
# action-dependent error, rank correlation; plus torso-feature srank and dormant units. Tests why pdc-hl-c51 level heads
# act worse than the base, and whether c51 ranks actions better than hl.
export PROJ_DATA="/data/user_data/\$USER/pdc-study"
export S2="\$PROJ_DATA/study2"
phase qa "test -f \$AE_RESULTS/qa/qa.json" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    grep -q '^ckpt-000100000\$' \\\$S2/pmt/ckpt/$G/LATEST
    python -m pdc_mta.diag.run_qa --ckpt \\\$S2/pmt/ckpt/$G --anchor $N --games all --n-states 30 --K 6 \\\\
        --states-dir \\\$S2/pmt/diag/$G/states --out \$AE_RESULTS/qa --raw \\\$S2/pmt/qa/$G
"
EOT
echo "$E -> $G (anchor $N)"
