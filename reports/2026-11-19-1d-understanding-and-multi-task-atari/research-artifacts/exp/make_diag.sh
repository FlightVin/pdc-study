#!/usr/bin/env bash
# Generate the diagnostic recipe for one anchor's selected grid network (project.md §6.7; H1 C3):
# 26 games × 100 states × K = 100 rollouts (truncated at 500 steps or the first d = 1), seed-0 grid network at the
# selected lr, final checkpoint. Resumable per game (run_diag skips games whose raw file exists).
# Usage: exp/make_diag.sh <anchor key: hl|c51|qr|c51_precond|pdc_hl_c51|pdc_mse_qr> <selected lr: 3e-5|1e-4|3e-4|...>
set -euo pipefail
A=$1; LR=$2
case $A in hl) N=1;; c51) N=2;; qr) N=3;; c51_precond) N=4;; pdc_hl_c51) N=5;; pdc_mse_qr) N=6;;
  *) echo "unknown anchor $A" >&2; exit 2;; esac
G=pmt-grid-${A//_/-}-lr$LR
E=pmt-diag-${A//_/-}
cat > "$(dirname "$0")/$E.sh" <<EOT
#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=08:00:00 part=preempt constraint=L40S|6000Ada|A100_80GB mem=64G
# HYPOTHESIS: diagnostic (project.md §6.7; H1 C3) of anchor $A (id $N) on its selected grid network $G (seed 0, final
# checkpoint): per game 100 greedy-policy states, K = 100 rollouts, per-state W1/W2/mean/sd/quantiles of every head
# against the full-return GT and, for PDC levels, against the level-k GT. Canary pmt-diag-canary (11224087): ≈ 9,100–
# 9,400 agent steps/s with 16 workers; 2–2.5 min per game there, ≤ 9 min per game if every rollout reaches 500 steps.
export PROJ_DATA="/data/user_data/\$USER/pdc-study"
export S2="\$PROJ_DATA/study2"
phase diag "test -f \$AE_RESULTS/diag/DONE" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    test -f \\\$S2/pmt/ckpt/$G/LATEST
    grep -q '^ckpt-000100000\$' \\\$S2/pmt/ckpt/$G/LATEST   # the final (100k) network, not a periodic one
    cat \\\$S2/pmt/ckpt/$G/LATEST; echo
    python -m pdc_mta.diag.run_diag --ckpt \\\$S2/pmt/ckpt/$G --anchor $N --games all --states 100 --K 100 \\\\
        --horizon 500 --out \$AE_RESULTS/diag --raw \\\$S2/pmt/diag/$G
    test \\\$(ls \\\$S2/pmt/diag/$G/*.npz | wc -l) -eq 26
    touch \$AE_RESULTS/diag/DONE
"
EOT
echo "$E -> $G (anchor $N)"
