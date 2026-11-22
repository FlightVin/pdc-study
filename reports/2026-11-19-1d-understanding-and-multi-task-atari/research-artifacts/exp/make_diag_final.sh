#!/usr/bin/env bash
# Generate the diagnostic recipe for one FINAL network (upside item 4, project.md §0.1; method as exp/make_diag.sh,
# project.md §6.7): 26 games × 100 states × K = 100 rollouts (truncated at 500 steps or the first d = 1), final run
# pmt-final-<anchor>-s<seed> at its selected lr, 100k checkpoint. Resumable per game (run_diag skips finished games).
# Differs from make_diag.sh only in the network (final run, not the seed-0 grid run) and the expid / raw directory.
# Usage: exp/make_diag_final.sh <anchor key: hl|c51|qr|c51_precond|pdc_hl_c51|pdc_mse_qr> <seed: 1|2|3|...>
set -euo pipefail
A=$1; S=$2
case $A in hl) N=1;; c51) N=2;; qr) N=3;; c51_precond) N=4;; pdc_hl_c51) N=5;; pdc_mse_qr) N=6;;
  *) echo "unknown anchor $A" >&2; exit 2;; esac
G=pmt-final-${A//_/-}-s$S
E=pmt-diag-${A//_/-}-s$S
cat > "$(dirname "$0")/$E.sh" <<EOT
#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=08:00:00 part=preempt constraint=L40S|6000Ada|A100_80GB mem=64G
# HYPOTHESIS: upside item 4 — diagnostic (project.md §6.7) of anchor $A (id $N) on its final network $G (seed $S, final
# checkpoint): per game 100 greedy-policy states, K = 100 rollouts, per-state W1/W2/mean/sd/quantiles of every head
# against the full-return GT and, for PDC levels, against the level-k GT. Tests whether report 01 §9 (seed-0 grid
# networks) holds across seeds. The six grid-network diagnostics took 1 h 56 min – 2 h 08 min each.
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
