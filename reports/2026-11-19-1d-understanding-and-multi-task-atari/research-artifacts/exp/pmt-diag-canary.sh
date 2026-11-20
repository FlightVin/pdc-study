#!/usr/bin/env bash
#EXP gpus=1 cpus=16 time=02:30:00 part=preempt constraint=L40S|6000Ada|A100_80GB mem=64G
# HYPOTHESIS: diagnostic canary (project.md §6.7 items 8–9; H1 C3). The §6.7 pipeline runs end to end on real grid
# networks with level heads (anchor 5, PDC HL-Gauss + C51) and quantile heads (anchor 3, QR), one game each at the
# full H1 size (100 states, K = 100, horizon 500), and gives the agent-step rate with 16 emulator workers for the
# M6 forecast. The networks are the grid runs' latest periodic checkpoints (read-only; training continues). Not a
# result: the networks are mid-training.
export PROJ_DATA="/data/user_data/$USER/pdc-study"
export S2="$PROJ_DATA/study2"
phase pdc "test -f $AE_RESULTS/a5/table.json" "
    source scripts/env_study2.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    cat \$S2/pmt/ckpt/pmt-grid-pdc-hl-c51-lr1e-4/LATEST; echo
    python -m pdc_mta.diag.run_diag --ckpt \$S2/pmt/ckpt/pmt-grid-pdc-hl-c51-lr1e-4 --anchor 5 \\
        --games Breakout --states 100 --K 100 --horizon 500 \\
        --out $AE_RESULTS/a5 --raw \$S2/pmt/diag-canary/a5 2>&1 | tail -60
"
phase qr "test -f $AE_RESULTS/a3/table.json" "
    source scripts/env_study2.sh
    cat \$S2/pmt/ckpt/pmt-grid-qr-lr3e-4/LATEST; echo
    python -m pdc_mta.diag.run_diag --ckpt \$S2/pmt/ckpt/pmt-grid-qr-lr3e-4 --anchor 3 \\
        --games Seaquest --states 100 --K 100 --horizon 500 \\
        --out $AE_RESULTS/a3 --raw \$S2/pmt/diag-canary/a3 2>&1 | tail -60
"
