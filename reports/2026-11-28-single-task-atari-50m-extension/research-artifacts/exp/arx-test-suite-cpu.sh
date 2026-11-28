#!/usr/bin/env bash
#EXP gpus=0 cpus=16 time=04:00:00 mem=64G
# HYPOTHESIS: TEST (not production; study "arx"). Full deterministic test suite of the pinned commit on CPU
# (JAX_PLATFORMS=cpu), used when no GPU standby is available. Writes the pytest summary to $AE_RESULTS/pytest.txt.
phase suite "false" "
    source scripts/ars/env.sh
    export JAX_PLATFORMS=cpu
    export XLA_FLAGS=\"--xla_gpu_deterministic_ops=true \${XLA_FLAGS:-}\"
    python -m pytest -q tests/ars > \$AE_RESULTS/pytest.txt 2>&1; rc=\$?
    tail -5 \$AE_RESULTS/pytest.txt
    exit \$rc
"
