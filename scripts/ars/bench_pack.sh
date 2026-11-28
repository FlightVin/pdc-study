#!/usr/bin/env bash
# Packing benchmark (labelled test): N concurrent fused learners on one GPU, steady state 280k-300k.
# Usage (compute node, repo root): bash scripts/ars/bench_pack.sh N tag
set -u
N=$1; TAG=$2
source scripts/ars/env.sh
games=(Breakout Qbert Seaquest Asterix)
pids=()
for i in $(seq 0 $((N-1))); do
  m=$([ $((i % 2)) -eq 0 ] && echo c51 || echo hlgauss)
  g=${games[$((i / 2 % 4))]}
  python scripts/ars/bench.py --impl fused --game $g --method $m --warm 280000 --measure 20000 --tag "$TAG-n$N" 2>/dev/null | tail -1 &
  pids+=($!)
done
wait "${pids[@]}"
