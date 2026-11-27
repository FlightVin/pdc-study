#!/usr/bin/env bash
# Pull the small per-run result files of study 3 from Babel (login node view of ~/ae-pdc/results) into data/live/.
# Files: eval_episodes.jsonl, eval.jsonl, diag.jsonl, config.json, summary.json, curve.jsonl. No checkpoints, no npz.
# Usage: bash scripts/pull_results.sh   (from research-artifacts/)
set -euo pipefail
out=data/live
rm -rf "$out.tmp" && mkdir -p "$out.tmp"
ssh babel 'cd ~/ae-pdc/results && tar -cf - $(ls -d dms-*/*/dms-*/s*-lr* 2>/dev/null | while read d; do
  for f in eval_episodes.jsonl eval.jsonl diag.jsonl config.json summary.json curve.jsonl; do
    [ -f "$d/$f" ] && echo "$d/$f"; done; done)' | tar -xf - -C "$out.tmp"
rm -rf "$out" && mv "$out.tmp" "$out"
date '+pulled %Y-%m-%d %H:%M %Z' > "$out/PULLED"
find "$out" -name eval_episodes.jsonl | wc -l | xargs echo "runs with evaluations:"
du -sh "$out"
