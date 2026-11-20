"""Print the swept step sizes next to the chosen one (one lower, one higher) from a run_partA sweep JSON.

Usage: python scripts/study2/lr_neighbours.py SWEEP_JSON  ->  prints "lo=<lr> hi=<lr>" (a side is omitted at a grid edge).
Used by the MLP selection-robustness check (report 00 §6.5): the reporting seeds are rerun at both neighbours.
"""
import json
import sys

s = json.load(open(sys.argv[1]))
lrs, i = s["lrs"], int(s["chosen_index"])
assert abs(lrs[i] - s["chosen_lr"]) <= 1e-12 * max(1.0, abs(s["chosen_lr"])), (lrs[i], s["chosen_lr"])
out = []
if i > 0:
    out.append(f"lo={lrs[i - 1]!r}")
if i + 1 < len(lrs):
    out.append(f"hi={lrs[i + 1]!r}")
print(" ".join(out))
