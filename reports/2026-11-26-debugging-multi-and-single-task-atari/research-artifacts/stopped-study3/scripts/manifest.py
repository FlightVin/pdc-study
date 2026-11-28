#!/usr/bin/env python3
"""Build manifest.csv: runs.csv (planned runs, A4 targets) joined with the harness ledger (job IDs, commit, recipe
hash, submission time). Every submission of a run's expid is listed (attempt history), newest last.
Usage (project root): python3 reports/2026-11-26-debugging-multi-and-single-task-atari/research-artifacts/scripts/manifest.py
Status, steps and evaluation coverage come from the scheduler and result files (hourly review), not from here.
"""
import csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
RA = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(RA, "../../.."))
ledger = [json.loads(l) for l in open(os.path.join(ROOT, "slurm-agentic-engineering/state/LEDGER.jsonl")) if l.strip()]
by = {}
for r in ledger:
    by.setdefault(r.get("expid"), []).append(r)
rows = list(csv.DictReader(open(os.path.join(RA, "runs.csv"))))
out = []
for r in rows:
    subs = by.get(r["expid"], [])
    r = dict(r)
    r["job_ids"] = ";".join(str(s.get("jobid")) for s in subs)
    r["commit"] = ";".join(str(s.get("sha", ""))[:7] for s in subs)
    r["recipe_hash"] = ";".join(str(s.get("expsha", "")) for s in subs)
    r["submitted"] = ";".join(str(s.get("submitted", "")) for s in subs)
    r["checkpoint_dir"] = f"/data/user_data/$USER/pdc-study/study3/ckpt/{r['run']}"
    out.append(r)
with open(os.path.join(RA, "manifest.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)
print(f"{len(out)} runs; submitted {sum(1 for r in out if r['job_ids'])}")
