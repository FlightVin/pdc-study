"""Write manifest.csv: one row per harvested run (one process = one game x seed x condition, 13 or 18 arms).

Usage: python manifest.py <ledger.jsonl> <results_root> <sacct.txt> <out.csv>
sacct.txt: output of `sacct -n -P -X -j <ids> -o JobID,State,NodeList,Start,End` (one line per job).
Every run row carries the job's node, so hardware differences (L40S, L40, A6000) can be checked per result.
"""
import csv
import glob
import json
import os
import sys

ledger, root, sacct, out = sys.argv[1:5]
L = {}
for ln in open(ledger):
    r = json.loads(ln)
    L[r["expid"]] = r                                   # last submission of an expid is the one harvested
S = {}
for ln in open(sacct):
    p = ln.strip().split("|")
    if len(p) == 5 and "." not in p[0]:
        S[p[0]] = dict(state=p[1], node=p[2], start=p[3], end=p[4])
rows = []
for f in sorted(glob.glob(os.path.join(root, "*", "*", "curves.json"))):
    expid, tag = f.split(os.sep)[-3], f.split(os.sep)[-2]
    r = json.load(open(f))
    m = r["meta"]
    led = L.get(expid, {})
    j = S.get(led.get("jobid", ""), {})
    rows.append(dict(expid=expid, run=tag, jobid=led.get("jobid", ""), sha=led.get("sha", "")[:7],
                     recipe=led.get("expsha", ""), algo=m.get("algo", "dqn"), game=m["game"],
                     seed=sorted({c["seed"] for c in r["curves"]}), stack=m.get("stack", 4), sticky=m["sticky"],
                     arms=len(r["curves"]), status=r["status"], steps=r.get("t", ""),
                     eval_modes="+".join(sorted((r.get("eval") or {}).keys())),
                     slurm_state=j.get("state", ""), node=j.get("node", ""), start=j.get("start", ""),
                     end=j.get("end", ""), path=os.path.relpath(f, root)))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    for x in rows:
        x["seed"] = " ".join(map(str, x["seed"]))
        w.writerow(x)
print(f"{len(rows)} runs -> {out}")
