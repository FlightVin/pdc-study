"""Write manifest.csv: one row per run (one learner = arm x game x seed x condition), PROJECT §9.

Usage: python manifest.py <ledger.jsonl> <results_root> <sacct.txt> <out.csv>
sacct.txt: output of `sacct -n -P -X -j <ids> -o JobID,State,NodeList,Start,End,Restarts` (one line per job).
`process` names the packed process that trained the run (13 or 18 learners); `resumes` = Slurm requeues of its job.
Column `used` says whether the run enters the report and, if not, why.
Every run row carries the job's node, so hardware differences (L40S, L40, A6000) can be checked per result.
"""
import csv
import glob
import json
import os
import sys

ledger, root, sacct, out = sys.argv[1:5]
L, OLD = {}, []
for ln in open(ledger):
    r = json.loads(ln)
    if r["expid"] in L:
        OLD.append(L[r["expid"]])                       # an earlier submission of the same expid (superseded)
    L[r["expid"]] = r                                   # last submission of an expid is the one harvested
S = {}
for ln in open(sacct):
    p = ln.strip().split("|")
    if len(p) == 6 and "." not in p[0]:
        S[p[0]] = dict(state=p[1].split(" by ")[0], node=p[2], start=p[3], end=p[4], restarts=p[5])
rows = []
files = sorted(glob.glob(os.path.join(root, "*", "*", "curves.json"))) + sorted(glob.glob(os.path.join(root, "*", "curves.json")))
for f in files:
    rel = os.path.relpath(f, root).split(os.sep)
    expid, tag = rel[0], (rel[1] if len(rel) == 3 else "-")
    r = json.load(open(f))
    m = r["meta"]
    led = L.get(expid, {})
    j = S.get(led.get("jobid", ""), {})
    for c in r["curves"]:
        rows.append(dict(arm=c["arm"], game=m["game"], seed=c["seed"], algo=m.get("algo", "dqn"),
                         stack=m.get("stack", 4), sticky=m["sticky"], expid=expid, process=tag,
                         jobid=led.get("jobid", ""), sha=led.get("sha", "")[:7], recipe=led.get("expsha", ""),
                         status=r["status"], steps=r.get("t", ""),
                         eval_modes=("+".join(sorted(r["eval"])) if isinstance(r.get("eval"), dict) else
                                     "list (old format)" if r.get("eval") else ""),
                         slurm_state=j.get("state", ""), resumes=j.get("restarts", ""), node=j.get("node", ""),
                         start=j.get("start", ""), end=j.get("end", ""), path=os.path.relpath(f, root)))
        x = rows[-1]                                    # used in the report only if complete and Step 2 or Step 3
        x["used"] = ("yes" if x["status"] == "complete" and x["algo"] in ("dqn", "passenger") and x["game"] != "Pong"
                     else "no: " + ("canary game" if x["game"] == "Pong" else
                                    "Design A gate (algo flow)" if x["algo"] == "flow" else
                                    f"status {x['status']}, Slurm {x['slurm_state'] or 'unknown'}"))
seen = {x["expid"] for x in rows}                       # ledger experiments that produced no training run
for expid, led in L.items():
    if not expid.startswith("pdc-") or expid in seen:
        continue
    j = S.get(led.get("jobid", ""), {})
    why = ("probe job: writes probes-*.json, no training run" if expid.startswith("pdc-p-") else
           f"no harvested run, Slurm {j.get('state', '') or 'unknown'}")
    rows.append(dict(arm="", game="", seed="", algo="", stack="", sticky="", expid=expid, process="",
                     jobid=led.get("jobid", ""), sha=led.get("sha", "")[:7], recipe=led.get("expsha", ""),
                     status="", steps="", eval_modes="", slurm_state=j.get("state", ""),
                     resumes=j.get("restarts", ""), node=j.get("node", ""), start=j.get("start", ""),
                     end=j.get("end", ""), path="", used="no: " + why))
for led in OLD:
    if not led["expid"].startswith("pdc-"):
        continue
    j = S.get(led.get("jobid", ""), {})
    rows.append(dict(arm="", game="", seed="", algo="", stack="", sticky="", expid=led["expid"], process="",
                     jobid=led.get("jobid", ""), sha=led.get("sha", "")[:7], recipe=led.get("expsha", ""),
                     status="", steps="", eval_modes="", slurm_state=j.get("state", ""),
                     resumes=j.get("restarts", ""), node=j.get("node", ""), start=j.get("start", ""),
                     end=j.get("end", ""), path="",
                     used=f"no: superseded submission (Slurm {j.get('state', '') or 'unknown'}); a later job of this expid is listed"))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    for x in rows:
        w.writerow(x)
print(f"{len(rows)} runs -> {out}")
