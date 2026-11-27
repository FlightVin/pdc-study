#!/usr/bin/env python3
"""Study-3 progress table from the result folders on the login node (reads only small text files under /home).
Run: ssh babel python3 - < reports/.../scripts/progress.py
For each run: newest result folder, last curve step, steps/s of the last bin, curve wall-clock age, evaluation
points complete per condition (episodes/10), diag.jsonl lines. Prints one CSV line per run."""
import glob, json, os, time
now = time.time()
print("run,step,sps,age_min,eval_on,eval_off,episodes_on,episodes_off,diag_lines,done")
for exp in sorted(glob.glob(os.path.expanduser("~/ae-pdc/results/dms-*"))):
    name = os.path.basename(exp)
    dirs = sorted(glob.glob(f"{exp}/*/{name}/s*-lr*"), key=os.path.getmtime)
    if not dirs:
        continue
    d = dirs[-1]
    step = sps = age = ""
    c = os.path.join(d, "curve.jsonl")
    if os.path.exists(c):
        last = None
        with open(c) as f:
            for line in f:
                if line.strip():
                    last = line
        if last:
            j = json.loads(last); step = j.get("step", ""); sps = j.get("sps", "")
        age = round((now - os.path.getmtime(c)) / 60, 1)
    on = off = 0; pts = {"sticky_on": {}, "sticky_off": {}}
    e = os.path.join(d, "eval_episodes.jsonl")
    if os.path.exists(e):
        for line in open(e):
            try:
                j = json.loads(line)
            except Exception:
                continue
            cnd = j.get("condition"); ix = j.get("eval_index")
            if cnd in pts:
                pts[cnd][ix] = pts[cnd].get(ix, 0) + 1
    full_on = sum(1 for v in pts["sticky_on"].values() if v >= 10)
    full_off = sum(1 for v in pts["sticky_off"].values() if v >= 10)
    ep_on = sum(pts["sticky_on"].values()); ep_off = sum(pts["sticky_off"].values())
    dg = os.path.join(d, "diag.jsonl")
    nd = sum(1 for _ in open(dg)) if os.path.exists(dg) else 0
    done = int(os.path.exists(os.path.join(os.path.dirname(d), "DONE")))
    print(f"{name},{step},{sps},{age},{full_on},{full_off},{ep_on},{ep_off},{nd},{done}")
