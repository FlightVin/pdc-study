import glob, json, os, re, collections
A = "/data/user_data/vineethb/pdc-study/arx/runs"
out = []
for d in sorted(glob.glob(A + "/ars-*")):
    if not os.path.exists(d + "/TRAIN_DONE"): continue
    for st in ("0.25", "0.00"):
        f = f"{d}/eval/eval-0050000000-sticky{st}.jsonl"
        if not os.path.exists(f): continue
        x = [json.loads(l) for l in open(f) if l.endswith("\n")]
        t = [e for e in x if e["length"] >= 27000]
        if t: out.append((os.path.basename(d), st, len(t), round(sum(e["return_raw"] for e in t) / len(t), 1), round(sum(e["return_raw"] for e in x) / len(x), 1)))
for o in out: print(*o)
print("runs with any truncated final-eval episode:", len({o[0] for o in out}))
