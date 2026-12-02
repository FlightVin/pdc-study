import glob, json, os
import numpy as np
A = "/data/user_data/vineethb/pdc-study/arx/runs"
agree = []; n6 = []
for d in sorted(glob.glob(A + "/ars-pdc-*")):
    rid = os.path.basename(d)
    if rid.endswith(("-s3",)) or not os.path.exists(d + "/TRAIN_DONE"): continue
    base = np.mean([json.loads(l)["return_raw"] for l in open(d + "/eval/eval-0050000000-sticky0.25.jsonl") if l.endswith("\n")])
    heads = [np.mean([json.loads(l)["return_raw"] for l in open(d + f"/eval/auxlevel{k}-0050000000-sticky0.25.jsonl") if l.endswith("\n")]) for k in range(1, 9)]
    p = json.load(open(d + "/probe/probe-0050000000.json"))
    ag = [p[f"pdc/level{k}/greedy_agreement"] for k in range(1, 9)]
    agree += ag; above = sum(h > base for h in heads)
    if above >= 6: n6.append(rid)
    print(rid, "base", round(base, 1), "heads", [round(h, 1) for h in heads], "above", above, "agree", round(min(ag), 3), round(max(ag), 3))
print("runs>=6 above", len(n6), n6); print("agreement range", round(min(agree), 3), round(max(agree), 3))
