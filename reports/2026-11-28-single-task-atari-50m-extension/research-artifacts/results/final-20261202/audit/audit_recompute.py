# Final audit, independent recomputation from raw evaluation files (no project code, no manifest).
import glob, json, os, re, math
import numpy as np
A = "/data/user_data/vineethb/pdc-study/arx/runs"; M = "/data/user_data/vineethb/pdc-study/ars/runs"
RX = re.compile(r"ars-(c51|hlgauss|pdc)(-ln)?(-ut)?-(breakout|qbert|seaquest|asterix)-s([12])")
def ev(d, step, st):
    f = f"{d}/eval/eval-{step:010d}-sticky{st}.jsonl"
    if not os.path.exists(f + ".DONE"): return None
    return np.array([json.loads(l)["return_raw"] for l in open(f) if l.endswith("\n")])
runs = {}
for d in glob.glob(A + "/ars-*"):
    m = RX.fullmatch(os.path.basename(d))
    if m and os.path.exists(d + "/TRAIN_DONE"): runs[os.path.basename(d)] = (d, m.groups())
print("runs", len(runs))
out = {}
for rid, (d, (meth, ln, ut, g, s)) in runs.items():
    for st in ("0.25", "0.00"):
        pts = {}
        for dd in (d, f"{M}/{rid}"):
            for f in glob.glob(f"{dd}/eval/eval-*-sticky{st}.jsonl"):
                step = int(os.path.basename(f).split("-")[1])
                if dd != d and step > 10_000_000: continue
                if dd == d and step in pts: continue
                x = ev(dd, step, st)
                if x is not None: pts[step] = x
        xs = sorted(pts); ys = np.array([pts[k].mean() for k in xs]); xa = np.array(xs, float)
        f50 = pts[50_000_000]; f10 = pts.get(10_000_000)
        area = float(np.sum((ys[1:] + ys[:-1]) * np.diff(xa)) / 2 / (xa[-1] - xa[0]))
        late = [pts[k].mean() for k in xs if k > 45_000_000]
        out[(rid, st)] = dict(n=len(xs), f50=float(f50.mean()), se=float(f50.std(ddof=1) / math.sqrt(len(f50))), n50=len(f50),
                              f10=None if f10 is None else float(f10.mean()), n10=None if f10 is None else len(f10), area=area,
                              late=float(np.mean(late)), nlate=len(late))
json.dump({f"{k[0]}|{k[1]}": v for k, v in out.items()}, open(os.path.expanduser("~/ae-pdc/run/hns-arx/f1202/audit_recompute.json"), "w"))
print("written", len(out), "points per run", sorted({v["n"] for v in out.values()}), "late n", sorted({v["nlate"] for v in out.values()}), "n50", sorted({v["n50"] for v in out.values()}), "n10", sorted({str(v["n10"]) for v in out.values()}))
