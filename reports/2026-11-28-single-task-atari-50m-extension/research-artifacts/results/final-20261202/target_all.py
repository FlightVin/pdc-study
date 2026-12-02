import glob, json, os, pickle
import numpy as np
A = "/data/user_data/vineethb/pdc-study/arx/runs"
man = [e for e in json.load(open(os.path.expanduser("~/ae-pdc/run/hns-arx/f1202/run_manifest.json")))["runs"] if e["phase"] == 1]
def leaves(t, pre=""):
    if isinstance(t, dict):
        for k, v in t.items(): yield from leaves(v, pre + "/" + k)
    else: yield pre, np.asarray(t)
ok = 0
for e in man:
    d = f"{A}/{e['run_id']}"
    gs = sorted(x for x in glob.glob(d + "/ckpt/gen-*") if os.path.exists(x + "/COMPLETE"))
    st = pickle.load(open(gs[-1] + "/state.pkl", "rb")); g = lambda t: t.get("params", t)
    on, tg = dict(leaves(g(st["learner"]["online"]))), dict(leaves(g(st["learner"]["target"])))
    same = set(on) == set(tg) and all(np.array_equal(on[k], tg[k]) for k in on)
    C = st["counters"]
    good = same and os.path.basename(gs[-1]) == "gen-0050000000" and C["target_copies"] == 6248 and C["sampled_transitions"] == 32 * C["updates"]
    ok += good
    print(e["run_id"], os.path.basename(gs[-1]), "target==online", same, "modules", len({k.split('/')[1] for k in on}), "copies", C["target_copies"], "updates", C["updates"], "OK" if good else "FAIL", flush=True)
print("ALL", ok, "of", len(man))
