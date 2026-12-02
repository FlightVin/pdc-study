# Bitwise check for the storage-write fix: run the control-regression driver's four cases with this tree's code and
# digest, in addition, every metric log's records (keys named "time" removed) and the checkpoint-free run outputs.
import hashlib, json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.getcwd(), "tests", "ars", "fixtures"))
import control_regression as cr
out = {}
for name in cr.CASES:
    root = tempfile.mkdtemp(prefix="storefix-")
    res = cr.run_case(name, root)
    mdir = [os.path.join(dp, "metrics") for dp, ds, fs in os.walk(root) if "metrics" in ds][0]
    for f in sorted(os.listdir(mdir)):
        recs = [{k: v for k, v in json.loads(l).items() if k != "time"} for l in open(os.path.join(mdir, f))]
        res["log:" + f] = (len(recs), hashlib.sha256(json.dumps(recs, sort_keys=True).encode()).hexdigest()[:16])
    out[name] = res
    print(name, {k: v for k, v in res.items() if k.startswith("log:")}, flush=True)
json.dump({"env": cr.env_key(), "cases": out}, open(sys.argv[1], "w"), indent=1, sort_keys=True)
