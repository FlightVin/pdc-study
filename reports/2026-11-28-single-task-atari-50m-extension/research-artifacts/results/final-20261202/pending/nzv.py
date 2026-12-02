import glob, json, os
A="/data/user_data/vineethb/pdc-study/arx/runs"
out={}
for d in sorted(glob.glob(A+"/ars-*-ln-*")):
    pf=sorted(glob.glob(d+"/probe/probe-*.json")); v0=None; mx=0; at=None
    for f in pf:
        p=json.load(open(f)); s=int(os.path.basename(f)[6:16])
        x=max(p.get(f"ln/{l}/near_zero_var_frac") or 0 for l in ("ln1","ln2","ln3","ln_fc"))
        if s==0: v0=x
        elif x>mx: mx, at = x, s
    print(os.path.basename(d), "step0", v0, "max_after0", round(mx,4), "at", at, "n", len(pf))
