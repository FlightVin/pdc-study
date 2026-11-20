"""Variant T Monte Carlo check on the bulk (DECISIONS 2026-11-20): both laws clipped to [-L, L], then the
project.md §5.2 pass rule W1 <= 0.005 + 3 bootstrap SE. Also prints the unclipped W1 and an MC-vs-MC baseline."""
import sys, json
import numpy as np
from pdc_toy1d import gt as G
from pdc_wdist import w1, empirical, categorical
L = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
n = int(sys.argv[2]) if len(sys.argv) > 2 else 10**6
truth = G.ground_truth("T")
z = truth.z
out = []
for s in range(20):
    rng = np.random.default_rng([7, s])
    a = G.simulate_returns("T", s, n, rng)
    b = G.simulate_returns("T", s, n, np.random.default_rng([8, s]))
    gt = categorical(np.clip(z, -L, L), truth.probs[s], renorm=True)
    ea, eb = empirical(np.clip(a, -L, L)), empirical(np.clip(b, -L, L))
    d = w1(gt, ea); base = w1(ea, eb)
    boots = [w1(gt, empirical(np.clip(a[rng.integers(0, n, n)], -L, L))) for _ in range(20)]
    se = float(np.std(boots, ddof=1)); ok = d <= 0.005 + 3 * se
    out.append(dict(s=s, w1_clipped=d, se=se, mc_vs_mc=base, pass_rule=bool(ok)))
    print(f"s={s:2d} W1(GT,MC)|clip{L:g} = {d:.5f}  SE {se:.5f}  bound {0.005+3*se:.5f}  MC-vs-MC {base:.5f}  {'pass' if ok else 'FAIL'}", flush=True)
print(json.dumps({"L": L, "n": n, "passed": sum(o["pass_rule"] for o in out), "states": len(out)}))
