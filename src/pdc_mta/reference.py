"""Slow loop-based reference of every target and loss in mta-spec §3–§4. Used only by tests.

Written independently of `heads.py`, `losses.py` and `anchors.py` (none is imported): plain Python loops per sample,
per head, per atom, in float64. The categorical projection follows Bellemare et al. 2017, Algorithm 1 (floor/ceil
split), not the triangular kernel of `heads.py`, so the two are independent checks of each other.

Head names (contract with anchors.py): anchors 1–4 "main"; PDC anchors "base", "L1".."L<L>".
"""
from __future__ import annotations

import math

import numpy as np

VMIN = -10.0
VMAX = 10.0


# ----------------------------------------------------------------------------------------------------------------------
# Primitives
# ----------------------------------------------------------------------------------------------------------------------
def ref_atoms(m):
    return [VMIN + i * (VMAX - VMIN) / (m - 1) for i in range(m)]


def ref_edges(m):
    return [VMIN + i * (VMAX - VMIN) / m for i in range(m + 1)]


def ref_centres(m):
    e = ref_edges(m)
    return [0.5 * (e[i] + e[i + 1]) for i in range(m)]


def ref_softmax(x):
    mx = max(x)
    ex = [math.exp(v - mx) for v in x]
    s = sum(ex)
    return [v / s for v in ex]


def ref_log_softmax(x):
    mx = max(x)
    lse = mx + math.log(sum(math.exp(v - mx) for v in x))
    return [v - lse for v in x]


def ref_project(positions, probs, m):
    """Bellemare et al. 2017 Algorithm 1: clip each position to [VMIN, VMAX], split its mass between floor and ceil."""
    dz = (VMAX - VMIN) / (m - 1)
    out = [0.0] * m
    for x, p in zip(positions, probs):
        x = min(max(float(x), VMIN), VMAX)
        b = (x - VMIN) / dz
        b = min(max(b, 0.0), float(m - 1))
        lo = int(math.floor(b))
        hi = int(math.ceil(b))
        if lo == hi:
            out[lo] += p
        else:
            out[lo] += p * (hi - b)
            out[hi] += p * (b - lo)
    return out


def ref_two_hot(y, m):
    return ref_project([y], [1.0], m)


def ref_hl_encode(y, m, sigma):
    """HL-Gauss encoding with math.erf, one bin at a time (mta-spec §4)."""
    e = ref_edges(m)
    s = math.sqrt(2.0) * sigma
    cdf = [math.erf((ei - y) / s) for ei in e]
    norm = cdf[m] - cdf[0]
    return [(cdf[i + 1] - cdf[i]) / norm for i in range(m)]


def ref_ce(logits, q):
    ls = ref_log_softmax(logits)
    return -sum(qi * li for qi, li in zip(q, ls))


def ref_quantile_huber(theta, samples, kappa=1.0):
    """sum_i mean_j |tau_i - 1{u<0}| L_kappa(u) / kappa, u = T_j - theta_i, tau_i = (2i - 1) / (2M)."""
    M, N = len(theta), len(samples)
    total = 0.0
    for i in range(M):
        tau = (2.0 * (i + 1) - 1.0) / (2.0 * M)
        acc = 0.0
        for j in range(N):
            u = samples[j] - theta[i]
            hub = 0.5 * u * u if abs(u) <= kappa else kappa * (abs(u) - 0.5 * kappa)
            ind = 1.0 if u < 0 else 0.0
            acc += abs(tau - ind) * hub / kappa
        total += acc / N
    return total


def ref_ctc_apply(v):
    """C^T C v with C_ij = 1 if i >= j: u = C v (prefix sums), then C^T u (suffix sums)."""
    m = len(v)
    u = [0.0] * m
    run = 0.0
    for k in range(m):
        run += v[k]
        u[k] = run
    w = [0.0] * m
    run = 0.0
    for i in reversed(range(m)):
        run += u[i]
        w[i] = run
    return w


def ref_precond_scale(m, n_pairs=10_000, seed=0):
    """c_m = mean ||p - q|| / mean ||C^T C (p - q)||, p then q drawn from np.random.default_rng(seed).dirichlet."""
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(m), size=n_pairs)
    Q = rng.dirichlet(np.ones(m), size=n_pairs)
    sd = 0.0
    sg = 0.0
    for r in range(n_pairs):
        p, q = P[r].tolist(), Q[r].tolist()
        d = [p[i] - q[i] for i in range(m)]
        g = ref_ctc_apply(d)
        sd += math.sqrt(sum(x * x for x in d))
        sg += math.sqrt(sum(x * x for x in g))
    return sd / sg


def ref_precond_grad(logits, q, c_m):
    """The anchor-4 logit gradient c_m C^T C (softmax(logits) - q)."""
    p = ref_softmax(logits)
    return [c_m * g for g in ref_ctc_apply([p[i] - q[i] for i in range(len(p))])]


def ref_nstep(r, d, gamma, n):
    """(G_n, boot_n): sum stops at the first d = 1 in the window; boot_n = gamma^n if no d = 1 among steps < n."""
    G = 0.0
    alive = 1.0
    for i in range(n):
        G += gamma ** i * alive * r[i]
        if d[i] >= 0.5:
            alive = 0.0
    return G, gamma ** n * alive


# ----------------------------------------------------------------------------------------------------------------------
# Anchors
# ----------------------------------------------------------------------------------------------------------------------
def ref_head_set(anchor, m, M, L):
    """[(name, kind, support)] with kind in {cat, quant, scalar} and support in {atoms, bins, None}."""
    if anchor == 1:
        return [("main", "cat", "bins")]
    if anchor in (2, 4, 7):
        return [("main", "cat", "atoms")]
    if anchor == 3:
        return [("main", "quant", None)]
    if anchor == 5:
        return [("base", "cat", "bins")] + [(f"L{k}", "cat", "atoms") for k in range(1, L + 1)]
    if anchor == 6:
        return [("base", "scalar", None)] + [(f"L{k}", "quant", None) for k in range(1, L + 1)]
    raise ValueError(anchor)


def ref_mean(kind, sup, x):
    if kind == "scalar":
        return float(x)
    if kind == "quant":
        return sum(float(v) for v in x) / len(x)
    p = ref_softmax([float(v) for v in x])
    s = ref_atoms(len(x)) if sup == "atoms" else ref_centres(len(x))
    return sum(pi * si for pi, si in zip(p, s))


def ref_argmax(values):
    best, arg = -math.inf, -1
    for a, v in enumerate(values):
        if v > best:
            best, arg = v, a
    return arg


def ref_anchor(anchor, outs, act0, rew, done, m=101, M=200, L=8, gamma=0.99, sigma_per_bin=0.75, kappa=1.0,
               c_m=None, level_n=1):
    """Every target and loss of one anchor, one sample and one head at a time (mta-spec §3–§4).

    outs: {"out0", "on1", "on3", "tg1", "tg3"} -> {head name: np.ndarray (B, A, K) or (B, A)}: online outputs at
    s_0, s_1, s_3 and target outputs at s_1, s_3 (on1/tg1 needed only for PDC anchors).
    Returns {"a3", "a1" (PDC): [B ints], "targets": {head: [per-sample target]}, "loss"/"opt"/"pred"/"tmean":
    {head: batch mean}, "total": sum of the batch-mean "opt" terms, "precond_grad": [per-sample list] (anchor 4)}.
    """
    hs = ref_head_set(anchor, m, M, L)
    acting = hs[0]
    sigma = sigma_per_bin * (VMAX - VMIN) / m
    B = len(act0)
    A = outs["out0"][acting[0]].shape[1]
    res = {"a3": [], "a1": [], "targets": {h[0]: [] for h in hs}, "precond_grad": []}
    sums = {key: {h[0]: 0.0 for h in hs} for key in ("loss", "opt", "pred", "tmean")}

    for b in range(B):
        r = [float(v) for v in rew[b]]
        d = [float(v) for v in done[b]]
        G3, boot3 = ref_nstep(r, d, gamma, 3)
        on3 = outs["on3"][acting[0]][b]
        a3 = ref_argmax([ref_mean(acting[1], acting[2], on3[a]) for a in range(A)])
        res["a3"].append(a3)
        x3 = outs["tg3"][acting[0]][b][a3]
        tg = {}
        if anchor in (1, 5):
            y3 = G3 + boot3 * ref_mean("cat", "bins", x3)
            tg[acting[0]] = ref_hl_encode(min(max(y3, VMIN), VMAX), m, sigma)
        elif anchor in (2, 4):
            z = ref_atoms(m)
            pbar = ref_softmax([float(v) for v in x3])
            tg[acting[0]] = ref_project([G3 + boot3 * zj for zj in z], pbar, m)
        elif anchor == 7:  # two-hot ablation: Pi_C[delta_{clip(y_3)}], y_3 from the target head mean
            y3 = G3 + boot3 * ref_mean("cat", "atoms", x3)
            tg[acting[0]] = ref_two_hot(min(max(y3, VMIN), VMAX), m)
        elif anchor == 3:
            tg[acting[0]] = [G3 + boot3 * float(v) for v in x3]
        else:  # anchor 6 base
            tg[acting[0]] = G3 + boot3 * float(x3)

        if anchor in (5, 6):
            sn = "1" if level_n == 1 else "3"   # owner H7: level_n = 3 puts the levels on the 3-step window
            G1, boot1 = ref_nstep(r, d, gamma, level_n)
            on1 = outs["on" + sn][acting[0]][b]
            a1 = ref_argmax([ref_mean(acting[1], acting[2], on1[a]) for a in range(A)])
            res["a1"].append(a1)
            y1 = G1 + boot1 * ref_mean(acting[1], acting[2], outs["tg" + sn][acting[0]][b][a1])
            for k in range(1, L + 1):
                name = f"L{k}"
                if anchor == 5:
                    if k == 1:
                        tg[name] = ref_two_hot(y1, m)
                    else:
                        prev = ref_softmax([float(v) for v in outs["tg" + sn][f"L{k - 1}"][b][a1]])
                        tg[name] = ref_project([G1 + boot1 * zj for zj in ref_atoms(m)], prev, m)
                else:
                    if k == 1:
                        tg[name] = [y1]
                    else:
                        tg[name] = [G1 + boot1 * float(v) for v in outs["tg" + sn][f"L{k - 1}"][b][a1]]

        for name, kind, sup in hs:
            x = outs["out0"][name][b][int(act0[b])]
            t = tg[name]
            res["targets"][name].append(t)
            if kind == "cat":
                xl = [float(v) for v in x]
                loss = ref_ce(xl, t)
                s = ref_atoms(m) if sup == "atoms" else ref_centres(m)
                tmean = sum(ti * si for ti, si in zip(t, s))
                if anchor == 4:
                    g = ref_precond_grad(xl, t, c_m)
                    res["precond_grad"].append(g)
                    opt = sum(gi * xi for gi, xi in zip(g, xl))
                else:
                    opt = loss
            elif kind == "quant":
                loss = opt = ref_quantile_huber([float(v) for v in x], t, kappa)
                tmean = sum(t) / len(t)
            else:
                loss = opt = 0.5 * (float(x) - t) ** 2
                tmean = t
            sums["loss"][name] += loss / B
            sums["opt"][name] += opt / B
            sums["pred"][name] += ref_mean(kind, sup, x) / B
            sums["tmean"][name] += tmean / B

    res.update(sums)
    res["total"] = sum(sums["opt"].values())
    return res
