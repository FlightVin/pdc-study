"""Study-3 checkpoint diagnostics (project.md §14; §5, §8, §9 for the definitions they measure).

Two entry points:
    rec = compute(anchor, cfg, params, target_params, opt_state, batch, gbar, key, probe_obs=None)   # ONE learner
    run(trainer, eval_index)                                                                       # all K learners

`run` is called by the trainer hook (`--diag-module pdc_mta.diag3`) after each evaluation. For learner k it draws
n = getattr(cfg, "diag_windows", 1024) replay windows with its own key
    base = fold_in(PRNGKey(seed_k), 0xD1A6 + eval_index);  k_sample, k_compute = split(base)
    batch = trainer.sample_windows(k, n, k_sample)       # the training batch structure, current Gbar applied
and appends one JSON line to `<run dir>/diag.jsonl` plus `<run dir>/diag3/e<eval_index>.npz` (per-state arrays,
float16, compressed; enough to recompute every reported quantile).

Isolation (§14 "Runtime and measurement controls"): nothing here writes to the trainer. There is no optimiser step, no
Gbar update, no replay write and no use of a training key; gradients come from `jax.grad` on the diagnostic batch.
The jitted functions take their inputs without donation, so the learner state is not consumed.

Measurement definitions (frozen; recorded in each line under "definitions"):
- Inputs: the n windows are augmented with `anchor.augment(batch, k_compute)` exactly as the training loss does; all
  replay statistics (losses, targets, features, activations, values) use the augmented s_0 (and s_1, s_3 for targets).
- Targets come from `losses.compute_targets` on the same network outputs as training (online and target network at
  s_1 / s_3). C51 coverage is measured on the shifted, discounted atoms BEFORE projection:
  positions x_j = G_n + gamma^n (1 - d) z_j weighted by the target probabilities p_j (PDC L1: the point y_1, weight 1).
  mass_below = sum_j p_j 1{x_j < -10}, mass_above = sum_j p_j 1{x_j > 10}, mean_before = sum_j p_j x_j,
  mean_after = sum_i proj_i z_i (the production target), delta = mean_after - mean_before.
- HL-Gauss: y_3 = G_3 + gamma^3 (1 - d) mean_target(s_3, a'_3); clipped if |y_3| > 10; magnitude |y_3 - clip(y_3)|.
- Gradients: the batch is split into chunks of the training batch size (256). Per chunk, jax.grad of the training loss
  (sum over heads of the batch-mean head loss). Reported per module: the mean over chunks of the chunk-gradient norm
  ("l2_b256", the training-batch scale) and the norm of the mean gradient over all n windows ("l2_mean").
  RMS = L2 / sqrt(number of parameters). PDC shared-parameter gradients (base loss, each level loss, sum of level
  losses) and their cosines are per chunk; cosines are averaged over chunks with a non-zero denominator, and chunks
  with a zero norm are counted separately.
- Activations: mean, std, RMS, fraction exactly zero and nonfinite count of the output of every trunk module call
  (and of the input of every LayerNorm), pooled over all states and elements. Conv / Dense outputs are
  pre-activation; the trunk output is the 512-d feature after ReLU.
- Dormant units (study 2, `diag/run_qa.py`): unit i is dormant if mean_s |h_si| / mean_i(mean_s |h_si|) <= 0.025.
- Effective rank: exp(entropy of s / sum(s)) for the singular values s of the column-centred feature matrix (n x 512).
  Study 2's srank_0.01 (uncentred, smallest k with cumulative singular-value share >= 0.99) is also recorded.
- Categorical spread: std and entropy (nats) of the head's law; IQR = q75 - q25 with C51 atoms as point masses
  (quantile = smallest atom with CDF >= tau) and HL-Gauss bins as uniform density within each bin (linear CDF).
  "greedy" = at the acting (base) head's greedy action, "allact" = mean over the 18 actions, "a0" = at the replay
  action (where the target is defined).
- Distributions over states: mean, p10, p50, p90, min, max (float64 on the host).

Probe observations (§14 "fixed, shared observation set"): `load_probe_obs(game)` reads study 1's probe set
`$PROJ_DATA/probes/<game>-mse-s0.pkl` (PROJ_DATA = /data/user_data/$USER/pdc-study). Provenance (study 1,
`src/pdc_initial/probes.py build`, 2026-11-17/18): 20 episodes of ONE fixed reference policy, the study-1 Nature-DQN
`mse` learner of seed 0, run in ale-py with envpool-equivalent preprocessing (84 x 84 grayscale, max of the last two
frames, 4-stack, newest frame last, zero frames at reset), eps = 0.05, sticky actions 0.25; 6,000 states sampled
uniformly without replacement (numpy default_rng(0)) from all visited states. The `-hlgauss-` files use a different
reference policy and are not used. The loader keeps 1,024 evenly spaced stacks of the 6,000 (deterministic). The file
holds only NumPy arrays; it is read with an unpickler that allows NumPy array reconstruction only.
"""
from __future__ import annotations

import functools
import json
import math
import os
import pickle
import time
import weakref

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from . import heads as H
from . import losses as LS

SCHEMA = "diag3/v1"
KEY_SALT = 0xD1A6
DORMANT_TAU = 0.025
QUANTS = (10, 50, 90)
# per-state spread arrays kept in the .npz (the "allact" variants are reported as summaries only; size cap 300 KB)
ARRAY_SPREAD_KEYS = ("std_greedy", "iqr_greedy", "entropy_greedy", "mass_lo_greedy", "mass_hi_greedy", "std_a0")

DEFINITIONS = {
    "sampling": "base=fold_in(PRNGKey(seed),0xD1A6+eval_index); k_sample,k_compute=split(base); "
                "batch=trainer.sample_windows(k,n,k_sample); augment(batch,k_compute) as training",
    "dormant": "unit i dormant iff mean_s|h_si| / mean_i(mean_s|h_si|) <= 0.025 (study 2 diag/run_qa.py)",
    "erank": "exp(entropy of normalized singular values) of column-centred features (n x width)",
    "srank01": "study-2 srank: smallest k with cumsum(s)/sum(s) >= 0.99, uncentred features",
    "c51_coverage": "x_j = G_n + gamma^n(1-d) z_j weighted by target probs p_j, before projection; "
                    "below = sum p 1{x<-10}, above = sum p 1{x>10}; mean_after = sum proj z",
    "hl_clip": "y3 = G3 + gamma^3(1-d) mean_target; clipped iff |y3|>10; magnitude |y3-clip(y3)|",
    "grad": "per chunk of training batch size: jax.grad of sum_h mean_batch(loss_h); l2_b256 = mean over chunks of "
            "chunk-grad L2; l2_mean = L2 of mean gradient over all windows; rms = l2/sqrt(n_params)",
    "pdc_cos": "per chunk cos(g_base, g_level) on trunk params; mean over chunks with nonzero norms; zero-norm "
               "chunks counted",
    "iqr": "C51 atoms: point masses; HL bins: uniform within bin",
    "spread_actions": "greedy = acting head argmax; allact = mean over actions; a0 = replay action",
    "adam_step_proxy": "lr * (mu_hat/(sqrt(nu_hat)+eps) + wd*param) from stored moments (excludes next gradient); "
                       "actual updates are in diag_update.jsonl",
    "summary": "mean, p10, p50, p90, min, max over states (float64)",
}


# ===================================================================================================== small helpers
def _rnd(v, sig: int = 6):
    if v is None:
        return None
    v = float(v)
    if not math.isfinite(v):
        return None if math.isnan(v) else (1e308 if v > 0 else -1e308)
    return float(f"{v:.{sig}g}")


def summ(x) -> dict:
    """Distribution summary over states (float64): mean, p10, p50, p90, min, max, n (and nonfinite if any)."""
    x = np.asarray(x, np.float64).ravel()
    fin = x[np.isfinite(x)]
    d = {"n": int(x.size)}
    if fin.size < x.size:
        d["nonfinite"] = int(x.size - fin.size)
    if fin.size == 0:
        return d
    p = np.percentile(fin, QUANTS)
    d.update(mean=_rnd(fin.mean()), p10=_rnd(p[0]), p50=_rnd(p[1]), p90=_rnd(p[2]), min=_rnd(fin.min()),
             max=_rnd(fin.max()))
    return d


def tree_index(tree, k: int):
    return jax.tree_util.tree_map(lambda x: x[k], tree)


def _key_name(p) -> str:
    for attr in ("key", "name", "idx"):
        if hasattr(p, attr):
            return str(getattr(p, attr))
    return str(p)


def leaf_paths(tree) -> list:
    """'/'-joined key paths of the leaves of a tree, in tree_leaves order."""
    return ["/".join(_key_name(p) for p in path) for path, _ in jax.tree_util.tree_leaves_with_path(tree)]


def module_groups(params) -> dict:
    """{group: [parameter path, ...]} of a {"trunk", "heads"} parameter tree (project.md §14 modules).

    Uses `pdc_mta.net.module_groups` when it exists, else the same rule: heads -> "head/<name>"; trunk modules
    "encoder" or "Conv_*" -> "encoder" (Group A IMPALA stack / Group B conv trunk); "task_embed" -> "embedding";
    everything else in the trunk -> "torso" (Group A ln_in, dense_*, ln_*; Group B Dense_0).
    """
    try:
        from . import net as NET
        fn = getattr(NET, "module_groups", None)
    except Exception:  # noqa: BLE001
        fn = None
    if fn is not None:
        return {g: list(v) for g, v in fn(params).items()}
    out = {}
    for path in leaf_paths(params):
        keys = path.split("/")
        top, mod = keys[0], keys[1]
        if top == "heads":
            g = f"head/{mod}"
        elif mod == "encoder" or mod.startswith("Conv_"):
            g = "encoder"
        elif mod == "task_embed":
            g = "embedding"
        else:
            g = "torso"
        out.setdefault(g, []).append(path)
    return out


def effective_rank(F) -> float:
    """exp(entropy of normalized singular values) of the column-centred matrix F (n x d), float64."""
    F = np.asarray(F, np.float64)
    s = np.linalg.svd(F - F.mean(axis=0, keepdims=True), compute_uv=False)
    tot = s.sum()
    if not np.isfinite(tot) or tot <= 0:
        return float("nan")
    p = s / tot
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def srank(F, delta: float = 0.01) -> int:
    """Study-2 srank_delta (diag/run_qa.py): uncentred singular values, smallest k with cumulative share >= 1-delta."""
    s = np.linalg.svd(np.asarray(F, np.float64), compute_uv=False)
    c = np.cumsum(s) / max(s.sum(), 1e-12)
    return int(np.searchsorted(c, 1.0 - delta) + 1)


def dormant_scores(F) -> np.ndarray:
    """Study-2 dormancy score per unit: mean_s |h_si| / mean_i(mean_s |h_si|)."""
    act = np.abs(np.asarray(F, np.float64)).mean(axis=0)
    return act / max(act.mean(), 1e-12)


def cosine_stats(dots, n1sq, n2sq) -> dict:
    """Cosines dots / sqrt(n1sq n2sq) over chunks; chunks where either norm is 0 (or nonfinite) are not divided but
    counted in "zero_norm". Returns {"mean", "per_chunk" (None where undefined), "zero_norm", "n"}."""
    dots, n1sq, n2sq = (np.asarray(x, np.float64).ravel() for x in (dots, n1sq, n2sq))
    ok = (n1sq > 0) & (n2sq > 0) & np.isfinite(n1sq) & np.isfinite(n2sq) & np.isfinite(dots)
    cos = np.full(dots.shape, np.nan)
    cos[ok] = dots[ok] / np.sqrt(n1sq[ok] * n2sq[ok])
    return {"mean": _rnd(cos[ok].mean()) if ok.any() else None,
            "per_chunk": [(_rnd(c) if o else None) for c, o in zip(cos, ok)],
            "zero_norm": int((~ok).sum()), "n": int(dots.size)}


def c51_coverage(positions, probs, z, proj) -> dict:
    """Per-sample C51 coverage before projection (module docstring). positions, probs (B, K); z (m,); proj (B, m)."""
    below = jnp.sum(probs * (positions < z[0]), axis=-1)
    above = jnp.sum(probs * (positions > z[-1]), axis=-1)
    before = jnp.sum(probs * positions, axis=-1)
    after = jnp.sum(proj * z, axis=-1)
    recon = jnp.max(jnp.abs(H.project_c51(positions, probs, z) - proj), axis=-1)
    return {"mass_below": below, "mass_above": above, "mean_before": before, "mean_after": after, "recon_err": recon}


def hl_clip(y) -> dict:
    """HL-Gauss scalar target clipping: {"y", "clipped" (0/1), "clip_mag" = |y - clip(y, -10, 10)|}."""
    c = jnp.clip(y, H.VMIN, H.VMAX)
    return {"y": y, "clipped": (jnp.abs(y - c) > 0).astype(y.dtype), "clip_mag": jnp.abs(y - c)}


def categorical_quantile(p, spec, tau: float):
    """tau-quantile of a categorical head law p (..., m): C51 atoms as point masses, HL bins uniform within bins."""
    m = p.shape[-1]
    cdf = jnp.cumsum(p, axis=-1)
    idx = jnp.clip(jnp.sum(cdf < tau, axis=-1), 0, m - 1)
    if spec.support == "atoms":
        return H.atoms(m, p.dtype)[idx]
    e = H.hl_edges(m, p.dtype)
    prev = jnp.where(idx > 0, jnp.take_along_axis(cdf, jnp.maximum(idx - 1, 0)[..., None], axis=-1)[..., 0], 0.0)
    pi = jnp.take_along_axis(p, idx[..., None], axis=-1)[..., 0]
    frac = jnp.clip((tau - prev) / jnp.maximum(pi, 1e-30), 0.0, 1.0)
    return e[idx] + frac * (e[idx + 1] - e[idx])


def head_semantics(anchor) -> dict:
    """Target semantics label per head (§14: label HL-Gauss smoothing and PDC horizon)."""
    c = anchor.cfg
    lvl_n = int(getattr(c, "level_n", 1))
    out = {}
    for i, s in enumerate(anchor.specs):
        if anchor.family == "hl":
            out[s.name] = f"hl_main_3step_gauss_smoothed_sigma{c.sigma_per_bin:g}bin"
        elif anchor.family == "c51":
            out[s.name] = "c51_main_3step_distributional_projected"
        elif anchor.family == "pdc_hl_c51":
            if i == 0:
                out[s.name] = f"hl_base_3step_gauss_smoothed_sigma{c.sigma_per_bin:g}bin"
            elif i == 1:
                out[s.name] = f"c51_level1_{lvl_n}step_twohot_of_scalar_target_base_horizon{lvl_n}"
            else:
                out[s.name] = f"c51_level{i}_{lvl_n}step_recursive_on_L{i - 1}_horizon{lvl_n * i}"
        else:
            out[s.name] = f"{anchor.family}_{s.name}"
    return out


# ===================================================================================================== device parts
def _sums(y) -> dict:
    y = jnp.asarray(y)
    return {"sum": jnp.sum(y), "sumsq": jnp.sum(y * y), "zero": jnp.sum(y == 0).astype(jnp.int32),
            "nonfinite": jnp.sum(~jnp.isfinite(y)).astype(jnp.int32), "count": jnp.asarray(y.size, jnp.int32)}


def _features_with_stats(net, params, obs, task):
    """Trunk output h (B, width) and activation sums of every trunk module call (outputs; LayerNorm inputs too)."""
    if not hasattr(net, "trunk"):
        h = net.features(params, obs, task)
        return h, {"trunk.__call__:out": _sums(h)}
    rec = {}

    def put(key, v):
        k, i = key, 2
        while k in rec:
            k, i = f"{key}#{i}", i + 1
        rec[k] = _sums(v)

    def icpt(next_fun, args, kwargs, context):
        y = next_fun(*args, **kwargs)
        if context.method_name in ("setup",) or not isinstance(y, jnp.ndarray) or \
                not jnp.issubdtype(y.dtype, jnp.floating):
            return y
        try:
            path = "/".join(context.module.scope.path) or "trunk"
        except Exception:  # noqa: BLE001
            path = type(context.module).__name__
        put(f"{path}.{context.method_name}:out", y)
        if isinstance(context.module, nn.LayerNorm) and args and isinstance(args[0], jnp.ndarray):
            put(f"{path}.{context.method_name}:in", args[0])
        return y

    with nn.intercept_methods(icpt):
        h = net.trunk.apply({"params": params["trunk"]}, obs, task)
    return h, rec


def _value_stats(anchor, out, a0=None) -> dict:
    """Per-state value and spread arrays from head outputs {head: (n, A, size)} (module docstring)."""
    specs = anchor.specs
    acting = specs[0]
    q = LS.head_mean(acting, out[acting.name])                      # (n, A)
    srt = jnp.sort(q, axis=-1)
    ga = jnp.argmax(q, axis=-1)
    res = {"q": q, "gap": srt[:, -1] - srt[:, -2], "greedy": ga, "heads": {}}

    def at(x, a):
        return jnp.take_along_axis(x, a[:, None], axis=1)[:, 0]

    means = {}
    for s in specs:
        x = out[s.name]
        if s.kind != "categorical":
            means[s.name] = LS.head_mean(s, x)
            continue
        z = LS.support(s, x.dtype)
        logp = jax.nn.log_softmax(x, axis=-1)
        p = jnp.exp(logp)
        mean = jnp.sum(p * z, axis=-1)
        std = jnp.sqrt(jnp.maximum(jnp.sum(p * (z - mean[..., None]) ** 2, axis=-1), 0.0))
        ent = -jnp.sum(p * logp, axis=-1)
        iqr = categorical_quantile(p, s, 0.75) - categorical_quantile(p, s, 0.25)
        lo, hi = p[..., 0], p[..., -1]
        means[s.name] = mean
        d = {}
        for nm, v in (("std", std), ("iqr", iqr), ("entropy", ent), ("mass_lo", lo), ("mass_hi", hi)):
            d[f"{nm}_greedy"] = at(v, ga)
            d[f"{nm}_allact"] = jnp.mean(v, axis=1)
            if a0 is not None:
                d[f"{nm}_a0"] = at(v, a0)
        d["mean_greedy"] = at(mean, ga)
        res["heads"][s.name] = d
    if anchor.pdc:
        base = means[acting.name]
        lv = {}
        for s in specs[1:]:
            diff = means[s.name] - base
            lv[s.name] = {"mean_diff_greedy": at(diff, ga), "mean_diff_allact": jnp.mean(diff, axis=1),
                          "disagree": (jnp.argmax(means[s.name], axis=-1) != ga).astype(q.dtype)}
        res["levels"] = lv
    return res


def _targets_chunk(anchor, params, target, o1, o3, task, rew, done):
    """Production targets (losses.compute_targets on the same outputs as anchors._targets) plus the pre-projection
    quantities of the module docstring, for one chunk."""
    net, specs, fam, c = anchor.net, anchor.specs, anchor.family, anchor.cfg
    acting = specs[0]
    dt = anchor.dtype
    rew, done = rew.astype(dt), done.astype(dt)
    if anchor.pdc:
        B = o1.shape[0]
        o13, t13 = jnp.concatenate([o1, o3]), jnp.concatenate([task, task])
        on, tg = net.apply(params, o13, t13), net.apply(target, o13, t13)
        on1, on3 = {k: v[:B] for k, v in on.items()}, {k: v[B:] for k, v in on.items()}
        tg1, tg3 = {k: v[:B] for k, v in tg.items()}, {k: v[B:] for k, v in tg.items()}
    else:
        on1 = tg1 = None
        on3, tg3 = net.apply(params, o3, task), net.apply(target, o3, task)
    lvl_n = int(getattr(c, "level_n", 1))
    tgt = LS.compute_targets(fam, specs, on1, on3, tg1, tg3, rew, done, c.gamma, c.sigma_per_bin, level_n=lvl_n)
    G3, b3 = LS.nstep(rew, done, c.gamma, 3)
    x3 = LS.select(tg3[acting.name], tgt["a3"])
    extra = {}
    if fam in ("hl", "pdc_hl_c51"):
        extra[acting.name] = hl_clip(G3 + b3 * LS.head_mean(acting, x3))
    elif fam in ("c51", "c51_precond"):
        z = H.atoms(acting.size, dt)
        extra[acting.name] = c51_coverage(G3[:, None] + b3[:, None] * z, jax.nn.softmax(x3, axis=-1), z,
                                          tgt[acting.name])
    if fam == "pdc_hl_c51":
        if lvl_n == 1:
            G1, b1 = LS.nstep(rew, done, c.gamma, 1)
            tgl = tg1
        else:
            G1, b1, tgl = G3, b3, tg3
        a1 = tgt["a1"]
        levels = specs[1:]
        for k, s in enumerate(levels, start=1):
            z = H.atoms(s.size, dt)
            if k == 1:
                y1 = G1 + b1 * LS.head_mean(acting, LS.select(tgl[acting.name], a1))
                pos, pr = y1[:, None], jnp.ones_like(y1)[:, None]
            else:
                pos = G1[:, None] + b1[:, None] * z
                pr = jax.nn.softmax(LS.select(tgl[levels[k - 2].name], a1), axis=-1)
            extra[s.name] = c51_coverage(pos, pr, z, tgt[s.name])
    return tgt, extra


def _tdot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def _leaf_sq(tree):
    ls = jax.tree_util.tree_leaves(tree)
    return (jnp.stack([jnp.sum(jnp.square(x)) for x in ls]),
            jnp.stack([jnp.sum(~jnp.isfinite(x)).astype(jnp.int32) for x in ls]))


def _head_loss_mean(anchor, spec, out, a0, tg):
    return jnp.mean(LS.head_loss(anchor.family, spec, out[spec.name], a0, tg[spec.name], anchor.c_m,
                                 anchor.cfg.kappa)["opt"])


def _grad_chunk(anchor, params, o0, task, a0, tg):
    """Per-chunk gradient of the training loss, and (PDC) the per-head shared-parameter gradient terms."""
    net, specs = anchor.net, anchor.specs

    def total(p):
        out = net.heads(p, net.features(p, o0, task))
        return sum(_head_loss_mean(anchor, s, out, a0, tg) for s in specs)

    g = jax.grad(total)(params)
    sq, nf = _leaf_sq(g)
    st = {"sq": sq, "nonfinite": nf}
    if anchor.pdc:
        def feats(tr):
            return net.features({"trunk": tr, "heads": params["heads"]}, o0, task)

        h0, vjp = jax.vjp(feats, params["trunk"])
        cots = [jax.grad(lambda hh, s=s: _head_loss_mean(anchor, s, net.heads(params, hh), a0, tg))(h0)
                for s in specs]
        gb = vjp(cots[0])[0]

        def one(cv):
            gk = vjp(cv)[0]
            return _tdot(gk, gb), _tdot(gk, gk)

        dk, nk2 = jax.lax.map(one, jnp.stack(cots[1:]))
        gs = vjp(sum(cots[1:]))[0]
        st["pdc"] = {"nb2": _tdot(gb, gb), "dk": dk, "nk2": nk2, "ds": _tdot(gs, gb), "ns2": _tdot(gs, gs),
                     "trunk_total2": _tdot(g["trunk"], g["trunk"]),
                     "trunk_recon2": _tdot(jax.tree_util.tree_map(jnp.add, gb, gs),
                                           jax.tree_util.tree_map(jnp.add, gb, gs))}
    return g, st


def _opt_stats(opt_state, params, cfg, leaf_index: dict):
    """Per-parameter-leaf norms of the Adam moments and the AdamW step implied by them (see DEFINITIONS)."""
    if opt_state is None:
        return None
    flat = jax.tree_util.tree_leaves_with_path(opt_state)
    mu, nu, count, lr = {}, {}, None, None
    hp = {}
    for path, x in flat:
        names = [_key_name(p) for p in path]
        if "hyperparams" in names and names[-1] in ("b1", "b2", "eps", "weight_decay"):
            hp[names[-1]] = x
        names = [_key_name(p) for p in path]
        for which, store in (("mu", mu), ("nu", nu)):
            if which in names:
                i = names.index(which)
                store["/".join(names[i + 1:])] = x
        if names and names[-1] == "count" and count is None:
            count = x
        if names and names[-1] == "learning_rate" and lr is None:
            lr = x
    if not mu or not nu:
        return None
    # injected hyperparameters (train.make_tx: inject_hyperparams(adamw)) take precedence over cfg / defaults
    b1 = hp.get("b1", float(getattr(cfg, "adam_b1", 0.9)))
    b2 = hp.get("b2", float(getattr(cfg, "adam_b2", 0.999)))
    eps = hp.get("eps", float(getattr(cfg, "adam_eps", 1.5e-4)))
    wd = hp.get("weight_decay", float(getattr(cfg, "weight_decay", 1e-4)))
    t = jnp.maximum(jnp.asarray(count if count is not None else 0, jnp.float32), 1.0)
    lr_ = jnp.asarray(lr if lr is not None else getattr(cfg, "lr", 1e-4), jnp.float32)
    pflat = dict(zip(leaf_paths(params), jax.tree_util.tree_leaves(params)))
    n = len(leaf_index)
    mu2, nu_rms2, step2 = [jnp.zeros((), jnp.float32)] * n, [jnp.zeros((), jnp.float32)] * n, \
        [jnp.zeros((), jnp.float32)] * n
    for path, i in leaf_index.items():
        if path not in mu or path not in nu:
            continue
        m_, v_ = mu[path], nu[path]
        mhat, vhat = m_ / (1 - b1 ** t), v_ / (1 - b2 ** t)
        step = lr_ * (mhat / (jnp.sqrt(vhat) + eps) + wd * pflat[path])
        mu2[i] = jnp.sum(m_ * m_).astype(jnp.float32)
        nu_rms2[i] = jnp.sum(v_).astype(jnp.float32)       # sum of nu = sum of sqrt(nu)^2
        step2[i] = jnp.sum(step * step).astype(jnp.float32)
    return {"mu2": jnp.stack(mu2), "nu_sum": jnp.stack(nu_rms2), "step2": jnp.stack(step2),
            "count": jnp.asarray(count if count is not None else -1, jnp.int32), "lr": lr_}


def _device(anchor, chunk, cfg, params, target, opt_state, batch, aug_key, probe_obs, probe_task):
    """All device work for one learner; returns arrays only (jit-compiled, see _jitted)."""
    net = anchor.net
    obs0, obs1, obs3 = anchor.augment(batch, aug_key)
    task, act0 = batch["task"], batch["act0"]
    n = obs0.shape[0]
    nc = n // chunk

    def rs(x):
        return x.reshape((nc, chunk) + x.shape[1:])

    def unrs(x):
        return x.reshape((nc * chunk,) + x.shape[2:])

    def fwd(args):
        o, t = args
        h, act = _features_with_stats(net, params, o, t)
        return h, net.heads(params, h), act

    h0, out0, act = jax.lax.map(fwd, (rs(obs0), rs(task)))
    h0, out0 = unrs(h0), jax.tree_util.tree_map(unrs, out0)

    def tfwd(args):
        return _targets_chunk(anchor, params, target, *args)

    tgt, extra = jax.lax.map(tfwd, (rs(obs1), rs(obs3), rs(task), rs(batch["rew"]), rs(batch["done"])))
    tgt, extra = jax.tree_util.tree_map(unrs, tgt), jax.tree_util.tree_map(unrs, extra)

    losses = {}
    for s in anchor.specs:
        r = LS.head_loss(anchor.family, s, out0[s.name], act0, tgt[s.name], anchor.c_m, anchor.cfg.kappa)
        d = {"loss": r["loss"], "pred_mean_a0": r["pred"], "target_mean_a0": r["target"]}
        if s.kind == "categorical":
            z = LS.support(s, r["target"].dtype)
            tp = tgt[s.name]
            d["target_std_a0"] = jnp.sqrt(jnp.maximum(jnp.sum(tp * (z - r["target"][:, None]) ** 2, -1), 0.0))
        losses[s.name] = d
    if anchor.family == "c51_precond":
        for s in anchor.specs:
            losses[s.name]["opt"] = LS.head_loss(anchor.family, s, out0[s.name], act0, tgt[s.name], anchor.c_m,
                                                 anchor.cfg.kappa)["opt"]
    values = _value_stats(anchor, out0, act0)

    tgt_heads = {s.name: tgt[s.name] for s in anchor.specs}

    def gbody(acc, args):
        o, t, a, tg = args
        g, st = _grad_chunk(anchor, params, o, t, a, tg)
        return jax.tree_util.tree_map(jnp.add, acc, g), st

    gsum, gst = jax.lax.scan(gbody, jax.tree_util.tree_map(jnp.zeros_like, params),
                             (rs(obs0), rs(task), rs(act0), jax.tree_util.tree_map(rs, tgt_heads)))
    gmean_sq, _ = _leaf_sq(jax.tree_util.tree_map(lambda x: x / nc, gsum))
    psq, pnf = _leaf_sq(params)
    tsq, tnf = _leaf_sq(target)
    leaf_index = {p: i for i, p in enumerate(leaf_paths(params))}
    res = {"h0": h0, "act": act, "losses": losses, "values": values, "extra": extra, "grad": gst,
           "gmean_sq": gmean_sq, "param_sq": psq, "param_nf": pnf, "target_sq": tsq, "target_nf": tnf,
           "opt": _opt_stats(opt_state, params, cfg, leaf_index)}
    if probe_obs is not None:
        npb = probe_obs.shape[0]
        pc = max(d for d in range(1, min(chunk, npb) + 1) if npb % d == 0)
        pt = jnp.full((npb,), probe_task, jnp.int32)
        ph, pout, pact = jax.lax.map(fwd, (probe_obs.reshape((npb // pc, pc) + probe_obs.shape[1:]),
                                           pt.reshape(npb // pc, pc)))
        ph = ph.reshape((npb,) + ph.shape[2:])
        pout = jax.tree_util.tree_map(lambda x: x.reshape((npb,) + x.shape[2:]), pout)
        res["probe"] = {"h": ph, "act": pact, "values": _value_stats(anchor, pout)}
    return res


_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _jitted(anchor, chunk: int, cfg):
    """One compiled device function per (anchor, chunk, cfg); jax.jit retraces on new shapes by itself."""
    per = _CACHE.setdefault(anchor, {})
    key = (chunk, id(cfg))
    if key not in per:
        per[key] = (jax.jit(functools.partial(_device, anchor, chunk, cfg), static_argnums=(6,)), cfg)
    return per[key][0]


# ===================================================================================================== host summary
def _act_summary(act) -> dict:
    out = {}
    for k, d in act.items():
        s = {f: np.asarray(v, np.float64).sum() for f, v in d.items()}
        cnt = max(s["count"], 1.0)
        mean = s["sum"] / cnt
        ms = s["sumsq"] / cnt
        out[k] = {"mean": _rnd(mean), "std": _rnd(math.sqrt(max(ms - mean * mean, 0.0)) if np.isfinite(ms) else ms),
                  "rms": _rnd(math.sqrt(ms) if np.isfinite(ms) and ms >= 0 else ms),
                  "frac_zero": _rnd(s["zero"] / cnt), "nonfinite": int(s["nonfinite"]), "count": int(s["count"])}
    return out


def _feature_summary(h) -> tuple:
    h = np.asarray(h, np.float64)
    score = dormant_scores(h)
    s = np.linalg.svd(h - h.mean(0, keepdims=True), compute_uv=False)
    norms = np.linalg.norm(h, axis=1)
    d = {"dim": int(h.shape[1]), "n": int(h.shape[0]), "norm": summ(norms),
         "dormant_frac": _rnd(np.mean(score <= DORMANT_TAU)), "dormant_tau": DORMANT_TAU,
         "zero_on_all_states_frac": _rnd(np.mean(np.all(h == 0, axis=0))),
         "erank": _rnd(effective_rank(h)), "srank01": srank(h), "nonfinite": int((~np.isfinite(h)).sum())}
    arrays = {"feat_norm": norms, "dormant_score": score, "sv_centred": s}
    return d, arrays


def _values_summary(v, pdc: bool) -> tuple:
    out = {"q_all": summ(v["q"]), "q_greedy": summ(np.max(np.asarray(v["q"]), axis=1)), "top1_minus_top2": summ(v["gap"]),
           "heads": {}}
    arrays = {"q": np.asarray(v["q"]), "gap": np.asarray(v["gap"]), "greedy": np.asarray(v["greedy"]).astype(np.uint8)}
    for h, d in v["heads"].items():
        out["heads"][h] = {k: summ(x) for k, x in d.items()}
        for k in ARRAY_SPREAD_KEYS:
            if k in d:
                arrays[f"{h}/{k}"] = np.asarray(d[k])
    if pdc and "levels" in v:
        out["levels"] = {}
        for h, d in v["levels"].items():
            out["levels"][h] = {"mean_diff_greedy": summ(d["mean_diff_greedy"]),
                                "mean_diff_allact": summ(d["mean_diff_allact"]),
                                "greedy_disagree_rate": _rnd(np.mean(np.asarray(d["disagree"])))}
            arrays[f"{h}/mean_diff_greedy"] = np.asarray(d["mean_diff_greedy"])
            arrays[f"{h}/disagree"] = np.asarray(d["disagree"]).astype(np.uint8)
    return out, arrays


def _group(vals, groups: dict, index: dict, kind: str = "sum") -> dict:
    vals = np.asarray(vals, np.float64)
    return {g: float(vals[[index[p] for p in ps]].sum()) for g, ps in groups.items()}


def compute(anchor, cfg, params, target_params, opt_state, batch, gbar, key, probe_obs=None, probe_task: int = 0):
    """§14 diagnostics of ONE learner on the given windows. Returns the JSON record; per-state arrays are under the
    key "arrays" (NumPy; `run` writes them to the .npz and removes the key). `key` is used for augmentation only."""
    t0 = time.time()
    n = int(batch["obs0"].shape[0])
    chunk = min(int(getattr(cfg, "batch_size", 256)), n)
    assert n % chunk == 0, f"diag windows n={n} must be a multiple of the chunk size {chunk}"
    per = _CACHE.get(anchor, {})
    fresh = (chunk, id(cfg)) not in per
    fn = _jitted(anchor, chunk, cfg)
    po = None if probe_obs is None else jnp.asarray(probe_obs, jnp.uint8)
    dev = fn(params, target_params, opt_state, batch, key, po, int(probe_task))
    dev = jax.device_get(dev)
    t_dev = time.time() - t0

    specs = anchor.specs
    groups = module_groups(params)
    paths = leaf_paths(params)
    index = {p: i for i, p in enumerate(paths)}
    nparam = {g: int(sum(int(np.prod(np.shape(x))) for p, x in zip(paths, jax.tree_util.tree_leaves(params))
                         if p in ps)) for g, ps in groups.items()}
    trunk_groups = [g for g in groups if not g.startswith("head/")]
    groups_all = dict(groups, shared=[p for g in trunk_groups for p in groups[g]], all=list(paths))
    nparam["shared"] = sum(nparam[g] for g in trunk_groups)
    nparam["all"] = sum(nparam[g] for g in groups)
    arrays = {}

    # ---- heads: losses, targets, coverage, spread
    sem = head_semantics(anchor)
    vals, varr = _values_summary(dev["values"], anchor.pdc)
    arrays.update(varr)
    heads = {}
    nonfinite_loss = 0
    for s in specs:
        L = dev["losses"][s.name]
        nonfinite_loss += int((~np.isfinite(np.asarray(L["loss"], np.float64))).sum())
        h = {"semantics": sem[s.name], "kind": s.kind, "support": s.support, "size": s.size,
             "loss": summ(L["loss"]), "loss_mean": _rnd(np.mean(np.asarray(L["loss"], np.float64))),
             "pred_mean_a0": summ(L["pred_mean_a0"]), "target_mean_a0": summ(L["target_mean_a0"])}
        for k in ("loss", "pred_mean_a0", "target_mean_a0", "target_std_a0"):
            if k in L:
                arrays[f"{s.name}/{k}"] = np.asarray(L[k])
        if "target_std_a0" in L:
            h["target_std_a0"] = summ(L["target_std_a0"])
            h["pred_std_a0"] = vals["heads"][s.name]["std_a0"]
        if s.name in vals["heads"]:
            h["spread"] = vals["heads"].pop(s.name)
        ex = dev["extra"].get(s.name)
        if ex is not None and "mass_below" in ex:
            mb, ma = np.asarray(ex["mass_below"], np.float64), np.asarray(ex["mass_above"], np.float64)
            dlt = np.asarray(ex["mean_after"], np.float64) - np.asarray(ex["mean_before"], np.float64)
            h["c51_coverage"] = {"mass_below": summ(mb), "mass_above": summ(ma),
                                 "mass_below_mean": _rnd(mb.mean()), "mass_above_mean": _rnd(ma.mean()),
                                 "frac_states_below": _rnd(np.mean(mb > 0)), "frac_states_above": _rnd(np.mean(ma > 0)),
                                 "mean_before": summ(ex["mean_before"]), "mean_after": summ(ex["mean_after"]),
                                 "delta_signed": summ(dlt), "delta_abs": summ(np.abs(dlt)),
                                 "recon_max_err": _rnd(np.max(np.asarray(ex["recon_err"], np.float64)))}
            for k in ("mass_below", "mass_above", "mean_before"):
                arrays[f"{s.name}/{k}"] = np.asarray(ex[k])
        if ex is not None and "clip_mag" in ex:
            h["hl_clip"] = {"y": summ(ex["y"]), "clip_frac": _rnd(np.mean(np.asarray(ex["clipped"], np.float64))),
                            "clip_mag": summ(ex["clip_mag"]),
                            "clip_mag_clipped_only": summ(np.asarray(ex["clip_mag"])[np.asarray(ex["clipped"]) > 0])}
            arrays[f"{s.name}/y3"] = np.asarray(ex["y"])
        heads[s.name] = h
    vals.pop("heads")

    # ---- gradients, parameters, optimiser moments
    gst = dev["grad"]
    sq_chunks = np.asarray(gst["sq"], np.float64)                       # (nc, leaves)
    grads = {}
    for g, ps in groups_all.items():
        ii = [index[p] for p in ps]
        per_chunk = np.sqrt(sq_chunks[:, ii].sum(axis=1))
        l2m = math.sqrt(float(np.asarray(dev["gmean_sq"], np.float64)[ii].sum()))
        grads[g] = {"l2_b256": _rnd(per_chunk.mean()), "rms_b256": _rnd(per_chunk.mean() / math.sqrt(max(nparam[g], 1))),
                    "l2_mean": _rnd(l2m), "rms_mean": _rnd(l2m / math.sqrt(max(nparam[g], 1))),
                    "l2_per_chunk": [_rnd(x) for x in per_chunk], "n_params": nparam[g],
                    "nonfinite": int(np.asarray(gst["nonfinite"])[:, ii].sum())}
    pn = {g: {"l2": _rnd(math.sqrt(v)), "n_params": nparam[g]} for g, v in _group(dev["param_sq"], groups_all, index).items()}
    for g, v in _group(dev["param_nf"], groups_all, index).items():
        pn[g]["nonfinite"] = int(v)
    tn = {g: {"l2": _rnd(math.sqrt(v))} for g, v in _group(dev["target_sq"], groups_all, index).items()}
    for g, v in _group(dev["target_nf"], groups_all, index).items():
        tn[g]["nonfinite"] = int(v)
    opt = None
    if dev["opt"] is not None:
        o = dev["opt"]
        opt = {"count": int(o["count"]), "lr": _rnd(o["lr"]), "modules": {}}
        mu2, nus, st2 = (_group(o[k], groups_all, index) for k in ("mu2", "nu_sum", "step2"))
        for g in groups_all:
            opt["modules"][g] = {"mu_l2": _rnd(math.sqrt(mu2[g])),
                                 "sqrt_nu_rms": _rnd(math.sqrt(nus[g] / max(nparam[g], 1))),
                                 "adamw_step_proxy_l2": _rnd(math.sqrt(st2[g])),
                                 "step_proxy_to_param_ratio": _rnd(math.sqrt(st2[g]) / max(math.sqrt(
                                     float(_group(dev["param_sq"], {g: groups_all[g]}, index)[g])), 1e-30))}

    pdc = None
    if anchor.pdc:
        p = gst["pdc"]
        nb2 = np.asarray(p["nb2"], np.float64)
        nk2 = np.asarray(p["nk2"], np.float64)                       # (nc, L)
        dk = np.asarray(p["dk"], np.float64)
        ns2, ds = np.asarray(p["ns2"], np.float64), np.asarray(p["ds"], np.float64)
        tt, tr = np.asarray(p["trunk_total2"], np.float64), np.asarray(p["trunk_recon2"], np.float64)
        lv = [s.name for s in specs[1:]]
        pdc = {"shared_grad": {
            "base_l2": _rnd(np.sqrt(nb2).mean()),
            "level_l2": {h: _rnd(np.sqrt(nk2[:, i]).mean()) for i, h in enumerate(lv)},
            "levels_sum_l2": _rnd(np.sqrt(ns2).mean()),
            "cos_base_level": {h: cosine_stats(dk[:, i], nb2, nk2[:, i]) for i, h in enumerate(lv)},
            "cos_base_levels_sum": cosine_stats(ds, nb2, ns2),
            "zero_norm_base_chunks": int(np.sum(~(nb2 > 0))),
            "zero_norm_level_chunks": {h: int(np.sum(~(nk2[:, i] > 0))) for i, h in enumerate(lv)},
            "zero_norm_sum_chunks": int(np.sum(~(ns2 > 0))),
            "check_rel_err_total_vs_base_plus_levels": _rnd(np.max(np.abs(np.sqrt(tt) - np.sqrt(tr)) /
                                                                   np.maximum(np.sqrt(tt), 1e-30))),
            "per_chunk": {"base_l2": [_rnd(x) for x in np.sqrt(nb2)],
                          "level_l2": [[_rnd(x) for x in r] for r in np.sqrt(nk2)],
                          "levels_sum_l2": [_rnd(x) for x in np.sqrt(ns2)]}},
            "levels": vals.pop("levels", None)}

    act = _act_summary(dev["act"])
    feat, farr = _feature_summary(dev["h0"])
    arrays.update(farr)
    emb = None
    for path, x in zip(paths, jax.tree_util.tree_leaves(params)):
        if "embed" in path.lower() and np.ndim(x) == 2:
            emb = {"param": path, "raw_row_norm": [_rnd(v) for v in np.linalg.norm(np.asarray(x, np.float64), axis=1)],
                   "note": "rows are L2-normalised to 1 in the forward pass (net.Trunk.embedding)"}
            break
    probe = None
    if "probe" in dev:
        pv, parr = _values_summary(dev["probe"]["values"], anchor.pdc)
        pfeat, pfarr = _feature_summary(dev["probe"]["h"])
        probe = {"n": int(np.asarray(dev["probe"]["h"]).shape[0]), "task": int(probe_task), "features": pfeat,
                 "activations": _act_summary(dev["probe"]["act"]), "values": pv}
        arrays.update({f"probe/{k}": v for k, v in {**parr, **pfarr}.items()})

    nonfinite = {"losses": nonfinite_loss,
                 "activations": int(sum(v["nonfinite"] for v in act.values())),
                 "gradients": grads["all"]["nonfinite"], "params": pn["all"]["nonfinite"],
                 "target_params": tn["all"]["nonfinite"]}
    gb = np.asarray(gbar, np.float64).ravel()
    floor = float(getattr(cfg, "gbar_floor", 1.0))
    rec = {
        "schema": SCHEMA, "family": anchor.family, "net": getattr(anchor.cfg, "net", "impala"),
        "m": int(anchor.cfg.m), "L": int(anchor.cfg.L) if anchor.pdc else None,
        "level_n": int(getattr(anchor.cfg, "level_n", 1)) if anchor.pdc else None,
        "n_windows": n, "chunk": chunk, "n_chunks": n // chunk,
        "gbar": {"current": [_rnd(x) for x in gb], "applied": [_rnd(max(x, floor)) for x in gb], "floor": floor,
                 "history": "train logs (eval.jsonl gbar per evaluation point)"},
        "heads": heads, "values": vals, "pdc": pdc,
        "grads": grads, "params": pn, "target_params": tn, "optimizer": opt,
        "activations": act, "features": feat, "embedding": emb,
        "nonfinite": nonfinite, "probe": probe,
        "module_groups": groups,
        "definitions": DEFINITIONS,
    }
    rt = {"seconds": _rnd(time.time() - t0), "device_seconds": _rnd(t_dev), "compiled_this_call": bool(fresh)}
    try:
        ms = jax.local_devices()[0].memory_stats() or {}
        rt["gpu_bytes_in_use"] = ms.get("bytes_in_use")
        rt["gpu_peak_bytes_in_use"] = ms.get("peak_bytes_in_use")
    except Exception:  # noqa: BLE001
        pass
    rec["runtime"] = rt
    rec["arrays"] = arrays
    return rec


# ===================================================================================================== probe states
class _NumpyOnlyUnpickler(pickle.Unpickler):
    _OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
           ("numpy._core.multiarray", "scalar"), ("builtins", "dict"), ("builtins", "list")}

    def find_class(self, module, name):
        if (module, name) not in self._OK:
            raise pickle.UnpicklingError(f"refusing global {module}.{name}")
        return super().find_class(module, name)


def probe_path(game: str, root: str | None = None) -> str:
    if root is None:
        pd = os.environ.get("PROJ_DATA") or os.path.join("/data/user_data", os.environ.get("USER", ""), "pdc-study")
        root = os.path.join(pd, "probes")
    return os.path.join(root, f"{game.lower()}-mse-s0.pkl")


@functools.lru_cache(maxsize=8)
def load_probe_obs(game: str, root: str | None = None, n: int = 1024):
    """Study-1 probe stacks of `game` (module docstring): (<= n, 84, 84, 4) uint8, n evenly spaced of the 6,000,
    or None if the file is absent. Returns (obs, provenance dict)."""
    path = probe_path(game, root)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        d = _NumpyOnlyUnpickler(f).load()
    s = np.asarray(d["s"], np.uint8)
    assert s.ndim == 4 and s.shape[1:] == (84, 84, 4), s.shape
    idx = np.unique(np.linspace(0, s.shape[0] - 1, min(n, s.shape[0])).round().astype(np.int64))
    meta = dict(d.get("meta", {}))
    meta.pop("ref_ckpt", None)   # a home-relative absolute path; not written to outputs
    prov = {"file": os.path.basename(path), "n_file": int(s.shape[0]), "n_used": int(idx.size),
            "selection": "np.linspace(0, n_file-1, n_used).round()", "meta": meta,
            "source": "study 1 src/pdc_initial/probes.py build (reference policy: study-1 mse learner seed 0)"}
    return s[idx], prov


# ===================================================================================================== trainer hook
def _run_dir(trainer, k: int) -> str:
    if hasattr(trainer, "run_dir"):
        return trainer.run_dir(k)
    files = getattr(trainer, "files", None)
    if files:
        return files[k].root
    return os.path.join(trainer.out, trainer.runs[k].tag)


def _f16(x):
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.floating):
        return x.astype(np.float16)
    if np.issubdtype(x.dtype, np.integer) and x.dtype.itemsize > 2:
        return x.astype(np.int16)
    return x


def write_outputs(run_dir: str, eval_index: int, rec: dict) -> dict:
    """Append rec (without "arrays") to <run_dir>/diag.jsonl and write the arrays to <run_dir>/diag3/e<idx>.npz.
    Singular values and dormancy scores stay float32; per-state arrays are float16."""
    arrays = rec.pop("arrays", {})
    # Study 3 (A4, 2026-11-26): with DMS_DIAG_NPZ_ROOT set, the .npz goes to <root>/<run>/<seed dir>/diag3/ on compute
    # storage (kept there, not harvested; 70 points x ~250 KB would exceed the harvest cap). diag.jsonl stays in run_dir.
    root = os.environ.get("DMS_DIAG_NPZ_ROOT")
    npz_base = os.path.join(root, *os.path.normpath(run_dir).split(os.sep)[-2:]) if root else run_dir
    os.makedirs(os.path.join(npz_base, "diag3"), exist_ok=True)
    rel = os.path.join("diag3", f"e{int(eval_index):02d}.npz")
    keep32 = ("sv_centred", "dormant_score")
    payload = {k.replace("/", "__"): (np.asarray(v, np.float32) if k.split("/")[-1] in keep32 else _f16(v))
               for k, v in arrays.items()}
    tmp = os.path.join(npz_base, rel + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, os.path.join(npz_base, rel))
    rec["npz"] = {"path": rel if not root else os.path.join(npz_base, rel),
                  "bytes": os.path.getsize(os.path.join(npz_base, rel)), "keys": sorted(payload)}
    with open(os.path.join(run_dir, "diag.jsonl"), "a") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return rec


def run(trainer, eval_index: int) -> list:
    """§14 diagnostics of every learner of `trainer` at evaluation point `eval_index` (module docstring)."""
    cfg, anchor = trainer.cfg, trainer.anchor
    n = int(getattr(cfg, "diag_windows", 1024))
    games = list(getattr(cfg, "games", ()))
    probe, prov = None, None
    if len(games) == 1 and getattr(cfg, "diag_probe", True):
        got = load_probe_obs(games[0])
        if got is not None:
            probe, prov = got
    out = []
    for k in range(trainer.K):
        seed = int(trainer.seeds[k])
        base = jax.random.fold_in(jax.random.PRNGKey(seed), KEY_SALT + int(eval_index))
        k_sample, k_compute = jax.random.split(base)
        batch = trainer.sample_windows(k, n, k_sample)
        lk = trainer.learner_k(k) if hasattr(trainer, "learner_k") else tree_index(trainer.learner, k)
        gbar = np.asarray(trainer.gbar_eff())[k]
        rec = compute(anchor, cfg, lk["params"], lk["target"], lk.get("opt"), batch, gbar, k_compute,
                      probe_obs=probe, probe_task=0)
        lrs = getattr(trainer, "lrs", None)
        head = {"eval_index": int(eval_index), "step": int(getattr(trainer, "step", -1)), "seed": seed, "k": k,
                "lr": None if lrs is None else float(lrs[k]), "games": games, "diag_windows": n,
                "sampling": {"key": f"fold_in(PRNGKey({seed}), {KEY_SALT:#x} + {int(eval_index)}) -> split",
                             "method": "trainer.sample_windows (training batch structure, current Gbar)"}}
        if rec.get("probe") is not None:
            rec["probe"]["provenance"] = prov
        rec = {**head, **rec}
        out.append(write_outputs(_run_dir(trainer, k), eval_index, rec))
    return out
