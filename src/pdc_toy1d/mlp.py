"""MLP stage of Part A (project.md §5.2 "Two stages" item 2; R7, R13; brief p1d-learn "Stage 2"). JAX on CPU.

Network (R13): input s / (N - 1); two hidden layers of width 64, each Dense -> LayerNorm -> ReLU; one linear output
per head. Initialisation: LeCun-normal kernels (truncated normal, variance 1 / fan_in) and zero biases for every
Dense layer, LayerNorm scale 1 and bias 0, epsilon 1e-6 (the flax defaults).

Training: Adam (optax ``scale_by_adam`` defaults: b1 0.9, b2 0.999, eps 1e-8) with the run's step size; batch 64 of
(uniform state, one transition); targets from a target network copied every 100 updates (R7). Losses (mean over the
batch, summed over heads with weight 1): MSE 1/2 (v - y)^2; HL-Gauss and C51 cross-entropy; preconditioned C51 the
surrogate sum_i stop_grad(c_m C^T C (p - q))_i logits_i; quantile heads the surrogate sum_i stop_grad(g_i) theta_i,
with g the quantile Huber gradient (:func:`qr_grad_jax`); both surrogates give the gradient that the spec names.

Runs (seed x step size) are sharded over the local devices with ``jax.pmap`` and vectorised within a device with
``jax.vmap``. XLA runs these kernels on one thread, so the driver splits the CPU into one device per core
(:func:`host_devices_flag`). Runs with the same seed share the initial network (``PRNGKey(seed)``) and the data
stream.
"""
from __future__ import annotations

import time
from typing import Dict, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.scipy.special import ndtr as _jndtr

from .chain import make_variant
from .heads import (
    KAPPA,
    N_QUANT,
    LearnerSpec,
    Support,
    build_targets,
    c51_index_weights,
    c_m_scale,
    head_dim,
    log_softmax,
    pc51_direction,
    qr_grad_dense,
    quantile_taus,
    softmax,
)
from .tabular import make_stream

HIDDEN = 64
BATCH = 64
TARGET_EVERY = 100
CHUNK = 10            # updates per jitted scan; checkpoints are multiples of it
LN_EPS = 1e-6


# ---------------------------------------------------------------------------------------------------------------------
# JAX versions of the two backend-specific steps
# ---------------------------------------------------------------------------------------------------------------------

def project_jax(sup: Support, atoms, probs):
    """Pi_C onto the atoms of ``sup`` (JAX scatter); same contract as :func:`pdc_toy1d.heads.project_np`."""
    probs = jnp.broadcast_to(probs, atoms.shape)
    lo, wl, wu, out = c51_index_weights(sup, atoms, jnp)
    lead, k, m = atoms.shape[:-1], atoms.shape[-1], sup.m

    def one(l, a, b):
        return jnp.zeros(m, dtype=probs.dtype).at[l].add(a).at[l + 1].add(b)

    q = jax.vmap(one)(lo.reshape(-1, k), (probs * wl).reshape(-1, k), (probs * wu).reshape(-1, k))
    clipped = jnp.sum(probs * out, axis=-1)
    return q.reshape(lead + (m,)), clipped


def qr_grad_jax(theta, T, tau, kappa: float = KAPPA):
    """The quantile Huber gradient (JAX), dense O(M J) form :func:`pdc_toy1d.heads.qr_grad_dense`.

    On XLA CPU the dense form measured faster than sorting and ``searchsorted`` (2026-11-20: 53 ms against 76 ms
    for 24 x 64 rows of 200 x 200 pairs), and it is exact.
    """
    return qr_grad_dense(theta, T, tau, kappa, jnp)


# ---------------------------------------------------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------------------------------------------------

def init_params(key, spec: LearnerSpec, sup: Support, M: int = N_QUANT):
    """Parameters of the trunk and of one linear head per head of ``spec``."""
    lecun = jax.nn.initializers.lecun_normal()
    keys = jax.random.split(key, 2 + len(spec.heads))
    params = {
        "d1": {"w": lecun(keys[0], (1, HIDDEN), jnp.float32), "b": jnp.zeros(HIDDEN)},
        "ln1": {"scale": jnp.ones(HIDDEN), "bias": jnp.zeros(HIDDEN)},
        "d2": {"w": lecun(keys[1], (HIDDEN, HIDDEN), jnp.float32), "b": jnp.zeros(HIDDEN)},
        "ln2": {"scale": jnp.ones(HIDDEN), "bias": jnp.zeros(HIDDEN)},
        "heads": [],
    }
    for h, (_, kind) in enumerate(spec.heads):
        dim = head_dim(kind, sup.m, M)
        params["heads"].append({"w": lecun(keys[2 + h], (HIDDEN, dim), jnp.float32), "b": jnp.zeros(dim)})
    return params


def _layernorm(h, p):
    mu = jnp.mean(h, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(h - mu), axis=-1, keepdims=True)
    return (h - mu) * jax.lax.rsqrt(var + LN_EPS) * p["scale"] + p["bias"]


def forward(params, x):
    """Head outputs for inputs ``x`` (..., 1): a list with one array (..., dim) per head."""
    h = jax.nn.relu(_layernorm(x @ params["d1"]["w"] + params["d1"]["b"], params["ln1"]))
    h = jax.nn.relu(_layernorm(h @ params["d2"]["w"] + params["d2"]["b"], params["ln2"]))
    return [h @ hp["w"] + hp["b"] for hp in params["heads"]]


# ---------------------------------------------------------------------------------------------------------------------
# Loss and update
# ---------------------------------------------------------------------------------------------------------------------

def make_loss(spec: LearnerSpec, sup: Support, n_states: int, gamma: float, M: int = N_QUANT,
              kappa: float = KAPPA):
    """loss(params, target_params, (s, r, sp, d)) -> (total loss, clipped mass per head), for one run."""
    c_m = c_m_scale(sup.m)
    tau = jnp.asarray(quantile_taus(M), dtype=jnp.float32)
    kinds = [k for _, k in spec.heads]
    scale = 1.0 / (n_states - 1)

    def loss_fn(params, target_params, batch):
        s, r, sp, d = batch
        x = (s.astype(jnp.float32) * scale)[:, None]
        xn = (jnp.minimum(sp, n_states - 1).astype(jnp.float32) * scale)[:, None]
        disc = gamma * (1.0 - d)
        cur = forward(params, x)
        nxt = [jax.lax.stop_gradient(o) for o in forward(target_params, xn)]
        targets, clipped = build_targets(spec, sup, nxt, r, disc, jnp, project_jax, _jndtr)
        total = 0.0
        for h, kind in enumerate(kinds):
            o, tg = cur[h], jax.lax.stop_gradient(targets[h])
            if kind == "value":
                per = 0.5 * jnp.square(o[:, 0] - tg)
            elif kind in ("hl", "cat"):
                if h == 0 and spec.base == "pc51":
                    dirn = jax.lax.stop_gradient(pc51_direction(softmax(o, jnp), tg, c_m, jnp))
                    per = jnp.sum(dirn * o, axis=-1)
                else:
                    per = -jnp.sum(tg * log_softmax(o, jnp), axis=-1)
            elif kind == "quant":
                g = jax.lax.stop_gradient(qr_grad_jax(o, tg, tau, kappa))
                per = jnp.sum(g * o, axis=-1)
            else:
                raise ValueError(kind)
            total = total + jnp.mean(per)
        return total, jnp.stack([jnp.mean(c) for c in clipped])

    return loss_fn


def make_runner(spec: LearnerSpec, sup: Support, n_states: int, gamma: float, M: int = N_QUANT,
                kappa: float = KAPPA):
    """pmap(vmap(chunk)): CHUNK updates for every run; runs are sharded over the local devices (leading axis) and
    vectorised within a device. Carry: (params, target, opt_state, update count, lr, clipped-mass sum)."""
    loss_fn = make_loss(spec, sup, n_states, gamma, M, kappa)
    adam = optax.scale_by_adam()

    def update(carry, batch):
        params, target, opt_state, u, lr, clip_acc = carry
        (_, clipped), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, target, batch)
        upd, opt_state = adam.update(grads, opt_state)
        params = jax.tree_util.tree_map(lambda p, g: p - lr * g, params, upd)
        u = u + 1
        copy = (u % TARGET_EVERY) == 0
        target = jax.tree_util.tree_map(lambda t, p: jnp.where(copy, p, t), target, params)
        return (params, target, opt_state, u, lr, clip_acc + clipped), None

    def chunk(carry, data):
        carry, _ = jax.lax.scan(update, carry, data)
        return carry

    return jax.pmap(jax.vmap(chunk)), adam


def host_devices_flag(n: int) -> str:
    """The XLA flag that splits the host CPU into ``n`` devices (set it in XLA_FLAGS before JAX starts)."""
    return f"--xla_force_host_platform_device_count={int(n)}"


def train_mlp(variant, spec: LearnerSpec, sup: Support, lrs: Sequence[float], seeds: Sequence[int],
              n_updates: int, ckpts: Sequence[int], M: int = N_QUANT,
              streams: Optional[Dict[int, dict]] = None, kappa: float = KAPPA) -> dict:
    """Train R = len(lrs) MLP runs of ``spec`` in parallel; run i uses step size lrs[i] and seed seeds[i].

    Runs are sharded over ``jax.local_device_count()`` devices (one per CPU when the driver sets
    :func:`host_devices_flag`); the run list is padded with copies of the last run to a multiple of the device
    count, and the copies are dropped. Returns dict(``tables``: one array (n_ckpt, R, N, dim) per head with the
    network outputs at every state after each checkpoint; ``clipped``: (R, n_heads) mean clipped target mass per
    update; ``seconds``; ``compile_seconds``; ``devices``).
    """
    t0 = time.perf_counter()
    p = make_variant(variant)
    N, gamma = p.n_states, float(p.gamma)
    if n_updates % CHUNK:
        raise ValueError(f"n_updates must be a multiple of {CHUNK}")
    ck = sorted(int(c) for c in ckpts)
    if any(c % CHUNK for c in ck):
        raise ValueError(f"checkpoints must be multiples of {CHUNK}")
    seeds = [int(s) for s in seeds]
    R = len(seeds)
    if len(lrs) != R:
        raise ValueError("lrs and seeds must have the same length")
    n_dev = max(1, min(jax.local_device_count(), R))
    per = -(-R // n_dev)
    Rp = per * n_dev
    lrs_p = np.asarray(list(lrs) + [lrs[-1]] * (Rp - R), dtype=np.float32)
    seeds_p = seeds + [seeds[-1]] * (Rp - R)
    if streams is None:
        streams = {}
    for sd in set(seeds):
        if sd not in streams or streams[sd]["s"].shape[0] < n_updates:
            streams[sd] = make_stream(p, sd, n_updates, BATCH, "mlp")
    useeds = sorted(set(seeds))
    pos = np.array([useeds.index(sd) for sd in seeds_p])
    S = np.stack([streams[sd]["s"][:n_updates] for sd in useeds]).astype(np.int32)        # (U, T, B)
    Rw = np.stack([streams[sd]["r"][:n_updates] for sd in useeds]).astype(np.float32)
    SP = np.stack([streams[sd]["sp"][:n_updates] for sd in useeds]).astype(np.int32)
    Dn = np.stack([streams[sd]["d"][:n_updates] for sd in useeds]).astype(np.float32)

    def shard(x):
        return x.reshape((n_dev, per) + x.shape[1:])

    keys = jnp.stack([jax.random.PRNGKey(sd) for sd in seeds_p])
    params = jax.vmap(lambda k: init_params(k, spec, sup, M))(keys)
    runner, adam = make_runner(spec, sup, N, gamma, M, kappa)
    opt_state = jax.vmap(adam.init)(params)
    H = len(spec.heads)
    carry = (params, params, opt_state, jnp.zeros(Rp, jnp.int32), jnp.asarray(lrs_p), jnp.zeros((Rp, H)))
    carry = jax.tree_util.tree_map(lambda x: shard(np.asarray(x)), carry)
    xs = jnp.asarray((np.arange(N, dtype=np.float32) / (N - 1))[:, None])
    evaluate = jax.pmap(jax.vmap(lambda prm: forward(prm, xs)))

    dims = [head_dim(k, sup.m, M) for _, k in spec.heads]
    snaps = [np.empty((len(ck), R, N, dm), dtype=np.float64) for dm in dims]
    ck_set = set(ck)
    ci = 0
    compile_s = None
    for u0 in range(0, n_updates, CHUNK):
        sl = slice(u0, u0 + CHUNK)
        data = (shard(S[pos, sl]), shard(Rw[pos, sl]), shard(SP[pos, sl]), shard(Dn[pos, sl]))
        tc = time.perf_counter()
        carry = runner(carry, data)
        if compile_s is None:
            jax.block_until_ready(carry[3])
            compile_s = time.perf_counter() - tc
        if u0 + CHUNK in ck_set:
            outs = evaluate(carry[0])
            for h in range(H):
                snaps[h][ci] = np.asarray(outs[h], dtype=np.float64).reshape((Rp, N, dims[h]))[:R]
            ci += 1
    clipped = np.asarray(carry[5], dtype=np.float64).reshape(Rp, H)[:R] / max(n_updates, 1)
    return dict(tables=snaps, clipped=clipped, seconds=time.perf_counter() - t0, compile_seconds=compile_s,
                checkpoints=ck, devices=n_dev)
