"""Targets and per-head losses of the six anchors, on network outputs (mta-spec §3–§4).

These functions take network outputs, not parameters; `anchors.py` runs the network and calls them.

Batch window (pmt-heads brief, batch contract): rew (B, 3) = r~_t..r~_{t+2}; done (B, 3) = d_t..d_{t+2}, where d_i = 1
means the segment ended after reward i. An n-step sum stops at the first d = 1 inside the window (mta-spec §3):
    G_n = sum_{i<n} gamma^i alive_i r~_i,   boot_n = gamma^n alive_n,   alive_i = prod_{k<i} (1 - d_k),
    y_n = G_n + boot_n * mbar(s_n, a'_n).
Main heads (and the PDC base) use n = 3 at s_3 = obs3; PDC levels use n = 1 at s_1 = obs1.

Families (anchor number -> family): 1 "hl", 2 "c51", 3 "qr", 4 "c51_precond", 5 "pdc_hl_c51", 6 "pdc_mse_qr",
7 "twohot" (ablation, owner H6 2026-11-22: the C51 head and loss with a scalar target, Pi_C[delta_{clip(y_3)}]).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from . import heads as H

FAMILIES = {1: "hl", 2: "c51", 3: "qr", 4: "c51_precond", 5: "pdc_hl_c51", 6: "pdc_mse_qr", 7: "twohot"}


def nstep(rew: jnp.ndarray, done: jnp.ndarray, gamma: float, n: int):
    """(G_n, boot_n) of the window, each (B,). Terms after the first d = 1 are masked (mta-spec §3)."""
    alive = jnp.ones_like(rew[:, 0])
    G = jnp.zeros_like(rew[:, 0])
    for i in range(n):
        G = G + (gamma ** i) * alive * rew[:, i]
        alive = alive * (1.0 - done[:, i])
    return G, (gamma ** n) * alive


def select(x: jnp.ndarray, a: jnp.ndarray) -> jnp.ndarray:
    """x[b, a[b]] for x (B, A, ...) -> (B, ...)."""
    return x[jnp.arange(x.shape[0]), a]


def support(spec, dtype):
    """The support of a categorical head: C51 atoms or HL-Gauss bin centres on [-10, 10]."""
    return H.atoms(spec.size, dtype) if spec.support == "atoms" else H.hl_centres(spec.size, dtype)


def head_mean(spec, x: jnp.ndarray) -> jnp.ndarray:
    """Head mean over the last axis (mta-spec §4): categorical sum p z, HL sum p c, QR mean theta, scalar q.

    x: (..., size) for categorical/quantile heads, (...) for scalar heads.
    """
    if spec.kind == "scalar":
        return x
    if spec.kind == "quantile":
        return H.quantile_mean(x)
    return H.categorical_mean(x, support(spec, x.dtype))


def compute_targets(family: str, specs, on1, on3, tg1, tg3, rew, done, gamma: float, sigma_per_bin: float,
                    level_n: int = 1) -> dict:
    """Targets of every head (no gradient), plus the bootstrap actions a3 (and a1 for PDC).

    on1/on3: online-network outputs at the augmented s_1/s_3 (dict head -> array); tg1/tg3: target-network outputs.
    on1/tg1 may be None for non-PDC families. specs[0] is the acting head (main, or the PDC base).
    Double Q (mta-spec §3, R-P1): a'_j = argmax_a mean_online(s_j, a) of the acting head; the target network evaluates.
    Returns {head name: target} with target = probabilities (B, m) for categorical heads, samples (B, N) for quantile
    heads, y (B,) for the scalar head; and "a3" (B,), "a1" (B,) (PDC only).
    level_n (PDC only; owner H7): 1 = levels back up one step at s_1 (default, the design used throughout); 3 = levels
    use the same 3-step window as the base: L1 = encode(y_3), Lk = Pi[G_3 + gamma^3 (1 - d) z under L(k-1)(s_3, a'_3)],
    so level k spans 3k steps. "a1" is then a'_3.
    """
    dtype = rew.dtype
    acting = specs[0]
    out = {}
    G3, b3 = nstep(rew, done, gamma, 3)
    a3 = jnp.argmax(head_mean(acting, on3[acting.name]), axis=-1)
    out["a3"] = a3
    x3 = select(tg3[acting.name], a3)  # target network, acting head, at (s_3, a'_3)

    if family in ("hl", "pdc_hl_c51"):  # anchor 1 / anchor-5 base: enc_HL(clip(y_3, -10, 10))
        m = acting.size
        y3 = G3 + b3 * head_mean(acting, x3)
        out[acting.name] = H.hl_gauss_encode(jnp.clip(y3, H.VMIN, H.VMAX), H.hl_edges(m, dtype),
                                             H.hl_sigma(m, sigma_per_bin))
    elif family in ("c51", "c51_precond"):  # anchors 2, 4: Pi_C[sum_j pbar_j delta_{G3 + boot3 z_j}]
        z = H.atoms(acting.size, dtype)
        out[acting.name] = H.project_c51(G3[:, None] + b3[:, None] * z, jax.nn.softmax(x3, axis=-1), z)
    elif family == "twohot":  # anchor 7 (ablation): C51 atoms and CE, target = two-hot of the scalar y_3
        z = H.atoms(acting.size, dtype)
        y3 = G3 + b3 * head_mean(acting, x3)
        out[acting.name] = H.two_hot(jnp.clip(y3, H.VMIN, H.VMAX), z)
    elif family == "qr":  # anchor 3: samples T_j = G3 + boot3 thetabar_j
        out[acting.name] = G3[:, None] + b3[:, None] * x3
    elif family == "pdc_mse_qr":  # anchor-6 base: y_3 with mbar = qbar^0
        out[acting.name] = G3 + b3 * x3
    else:
        raise ValueError(family)

    if family.startswith("pdc"):
        if level_n == 1:
            G1, b1 = nstep(rew, done, gamma, 1)
            a1 = jnp.argmax(head_mean(acting, on1[acting.name]), axis=-1)  # online base at s_1 (R-P1)
        elif level_n == 3:  # owner H7: levels on the base's 3-step window (gamma^3 bootstrap at s_3)
            G1, b1, a1, tg1 = G3, b3, a3, tg3
        else:
            raise ValueError(f"level_n must be 1 or 3, got {level_n}")
        out["a1"] = a1
        y1 = G1 + b1 * head_mean(acting, select(tg1[acting.name], a1))  # target base mean at (s_n, a'_n)
        levels = specs[1:]
        for k, spec in enumerate(levels, start=1):
            if family == "pdc_hl_c51":
                z = H.atoms(spec.size, dtype)
                if k == 1:  # L1: sharp two-hot of y_1
                    out[spec.name] = H.two_hot(y1, z)
                else:  # Lk: Pi_C[r~_0 + gamma (1 - d_0) z under pbar^{k-1}(s_1, a'_1)]
                    prev = jax.nn.softmax(select(tg1[levels[k - 2].name], a1), axis=-1)
                    out[spec.name] = H.project_c51(G1[:, None] + b1[:, None] * z, prev, z)
            else:
                if k == 1:  # L1: the single sample y_1
                    out[spec.name] = y1[:, None]
                else:  # Lk: samples r~_0 + gamma (1 - d_0) thetabar^{k-1}_j(s_1, a'_1)
                    out[spec.name] = G1[:, None] + b1[:, None] * select(tg1[levels[k - 2].name], a1)
    return jax.lax.stop_gradient(out)


def head_loss(family: str, spec, x_all: jnp.ndarray, act0: jnp.ndarray, target: jnp.ndarray,
              c_m: float | None = None, kappa: float = 1.0) -> dict:
    """Per-sample loss of one head at (s_0, a_0) (mta-spec §4). x_all: online output (B, A, size) or (B, A).

    Returns per-sample arrays (B,): "loss" (CE / quantile Huber / squared error), "opt" (the term that is
    differentiated: the anchor-4 surrogate for family "c51_precond", else "loss"), "pred" (head mean at (s_0, a_0)),
    "target" (mean of the target distribution / samples, or y).
    """
    x = select(x_all, act0)
    if spec.kind == "categorical":
        loss = H.ce(x, target)
        opt = H.precond_surrogate(x, target, c_m) if family == "c51_precond" else loss
        tmean = jnp.sum(target * support(spec, x.dtype), axis=-1)
    elif spec.kind == "quantile":
        loss = opt = H.quantile_huber(x, target, kappa)
        tmean = jnp.mean(target, axis=-1)
    else:  # scalar (anchor-6 base): 1/2 (q0 - y3)^2
        loss = opt = 0.5 * (x - target) ** 2
        tmean = target
    return {"loss": loss, "opt": opt, "pred": head_mean(spec, x), "target": tmean}
