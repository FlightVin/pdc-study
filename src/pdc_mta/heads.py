"""Distribution primitives for the Phase 2 heads (mta-spec §4).

All functions are pure `jax.numpy` and keep the dtype of their inputs (float32 in runs, float64 in tests).
Conventions (mta-spec §4):
- support [vmin, vmax] = [-10, 10];
- C51 atoms z = linspace(vmin, vmax, m);
- HL-Gauss edges e = linspace(vmin, vmax, m + 1), centres c_i = (e_i + e_{i+1}) / 2, sigma = 0.75 * (vmax - vmin) / m;
- QR quantile midpoints tau_i = (2i - 1) / (2M), i = 1..M.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf

VMIN = -10.0
VMAX = 10.0


# ----------------------------------------------------------------------------------------------------------------------
# Supports
# ----------------------------------------------------------------------------------------------------------------------
def atoms(m: int, dtype=jnp.float32, vmin: float = VMIN, vmax: float = VMAX) -> jnp.ndarray:
    """C51 atoms z = linspace(vmin, vmax, m) (mta-spec §4)."""
    return jnp.asarray(np.linspace(vmin, vmax, m), dtype=dtype)


def hl_edges(m: int, dtype=jnp.float32, vmin: float = VMIN, vmax: float = VMAX) -> jnp.ndarray:
    """HL-Gauss bin edges e = linspace(vmin, vmax, m + 1) (mta-spec §4, anchor 1)."""
    return jnp.asarray(np.linspace(vmin, vmax, m + 1), dtype=dtype)


def hl_centres(m: int, dtype=jnp.float32, vmin: float = VMIN, vmax: float = VMAX) -> jnp.ndarray:
    """HL-Gauss bin centres c_i = (e_i + e_{i+1}) / 2 (mta-spec §4)."""
    e = np.linspace(vmin, vmax, m + 1)
    return jnp.asarray(0.5 * (e[:-1] + e[1:]), dtype=dtype)


def hl_sigma(m: int, sigma_per_bin: float = 0.75, vmin: float = VMIN, vmax: float = VMAX) -> float:
    """HL-Gauss width sigma = 0.75 * (20 / m) (mta-spec §4, anchor 1)."""
    return float(sigma_per_bin * (vmax - vmin) / m)


def taus(M: int, dtype=jnp.float32) -> jnp.ndarray:
    """Quantile midpoints tau_i = (2i - 1) / (2M), i = 1..M (mta-spec §4, anchor 3)."""
    return jnp.asarray((2.0 * np.arange(1, M + 1) - 1.0) / (2.0 * M), dtype=dtype)


# ----------------------------------------------------------------------------------------------------------------------
# Categorical projection, two-hot, HL-Gauss encoding
# ----------------------------------------------------------------------------------------------------------------------
def project_c51(positions: jnp.ndarray, probs: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
    """Categorical projection Pi_C (mta-spec §4) of sum_j probs_j * delta_{positions_j} onto the atoms z.

    Each position is clipped to [z_0, z_{m-1}]; its mass is split linearly between its two neighbouring atoms
    (triangular kernel max(0, 1 - |x - z_i| / dz)). Mass is conserved; inside the support the mean is conserved too.

    Args: positions (..., K), probs (..., K), z (m,) evenly spaced. Returns (..., m).
    """
    m = z.shape[0]
    dz = (z[-1] - z[0]) / (m - 1)
    x = jnp.clip(positions, z[0], z[-1])
    w = jnp.clip(1.0 - jnp.abs(x[..., None, :] - z[:, None]) / dz, 0.0, 1.0)  # (..., m, K)
    return jnp.sum(w * probs[..., None, :], axis=-1)


def two_hot(y: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
    """Sharp two-hot encoding of the scalars y (...,) on the atoms z: Pi_C[delta_y] (mta-spec §4, PDC level 1)."""
    return project_c51(y[..., None], jnp.ones_like(y)[..., None], z)


def hl_gauss_encode(y: jnp.ndarray, edges: jnp.ndarray, sigma: float) -> jnp.ndarray:
    """HL-Gauss encoding of the scalars y (...,) on m bins (mta-spec §4, Stop Regressing App. A).

    enc(y)_i = [erf((e_{i+1} - y)/(sqrt2 sigma)) - erf((e_i - y)/(sqrt2 sigma))]
               / [erf((e_m - y)/(sqrt2 sigma)) - erf((e_0 - y)/(sqrt2 sigma))].
    The caller clips y to the support first (anchor 1 encodes clip(y, -10, 10)). Returns (..., m).
    """
    cdf = erf((edges - y[..., None]) / float(np.sqrt(2.0) * sigma))  # (..., m+1)
    return (cdf[..., 1:] - cdf[..., :-1]) / (cdf[..., -1:] - cdf[..., :1])


# ----------------------------------------------------------------------------------------------------------------------
# Head means (mta-spec §4: categorical sum p z; HL sum p c; QR mean theta; scalar q)
# ----------------------------------------------------------------------------------------------------------------------
def categorical_mean(logits: jnp.ndarray, support: jnp.ndarray) -> jnp.ndarray:
    """Mean sum_i softmax(logits)_i support_i over the last axis."""
    return jnp.sum(jax.nn.softmax(logits, axis=-1) * support, axis=-1)


def quantile_mean(theta: jnp.ndarray) -> jnp.ndarray:
    """Mean of the quantile values over the last axis."""
    return jnp.mean(theta, axis=-1)


# ----------------------------------------------------------------------------------------------------------------------
# Losses (per sample; the caller averages over the batch)
# ----------------------------------------------------------------------------------------------------------------------
def ce(logits: jnp.ndarray, target_probs: jnp.ndarray) -> jnp.ndarray:
    """Cross-entropy -sum_i q_i log softmax(logits)_i over the last axis (per sample)."""
    return -jnp.sum(target_probs * jax.nn.log_softmax(logits, axis=-1), axis=-1)


def quantile_huber(theta: jnp.ndarray, samples: jnp.ndarray, kappa: float = 1.0) -> jnp.ndarray:
    """Quantile Huber loss sum_i mean_j rho^kappa_{tau_i}(T_j - theta_i) (mta-spec §4, anchor 3), per sample.

    rho^kappa_tau(u) = |tau - 1{u < 0}| * L_kappa(u) / kappa, with L_kappa(u) = u^2/2 if |u| <= kappa else
    kappa (|u| - kappa/2) (QR-DQN). Args: theta (B, M) predicted quantiles, samples (B, N) target samples. Returns (B,).
    """
    M = theta.shape[-1]
    tau = taus(M, theta.dtype)
    u = samples[..., None, :] - theta[..., :, None]  # (B, M, N): u_ij = T_j - theta_i
    abs_u = jnp.abs(u)
    huber = jnp.where(abs_u <= kappa, 0.5 * u * u, kappa * (abs_u - 0.5 * kappa))
    weight = jnp.abs(tau[:, None] - (u < 0).astype(theta.dtype))
    return jnp.sum(jnp.mean(weight * huber / kappa, axis=-1), axis=-1)


# ----------------------------------------------------------------------------------------------------------------------
# Preconditioner (Kastner et al. 2025 Eq. 9; mta-spec §4 anchor 4; project.md §6.2)
# ----------------------------------------------------------------------------------------------------------------------
def precond_matrix(m: int) -> np.ndarray:
    """C (m x m) with C_ij = 1 if i >= j else 0 (lower triangular ones; C p is the CDF). Float64 NumPy."""
    return np.tril(np.ones((m, m), dtype=np.float64))


@functools.lru_cache(maxsize=None)
def precond_ctc(m: int) -> np.ndarray:
    """C^T C (m x m), float64 NumPy, cached per m. (C^T C)_ij = m - max(i, j) with 0-based indices."""
    C = precond_matrix(m)
    return C.T @ C


@functools.lru_cache(maxsize=None)
def precond_scale(m: int, n_pairs: int = 10_000, seed: int = 0) -> float:
    """Preconditioner scale c_m (mta-spec §4; project.md §6.2), cached per m.

    c_m = mean ||p - q||_2 / mean ||C^T C (p - q)||_2 over n_pairs pairs p, q ~ Dirichlet(1_m).
    # SPEC-QUESTION: "numpy seed 0" does not name the generator or the draw order. Chosen:
    # rng = np.random.default_rng(seed); p = rng.dirichlet(1_m, n_pairs) first, then q = rng.dirichlet(1_m, n_pairs).
    """
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(m), size=n_pairs)
    q = rng.dirichlet(np.ones(m), size=n_pairs)
    d = p - q
    g = d @ precond_ctc(m)  # C^T C is symmetric, so row-wise (C^T C d) = d @ C^T C
    return float(np.mean(np.linalg.norm(d, axis=1)) / np.mean(np.linalg.norm(g, axis=1)))


def precond_direction(logits: jnp.ndarray, target_probs: jnp.ndarray, c_m: float) -> jnp.ndarray:
    """The preconditioned logit gradient c_m C^T C (softmax(logits) - q) over the last axis (no stop-gradient)."""
    m = logits.shape[-1]
    ctc = jnp.asarray(precond_ctc(m), dtype=logits.dtype)
    d = jax.nn.softmax(logits, axis=-1) - target_probs
    return c_m * (d @ ctc)


def precond_surrogate(logits: jnp.ndarray, target_probs: jnp.ndarray, c_m: float) -> jnp.ndarray:
    """Anchor-4 surrogate per sample: sum_i stop_grad(c_m C^T C (p - q))_i * logits_i (mta-spec §4).

    Its gradient w.r.t. the logits is exactly c_m C^T C (p - q); its value has no meaning as a loss.
    """
    g = jax.lax.stop_gradient(precond_direction(logits, target_probs, c_m))
    return jnp.sum(g * logits, axis=-1)
