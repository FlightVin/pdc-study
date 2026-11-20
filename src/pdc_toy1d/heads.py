"""Heads, targets and update directions of Part A (project.md §5.2 "Heads and targets"; brief p1d-learn).

Shared by the tabular stage (NumPy, :mod:`pdc_toy1d.tabular`) and the MLP stage (JAX, :mod:`pdc_toy1d.mlp`).
Functions that take ``xp`` work with ``numpy`` and with ``jax.numpy``. The scatter step of the C51 projection has
one NumPy version here and one JAX version in mlp.py. The quantile gradient has a fast sort-based NumPy version here
(:func:`qr_grad_np`); the JAX stage uses the dense form (:func:`qr_grad_dense`), which is faster on XLA CPU.

Heads (project.md §5.2 table; the first study's pdc-spec.md §1-§3 adapted to the toy, d = 1 at the episode end):

=================  ===========================================================================================
kind ``value``     one value v(s) (MSE head, PDC MSE base)
kind ``hl``        logits on m HL-Gauss bins; bin edges ``linspace(vmin, vmax, m + 1)``; mass read at bin centres
kind ``cat``       logits on m C51 atoms ``linspace(vmin, vmax, m)`` (C51, preconditioned C51, PDC C51 levels)
kind ``quant``     M quantile values at tau_i = (2i - 1) / (2M) (QR head, PDC QR levels)
=================  ===========================================================================================

Targets (no gradient; ``disc`` = gamma * (1 - d)):

- MSE: y = r + disc * v(s').
- HL-Gauss: the HL-Gauss encoding of y = r + disc * mean(p(s')), with y clipped into the support (brief: "clip
  targets into the support"); sigma = 0.75 bin widths; the bin edges define the integration.
- C51 and preconditioned C51: Pi_C[ sum_j p_j(s') delta_(r + disc z_j) ] (linear projection; atoms outside the support
  are clipped to the edge atoms and their mass is recorded).
- QR: the samples T_j = r + disc * theta_j(s'), j = 1..M.
- PDC HL-Gauss/C51: base as HL-Gauss; level 1 the sharp two-hot Pi_C[delta_y] of the base's y; level k >= 2 the C51
  target built from level k - 1 at s'.
- PDC MSE/QR: base as MSE; level 1 the single sample y = r + disc * v0(s'); level k >= 2 the samples
  r + disc * theta^(k-1)_j(s').

Update directions on the head outputs (tabular SGD; the MLP stage gets the same directions by autodiff or by a
stop-gradient surrogate): MSE v - y; HL-Gauss and C51 p - q (the softmax cross-entropy gradient on the logits);
preconditioned C51 c_m * C^T C (p - q) with C the lower-triangular matrix of ones (project.md §4.4); QR the gradient of
the quantile Huber loss (kappa = 1; sum over predicted quantiles, mean over target samples).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.special import ndtr as _np_ndtr

# ---------------------------------------------------------------------------------------------------------------------
# Constants (project.md §5.2, R8; brief p1d-learn)
# ---------------------------------------------------------------------------------------------------------------------

N_ATOMS = 101          # m: C51 atoms and HL-Gauss bins (R8)
N_QUANT = 200          # M: quantiles (R8)
HL_SIGMA_BINS = 0.75   # HL-Gauss sigma in bin widths (R8)
# SPEC-QUESTION: with kappa = 1 every target spread of D, C and S is inside the quadratic Huber region, so quantile
# heads converge to expectile-like values (coin at s = 10: W1 about 0.39 to the true law). Kept at the spec value;
# the driver exposes --kappa (the loss is divided by kappa, as in QR-DQN, so the step scale is kept).
KAPPA = 1.0            # quantile Huber threshold (spec); must be > 0
C_M_PAIRS = 10_000     # Dirichlet(1_m) pairs for the preconditioner scale (brief p1d-learn)
C_M_SEED = 0           # numpy seed of those pairs

# One place for every support choice (brief p1d-learn "Supports"; project.md §5.2, R3, R8). Values are (vmin, vmax).
# D, C, S: returns lie in [-1, 1]; [-1.5, 1.5] keeps 0.5 >= 3 sigma_HL = 0.067 between each edge and +-1.
# G: the GT must have at most 1e-3 mass outside; the run driver computes that mass from the GT and records it.
# T: returns are heavy-tailed; targets are clipped into the support and the clipped mass is recorded (R3).
SUPPORTS = {
    "D": (-1.5, 1.5),
    "C": (-1.5, 1.5),
    "S": (-1.5, 1.5),
    "G": (-6.0, 6.0),
    "T": (-20.0, 20.0),
}


# ---------------------------------------------------------------------------------------------------------------------
# Supports
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Support:
    """C51 atoms and HL-Gauss bins on [vmin, vmax] with m atoms (and m bins)."""

    vmin: float
    vmax: float
    m: int = N_ATOMS
    z: np.ndarray = field(init=False, repr=False, compare=False)
    dz: float = field(init=False, repr=False, compare=False)
    edges: np.ndarray = field(init=False, repr=False, compare=False)
    centres: np.ndarray = field(init=False, repr=False, compare=False)
    width: float = field(init=False, repr=False, compare=False)
    sigma: float = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not self.vmax > self.vmin:
            raise ValueError(f"vmax must exceed vmin; got [{self.vmin}, {self.vmax}]")
        if self.m < 2:
            raise ValueError(f"m must be >= 2; got {self.m}")
        z = np.linspace(self.vmin, self.vmax, self.m)
        edges = np.linspace(self.vmin, self.vmax, self.m + 1)
        width = (self.vmax - self.vmin) / self.m
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "dz", (self.vmax - self.vmin) / (self.m - 1))
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "centres", 0.5 * (edges[:-1] + edges[1:]))
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "sigma", HL_SIGMA_BINS * width)

    def describe(self) -> dict:
        """The numbers to print and record (brief: "print them in the run output")."""
        return dict(vmin=self.vmin, vmax=self.vmax, m=self.m, atom_spacing=self.dz, bin_width=self.width,
                    hl_sigma=self.sigma, hl_margin_to_unit_returns_in_sigma=(self.vmax - 1.0) / self.sigma)


def make_support(variant: str, m: int = N_ATOMS) -> Support:
    """The support of ``variant`` from :data:`SUPPORTS`."""
    vmin, vmax = SUPPORTS[str(variant).upper()]
    return Support(float(vmin), float(vmax), int(m))


# ---------------------------------------------------------------------------------------------------------------------
# Learners
# ---------------------------------------------------------------------------------------------------------------------

_BASE_KIND = {"mse": "value", "hlgauss": "hl", "c51": "cat", "pc51": "cat", "qr": "quant"}
_LEVEL_KIND = {"c51": "cat", "qr": "quant"}


@dataclass(frozen=True)
class LearnerSpec:
    """One learner: a base head and, for PDC, L level heads (project.md §5.2)."""

    name: str
    base: str                       # 'mse' | 'hlgauss' | 'c51' | 'pc51' | 'qr'
    levels: Optional[str] = None    # None | 'c51' | 'qr'
    L: int = 0

    @property
    def heads(self) -> Tuple[Tuple[str, str], ...]:
        """((head name, head kind), ...): 'base' first, then 'L1' .. 'LL'."""
        out = [("base", _BASE_KIND[self.base])]
        if self.levels is not None:
            out += [(f"L{k}", _LEVEL_KIND[self.levels]) for k in range(1, self.L + 1)]
        return tuple(out)

    @property
    def is_pdc(self) -> bool:
        return self.levels is not None


LEARNERS = {
    "mse": LearnerSpec("mse", "mse"),
    "hlgauss": LearnerSpec("hlgauss", "hlgauss"),
    "c51": LearnerSpec("c51", "c51"),
    "pc51": LearnerSpec("pc51", "pc51"),
    "qr": LearnerSpec("qr", "qr"),
    "pdc_hlc51_L4": LearnerSpec("pdc_hlc51_L4", "hlgauss", "c51", 4),
    "pdc_hlc51_L8": LearnerSpec("pdc_hlc51_L8", "hlgauss", "c51", 8),
    "pdc_mseqr_L4": LearnerSpec("pdc_mseqr_L4", "mse", "qr", 4),
    "pdc_mseqr_L8": LearnerSpec("pdc_mseqr_L8", "mse", "qr", 8),
}


def head_dim(kind: str, m: int = N_ATOMS, M: int = N_QUANT) -> int:
    """Output size of one head."""
    return {"value": 1, "hl": m, "cat": m, "quant": M}[kind]


# ---------------------------------------------------------------------------------------------------------------------
# Elementary maps (xp = numpy or jax.numpy)
# ---------------------------------------------------------------------------------------------------------------------

def softmax(logits, xp=np):
    """Softmax over the last axis (max-shifted)."""
    a = logits - xp.max(logits, axis=-1, keepdims=True)
    e = xp.exp(a)
    return e / xp.sum(e, axis=-1, keepdims=True)


def log_softmax(logits, xp=np):
    a = logits - xp.max(logits, axis=-1, keepdims=True)
    return a - xp.log(xp.sum(xp.exp(a), axis=-1, keepdims=True))


def cat_mean(sup: Support, logits, xp=np):
    """Mean of a C51-type head: sum_i p_i z_i."""
    return xp.sum(softmax(logits, xp) * xp.asarray(sup.z, dtype=logits.dtype), axis=-1)


def hl_mean(sup: Support, logits, xp=np):
    """Mean of an HL-Gauss head: sum_i p_i c_i (bin centres)."""
    return xp.sum(softmax(logits, xp) * xp.asarray(sup.centres, dtype=logits.dtype), axis=-1)


def head_mean(kind: str, sup: Support, out, xp=np):
    """Mean of one head's output ``out`` (..., dim)."""
    if kind == "value":
        return out[..., 0]
    if kind == "hl":
        return hl_mean(sup, out, xp)
    if kind == "cat":
        return cat_mean(sup, out, xp)
    if kind == "quant":
        return xp.mean(out, axis=-1)
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------------------------------
# C51 projection Pi_C (linear split onto the two neighbouring atoms; clipping at both ends)
# ---------------------------------------------------------------------------------------------------------------------

def c51_index_weights(sup: Support, x, xp=np):
    """Linear-projection indices and weights of positions ``x`` (any shape) onto the atoms of ``sup``.

    Returns ``(l, w_l, w_u, outside)``: the lower atom index l (the upper one is l + 1), the weights on the two atoms
    (they sum to 1), and a boolean mask of the positions outside [vmin, vmax] (clipped to the edge atom).
    """
    outside = (x < sup.vmin) | (x > sup.vmax)
    b = (xp.clip(x, sup.vmin, sup.vmax) - sup.vmin) / sup.dz
    lf = xp.clip(xp.floor(b), 0, sup.m - 2)
    frac = xp.clip(b - lf, 0.0, 1.0)
    return lf.astype(xp.int32 if xp is not np else np.int64), 1.0 - frac, frac, outside


def project_np(sup: Support, atoms, probs):
    """Pi_C of the discrete laws (``atoms``, ``probs``) of shape (..., k) onto the m atoms (NumPy, scatter by bincount).

    Returns ``(q, clipped)``: q (..., m) and the probability mass that lay outside the support before clipping
    (..., ). Conserves mass exactly; conserves the mean when every atom lies inside the support.
    """
    atoms = np.asarray(atoms, dtype=np.float64)
    probs = np.broadcast_to(np.asarray(probs, dtype=np.float64), atoms.shape)
    lead, k, m = atoms.shape[:-1], atoms.shape[-1], sup.m
    a2 = atoms.reshape(-1, k)
    p2 = probs.reshape(-1, k)
    n = a2.shape[0]
    lo, wl, wu, out = c51_index_weights(sup, a2, np)
    idx = lo + (np.arange(n, dtype=np.int64) * m)[:, None]
    q = np.bincount(idx.ravel(), weights=(p2 * wl).ravel(), minlength=n * m)
    q += np.bincount((idx + 1).ravel(), weights=(p2 * wu).ravel(), minlength=n * m)
    clipped = np.sum(p2 * out, axis=-1)
    return q.reshape(lead + (m,)), clipped.reshape(lead)


def c51_atoms(sup: Support, r, disc, xp=np):
    """Shifted and scaled atoms r + disc * z_j, shape (..., m)."""
    z = xp.asarray(sup.z, dtype=xp.asarray(r).dtype)
    return r[..., None] + disc[..., None] * z


def two_hot_np(sup: Support, y):
    """Sharp two-hot of the scalars ``y``: Pi_C[delta_y] (NumPy)."""
    y = np.asarray(y, dtype=np.float64)
    return project_np(sup, y[..., None], np.ones(y.shape + (1,)))


# ---------------------------------------------------------------------------------------------------------------------
# HL-Gauss encoding (Stop Regressing, App. A; first study's pdc-spec.md §1)
# ---------------------------------------------------------------------------------------------------------------------

def hl_encode(sup: Support, y, xp=np, ndtr=None):
    """HL-Gauss encoding of the scalars ``y`` (any shape) on the bins of ``sup``.

    q_i = [Phi((e_(i+1) - y) / sigma) - Phi((e_i - y) / sigma)] / [Phi((e_m - y) / sigma) - Phi((e_0 - y) / sigma)],
    with y first clipped into [vmin, vmax]. Returns ``(q, outside)``: q (..., m) and the mask of the y that were
    clipped. Near an edge the encoded mean is pulled inward (the truncated Gaussian is renormalised on the support).
    """
    if ndtr is None:
        ndtr = _np_ndtr
    y = xp.asarray(y)
    outside = (y < sup.vmin) | (y > sup.vmax)
    yc = xp.clip(y, sup.vmin, sup.vmax)
    edges = xp.asarray(sup.edges, dtype=yc.dtype)
    cdf = ndtr((edges - yc[..., None]) / sup.sigma)
    mass = xp.maximum(cdf[..., 1:] - cdf[..., :-1], 0.0)
    q = mass / (cdf[..., -1:] - cdf[..., :1])
    return q, outside


# ---------------------------------------------------------------------------------------------------------------------
# Preconditioned C51 (Kastner et al. 2025; project.md §4.4, §6.2 rule for c_m)
# ---------------------------------------------------------------------------------------------------------------------

def ctc(d, xp=np):
    """C^T C d with C_ij = 1 if i >= j: C d is the cumulative sum, C^T x the reverse cumulative sum."""
    c = xp.cumsum(d, axis=-1)
    return xp.flip(xp.cumsum(xp.flip(c, axis=-1), axis=-1), axis=-1)


def pc51_direction(p, q, c_m: float, xp=np):
    """The preconditioned logit update direction c_m * C^T C (p - q)."""
    return c_m * ctc(p - q, xp)


@functools.lru_cache(maxsize=None)
def c_m_scale(m: int = N_ATOMS, n_pairs: int = C_M_PAIRS, seed: int = C_M_SEED) -> float:
    """c_m = mean ||p - q|| / mean ||C^T C (p - q)|| over ``n_pairs`` Dirichlet(1_m) pairs (Euclidean norms).

    Draws with ``np.random.default_rng(seed)``: first the n_pairs p vectors, then the n_pairs q vectors.
    """
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(m), size=n_pairs)
    q = rng.dirichlet(np.ones(m), size=n_pairs)
    d = p - q
    return float(np.mean(np.linalg.norm(d, axis=1)) / np.mean(np.linalg.norm(ctc(d), axis=1)))


# ---------------------------------------------------------------------------------------------------------------------
# Quantile regression (QR-DQN; quantile Huber, kappa = 1)
# ---------------------------------------------------------------------------------------------------------------------

def quantile_taus(M: int = N_QUANT) -> np.ndarray:
    """tau_i = (2i - 1) / (2M), i = 1..M."""
    return (2.0 * np.arange(1, M + 1) - 1.0) / (2.0 * M)


def qr_loss_dense(theta, T, tau, kappa: float = KAPPA, xp=np):
    """Quantile Huber loss: sum_i mean_j rho^kappa_(tau_i)(T_j - theta_i). theta (..., M), T (..., J) -> (...).

    rho^kappa_tau(u) = |tau - 1{u < 0}| L_kappa(u) / kappa with the Huber function L_kappa (QR-DQN). The division by
    kappa changes nothing at the spec value kappa = 1; for small kappa it keeps the gradient scale and approaches
    the pure quantile loss.
    """
    u = T[..., None, :] - theta[..., :, None]
    au = xp.abs(u)
    hub = xp.where(au <= kappa, 0.5 * u * u, kappa * (au - 0.5 * kappa))
    w = xp.abs(xp.asarray(tau)[:, None] - (u < 0))
    return xp.sum(xp.mean(w * hub, axis=-1), axis=-1) / kappa


def qr_grad_dense(theta, T, tau, kappa: float = KAPPA, xp=np):
    """d loss / d theta_i = -mean_j |tau_i - 1{T_j < theta_i}| clip(T_j - theta_i, -kappa, kappa) / kappa; O(M J)."""
    u = T[..., None, :] - theta[..., :, None]
    w = xp.abs(xp.asarray(tau)[:, None] - (u < 0))
    return -xp.mean(w * xp.clip(u, -kappa, kappa), axis=-1) / kappa


def qr_grad_from_counts(theta, t_sorted, a, b, c, tau, kappa: float = KAPPA, xp=np):
    """The quantile Huber gradient from the sorted targets and three counts (exact; O((M + J) log J) overall).

    ``a``, ``b``, ``c`` = number of targets strictly below theta - kappa, theta, theta + kappa. With prefix sums P of
    the sorted targets, the four regions of u = T - theta give
    sum_j w_ij clip(u_ij) = (1 - tau)(-kappa a + [P_b - P_a - (b - a) theta]) + tau([P_c - P_b - (c - b) theta]
    + kappa (J - c)), and the gradient is minus that over J kappa. The Huber derivative is continuous and 0 at
    u = 0, so ties do not change the result.
    """
    J = t_sorted.shape[-1]
    zeros = xp.zeros(t_sorted.shape[:-1] + (1,), dtype=t_sorted.dtype)
    P = xp.concatenate([zeros, xp.cumsum(t_sorted, axis=-1)], axis=-1)
    Pa = xp.take_along_axis(P, a, axis=-1)
    Pb = xp.take_along_axis(P, b, axis=-1)
    Pc = xp.take_along_axis(P, c, axis=-1)
    neg = (Pb - Pa) - (b - a) * theta
    pos = (Pc - Pb) - (c - b) * theta
    tau = xp.asarray(tau, dtype=theta.dtype)
    s = (1.0 - tau) * (-kappa * a + neg) + tau * (pos + kappa * (J - c))
    return -s / (J * kappa)


def count_below_np(t_sorted, x):
    """For each row, the number of entries of ``t_sorted`` strictly below each entry of ``x`` (exact, batched).

    t_sorted (..., J) sorted ascending; x (..., K). One stable merge sort per row; on ties x is placed first, so the
    count is strict.
    """
    t2 = t_sorted.reshape(-1, t_sorted.shape[-1])
    x2 = x.reshape(-1, x.shape[-1])
    n, K = x2.shape
    vals = np.concatenate([x2, t2], axis=1)
    order = np.argsort(vals, axis=1, kind="stable")
    is_x = order < K
    t_seen = np.cumsum(~is_x, axis=1)
    rows, pos = np.nonzero(is_x)
    out = np.empty((n, K), dtype=np.int64)
    out[rows, order[rows, pos]] = t_seen[rows, pos]
    return out.reshape(x.shape)


def qr_grad_np(theta, T, tau, kappa: float = KAPPA):
    """Fast exact quantile Huber gradient (NumPy): theta (..., M), T (..., J) -> (..., M)."""
    theta = np.asarray(theta, dtype=np.float64)
    t = np.sort(np.asarray(T, dtype=np.float64), axis=-1)
    M = theta.shape[-1]
    cnt = count_below_np(t, np.concatenate([theta - kappa, theta, theta + kappa], axis=-1))
    a, b, c = cnt[..., :M], cnt[..., M:2 * M], cnt[..., 2 * M:]
    return qr_grad_from_counts(theta, t, a, b, c, tau, kappa, np)


# ---------------------------------------------------------------------------------------------------------------------
# Targets of every head of a learner (shared by both stages)
# ---------------------------------------------------------------------------------------------------------------------

def build_targets(spec: LearnerSpec, sup: Support, nxt, r, disc, xp=np, project=None, ndtr=None):
    """Targets of every head of ``spec`` (project.md §5.2 table), from the head outputs ``nxt`` at s'.

    ``nxt``: list of arrays (..., dim), one per head, from the current table (tabular) or the target network (MLP).
    ``r``, ``disc``: (...,), with disc = gamma * (1 - d). ``project(sup, atoms, probs) -> (q, clipped)`` is the
    C51 projection of the array backend (default :func:`project_np`).

    Returns ``(targets, clipped)``, lists over heads: a value head gets y (...,); an ``hl`` or ``cat`` head gets
    q (..., m); a ``quant`` head gets samples (..., J) (J = M, or 1 for PDC level 1). ``clipped[h]`` (...,) is the
    target mass that lay outside the support and was clipped into it (0 for value and quantile heads).
    """
    if project is None:
        project = project_np
    zero = xp.zeros_like(r)
    targets, clipped = [], []
    # base head
    # SPEC-QUESTION: "clip targets into the support" (T) is applied to the heads that have a support (HL-Gauss, C51
    # and its levels). MSE and QR targets are not clipped: they have no support, and clipping them would remove the
    # heavy-tail effect that prediction A6 tests.
    if spec.base == "mse":
        y = r + disc * nxt[0][..., 0]
        targets.append(y)
        clipped.append(zero)
    elif spec.base == "hlgauss":
        y = r + disc * hl_mean(sup, nxt[0], xp)
        q, out = hl_encode(sup, y, xp, ndtr)
        targets.append(q)
        clipped.append(out.astype(r.dtype))
    elif spec.base in ("c51", "pc51"):
        y = None
        q, c = project(sup, c51_atoms(sup, r, disc, xp), softmax(nxt[0], xp))
        targets.append(q)
        clipped.append(c)
    elif spec.base == "qr":
        y = None
        targets.append(r[..., None] + disc[..., None] * nxt[0])
        clipped.append(zero)
    else:
        raise ValueError(spec.base)
    # PDC levels
    for k in range(1, spec.L + 1):
        if spec.levels == "c51":
            if k == 1:
                q, c = project(sup, y[..., None], xp.ones_like(y)[..., None])
            else:
                q, c = project(sup, c51_atoms(sup, r, disc, xp), softmax(nxt[k - 1], xp))
            targets.append(q)
            clipped.append(c)
        elif spec.levels == "qr":
            if k == 1:
                targets.append(y[..., None])
            else:
                targets.append(r[..., None] + disc[..., None] * nxt[k - 1])
            clipped.append(zero)
        else:
            raise ValueError(spec.levels)
    return targets, clipped


# ---------------------------------------------------------------------------------------------------------------------
# Reading a head as a distribution (sketch §1 table; for the measurements)
# ---------------------------------------------------------------------------------------------------------------------

def head_law(kind: str, sup: Support, out):
    """Atoms (sorted ascending) and weights of head outputs ``out`` (..., dim), float64 NumPy.

    value: a point mass at v; hl: softmax mass at the bin centres; cat: softmax mass at the atoms; quant: the sorted
    quantile values, weight 1/M each.
    """
    out = np.asarray(out, dtype=np.float64)
    lead = out.shape[:-1]
    if kind == "value":
        return out[..., :1].copy(), np.ones(lead + (1,))
    if kind == "hl":
        return np.broadcast_to(sup.centres, lead + (sup.m,)), softmax(out)
    if kind == "cat":
        return np.broadcast_to(sup.z, lead + (sup.m,)), softmax(out)
    if kind == "quant":
        M = out.shape[-1]
        return np.sort(out, axis=-1), np.full(out.shape, 1.0 / M)
    raise ValueError(kind)
