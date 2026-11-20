"""Exact W1 and W2 between 1-D discrete distributions.

Spec: `next_1d_task_pdc_sketch.md` §1 (the metrics and the per-head quantile-function readers) and
`project.md` §4.4 (identities), §5.1 (layout), §5.2 (measurements), §6.7 (Phase 2 diagnostic).

Representation
--------------
Every distribution is a pair ``(x, w)`` (the named tuple :class:`Dist`): ``x`` holds float64 support points in
strictly increasing order, ``w`` holds float64 weights, all > 0, summing to 1. :func:`normalize` produces this form;
every constructor returns it. Every public function also accepts a raw pair: it checks the pair in O(n) and calls
:func:`normalize` when the pair is not in normal form.

Conventions (sketch §1)
-----------------------
- CDF: F(t) = sum of the weights of atoms x_i <= t (right-continuous).
- Quantile function: F^-1(u) = the smallest x with F(x) >= u, for u in (0, 1]. For u = 0 the definition gives -inf;
  this module returns the smallest support point instead (the left end of the support).
- W1 = integral of |F_a(t) - F_b(t)| dt, summed exactly over the merged support points of both laws.
- W2 = ( integral over (0, 1] of (F_a^-1(u) - F_b^-1(u))^2 du )^(1/2), summed exactly over the merged cumulative
  weights of both laws.
Both sides are step functions, so the sums are exact up to floating-point rounding.
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np

SUM_TOL = 1e-6          # normalize(): allowed |sum(w) - 1| when renorm=False (brief p1d-wdist)
_FAST_SUM_TOL = 1e-12   # as_dist(): a pair within this of 1 is accepted as already normalised


class Dist(NamedTuple):
    """A normalised 1-D distribution: support ``x`` (strictly increasing) and weights ``w`` (> 0, sum 1)."""

    x: np.ndarray
    w: np.ndarray


# --------------------------------------------------------------------------------------------------------------------
# Normal form
# --------------------------------------------------------------------------------------------------------------------

def normalize(x, w, renorm: bool = False) -> Dist:
    """Return the normal form of the discrete law with atoms ``x`` and weights ``w`` (sketch §1).

    Steps: drop zero weights, sort by ``x``, merge equal support points (adding their weights), and divide the
    weights by their sum.

    Raises ``ValueError`` when ``x`` or ``w`` is not 1-D, the lengths differ, a value is not finite, a weight is
    negative, all weights are zero, or (with ``renorm=False``) ``|sum(w) - 1| > 1e-6``. Use ``renorm=True`` for
    weights that are not probabilities yet (for example a density times a grid spacing).
    """
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    w = np.atleast_1d(np.asarray(w, dtype=np.float64))
    if x.ndim != 1 or w.ndim != 1:
        raise ValueError(f"x and w must be 1-D; got shapes {x.shape} and {w.shape}")
    if x.shape != w.shape:
        raise ValueError(f"x and w must have the same length; got {x.size} and {w.size}")
    if x.size == 0:
        raise ValueError("empty distribution")
    if not np.all(np.isfinite(x)):
        raise ValueError("support points must be finite")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite")
    if np.any(w < 0):
        raise ValueError(f"weights must be non-negative; min weight {w.min()!r}")
    total = float(np.sum(w))
    if total <= 0.0:
        raise ValueError("all weights are zero")
    if not renorm and abs(total - 1.0) > SUM_TOL:
        raise ValueError(f"weights sum to {total!r}, not within {SUM_TOL} of 1 (pass renorm=True to rescale)")

    keep = w > 0
    x, w = x[keep], w[keep]
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    if x.size > 1:
        new = np.empty(x.size, dtype=bool)
        new[0] = True
        np.not_equal(x[1:], x[:-1], out=new[1:])
        if not np.all(new):
            starts = np.flatnonzero(new)
            x = x[starts]
            w = np.add.reduceat(w, starts)
    w = w / np.sum(w)
    return Dist(x, w)


def as_dist(d) -> Dist:
    """Return ``d`` unchanged if it is already in normal form; otherwise ``normalize(*d)``.

    The check is O(n): float64 1-D arrays of equal length, strictly increasing finite ``x``, ``w > 0`` and
    ``|sum(w) - 1| <= 1e-12``.
    """
    x, w = d
    if (
        isinstance(x, np.ndarray) and isinstance(w, np.ndarray)
        and x.dtype == np.float64 and w.dtype == np.float64
        and x.ndim == 1 and w.ndim == 1 and x.size == w.size and x.size > 0
        and np.isfinite(x[0]) and np.isfinite(x[-1])
        and bool(np.all(x[1:] > x[:-1]))
        and bool(np.all(w > 0))
        and abs(float(np.sum(w)) - 1.0) <= _FAST_SUM_TOL
    ):
        return d if isinstance(d, Dist) else Dist(x, w)
    return normalize(x, w)


def _cumw(d: Dist) -> np.ndarray:
    """Cumulative weights of a normalised law: non-decreasing, at most 1, last entry exactly 1."""
    c = np.minimum(np.cumsum(d.w), 1.0)
    c[-1] = 1.0
    return c


# --------------------------------------------------------------------------------------------------------------------
# Constructors: one per head type (sketch §1 table)
# --------------------------------------------------------------------------------------------------------------------

def point(v) -> Dist:
    """MSE head: a point mass at the value ``v``."""
    return normalize([float(v)], [1.0])


def categorical(z, p, renorm: bool = False) -> Dist:
    """C51, preconditioned C51 and PDC C51 levels: probabilities ``p`` on atoms ``z``.

    Zero-probability atoms are dropped, so the quantile function never returns them.
    """
    return normalize(z, p, renorm=renorm)


def histogram(centres, p, renorm: bool = False) -> Dist:
    """HL-Gauss head: probabilities ``p`` on bins, with each bin's mass at its centre (same reader as C51)."""
    return normalize(centres, p, renorm=renorm)


def quantiles(theta) -> Dist:
    """QR head and PDC QR levels: m quantile values, weight 1/m each.

    The values are sorted first, because learned quantiles can cross; then F^-1(u) is the ceil(u*m)-th smallest
    value (sketch §1). Equal values are merged into one atom of weight k/m.
    """
    theta = np.atleast_1d(np.asarray(theta, dtype=np.float64))
    if theta.ndim != 1:
        raise ValueError(f"theta must be 1-D; got shape {theta.shape}")
    m = theta.size
    return normalize(theta, np.full(m, 1.0 / m), renorm=True)


def empirical(samples) -> Dist:
    """Monte Carlo or rollout returns: each sample has weight 1/n; equal samples are merged."""
    samples = np.atleast_1d(np.asarray(samples, dtype=np.float64))
    if samples.ndim != 1:
        raise ValueError(f"samples must be 1-D; got shape {samples.shape}")
    n = samples.size
    return normalize(samples, np.full(n, 1.0 / n), renorm=True)


# --------------------------------------------------------------------------------------------------------------------
# CDF, quantile function, moments
# --------------------------------------------------------------------------------------------------------------------

def cdf(d, t):
    """F(t) = total weight of atoms <= t (right-continuous), vectorised over ``t``."""
    d = as_dist(d)
    t_arr = np.asarray(t, dtype=np.float64)
    c = _cumw(d)
    idx = np.searchsorted(d.x, t_arr, side="right")
    out = np.where(idx > 0, c[np.maximum(idx - 1, 0)], 0.0)
    return float(out) if out.ndim == 0 else out


def quantile_fn(d, u):
    """F^-1(u) = the smallest support point x with F(x) >= u, vectorised over ``u`` in [0, 1] (sketch §1).

    At a jump (``u`` exactly equal to a cumulative weight F(x_i)) the result is x_i, not the next atom.
    For ``u = 0`` the result is the smallest support point. Raises ``ValueError`` for ``u`` outside [0, 1] or NaN.
    """
    d = as_dist(d)
    u_arr = np.asarray(u, dtype=np.float64)
    if not np.all((u_arr >= 0.0) & (u_arr <= 1.0)):
        raise ValueError("u must lie in [0, 1]")
    c = _cumw(d)
    idx = np.minimum(np.searchsorted(c, u_arr, side="left"), d.x.size - 1)
    out = d.x[idx]
    return float(out) if out.ndim == 0 else out


def mean(d) -> float:
    """Mean of the law."""
    d = as_dist(d)
    return float(np.sum(d.w * d.x))


def std(d) -> float:
    """Standard deviation of the law (population form: the square root of E[(X - mean)^2])."""
    d = as_dist(d)
    mu = np.sum(d.w * d.x)
    return float(np.sqrt(np.sum(d.w * (d.x - mu) ** 2)))


def quantiles_at(d, us: Sequence[float] = (0.1, 0.5, 0.9)) -> np.ndarray:
    """F^-1 at the levels ``us`` (default the 10 %, 50 % and 90 % quantiles of sketch §1)."""
    return np.atleast_1d(quantile_fn(d, np.asarray(us, dtype=np.float64)))


# --------------------------------------------------------------------------------------------------------------------
# Distances
# --------------------------------------------------------------------------------------------------------------------

def w1(a, b) -> float:
    """W1(a, b) = integral of |F_a(t) - F_b(t)| dt (sketch §1), exact.

    Both CDFs are constant between consecutive points of the merged support t_0 <= t_1 <= ..., so
    W1 = sum_j |F_a(t_j) - F_b(t_j)| * (t_(j+1) - t_j).
    """
    a = as_dist(a)
    b = as_dist(b)
    t = np.concatenate([a.x, b.x])
    t.sort(kind="stable")
    left = t[:-1]
    fa = _cdf_sorted(a, left)
    fb = _cdf_sorted(b, left)
    return float(np.sum(np.abs(fa - fb) * np.diff(t)))


def w2(a, b) -> float:
    """W2(a, b) = ( integral over (0, 1] of (F_a^-1(u) - F_b^-1(u))^2 du )^(1/2) (sketch §1), exact.

    Both quantile functions are constant on each interval (u_(j-1), u_j] between consecutive points of the merged
    cumulative weights u_0 = 0 < u_1 <= ... <= 1, so W2^2 = sum_j (u_j - u_(j-1)) * (F_a^-1(u_j) - F_b^-1(u_j))^2.
    """
    a = as_dist(a)
    b = as_dist(b)
    ca = _cumw(a)
    cb = _cumw(b)
    u = np.concatenate([ca, cb])
    u.sort(kind="stable")
    du = np.diff(u, prepend=0.0)
    ia = np.minimum(np.searchsorted(ca, u, side="left"), a.x.size - 1)
    ib = np.minimum(np.searchsorted(cb, u, side="left"), b.x.size - 1)
    diff = a.x[ia] - b.x[ib]
    return float(np.sqrt(np.sum(du * diff * diff)))


def _cdf_sorted(d: Dist, t: np.ndarray) -> np.ndarray:
    """F_d at the points ``t`` (any order); internal helper for :func:`w1`."""
    c = _cumw(d)
    idx = np.searchsorted(d.x, t, side="right")
    return np.where(idx > 0, c[np.maximum(idx - 1, 0)], 0.0)


def w1_many(list_a, list_b) -> np.ndarray:
    """W1 for each pair (list_a[i], list_b[i]); returns a float64 array."""
    if len(list_a) != len(list_b):
        raise ValueError(f"lists differ in length: {len(list_a)} and {len(list_b)}")
    return np.array([w1(a, b) for a, b in zip(list_a, list_b)], dtype=np.float64)


def summary(a, b, us: Sequence[float] = (0.1, 0.5, 0.9)) -> dict:
    """Per-state comparison of a prediction ``a`` with a reference ``b`` (sketch §1; project.md §5.2, §6.7).

    Keys: ``w1``, ``w2``; ``mean_a``, ``mean_b``, ``mean_err`` = mean_a - mean_b; ``sd_a``, ``sd_b``,
    ``sd_err`` = sd_a - sd_b; and ``q<100u>_a``, ``q<100u>_b`` for each level in ``us`` (default q10, q50, q90).
    All values are Python floats.
    """
    a = as_dist(a)
    b = as_dist(b)
    out = {"w1": w1(a, b), "w2": w2(a, b)}
    ma, mb = mean(a), mean(b)
    sa, sb = std(a), std(b)
    out.update(mean_a=ma, mean_b=mb, mean_err=ma - mb, sd_a=sa, sd_b=sb, sd_err=sa - sb)
    qa = quantiles_at(a, us)
    qb = quantiles_at(b, us)
    for u, va, vb in zip(us, qa, qb):
        tag = f"q{int(round(100 * float(u)))}"
        out[f"{tag}_a"] = float(va)
        out[f"{tag}_b"] = float(vb)
    return out
