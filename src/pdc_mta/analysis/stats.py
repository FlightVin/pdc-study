"""Statistics of report 01 (project.md §6.6): IQM, stratified bootstrap, probability of improvement, win counts.

Score matrices have shape (seeds, games). NaN marks a missing (seed, game) score; every statistic ignores it.

- IQM: scipy.stats.trim_mean(x, 0.25) of the finite values (cut int(0.25 n) values at each end).
- Stratified bootstrap (rliable `StratifiedBootstrap`, task_bootstrap=False): in each replicate, resample the seeds
  with replacement independently within each game, then recompute the statistic over all game x seed scores.
  Interval: percentile, 95 %.
- Paired difference: one set of resampled seed indices per replicate, used for both anchors (paired by game and
  seed index).
- Probability of improvement (rliable `probability_of_improvement`): per game, the Mann-Whitney U of A against B
  divided by n_A n_B (ties count 1/2); averaged over games. Its interval resamples A's and B's seeds independently
  within each game (rliable `StratifiedIndependentBootstrap`).
"""
from __future__ import annotations

import zlib

import numpy as np


# ----------------------------------------------------------------------------------------------------- IQM
def iqm(x) -> float:
    """Interquartile mean of the finite values of x, with scipy.stats.trim_mean(x, 0.25) semantics."""
    a = np.asarray(x, np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(_trim_sorted(np.sort(a)[None, :])[0])


def _trim_sorted(s: np.ndarray) -> np.ndarray:
    """Trimmed mean (25 % each end) of each row of a sorted (B, n) array without NaN."""
    n = s.shape[1]
    lo = int(0.25 * n)
    return s[:, lo:n - lo].mean(axis=1)


def iqm_rows(a: np.ndarray) -> np.ndarray:
    """IQM of each row of a (B, n) array (finite values of each row)."""
    a = np.asarray(a, np.float64)
    if np.isfinite(a).all():
        return _trim_sorted(np.sort(a, axis=1))
    return np.array([iqm(row) for row in a])


# ----------------------------------------------------------------------------------------------- bootstrap
def rng_for(seed: int, label: str) -> np.random.Generator:
    """A generator that depends only on (seed, label), so every number is reproducible on its own."""
    return np.random.default_rng([int(seed), zlib.crc32(label.encode("utf-8"))])


def _strat_sample(X: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """X (S, G), idx (B, S, G) seed indices -> (B, S, G) resampled scores (seed resampled within each game)."""
    G = X.shape[1]
    return X[idx, np.arange(G)[None, None, :]]


def _interval(stats: np.ndarray, alpha: float) -> tuple:
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap_iqm(X, reps: int, rng: np.random.Generator, alpha: float = 0.05) -> dict:
    """IQM over all game x seed scores of X (S, G), with its stratified-bootstrap percentile interval."""
    X = np.asarray(X, np.float64)
    S, G = X.shape
    point = iqm(X)
    if S == 0 or G == 0 or reps <= 0:
        return dict(point=point, lo=float("nan"), hi=float("nan"), reps=0)
    idx = rng.integers(0, S, size=(reps, S, G))
    stats = iqm_rows(_strat_sample(X, idx).reshape(reps, S * G))
    lo, hi = _interval(stats, alpha)
    return dict(point=point, lo=lo, hi=hi, reps=int(reps))


def bootstrap_iqm_diff(XA, XB, reps: int, rng: np.random.Generator, alpha: float = 0.05) -> dict:
    """IQM(XA) - IQM(XB) for XA, XB (S, G) paired by game and seed index; stratified-bootstrap interval with the
    same resampled seed indices for both."""
    XA = np.asarray(XA, np.float64)
    XB = np.asarray(XB, np.float64)
    assert XA.shape == XB.shape, (XA.shape, XB.shape)
    S, G = XA.shape
    point = iqm(XA) - iqm(XB)
    if S == 0 or G == 0 or reps <= 0:
        return dict(point=point, lo=float("nan"), hi=float("nan"), reps=0)
    idx = rng.integers(0, S, size=(reps, S, G))
    da = iqm_rows(_strat_sample(XA, idx).reshape(reps, S * G))
    db = iqm_rows(_strat_sample(XB, idx).reshape(reps, S * G))
    lo, hi = _interval(da - db, alpha)
    return dict(point=point, lo=lo, hi=hi, reps=int(reps))


# ------------------------------------------------------------------------------------ probability of improvement
def _poi_batch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A (R, Sa, G), B (R, Sb, G) -> (R,) probability of improvement P(A > B), NaN-aware."""
    a = A[:, :, None, :]
    b = B[:, None, :, :]
    valid = np.isfinite(a) & np.isfinite(b)
    with np.errstate(invalid="ignore"):
        s = (a > b).astype(np.float64) + 0.5 * (a == b)
    s = np.where(valid, s, 0.0)
    n = valid.sum(axis=(1, 2))                                   # (R, G)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_game = s.sum(axis=(1, 2)) / n                        # NaN where a game has no valid pair
    out = np.full(per_game.shape[0], np.nan)
    ok = np.isfinite(per_game).any(axis=1)
    out[ok] = np.nanmean(per_game[ok], axis=1)
    return out


def prob_improvement(XA, XB) -> float:
    """rliable's probability of improvement P(A > B) for XA (Sa, G), XB (Sb, G)."""
    XA = np.asarray(XA, np.float64)
    XB = np.asarray(XB, np.float64)
    return float(_poi_batch(XA[None], XB[None])[0])


def per_game_poi(XA, XB) -> list:
    """Per-game Mann-Whitney U / (n_A n_B) (ties 1/2); NaN for a game without a valid pair."""
    XA = np.asarray(XA, np.float64)
    XB = np.asarray(XB, np.float64)
    out = []
    for g in range(XA.shape[1]):
        a = XA[:, g][np.isfinite(XA[:, g])]
        b = XB[:, g][np.isfinite(XB[:, g])]
        if a.size == 0 or b.size == 0:
            out.append(float("nan"))
            continue
        s = (a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()
        out.append(float(s / (a.size * b.size)))
    return out


def bootstrap_poi(XA, XB, reps: int, rng: np.random.Generator, alpha: float = 0.05) -> dict:
    """Probability of improvement with a stratified independent bootstrap interval (A's and B's seeds resampled
    independently within each game)."""
    XA = np.asarray(XA, np.float64)
    XB = np.asarray(XB, np.float64)
    point = prob_improvement(XA, XB)
    Sa, G = XA.shape
    Sb = XB.shape[0]
    if Sa == 0 or Sb == 0 or reps <= 0:
        return dict(point=point, lo=float("nan"), hi=float("nan"), reps=0)
    stats = []
    chunk = 1000
    for start in range(0, reps, chunk):
        r = min(chunk, reps - start)
        ia = rng.integers(0, Sa, size=(r, Sa, G))
        ib = rng.integers(0, Sb, size=(r, Sb, G))
        stats.append(_poi_batch(_strat_sample(XA, ia), _strat_sample(XB, ib)))
    lo, hi = _interval(np.concatenate(stats), alpha)
    return dict(point=point, lo=lo, hi=hi, reps=int(reps))


# ---------------------------------------------------------------------------------------------- win counts
def win_counts(XA, XB) -> dict:
    """Per game, compare the mean over seeds of A with the mean over seeds of B (exact comparison).
    Returns counts of games where A wins, B wins, they tie, or a mean is missing."""
    XA = np.asarray(XA, np.float64)
    XB = np.asarray(XB, np.float64)
    with np.errstate(invalid="ignore"):
        ma = np.array([np.mean(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in XA.T])
        mb = np.array([np.mean(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in XB.T])
    ok = np.isfinite(ma) & np.isfinite(mb)
    return dict(a_wins=int((ma[ok] > mb[ok]).sum()), b_wins=int((ma[ok] < mb[ok]).sum()),
                ties=int((ma[ok] == mb[ok]).sum()), missing=int((~ok).sum()), games=int(XA.shape[1]))


# ------------------------------------------------------------------------------------------- small helpers
def slope(x, y) -> float:
    """Least-squares slope of y on x over the finite pairs; NaN with fewer than 2 distinct x."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if np.unique(x).size < 2:
        return float("nan")
    xm = x - x.mean()
    return float(np.sum(xm * (y - y.mean())) / np.sum(xm * xm))


def spearman(x, y) -> dict:
    """Spearman correlation over the finite pairs; rho None with fewer than 3 pairs or a constant input."""
    from scipy.stats import spearmanr

    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return dict(rho=None, p=None, n=n)
    rho, p = spearmanr(x[ok], y[ok])
    return dict(rho=float(rho), p=float(p), n=n)


def quartiles(x) -> dict:
    """Median and interquartile range (25 %, 75 %) of the finite values; n = their count."""
    a = np.asarray(x, np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(median=None, q25=None, q75=None, n=0)
    q25, med, q75 = np.percentile(a, [25, 50, 75])
    return dict(median=float(med), q25=float(q25), q75=float(q75), n=int(a.size))
