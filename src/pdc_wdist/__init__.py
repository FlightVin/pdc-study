"""pdc_wdist: exact W1 and W2 between 1-D discrete return distributions.

Shared by Phase 1 (1-D toy, exact ground truth) and Phase 2 (Atari rollout diagnostic).
Spec: `next_1d_task_pdc_sketch.md` §1; `project.md` §4.4, §5.1, §5.2, §6.7.

Usage
-----
Build each side with the constructor that matches the head, then compare::

    from pdc_wdist import categorical, quantiles, empirical, point, histogram, w1, w2, summary

    gt   = categorical(grid, probs)      # exact ground truth on a fine grid
    pred = quantiles(theta)              # QR head (sorted first; crossing quantiles are allowed)
    w1(pred, gt), w2(pred, gt)           # exact distances, in return units
    summary(pred, gt)                    # w1, w2, mean/sd errors (pred - gt), 10/50/90 % quantiles of both

A distribution is a pair ``(x, w)`` (named tuple :class:`Dist`) in normal form: ``x`` strictly increasing float64,
``w`` > 0 float64 summing to 1. Every function also accepts a raw pair and normalises it (weights must sum to 1
within 1e-6). See :mod:`pdc_wdist.core` for the conventions at jump points.
"""
from .core import (
    Dist,
    as_dist,
    categorical,
    cdf,
    empirical,
    histogram,
    mean,
    normalize,
    point,
    quantile_fn,
    quantiles,
    quantiles_at,
    std,
    summary,
    w1,
    w1_many,
    w2,
)

__all__ = [
    "Dist",
    "as_dist",
    "categorical",
    "cdf",
    "empirical",
    "histogram",
    "mean",
    "normalize",
    "point",
    "quantile_fn",
    "quantiles",
    "quantiles_at",
    "std",
    "summary",
    "w1",
    "w1_many",
    "w2",
]
