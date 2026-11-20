"""Tabular stage of Part A (project.md §5.2 "Two stages" item 1 and "Training protocol"; R7; brief p1d-learn
"Stage 1").

One parameter vector per state and head (values, logits or quantile values). Each update draws a state uniformly
from 0..N-1, samples ONE transition from the chain, builds every head's target from the CURRENT table (no separate
target table, R7), and takes one plain SGD step on the head outputs at that state:

- value heads: v <- v - lr (v - y);
- HL-Gauss and C51 heads: logits <- logits - lr (p - q);
- preconditioned C51: logits <- logits - lr c_m C^T C (p - q);
- quantile heads: theta <- theta - lr * (quantile Huber gradient).

For PDC, "the losses are summed with weight 1" means each head's own parameters take their own step with the same
step size (brief p1d-learn). Runs (seed x step size) are vectorised: a batch of R independent tables.

Data streams: every seed has one pre-drawn stream of (state, reward, next state, done), shared by every learner and
every step size with that seed (common random numbers). The stream depends only on (seed, stage) and is drawn in
fixed chunks, so a longer run (the R7 extension) starts with the same transitions.
"""
from __future__ import annotations

import time
from typing import Dict, Optional, Sequence

import numpy as np

from .chain import make_variant, step
from .heads import (
    KAPPA,
    N_QUANT,
    LearnerSpec,
    Support,
    build_targets,
    c_m_scale,
    head_dim,
    pc51_direction,
    qr_grad_np,
    quantile_taus,
    softmax,
)

STAGE_TAG = {"tabular": 0, "mlp": 1}
STREAM_CHUNK = 1000        # updates per independently seeded chunk of a stream
INIT_TAG = 7               # SeedSequence tag of the 'random' initialisation
INIT_RANDOM_HALF_WIDTH = 0.5


# ---------------------------------------------------------------------------------------------------------------------
# Streams and checkpoints
# ---------------------------------------------------------------------------------------------------------------------

def make_stream(variant, seed: int, n_updates: int, batch: int, stage: str) -> Dict[str, np.ndarray]:
    """Pre-drawn transitions of one seed: arrays ``s``, ``r``, ``sp``, ``d`` of shape (n_updates, batch).

    Chunk i of STREAM_CHUNK updates uses ``default_rng(SeedSequence([seed, stage tag, i]))``: states uniform on
    0..N-1, then :func:`pdc_toy1d.chain.step`. Full chunks are always drawn, so streams are prefix-stable.
    ``sp`` = N and ``d`` = True mark the terminal transition (chain.py convention).
    """
    p = make_variant(variant)
    n_chunks = -(-int(n_updates) // STREAM_CHUNK)
    parts = {k: [] for k in ("s", "r", "sp", "d")}
    for ci in range(n_chunks):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), STAGE_TAG[stage], ci]))
        s = rng.integers(0, p.n_states, size=(STREAM_CHUNK, batch))
        r, sp, d = step(p, s, rng)
        parts["s"].append(s.astype(np.int16))
        parts["r"].append(r.astype(np.float64))
        parts["sp"].append(sp.astype(np.int16))
        parts["d"].append(d.astype(bool))
    return {k: np.concatenate(v, axis=0)[:n_updates] for k, v in parts.items()}


def checkpoints(n_updates: int, n_log: int = 10, first: int = 10, round_to: int = 10) -> list:
    """Measurement points: ``n_log`` log-spaced update counts from ``first`` (geomspace to the end, end excluded),
    the 0.9 point (needed by the R7 extension rule: "falls by > 5 % over the last tenth") and the end.
    Counts are rounded to multiples of ``round_to`` (the MLP stage runs in chunks of that size)."""
    n_updates = int(n_updates)
    if n_updates % round_to:
        raise ValueError(f"n_updates must be a multiple of {round_to}; got {n_updates}")
    # SPEC-QUESTION: the 0.9 T point is added to the "10 log-spaced counts plus the end" because the R7 rule needs it.
    g = np.geomspace(first, n_updates, n_log + 1)[:-1]
    ck = {int(max(round_to, round(x / round_to) * round_to)) for x in g}
    ck |= {int(0.9 * n_updates) // round_to * round_to, n_updates}
    return sorted(c for c in ck if 0 < c <= n_updates)


# ---------------------------------------------------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------------------------------------------------

def init_tables(spec: LearnerSpec, sup: Support, seeds: Sequence[int], n_states: int, init: str = "zero",
                M: int = N_QUANT):
    """One table (R, N, dim) per head. ``init``:

    - 'zero' (brief default): values 0, logits 0 (uniform), quantiles 0.
    - 'random': per seed and head, values and quantiles uniform on [-0.5, 0.5] (quantiles sorted), logits N(0, 1).
      Runs with the same seed start from the same table.
    """
    # SPEC-QUESTION: every variant has true V = 0, so the default 'zero' start is exactly right in the mean for MSE and
    # HL-Gauss (and exact for MSE and QR on D). The |mean error| selection metric then prefers the smallest step size.
    # 'random' is offered as an alternative; the default follows the brief.
    R = len(seeds)
    tables = []
    for h, (_, kind) in enumerate(spec.heads):
        dim = head_dim(kind, sup.m, M)
        tab = np.zeros((R, n_states, dim), dtype=np.float64)
        if init == "random":
            for i, sd in enumerate(seeds):
                rng = np.random.default_rng(np.random.SeedSequence([int(sd), INIT_TAG, h]))
                if kind in ("value", "quant"):
                    x = rng.uniform(-INIT_RANDOM_HALF_WIDTH, INIT_RANDOM_HALF_WIDTH, size=(n_states, dim))
                    tab[i] = np.sort(x, axis=-1)
                else:
                    tab[i] = rng.normal(0.0, 1.0, size=(n_states, dim))
        elif init != "zero":
            raise ValueError(f"unknown init {init!r}")
        tables.append(tab)
    return tables


# ---------------------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------------------

def directions(spec: LearnerSpec, cur, targets, c_m: float, tau: np.ndarray, kappa: float = KAPPA):
    """The SGD direction of every head at the sampled states (brief p1d-learn "Stage 1")."""
    out = []
    for h, (_, kind) in enumerate(spec.heads):
        o, t = cur[h], targets[h]
        if kind == "value":
            out.append((o[:, 0] - t)[:, None])
        elif kind in ("hl", "cat"):
            p = softmax(o)
            if h == 0 and spec.base == "pc51":
                out.append(pc51_direction(p, t, c_m))
            else:
                out.append(p - t)
        elif kind == "quant":
            out.append(qr_grad_np(o, t, tau, kappa))
        else:
            raise ValueError(kind)
    return out


def train_tabular(variant, spec: LearnerSpec, sup: Support, lrs: Sequence[float], seeds: Sequence[int],
                  n_updates: int, ckpts: Sequence[int], init: str = "zero", M: int = N_QUANT,
                  streams: Optional[Dict[int, dict]] = None, kappa: float = KAPPA) -> dict:
    """Train R = len(lrs) tabular runs of ``spec`` in parallel; run i uses step size lrs[i] and seed seeds[i].
    ``kappa`` is the quantile Huber threshold of the quantile heads (spec default 1).

    Returns dict(``tables``: one array (n_ckpt, R, N, dim) per head, the tables after each checkpoint's update count;
    ``clipped``: (R, n_heads) mean clipped target mass per update; ``seconds``).
    """
    t0 = time.perf_counter()
    p = make_variant(variant)
    N, gamma = p.n_states, p.gamma
    lrs = np.asarray(lrs, dtype=np.float64)
    seeds = [int(s) for s in seeds]
    if len(seeds) != lrs.size:
        raise ValueError("lrs and seeds must have the same length")
    R = lrs.size
    if streams is None:
        streams = {}
    for sd in set(seeds):
        if sd not in streams or streams[sd]["s"].shape[0] < n_updates:
            streams[sd] = make_stream(p, sd, n_updates, 1, "tabular")
    S = np.stack([streams[sd]["s"][:n_updates, 0] for sd in seeds]).astype(np.int64)      # (R, T)
    Rw = np.stack([streams[sd]["r"][:n_updates, 0] for sd in seeds])
    SP = np.minimum(np.stack([streams[sd]["sp"][:n_updates, 0] for sd in seeds]).astype(np.int64), N - 1)
    DISC = gamma * (1.0 - np.stack([streams[sd]["d"][:n_updates, 0] for sd in seeds]).astype(np.float64))

    tables = init_tables(spec, sup, seeds, N, init, M)
    c_m = c_m_scale(sup.m)
    tau = quantile_taus(M)
    rows = np.arange(R)
    H = len(spec.heads)
    ck = sorted(int(c) for c in ckpts)
    if ck and ck[-1] > n_updates:
        raise ValueError("checkpoints beyond n_updates")
    ck_set = set(ck)
    snaps = [np.empty((len(ck), R, N, t.shape[-1]), dtype=np.float64) for t in tables]
    clip_sum = np.zeros((R, H), dtype=np.float64)
    lr_col = lrs[:, None]
    errs = np.seterr(over="ignore", invalid="ignore")     # runs with too large a step diverge to inf / NaN
    try:
        _loop(spec, sup, tables, snaps, clip_sum, S, SP, Rw, DISC, rows, lr_col, c_m, tau, kappa, n_updates, ck_set)
    finally:
        np.seterr(**errs)
    return dict(tables=snaps, clipped=clip_sum / max(n_updates, 1), seconds=time.perf_counter() - t0,
                checkpoints=ck)


def _loop(spec, sup, tables, snaps, clip_sum, S, SP, Rw, DISC, rows, lr_col, c_m, tau, kappa, n_updates, ck_set):
    """The update loop of :func:`train_tabular` (tables and snapshots are filled in place)."""
    H = len(spec.heads)
    ci = 0
    for u in range(n_updates):
        s, sp = S[:, u], SP[:, u]
        cur = [t[rows, s] for t in tables]
        nxt = [t[rows, sp] for t in tables]
        targets, clipped = build_targets(spec, sup, nxt, Rw[:, u], DISC[:, u])
        dirs = directions(spec, cur, targets, c_m, tau, kappa)
        for h in range(H):
            tables[h][rows, s] = cur[h] - lr_col * dirs[h]
            clip_sum[:, h] += clipped[h]
        if u + 1 in ck_set:
            for h in range(H):
                snaps[h][ci] = tables[h]
            ci += 1
