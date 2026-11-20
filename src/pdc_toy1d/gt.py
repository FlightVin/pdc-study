"""Exact ground truth (GT) for the chain variants (project.md §5.2 "Exact ground truth", §11 R3; 1-D sketch §3).

Representation
--------------
Every law is a float64 probability vector on the fixed grid z_i = i * delta, i = -n_half .. n_half (delta = 0.001
by default). A law that the Bellman map moves off the grid is clipped: the mass below the grid goes to the first
atom, the mass above it to the last atom, and the clipped mass is recorded (R3).

Solver
------
The distributional Bellman equation eta(s) = Law(R(s) + gamma * eta(S')) is applied with the linear projection:
an atom at y between grid points z_l <= y <= z_(l+1) puts (z_(l+1) - y) / delta of its mass on z_l and the rest on
z_(l+1). This conserves mass and mean. The reward noise of G and T enters by convolution (FFT) with the noise law
discretised on the grid: the grid atom k * delta gets P((k - 1/2) delta < eps <= (k + 1/2) delta).

- D, C, G, T are acyclic: one backward pass from state N-1.
- S has self-loops: each state is iterated to a fixed point, until the W1 change between iterates is below 1e-7.

Each projection moves mass by at most delta / 2 and the Bellman map contracts W1 by gamma, so the grid adds at most
delta / (2 (1 - gamma)) = 0.005 to W1 (sketch §3). This is also the constant of the Monte Carlo pass rule.

Level-k laws (project.md §5.2): the law of the first k rewards plus gamma^k V(S_k), with V an input vector; an
episode that ends before k steps contributes only its rewards. This is the k-fold Bellman map applied to the point
masses delta_V(s), computed with the same machinery.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import scipy.fft
import scipy.stats

from .chain import ChainParams, VariantLike, make_variant, outcomes, step, true_values

DELTA = 1e-3              # grid spacing (project.md §5.2)
W1_TOL = 1e-7             # fixed-point stopping rule for S (project.md §5.2)
MC_TOL = 0.005            # delta / (2 (1 - gamma)): the constant of the Monte Carlo pass rule (project.md §5.2)
MC_N_BOOT = 20            # bootstrap resamples for the standard error of the Monte Carlo W1 (brief p1d-chain)
KMAX = 8                  # largest level (project.md §5.2: k = 1 ... 8)
_SNAP = 1e-6              # positions within this many grid units of a grid point are put on it (float round-off)
_CDF_TOL = 1e-12          # quantile reader: F(z) >= u - _CDF_TOL counts as F(z) >= u (cumulative-sum round-off)


# ---------------------------------------------------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Grid:
    """The grid z_i = i * delta for i = -n_half .. n_half."""

    delta: float
    n_half: int

    def __post_init__(self):
        if not self.delta > 0.0:
            raise ValueError(f"delta must be > 0; got {self.delta}")
        if self.n_half < 1:
            raise ValueError(f"n_half must be >= 1; got {self.n_half}")

    @property
    def size(self) -> int:
        return 2 * self.n_half + 1

    @property
    def half_width(self) -> float:
        return self.n_half * self.delta

    @property
    def lo(self) -> float:
        return -self.half_width

    @property
    def hi(self) -> float:
        return self.half_width

    @property
    def z(self) -> np.ndarray:
        return self.delta * np.arange(-self.n_half, self.n_half + 1, dtype=np.float64)

    def index_of_zero(self) -> int:
        return self.n_half


def make_grid(half_width: float, delta: float = DELTA) -> Grid:
    """The symmetric grid [-half_width, half_width] with spacing ``delta`` (half_width rounded to a multiple)."""
    return Grid(delta=float(delta), n_half=int(round(half_width / delta)))


def default_half_width(variant: VariantLike) -> float:
    """Grid half-width for a variant (project.md §5.2; brief p1d-chain "Grid range").

    B = R + |move_reward| * sum_(j < N) gamma^j bounds |return| without noise (R is counted for D too, so that D
    shares the grid of C). The rule gives the brief's ranges for the default variants: D, C, S: B + 0.5 = 1.5;
    G: B + 0.5 + 21 sd = 12; T: max(B + 0.5, 400 scale) = 200.
    Pass an explicit grid for other settings if the recorded outside mass is too large.
    """
    p = make_variant(variant)
    geo = float(np.sum(p.gamma ** np.arange(p.n_states)))
    b = p.coin_size + abs(p.move_reward) * geo + 0.5
    if p.noise == "gauss":
        return b + 21.0 * p.noise_scale
    if p.noise == "t":
        return max(b, 400.0 * p.noise_scale)
    return b


def default_grid(variant: VariantLike, delta: float = DELTA) -> Grid:
    return make_grid(default_half_width(variant), delta)


# ---------------------------------------------------------------------------------------------------------------------
# Law helpers (all vectorised over leading axes; the grid is the last axis)
# ---------------------------------------------------------------------------------------------------------------------

def w1_grid(p: np.ndarray, q: np.ndarray, delta: float) -> np.ndarray:
    """W1 between laws on the same grid: delta * sum |F_p - F_q| (exact for step CDFs)."""
    return delta * np.sum(np.abs(np.cumsum(np.asarray(p) - np.asarray(q), axis=-1)), axis=-1)


def w1_to_point(p: np.ndarray, z: np.ndarray, v) -> np.ndarray:
    """W1 between laws ``p`` on grid ``z`` and point masses at ``v`` (one per law): E|X - v|."""
    v = np.asarray(v, dtype=np.float64)
    return np.sum(p * np.abs(z - v[..., None]), axis=-1)


def law_mean(p: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sum(p * z, axis=-1)


def law_sd(p: np.ndarray, z: np.ndarray) -> np.ndarray:
    m = law_mean(p, z)
    return np.sqrt(np.maximum(np.sum(p * (z - m[..., None]) ** 2, axis=-1), 0.0))


def law_quantiles(p: np.ndarray, z: np.ndarray, us: Sequence[float] = (0.1, 0.5, 0.9)) -> np.ndarray:
    """F^-1(u) = the smallest z with F(z) >= u (sketch §1), for each u in ``us``; shape (..., len(us))."""
    p = np.asarray(p)
    flat = p.reshape(-1, p.shape[-1])
    out = np.empty((flat.shape[0], len(us)), dtype=np.float64)
    for i, row in enumerate(flat):
        c = np.cumsum(row)
        for j, u in enumerate(us):
            idx = int(np.searchsorted(c, u - _CDF_TOL, side="left"))
            out[i, j] = z[min(idx, z.size - 1)]
    return out.reshape(p.shape[:-1] + (len(us),))


def pairs(z: np.ndarray, p: np.ndarray):
    """The law as an ``(x, w)`` pair without zero weights (the input format of :mod:`pdc_wdist`)."""
    keep = p > 0
    return z[keep].copy(), p[keep].copy()


# ---------------------------------------------------------------------------------------------------------------------
# Projection and the Bellman map
# ---------------------------------------------------------------------------------------------------------------------

def _project(grid: Grid, pos: np.ndarray, weights: np.ndarray, out: np.ndarray):
    """Add atoms at ``pos`` (in grid units, x / delta) to ``out`` by linear projection.

    Returns the masses (below, above) that fell outside the grid. Clipping the positions to the grid range puts
    that mass on the edge atoms; the caller only records it.
    """
    M = grid.size
    f = pos + grid.n_half                         # fractional array index
    r = np.rint(f)
    f = np.where(np.abs(f - r) < _SNAP, r, f)
    below = float(np.sum(weights[f < 0.0]))
    above = float(np.sum(weights[f > M - 1]))
    f = np.clip(f, 0.0, M - 1)
    lower = np.minimum(np.floor(f).astype(np.int64), M - 2)
    frac = f - lower
    out += np.bincount(lower, weights=weights * (1.0 - frac), minlength=M)
    out += np.bincount(lower + 1, weights=weights * frac, minlength=M)
    return below, above


def _push_law(grid: Grid, law: np.ndarray, scale: float, shift: float, weight: float, out: np.ndarray):
    """Add ``weight`` x Law(shift + scale * X), X ~ ``law``, to ``out`` (linear projection)."""
    nz = np.flatnonzero(law)
    pos = scale * (nz - grid.n_half).astype(np.float64) + shift / grid.delta
    return _project(grid, pos, weight * law[nz], out)


def _push_point(grid: Grid, x: float, weight: float, out: np.ndarray):
    """Add ``weight`` x delta_x to ``out`` (linear projection)."""
    return _project(grid, np.array([x / grid.delta]), np.array([weight], dtype=np.float64), out)


def _noise_sf(params: ChainParams, x: np.ndarray) -> np.ndarray:
    """P(eps > x) for the reward noise of the variant (x >= 0)."""
    if params.noise == "gauss":
        return scipy.stats.norm.sf(x, scale=params.noise_scale)
    if params.noise == "t":
        return scipy.stats.t.sf(x / params.noise_scale, params.t_df)
    raise ValueError("no noise")


class _NoiseConv:
    """Convolution of a grid law with the reward noise discretised on the grid (FFT, kernel transform cached).

    Kernel offsets run over -K .. K with K = M - 1, so every pair of grid points is covered; the noise mass beyond
    the kernel (|eps| > (K + 1/2) delta) always leaves the grid and goes to the edge atom on its side.
    """

    def __init__(self, params: ChainParams, grid: Grid):
        M = grid.size
        K = M - 1
        edges = (np.arange(K + 1, dtype=np.float64) + 0.5) * grid.delta
        sf = _noise_sf(params, edges)                       # P(eps > (k + 1/2) delta), k = 0 .. K
        cells = np.empty(K + 1, dtype=np.float64)
        cells[0] = 1.0 - 2.0 * sf[0]
        cells[1:] = sf[:-1] - sf[1:]
        self.kernel = np.concatenate([cells[:0:-1], cells])  # offsets -K .. K (the noise is symmetric)
        self.tail = float(sf[-1])                           # mass beyond the kernel, on each side
        self.M, self.K = M, K
        self.nfft = scipy.fft.next_fast_len(M + 2 * K, real=True)
        self.khat = scipy.fft.rfft(self.kernel, self.nfft)

    def __call__(self, law: np.ndarray):
        M, K = self.M, self.K
        mass = float(np.sum(law))
        full = scipy.fft.irfft(scipy.fft.rfft(law, self.nfft) * self.khat, self.nfft)[: M + 2 * K]
        below = max(float(np.sum(full[:K])), 0.0) + self.tail * mass
        above = max(float(np.sum(full[K + M:])), 0.0) + self.tail * mass
        out = np.maximum(full[K:K + M], 0.0)                 # FFT round-off can give tiny negative weights
        out[0] += below
        out[-1] += above
        out *= mass / np.sum(out)
        return out, below + above


class _Bellman:
    """One application of the projected distributional Bellman map at one state."""

    def __init__(self, params: ChainParams, grid: Grid):
        self.params = params
        self.grid = grid
        self.noise = _NoiseConv(params, grid) if params.noise != "none" else None
        self.outcomes = [outcomes(params, s) for s in range(params.n_states)]

    def __call__(self, s: int, law_self: Optional[np.ndarray], law_next: Optional[np.ndarray]):
        """Law(R(s) + gamma * eta(S')), with eta(s) = ``law_self`` and eta(s + 1) = ``law_next``.

        Returns (law, clipped mass of this application).
        """
        g = self.grid
        acc = np.zeros(g.size, dtype=np.float64)
        clipped = 0.0
        for prob, rew, nxt, done in self.outcomes[s]:
            if done:
                below, above = _push_point(g, rew, prob, acc)
            else:
                src = law_self if nxt == s else law_next
                below, above = _push_law(g, src, self.params.gamma, rew, prob, acc)
            clipped += below + above
        if self.noise is not None:
            acc, c = self.noise(acc)
            clipped += c
        return acc, clipped


# ---------------------------------------------------------------------------------------------------------------------
# Full-return ground truth
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class GroundTruth:
    """Per-state GT return laws on a grid.

    ``probs[s]`` is the law of the return from state s. ``outside[s]`` is the mass the last Bellman application at
    s clipped to the edge atoms. ``outside_cum[s]`` adds the clipped mass inherited from the successor states (an
    upper bound on the GT mass whose position the clipping changed; R3 reports it).
    """
    # SPEC-QUESTION: R3 asks for "the GT mass outside the grid"; a clipped solver cannot measure it exactly. Both
    # numbers are recorded: for T at state 0, outside = 6.3e-6 and outside_cum = 1.25e-4 bracket the tail estimate
    # sum_j P(|0.5 gamma^j t_2| > 200) = 3.3e-5.

    params: ChainParams
    grid: Grid
    probs: np.ndarray
    outside: np.ndarray
    outside_cum: np.ndarray
    iterations: np.ndarray
    last_change: np.ndarray
    seconds: float = 0.0

    @property
    def z(self) -> np.ndarray:
        return self.grid.z

    def mean(self) -> np.ndarray:
        return law_mean(self.probs, self.z)

    def sd(self) -> np.ndarray:
        return law_sd(self.probs, self.z)

    def quantiles(self, us=(0.1, 0.5, 0.9)) -> np.ndarray:
        return law_quantiles(self.probs, self.z, us)

    def pair(self, s: int):
        return pairs(self.z, self.probs[s])


def ground_truth(variant: VariantLike, grid: Optional[Grid] = None, tol: float = W1_TOL,
                 max_iter: int = 10_000) -> GroundTruth:
    """The GT return law of every state (project.md §5.2; sketch §3).

    Acyclic variants (slip = 0): one backward pass from state N-1. With slips: each state is iterated
    eta <- Bellman(eta) until the W1 change is below ``tol``, starting from a point mass at the true value.
    """
    t0 = time.perf_counter()
    p = make_variant(variant)
    g = grid if grid is not None else default_grid(p)
    bell = _Bellman(p, g)
    N = p.n_states
    probs = np.zeros((N, g.size), dtype=np.float64)
    outside = np.zeros(N, dtype=np.float64)
    outside_cum = np.zeros(N, dtype=np.float64)
    iterations = np.zeros(N, dtype=np.int64)
    last_change = np.zeros(N, dtype=np.float64)
    V = true_values(p) if p.slip > 0.0 else None
    for s in range(N - 1, -1, -1):
        law_next = probs[s + 1] if s + 1 < N else None
        if p.slip == 0.0:
            law, clipped = bell(s, None, law_next)
            n_it, change = 1, 0.0
        else:
            cur = np.zeros(g.size, dtype=np.float64)
            _push_point(g, float(np.clip(V[s], g.lo, g.hi)), 1.0, cur)
            for n_it in range(1, max_iter + 1):
                law, clipped = bell(s, cur, law_next)
                change = float(w1_grid(law, cur, g.delta))
                cur = law
                if change < tol:
                    break
            else:
                raise RuntimeError(f"state {s}: no fixed point after {max_iter} iterations (W1 change {change:.3e})")
        probs[s] = law
        outside[s] = clipped
        iterations[s] = n_it
        last_change[s] = change
        # cumulative clipped mass: o(s) = clipped(s) + sum over non-terminal outcomes of prob * o(next)
        inherited, self_prob = 0.0, 0.0
        for prob, _, nxt, done in bell.outcomes[s]:
            if done:
                continue
            if nxt == s:
                self_prob += prob
            else:
                inherited += prob * outside_cum[nxt]
        outside_cum[s] = (clipped + inherited) / (1.0 - self_prob)
    return GroundTruth(p, g, probs, outside, outside_cum, iterations, last_change, time.perf_counter() - t0)


# ---------------------------------------------------------------------------------------------------------------------
# Level-k laws
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class LevelK:
    """Level-k laws: ``probs[k - 1, s]`` is the law of the first k rewards plus gamma^k V(S_k) from state s."""

    params: ChainParams
    grid: Grid
    V: np.ndarray
    probs: np.ndarray            # (kmax, N, M)
    outside: np.ndarray          # (kmax, N): mass clipped by the k-th application at s
    outside_cum: np.ndarray      # (kmax, N): with the clipped mass inherited from the k - 1 laws
    seconds: float = 0.0

    @property
    def kmax(self) -> int:
        return self.probs.shape[0]

    @property
    def z(self) -> np.ndarray:
        return self.grid.z

    def law(self, k: int, s: int) -> np.ndarray:
        if not 1 <= k <= self.kmax:
            raise ValueError(f"k must be in [1, {self.kmax}]; got {k}")
        return self.probs[k - 1, s]

    def w1_to(self, gt: GroundTruth) -> np.ndarray:
        """W1 of every level-k law to the full-return GT, shape (kmax, N)."""
        if gt.grid != self.grid:
            raise ValueError("level-k laws and GT are on different grids")
        return np.stack([w1_grid(self.probs[k], gt.probs, self.grid.delta) for k in range(self.kmax)])


def level_k_laws(variant: VariantLike, V, kmax: int = KMAX, grid: Optional[Grid] = None) -> LevelK:
    """Level-k laws for k = 1 .. kmax and every state (project.md §5.2), with the value vector ``V``.

    L_0(s) = delta_V(s) (projected); L_k(s) = Law(R(s) + gamma * L_(k-1)(S')), where a terminal transition keeps
    only its reward. ``V`` is the true value vector or a learned base head's values.
    """
    t0 = time.perf_counter()
    p = make_variant(variant)
    g = grid if grid is not None else default_grid(p)
    N = p.n_states
    V = np.asarray(V, dtype=np.float64)
    if V.shape != (N,) or not np.all(np.isfinite(V)):
        raise ValueError(f"V must be a finite vector of length {N}; got shape {V.shape}")
    if kmax < 1:
        raise ValueError(f"kmax must be >= 1; got {kmax}")
    bell = _Bellman(p, g)
    prev = np.zeros((N, g.size), dtype=np.float64)
    prev_oc = np.zeros(N, dtype=np.float64)
    for s in range(N):
        below, above = _push_point(g, V[s], 1.0, prev[s])
        prev_oc[s] = below + above
    probs = np.zeros((kmax, N, g.size), dtype=np.float64)
    outside = np.zeros((kmax, N), dtype=np.float64)
    outside_cum = np.zeros((kmax, N), dtype=np.float64)
    for k in range(1, kmax + 1):
        for s in range(N):
            law_next = prev[s + 1] if s + 1 < N else None
            law, clipped = bell(s, prev[s], law_next)
            probs[k - 1, s] = law
            outside[k - 1, s] = clipped
            inherited = sum(prob * prev_oc[nxt] for prob, _, nxt, done in bell.outcomes[s] if not done)
            outside_cum[k - 1, s] = clipped + inherited
        prev = probs[k - 1]
        prev_oc = outside_cum[k - 1]
    return LevelK(p, g, V.copy(), probs, outside, outside_cum, time.perf_counter() - t0)


# ---------------------------------------------------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------------------------------------------------

def simulate_returns(variant: VariantLike, start: int, n: int, rng: np.random.Generator,
                     max_steps: int = 100_000) -> np.ndarray:
    """Discounted returns of ``n`` episodes from state ``start``, simulated with :func:`pdc_toy1d.chain.step`."""
    p = make_variant(variant)
    G = np.zeros(n, dtype=np.float64)
    idx = np.arange(n)
    states = np.full(n, start, dtype=np.int64)
    disc = np.ones(n, dtype=np.float64)
    for _ in range(max_steps):
        if idx.size == 0:
            return G
        r, nxt, done = step(p, states, rng)
        G[idx] += disc * r
        keep = ~done
        idx, states, disc = idx[keep], nxt[keep], disc[keep] * p.gamma
    raise RuntimeError(f"{idx.size} episodes still running after {max_steps} steps")


def _rng(seed: int, s: int, tag: int) -> np.random.Generator:
    """Independent stream per (seed, state, purpose): tag 0 Monte Carlo, 1 bootstrap, 2 rollouts."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(s), int(tag)]))


class _W1GridSamples:
    """Exact W1 between a grid law and weighted samples; the merge order is computed once for the bootstrap."""

    def __init__(self, z: np.ndarray, p: np.ndarray, samples: np.ndarray):
        self.p = p
        self.n = samples.size
        pos = np.concatenate([z, samples])
        self.order = np.argsort(pos, kind="stable")
        self.gaps = np.diff(pos[self.order])

    def __call__(self, sample_weights: np.ndarray) -> float:
        signed = np.concatenate([self.p, -sample_weights])[self.order]
        c = np.cumsum(signed)[:-1]
        return float(np.sum(np.abs(c) * self.gaps))


def w1_grid_samples(z: np.ndarray, p: np.ndarray, samples: np.ndarray) -> float:
    """Exact W1 between the grid law ``p`` on ``z`` and the empirical law of ``samples``."""
    samples = np.asarray(samples, dtype=np.float64)
    f = _W1GridSamples(z, p, samples)
    return f(np.full(samples.size, 1.0 / samples.size))


def mc_check(variant: VariantLike, n_episodes: int = 10 ** 6, seed: int = 0, gt: Optional[GroundTruth] = None,
             n_boot: int = MC_N_BOOT, tol: float = MC_TOL) -> dict:
    """Monte Carlo check of the GT (project.md §5.2): ``n_episodes`` episodes from every state.

    Per state: W1(GT, empirical), its bootstrap standard error (``n_boot`` resamples) and the pass rule
    W1 <= tol + 3 SE. Both laws are clipped to the grid range (R3; this matters only for T): samples outside the
    grid are moved to the nearest edge, and their fraction is reported next to the GT's recorded outside mass.
    """
    t0 = time.perf_counter()
    p = make_variant(variant)
    if gt is None:
        gt = ground_truth(p)
    elif gt.params != p:
        raise ValueError("gt was computed for other parameters")
    z = gt.z
    rows = []
    for s in range(p.n_states):
        x = simulate_returns(p, s, n_episodes, _rng(seed, s, 0))
        mc_mean = float(np.mean(x))
        out_frac = float(np.mean((x < gt.grid.lo) | (x > gt.grid.hi)))
        x = np.clip(x, gt.grid.lo, gt.grid.hi)
        f = _W1GridSamples(z, gt.probs[s], x)
        w1 = f(np.full(n_episodes, 1.0 / n_episodes))
        brng = _rng(seed, s, 1)
        boots = np.array([f(np.bincount(brng.integers(0, n_episodes, n_episodes), minlength=n_episodes)
                            / n_episodes) for _ in range(n_boot)])
        se = float(np.std(boots, ddof=1))
        bound = tol + 3.0 * se
        rows.append(dict(state=s, w1=w1, se=se, bound=bound, passed=bool(w1 <= bound),
                         mc_mean=mc_mean, gt_mean=float(law_mean(gt.probs[s], z)),
                         mc_outside=out_frac, gt_outside=float(gt.outside[s]),
                         gt_outside_cum=float(gt.outside_cum[s])))
    return dict(variant=p.name, n_episodes=int(n_episodes), seed=int(seed), n_boot=int(n_boot), tol=tol,
                grid=dict(delta=gt.grid.delta, half_width=gt.grid.half_width, size=gt.grid.size),
                all_passed=all(r["passed"] for r in rows), max_w1=max(r["w1"] for r in rows),
                per_state=rows, seconds=time.perf_counter() - t0)


def rollout_estimate(variant: VariantLike, K: int, seed: int = 0) -> np.ndarray:
    """Returns of ``K`` episodes from every state, shape (N, K): the empirical law per state (sketch §3 rollout check)."""
    p = make_variant(variant)
    return np.stack([simulate_returns(p, s, K, _rng(seed, s, 2)) for s in range(p.n_states)])
