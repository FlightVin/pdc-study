"""Exact fixed points of the tabular Part A learners, and representation floors (owner amendment H3; DECISIONS
2026-11-20 19:19, items D and S; brief p1d-deepA).

What a fixed point is
---------------------
The tabular learner (:mod:`pdc_toy1d.tabular`) draws a state s uniformly, samples one transition (r, s', d), builds
every head's target from the current table (:func:`pdc_toy1d.heads.build_targets`) and moves the head outputs at s by
minus the step size times :func:`pdc_toy1d.tabular.directions`. The expected change of the outputs at s is
(lr / N) D_h(s), with

    D_h(s) = E[ direction_h(table(s), target_h(table(s'), r + eps, disc)) ],

the expectation taken over the exact outcomes of :func:`pdc_toy1d.chain.outcomes` and, for G and T, over the reward
noise eps that R2 adds to every transition. disc = gamma (1 - d); a terminal transition reads table row N - 1 with
disc = 0 (``tabular._loop``). The fixed point (FP) is the table with D_h(s) = 0 at every state and head. States are
sampled uniformly, so the FP depends neither on the sampling nor on the step size. Head by head (Z(s') ~ p(s') on the
C51 atoms z; Pi the C51 projection; enc the HL-Gauss encoding; psi_tau(u) = |tau - 1{u < 0}| clip(u, -kappa, kappa)):

======================  ==============================================================================================
value                   v(s) = E[r + disc v(s')] = chain.true_values (the noise has mean 0).
hl (HL-Gauss base)      p(s) = E[enc(r + eps + disc * mean_c(p(s')))] (mean_c: mass at the bin centres).
cat (C51; C51 levels)   p(s) = E[Pi(sum_j p_j(s') delta_(r + eps + disc z_j))] = Pi(Law(r + eps + disc Z(s'))),
                        because Pi is linear in the input measure (clipping at the edges included). Level 1:
                        Pi(Law(r + eps + disc * y_base(s'))); level k >= 2 reads level k - 1 at s'.
pc51                    D = c_m C^T C (p - E[q]); C^T C is invertible, so the FP is the C51 FP.
quant (QR; QR levels)   theta_i(s) is the root of g_i(theta_i) = -(1 / (J kappa)) sum_j E[psi_tau_i(T_j + eps - theta_i)]
                        with T_j = r + disc theta_j(s') (J = M), or the single sample y = r + disc v0(s') (level 1).
                        g_i depends on theta_i only and is non-decreasing in it: vectorised bisection.
======================  ==============================================================================================

Order: the base head first, then level 1, 2, ... (each reads only the head below it, or the base). Within a head the
states are solved from the terminal end leftwards. In variant S a slip reads the same state (self-loop): the base
head's equation at that state is iterated to convergence (a contraction: gamma = 0.9 and the slip weight 0.25); a
level reads the level below it at the same state, which is already solved, so it needs no iteration.

Noise integration (G and T)
---------------------------
- cat heads (brief: "build that law on the GT grid, reuse the GT noise convolution, the same truncation as the GT"):
  the law of r + disc Z(s') is put on the GT grid (gt._project), convolved with the GT's discretised noise
  (gt._NoiseConv), and the grid points are projected with their masses. The residual is then also measured against
  the exact noise law: E[Pi(delta_(x + eps))] has a closed form, because each C51 weight is a second difference of
  ramps R(u) = max(u, 0) and E[R(x + eps - a)] = C(a - x) with C(k) = E[(eps - k)_+] (Gaussian:
  s phi(k/s) - k Phi(-k/s); Student t: s((nu + u^2)/(nu - 1) f_nu(u) - u S_nu(u)), u = k/s). The difference between
  the two is the integration error of the grid method.
- hl heads: E[enc(clip(mu + eps))] = P(mu + eps < vmin) enc(vmin) + P(mu + eps > vmax) enc(vmax)
  + int_vmin^vmax enc(y) f(y - mu) dy, the integral by composite Gauss-Legendre (order 10; panel width
  min(sigma_HL, noise scale) / 4). The integration error is estimated with half the panel width.
- quant heads: E[psi_tau(c + eps)] = tau [C(-c) - C(kappa - c)] - (1 - tau) [C(c) - C(kappa + c)] (exact, the same
  C); the closed form C is checked against adaptive quadrature (scipy.integrate.quad), and that difference is
  reported as the integration error.

Tolerances: value heads 1e-12; heads without noise 1e-8 (pc51 1e-9); noise-integrated heads 1e-6 against the exact
noise law. The quantile bisection stops at a bracket width of 1e-12 (the brief asks for 1e-10 or finer).

Representation floors (item D, e_rep): per state, the nearest-atom law and the Cramer (C51) projection of a law onto
the head's atoms (C51 atoms; HL-Gauss bin centres), the W1-optimal M-quantile law (quantiles at
tau_i = (2i - 1)/(2M)), and the point mass at V for value heads.
"""
from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.integrate
import scipy.special
import scipy.stats

from .chain import ChainParams, VariantLike, make_variant, outcomes, true_values
from .gt import Grid, _NoiseConv, _project, default_grid, law_quantiles
from .heads import (
    KAPPA,
    N_QUANT,
    LearnerSpec,
    Support,
    build_targets,
    c_m_scale,
    hl_encode,
    pc51_direction,
    project_np,
    qr_grad_np,
    quantile_taus,
)
from .tabular import directions

BISECT_TOL = 1e-12           # bracket width at which the quantile bisection stops
FLAT_PROBE = 1e-6            # a quantile root is non-unique if g is ~0 this far from it ...
FLAT_TOL = 1e-13             # ... within this tolerance (only possible without noise)
ITER_TOL = {"hl": 1e-15, "cat": 1e-15, "quant": 1e-11}   # self-loop iteration: max change between iterates
MAX_ITER = 20_000
LOGIT_FLOOR = 1e-300         # logits = log(max(p, LOGIT_FLOOR)): atoms with p = 0 get mass <= 1e-298
HL_GL_ORDER = 10
HL_PANELS_PER_SCALE = 4
TOL_VALUE = 1e-12
TOL_PLAIN = 1e-8
TOL_PC51 = 1e-9
TOL_NOISE = 1e-6


# ---------------------------------------------------------------------------------------------------------------------
# Transitions as the tabular update reads them
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Outcome:
    """One outcome of a transition as the tabular update reads it (noise excluded)."""

    prob: float
    reward: float
    nxt: int          # table row read for the target: min(next state, N - 1) (tabular._loop)
    disc: float       # gamma (1 - done)
    self_loop: bool   # a non-terminal outcome that reads the same state (variant S slip)


def transitions(variant: VariantLike) -> List[List[Outcome]]:
    """Per state, the outcomes of :func:`pdc_toy1d.chain.outcomes` in the form the tabular update reads them."""
    p = make_variant(variant)
    N = p.n_states
    out = []
    for s in range(N):
        row = []
        for prob, rew, nxt, done in outcomes(p, s):
            if done:
                row.append(Outcome(float(prob), float(rew), N - 1, 0.0, False))
            else:
                if nxt < s:
                    raise ValueError("the solver assumes moves to the same or a later state")
                row.append(Outcome(float(prob), float(rew), int(nxt), float(p.gamma), int(nxt) == s))
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Reward noise: closed forms and the law
# ---------------------------------------------------------------------------------------------------------------------

class RewardNoise:
    """The reward noise of a variant (R2): density, distribution function and C(k) = E[(eps - k)_+]."""

    def __init__(self, params: ChainParams):
        self.kind = params.noise
        self.scale = float(params.noise_scale)
        self.df = float(params.t_df)

    @property
    def none(self) -> bool:
        return self.kind == "none"

    def call(self, k) -> np.ndarray:
        """C(k) = E[(eps - k)_+] (closed form; eps = 0 gives max(-k, 0))."""
        k = np.asarray(k, dtype=np.float64)
        if self.kind == "none":
            return np.maximum(-k, 0.0)
        s = self.scale
        u = k / s
        if self.kind == "gauss":
            return s * (np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi) - u * scipy.special.ndtr(-u))
        if self.df == 2.0:
            # t_2: E[(T - u)_+] = (sqrt(2 + u^2) - u) / 2 = 1 / (sqrt(2 + u^2) + u) (stable form for u > 0)
            r = np.sqrt(2.0 + u * u)
            return s * np.where(u > 0.0, 1.0 / (r + np.abs(u)), 0.5 * (r - u))
        nu = self.df
        return s * ((nu + u * u) / (nu - 1.0) * scipy.stats.t.pdf(u, nu) - u * scipy.stats.t.sf(u, nu))

    def pdf(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.kind == "gauss":
            return np.exp(-0.5 * (x / self.scale) ** 2) / (self.scale * math.sqrt(2.0 * math.pi))
        if self.kind == "t":
            return scipy.stats.t.pdf(x / self.scale, self.df) / self.scale
        raise ValueError("no noise")

    def cdf(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.kind == "gauss":
            return scipy.special.ndtr(x / self.scale)
        if self.kind == "t":
            return scipy.special.stdtr(self.df, x / self.scale)
        return (x >= 0.0).astype(np.float64)

    def sf(self, x) -> np.ndarray:
        return self.cdf(-np.asarray(x, dtype=np.float64)) if not self.none else (np.asarray(x) < 0.0).astype(float)


def noise_call_check(noise: RewardNoise, ks: Optional[Sequence[float]] = None) -> float:
    """max |C(k) closed form - adaptive quadrature of int_k^inf (e - k) f(e) de| over a grid of k (0 without noise).

    This is the integration error reported for the noise-integrated quantile heads."""
    if noise.none:
        return 0.0
    if ks is None:
        ks = np.linspace(-8.0, 8.0, 33) * noise.scale
    worst = 0.0
    for k in ks:
        k = float(k)
        f = lambda e: (e - k) * float(noise.pdf(e))                             # noqa: E731
        opts = dict(epsabs=1e-14, epsrel=1e-12, limit=500)
        if k < 0.0:                                     # split at the mode so that the finite part sees the peak
            val = scipy.integrate.quad(f, k, 0.0, **opts)[0] + scipy.integrate.quad(f, 0.0, np.inf, **opts)[0]
        else:
            val = scipy.integrate.quad(f, k, np.inf, **opts)[0]
        worst = max(worst, abs(float(noise.call(k)) - val))
    return worst


def expected_projection_weights(sup: Support, x, noise: RewardNoise) -> np.ndarray:
    """E[Pi(delta_(x + eps))] for points ``x`` (n,): array (n, m), exact (closed form).

    With atoms a_i = vmin + i dz and R(u) = max(u, 0): the interior weight is [R(y - a_(i-1)) - 2 R(y - a_i)
    + R(y - a_(i+1))] / dz, the first 1 - [R(y - a_0) - R(y - a_1)] / dz, the last [R(y - a_(m-2)) - R(y - a_(m-1))]
    / dz (clipping included), and E[R(x + eps - a)] = C(a - x). Without noise this equals ``project_np``.
    """
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    a = sup.vmin + sup.dz * np.arange(sup.m)
    C = noise.call(a[None, :] - x[:, None])
    W = np.empty_like(C)
    W[:, 1:-1] = (C[:, :-2] - 2.0 * C[:, 1:-1] + C[:, 2:]) / sup.dz
    W[:, 0] = 1.0 - (C[:, 0] - C[:, 1]) / sup.dz
    W[:, -1] = (C[:, -2] - C[:, -1]) / sup.dz
    return W


class _HLQuad:
    """E[enc(clip(mu + eps))] by composite Gauss-Legendre on [vmin, vmax] plus the two exact tail masses."""

    def __init__(self, sup: Support, noise: RewardNoise, refine: int = 1):
        h = min(sup.sigma, noise.scale) / HL_PANELS_PER_SCALE / refine
        n = int(np.ceil((sup.vmax - sup.vmin) / h))
        edges = np.linspace(sup.vmin, sup.vmax, n + 1)
        xg, wg = np.polynomial.legendre.leggauss(HL_GL_ORDER)
        mid = 0.5 * (edges[1:] + edges[:-1])
        half = 0.5 * np.diff(edges)
        self.nodes = (mid[:, None] + half[:, None] * xg[None, :]).ravel()
        self.weights = (half[:, None] * wg[None, :]).ravel()
        self.enc = hl_encode(sup, self.nodes)[0]
        ends = hl_encode(sup, np.array([sup.vmin, sup.vmax]))[0]
        self.enc_lo, self.enc_hi = ends[0], ends[1]
        self.noise, self.lo, self.hi = noise, sup.vmin, sup.vmax
        self.panel = h

    def expect(self, mu: float) -> np.ndarray:
        dens = self.noise.pdf(self.nodes - mu)
        return (float(self.noise.cdf(self.lo - mu)) * self.enc_lo + float(self.noise.sf(self.hi - mu)) * self.enc_hi
                + (self.weights * dens) @ self.enc)


# ---------------------------------------------------------------------------------------------------------------------
# Solver context: the expected targets of each head type
# ---------------------------------------------------------------------------------------------------------------------

class _Ctx:
    def __init__(self, params: ChainParams, sup: Support, M: int, kappa: float, grid: Optional[Grid]):
        self.p = params
        self.N = params.n_states
        self.sup = sup
        self.M = int(M)
        self.kappa = float(kappa)
        self.tau = quantile_taus(self.M)
        self.trans = transitions(params)
        self.noise = RewardNoise(params)
        self._grid = grid
        self._conv = None
        self._hlq: Dict[int, _HLQuad] = {}
        self._call_check: Optional[float] = None

    def call_check(self) -> float:
        """:func:`noise_call_check` of this variant's noise (computed once)."""
        if self._call_check is None:
            self._call_check = noise_call_check(self.noise)
        return self._call_check

    @property
    def grid(self) -> Grid:
        if self._grid is None:
            self._grid = default_grid(self.p)
        return self._grid

    def conv(self) -> _NoiseConv:
        if self._conv is None:
            self._conv = _NoiseConv(self.p, self.grid)
        return self._conv

    def hlquad(self, refine: int) -> _HLQuad:
        if refine not in self._hlq:
            self._hlq[refine] = _HLQuad(self.sup, self.noise, refine)
        return self._hlq[refine]

    def has_self_loop(self, s: int) -> bool:
        return any(o.self_loop for o in self.trans[s])

    # -- cat heads ----------------------------------------------------------------------------------------------------
    def cat_target(self, items, exact: bool = False) -> np.ndarray:
        """sum over items (prob, positions, weights) of prob * E[Pi(sum_j w_j delta_(x_j + eps))].

        Without noise: ``project_np`` (exact). With noise: the GT-grid method, or with ``exact`` the closed form."""
        sup = self.sup
        if self.noise.none or exact:
            q = np.zeros(sup.m)
            for prob, x, w in items:
                x = np.asarray(x, dtype=np.float64)
                w = np.asarray(w, dtype=np.float64)
                if self.noise.none:
                    q += prob * project_np(sup, x, w)[0]
                else:
                    q += prob * (w @ expected_projection_weights(sup, x, self.noise))
            return q
        g = self.grid
        acc = np.zeros(g.size, dtype=np.float64)
        for prob, x, w in items:
            _project(g, np.asarray(x, dtype=np.float64) / g.delta, prob * np.asarray(w, dtype=np.float64), acc)
        acc, _ = self.conv()(acc)
        nz = np.flatnonzero(acc)
        return project_np(sup, g.z[nz], acc[nz])[0]

    # -- hl heads -----------------------------------------------------------------------------------------------------
    def hl_target(self, mus, probs, refine: int = 1) -> np.ndarray:
        """sum_o probs_o E[enc(mus_o + eps)]."""
        mus = np.asarray(mus, dtype=np.float64)
        probs = np.asarray(probs, dtype=np.float64)
        if self.noise.none:
            return probs @ hl_encode(self.sup, mus)[0]
        Q = self.hlquad(refine)
        return sum(pr * Q.expect(mu) for pr, mu in zip(probs, mus))

    # -- quant heads --------------------------------------------------------------------------------------------------
    def qr_g(self, theta: np.ndarray, samples, closed: bool = False) -> np.ndarray:
        """Expected quantile Huber direction: sum_o prob_o E_eps[qr_grad_np(theta, T_o + eps)], shape (M,).

        Without noise this is ``qr_grad_np`` itself; with noise (or ``closed``) the closed form in C."""
        if self.noise.none and not closed:
            return sum(pr * qr_grad_np(theta, T, self.tau, self.kappa) for pr, T in samples)
        k = self.kappa
        tau = self.tau[:, None]
        g = np.zeros(self.M)
        for pr, T in samples:
            c = np.asarray(T, dtype=np.float64)[None, :] - theta[:, None]       # (M, J)
            A = self.noise.call(-c) - self.noise.call(k - c)                   # E[clip(c + eps, 0, kappa)]
            B = self.noise.call(c) - self.noise.call(k + c)                    # -E[clip(c + eps, -kappa, 0)]
            g -= pr * np.mean(tau * A - (1.0 - tau) * B, axis=1) / k
        return g

    def qr_root(self, samples, guess: Optional[np.ndarray] = None, width: Optional[float] = None):
        """Root theta (M,) of :meth:`qr_g`; returns (theta, number of non-unique roots, largest zero-set width)."""
        G = lambda th: self.qr_g(th, samples)                                   # noqa: E731
        allT = np.concatenate([np.atleast_1d(np.asarray(T, dtype=np.float64)) for _, T in samples])
        wide_lo = np.full(self.M, allT.min() - self.kappa - 1.0)
        wide_hi = np.full(self.M, allT.max() + self.kappa + 1.0)
        if guess is None:
            lo, hi = wide_lo, wide_hi
        else:
            lo, hi = guess - width, guess + width
        lo, hi = _bracket(G, lo, hi)
        th = _bisect(G, lo, hi, BISECT_TOL)
        if not self.noise.none:
            return th, 0, 0.0                                                   # strictly increasing: unique root
        lo2, hi2 = _bracket(G, np.minimum(wide_lo, lo), np.maximum(wide_hi, hi))
        return _resolve_flats(G, th, lo2, hi2)


def _bracket(G, lo: np.ndarray, hi: np.ndarray, max_doublings: int = 200):
    """Widen [lo, hi] componentwise until G(lo) < 0 < G(hi) (G non-decreasing, limits -tau and 1 - tau)."""
    lo = np.array(lo, dtype=np.float64)
    hi = np.array(hi, dtype=np.float64)
    step = np.maximum(hi - lo, 1e-9)
    for _ in range(max_doublings):
        bad = G(lo) >= 0.0
        if not bad.any():
            break
        lo = np.where(bad, lo - step, lo)
        step = np.where(bad, 2.0 * step, step)
    else:
        raise RuntimeError("quantile bisection: no lower bracket")
    step = np.maximum(hi - lo, 1e-9)
    for _ in range(max_doublings):
        bad = G(hi) <= 0.0
        if not bad.any():
            break
        hi = np.where(bad, hi + step, hi)
        step = np.where(bad, 2.0 * step, step)
    else:
        raise RuntimeError("quantile bisection: no upper bracket")
    return lo, hi


def _bisect(G, lo: np.ndarray, hi: np.ndarray, tol: float, max_steps: int = 400) -> np.ndarray:
    """Vectorised bisection of a componentwise non-decreasing G with G(lo) <= 0 <= G(hi); returns the midpoints."""
    for _ in range(max_steps):
        if np.max(hi - lo) <= tol:
            break
        mid = 0.5 * (lo + hi)
        g = G(mid)
        lo = np.where(g <= 0.0, mid, lo)
        hi = np.where(g >= 0.0, mid, hi)
    return 0.5 * (lo + hi)


def _resolve_flats(G, th: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """If G vanishes on an interval around a root (possible only without noise: then g_i = F(theta) - tau_i between
    target atoms, and F can equal tau_i exactly), the FP is not unique: return the interval's midpoint, the number of
    such components and the largest interval width."""
    gp, gm = G(th + FLAT_PROBE), G(th - FLAT_PROBE)
    fp_side, fm_side = np.abs(gp) <= FLAT_TOL, np.abs(gm) <= FLAT_TOL
    flat = fp_side | fm_side
    if not flat.any():
        return th, 0, 0.0
    inside = np.where(fp_side, th + FLAT_PROBE, th - FLAT_PROBE)               # a point of the zero set
    a_lo, a_hi = lo.copy(), inside.copy()                                       # left end: G >= -FLAT_TOL
    b_lo, b_hi = inside.copy(), hi.copy()                                       # right end: G <= FLAT_TOL
    for _ in range(400):
        if max(np.max(a_hi - a_lo), np.max(b_hi - b_lo)) <= BISECT_TOL:
            break
        ma = 0.5 * (a_lo + a_hi)
        pa = G(ma) >= -FLAT_TOL
        a_hi, a_lo = np.where(pa, ma, a_hi), np.where(pa, a_lo, ma)
        mb = 0.5 * (b_lo + b_hi)
        pb = G(mb) <= FLAT_TOL
        b_lo, b_hi = np.where(pb, mb, b_lo), np.where(pb, b_hi, mb)
    a, b = 0.5 * (a_lo + a_hi), 0.5 * (b_lo + b_hi)
    out = np.where(flat, 0.5 * (a + b), th)
    width = np.where(flat, b - a, 0.0)
    return out, int(np.count_nonzero(flat)), float(np.max(width))


def _iterate(update, x0: np.ndarray, tol: float):
    """x <- update(x) until max |change| <= tol; returns (x, iterations, last change)."""
    x = np.asarray(x0, dtype=np.float64)
    change = np.inf
    for it in range(1, MAX_ITER + 1):
        nx = update(x)
        change = float(np.max(np.abs(nx - x)))
        x = nx
        if change <= tol:
            return x, it, change
    return x, MAX_ITER, change


# ---------------------------------------------------------------------------------------------------------------------
# Inputs of each head's expected target at one state, given the laws it reads
# ---------------------------------------------------------------------------------------------------------------------

def _cat_items(ctx: _Ctx, s: int, src: Optional[np.ndarray] = None, means: Optional[np.ndarray] = None,
               src_self: Optional[np.ndarray] = None):
    """(prob, positions, weights) per outcome. ``src`` (N, m): the law the C51 target reads at s' (C51 base: itself,
    with ``src_self`` the current iterate at s; level k >= 2: level k - 1). ``means`` (N,): level 1 (two-hot of
    y = r + disc * base mean). A terminal outcome is the point mass at r in every case."""
    items = []
    for o in ctx.trans[s]:
        if o.disc == 0.0:
            items.append((o.prob, np.array([o.reward]), np.array([1.0])))
        elif means is not None:
            items.append((o.prob, np.array([o.reward + o.disc * means[o.nxt]]), np.array([1.0])))
        else:
            law = src_self if (o.self_loop and src_self is not None) else src[o.nxt]
            items.append((o.prob, o.reward + o.disc * ctx.sup.z, law))
    return items


def _hl_inputs(ctx: _Ctx, s: int, means: np.ndarray, mean_self: Optional[float] = None):
    """(mus, probs): y = r + disc * mean_c(p(s')) per outcome (``mean_self`` for a self-loop)."""
    mus, probs = [], []
    for o in ctx.trans[s]:
        m = mean_self if (o.self_loop and mean_self is not None) else means[o.nxt]
        mus.append(o.reward + o.disc * m)
        probs.append(o.prob)
    return mus, probs


def _qr_samples(ctx: _Ctx, s: int, src: Optional[np.ndarray] = None, values: Optional[np.ndarray] = None,
                src_self: Optional[np.ndarray] = None):
    """(prob, T) per outcome: T = r + disc theta(s') (J = M), or the single sample r + disc values(s') (level 1)."""
    out = []
    for o in ctx.trans[s]:
        if o.disc == 0.0:
            out.append((o.prob, np.array([o.reward])))
        elif values is not None:
            out.append((o.prob, np.array([o.reward + o.disc * values[o.nxt]])))
        else:
            th = src_self if (o.self_loop and src_self is not None) else src[o.nxt]
            out.append((o.prob, o.reward + o.disc * th))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Solvers, one per head type
# ---------------------------------------------------------------------------------------------------------------------

def _solve_hl(ctx: _Ctx):
    sup, N = ctx.sup, ctx.N
    P = np.zeros((N, sup.m))
    means = np.zeros(N)
    its, chg = np.ones(N, dtype=np.int64), np.zeros(N)
    for s in range(N - 1, -1, -1):
        def update(p_self, s=s):
            mus, probs = _hl_inputs(ctx, s, means, float(p_self @ sup.centres))
            return ctx.hl_target(mus, probs)
        if ctx.has_self_loop(s):
            P[s], its[s], chg[s] = _iterate(update, np.full(sup.m, 1.0 / sup.m), ITER_TOL["hl"])
        else:
            P[s] = update(np.zeros(sup.m))
        means[s] = P[s] @ sup.centres
    return P, dict(iterations=int(its.max()), last_change=float(chg.max()))


def _solve_cat_base(ctx: _Ctx):
    sup, N = ctx.sup, ctx.N
    P = np.zeros((N, sup.m))
    its, chg = np.ones(N, dtype=np.int64), np.zeros(N)
    for s in range(N - 1, -1, -1):
        def update(p_self, s=s):
            return ctx.cat_target(_cat_items(ctx, s, src=P, src_self=p_self))
        if ctx.has_self_loop(s):
            P[s], its[s], chg[s] = _iterate(update, np.full(sup.m, 1.0 / sup.m), ITER_TOL["cat"])
        else:
            P[s] = update(None)
    return P, dict(iterations=int(its.max()), last_change=float(chg.max()))


def _solve_quant_base(ctx: _Ctx):
    N, M = ctx.N, ctx.M
    TH = np.zeros((N, M))
    its, chg = np.ones(N, dtype=np.int64), np.zeros(N)
    n_flat, w_flat = 0, 0.0
    for s in range(N - 1, -1, -1):
        if not ctx.has_self_loop(s):
            TH[s], nf, wf = ctx.qr_root(_qr_samples(ctx, s, src=TH))
        else:
            th = TH[s + 1].copy() if s + 1 < N else np.zeros(M)
            last = None
            change = np.inf
            for it in range(1, MAX_ITER + 1):
                samples = _qr_samples(ctx, s, src=TH, src_self=th)
                if last is None:
                    new, nf, wf = ctx.qr_root(samples)
                else:
                    new, nf, wf = ctx.qr_root(samples, guess=th, width=max(4.0 * last, 1e-10))
                change = float(np.max(np.abs(new - th)))
                th, last = new, change
                if change <= ITER_TOL["quant"]:
                    break
            TH[s], its[s], chg[s] = th, it, change
        n_flat += nf
        w_flat = max(w_flat, wf)
    return TH, dict(iterations=int(its.max()), last_change=float(chg.max()), nonunique_roots=n_flat,
                    max_zero_set_width=w_flat)


def _solve_cat_levels(ctx: _Ctx, base_mean: np.ndarray, L: int):
    out, prev = [], None
    for k in range(1, L + 1):
        P = np.zeros((ctx.N, ctx.sup.m))
        for s in range(ctx.N):
            items = _cat_items(ctx, s, means=base_mean) if k == 1 else _cat_items(ctx, s, src=prev)
            P[s] = ctx.cat_target(items)
        out.append((P, dict(iterations=1, last_change=0.0)))
        prev = P
    return out


def _solve_quant_levels(ctx: _Ctx, base_value: np.ndarray, L: int):
    out, prev = [], None
    for k in range(1, L + 1):
        TH = np.zeros((ctx.N, ctx.M))
        n_flat, w_flat = 0, 0.0
        for s in range(ctx.N):
            samples = _qr_samples(ctx, s, values=base_value) if k == 1 else _qr_samples(ctx, s, src=prev)
            TH[s], nf, wf = ctx.qr_root(samples)
            n_flat += nf
            w_flat = max(w_flat, wf)
        out.append((TH, dict(iterations=1, last_change=0.0, nonunique_roots=n_flat, max_zero_set_width=w_flat)))
        prev = TH
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class FixedPoint:
    """The FP of one learner. ``laws[h]``: value (N,), probabilities (N, m) or quantiles (N, M). ``tables[h]``: the
    learned-table parametrisation with a leading run axis of length 1: (1, N, dim) (value; logits log p; theta).
    ``residual[h]``: max over states and outputs of |expected direction| against the exact noise law;
    ``residual_solved[h]``: the same for the equation actually solved (GT-grid noise for cat heads, the quadrature for
    hl heads); ``integration_error[h]``: the estimated error of the noise integration (0 without noise).
    ``tolerance[h]`` bounds ``residual[h]`` and ``tolerance_solved[h]`` bounds ``residual_solved[h]``."""

    spec: LearnerSpec
    params: ChainParams
    sup: Support
    M: int
    kappa: float
    laws: List[np.ndarray]
    tables: List[np.ndarray]
    residual: List[float]
    residual_solved: List[float]
    integration_error: List[float]
    tolerance: List[float]
    tolerance_solved: List[float]
    info: List[dict]
    seconds: float = 0.0

    def measure_tables(self) -> List[np.ndarray]:
        """Tables shaped (n_ck = 1, R = 1, N, dim) for :func:`pdc_toy1d.run_partA.measure`."""
        return [t[None] for t in self.tables]

    @property
    def ok(self) -> bool:
        return (all(a <= t for a, t in zip(self.residual, self.tolerance))
                and all(b <= t for b, t in zip(self.residual_solved, self.tolerance_solved)))

    def base_value(self) -> np.ndarray:
        """Mean of the base head per state (the value the PDC level-1 target reads)."""
        kind = self.spec.heads[0][1]
        law = self.laws[0]
        if kind == "value":
            return law.copy()
        if kind == "hl":
            return law @ self.sup.centres
        if kind == "cat":
            return law @ self.sup.z
        return law.mean(axis=1)

    def summary(self) -> dict:
        return dict(learner=self.spec.name, variant=self.params.name, m=self.sup.m, sigma=self.sup.sigma, M=self.M,
                    kappa=self.kappa, heads=[n for n, _ in self.spec.heads],
                    residual=[float(x) for x in self.residual],
                    residual_solved=[float(x) for x in self.residual_solved],
                    integration_error=[float(x) for x in self.integration_error],
                    tolerance=[float(x) for x in self.tolerance],
                    tolerance_solved=[float(x) for x in self.tolerance_solved], ok=bool(self.ok), info=self.info,
                    seconds=float(self.seconds))


def _to_table(kind: str, law: np.ndarray) -> np.ndarray:
    if kind == "value":
        return law[None, :, None].copy()
    if kind in ("hl", "cat"):
        return np.log(np.maximum(law, LOGIT_FLOOR))[None]
    return law[None].copy()


# ---------------------------------------------------------------------------------------------------------------------
# Residuals
# ---------------------------------------------------------------------------------------------------------------------

def expected_directions(spec: LearnerSpec, sup: Support, tables, variant: VariantLike, kappa: float = KAPPA,
                        M: int = N_QUANT) -> List[np.ndarray]:
    """D_h(s) without reward noise, through the learner's own code (heads.build_targets and tabular.directions),
    averaged over the exact outcomes: one array (N, dim) per head. ``tables``: one (N, dim) or (1, N, dim) per head.

    Exact for D, C and S. For G and T it is exact for value heads only (their direction is linear in the noise)."""
    p = make_variant(variant)
    N = p.n_states
    rows = [(s, o) for s, row in enumerate(transitions(p)) for o in row]
    S = np.array([s for s, _ in rows], dtype=np.int64)
    SP = np.array([o.nxt for _, o in rows], dtype=np.int64)
    R = np.array([o.reward for _, o in rows], dtype=np.float64)
    D = np.array([o.disc for _, o in rows], dtype=np.float64)
    W = np.array([o.prob for _, o in rows], dtype=np.float64)
    tabs = [np.asarray(t, dtype=np.float64).reshape(N, -1) for t in tables]
    cur = [t[S] for t in tabs]
    nxt = [t[SP] for t in tabs]
    targets, _ = build_targets(spec, sup, nxt, R, D)
    dirs = directions(spec, cur, targets, c_m_scale(sup.m), quantile_taus(M), kappa)
    out = []
    for d in dirs:
        acc = np.zeros((N, d.shape[-1]))
        np.add.at(acc, S, W[:, None] * d)
        out.append(acc)
    return out


def _noise_residuals(ctx: _Ctx, spec: LearnerSpec, laws: List[np.ndarray], base_mean: np.ndarray, base_value):
    """(residual, residual_solved, integration_error) per head for a variant with reward noise."""
    sup, N = ctx.sup, ctx.N
    res, res_s, ierr = [], [], []
    c_m = c_m_scale(sup.m)
    for h, (_, kind) in enumerate(spec.heads):
        law = laws[h]
        if kind == "value":
            d = expected_directions(LearnerSpec("value_only", "mse"), sup, [law[:, None]], ctx.p)[0]
            r = float(np.max(np.abs(d)))
            res.append(r), res_s.append(r), ierr.append(0.0)
        elif kind == "hl":
            r1 = r2 = ie = 0.0
            for s in range(N):
                mus, probs = _hl_inputs(ctx, s, base_mean)
                e1 = ctx.hl_target(mus, probs, refine=1)
                e2 = ctx.hl_target(mus, probs, refine=2)
                r1 = max(r1, float(np.max(np.abs(law[s] - e1))))
                r2 = max(r2, float(np.max(np.abs(law[s] - e2))))
                ie = max(ie, float(np.max(np.abs(e1 - e2))))
            res.append(r2), res_s.append(r1), ierr.append(ie)
        elif kind == "cat":
            r_g = r_e = ie = 0.0
            for s in range(N):
                if h == 0:
                    items = _cat_items(ctx, s, src=law)
                elif h == 1:
                    items = _cat_items(ctx, s, means=base_value)
                else:
                    items = _cat_items(ctx, s, src=laws[h - 1])
                if h == 0 and spec.base == "pc51":
                    dg = sum(pr * pc51_direction(law[s], ctx.cat_target([(1.0, x, w)]), c_m) for pr, x, w in items)
                    de = sum(pr * pc51_direction(law[s], ctx.cat_target([(1.0, x, w)], exact=True), c_m)
                             for pr, x, w in items)
                    qg, qe = ctx.cat_target(items), ctx.cat_target(items, exact=True)
                else:
                    qg, qe = ctx.cat_target(items), ctx.cat_target(items, exact=True)
                    dg, de = law[s] - qg, law[s] - qe
                r_g = max(r_g, float(np.max(np.abs(dg))))
                r_e = max(r_e, float(np.max(np.abs(de))))
                ie = max(ie, float(np.max(np.abs(qg - qe))))
            res.append(r_e), res_s.append(r_g), ierr.append(ie)
        elif kind == "quant":
            r = 0.0
            for s in range(N):
                if h == 0:
                    samples = _qr_samples(ctx, s, src=law)
                elif h == 1:
                    samples = _qr_samples(ctx, s, values=base_value)
                else:
                    samples = _qr_samples(ctx, s, src=laws[h - 1])
                r = max(r, float(np.max(np.abs(ctx.qr_g(law[s], samples)))))
            res.append(r), res_s.append(r), ierr.append(ctx.call_check())
        else:
            raise ValueError(kind)
    return res, res_s, ierr


def _tolerances(spec: LearnerSpec, noisy: bool) -> Tuple[List[float], List[float]]:
    """(tolerance, tolerance_solved) per head: value 1e-12; pc51 base 1e-9; other heads 1e-8; against the exact noise
    law of G and T 1e-6 (noise-integrated heads)."""
    tol, tol_s = [], []
    for h, (_, kind) in enumerate(spec.heads):
        if kind == "value":
            ts = t = TOL_VALUE
        else:
            ts = TOL_PC51 if (h == 0 and spec.base == "pc51") else TOL_PLAIN
            t = TOL_NOISE if noisy else ts
        tol.append(t)
        tol_s.append(ts)
    return tol, tol_s


# ---------------------------------------------------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------------------------------------------------

def fixed_point(spec: LearnerSpec, sup: Support, variant: VariantLike, M: int = N_QUANT, kappa: float = KAPPA,
                grid: Optional[Grid] = None, check: bool = True) -> FixedPoint:
    """The FP of the expected tabular update of ``spec`` on ``variant`` (module docstring), with its residuals.

    ``grid``: the GT grid for the noise integration of cat heads (default: the GT's default grid of the variant).
    ``check``: compute the residuals (otherwise they are NaN)."""
    t0 = time.perf_counter()
    p = make_variant(variant)
    ctx = _Ctx(p, sup, M, kappa, grid)
    laws, infos = [], []
    base_kind = spec.heads[0][1]
    if base_kind == "value":
        laws.append(true_values(p))
        infos.append(dict(iterations=1, last_change=0.0))
    elif base_kind == "hl":
        P, inf = _solve_hl(ctx)
        laws.append(P), infos.append(inf)
    elif base_kind == "cat":
        P, inf = _solve_cat_base(ctx)
        laws.append(P), infos.append(inf)
    elif base_kind == "quant":
        TH, inf = _solve_quant_base(ctx)
        laws.append(TH), infos.append(inf)
    else:
        raise ValueError(base_kind)
    base_mean = laws[0] @ sup.centres if base_kind == "hl" else None
    if spec.levels is not None:
        if spec.base == "hlgauss":
            base_value = base_mean
        elif spec.base == "mse":
            base_value = laws[0]
        else:
            raise ValueError("PDC levels need an MSE or HL-Gauss base (heads.build_targets)")
        lv = (_solve_cat_levels(ctx, base_value, spec.L) if spec.levels == "c51"
              else _solve_quant_levels(ctx, base_value, spec.L))
        for law, inf in lv:
            laws.append(law), infos.append(inf)
    else:
        base_value = None
    tables = [_to_table(kind, law) for (_, kind), law in zip(spec.heads, laws)]
    H = len(spec.heads)
    nan = [float("nan")] * H
    res, res_s, ierr = nan, nan, nan
    if check:
        if ctx.noise.none:
            d = expected_directions(spec, sup, tables, p, kappa, M)
            res = [float(np.max(np.abs(x))) for x in d]
            res_s, ierr = list(res), [0.0] * H
        else:
            res, res_s, ierr = _noise_residuals(ctx, spec, laws, base_mean, base_value)
    tol, tol_s = _tolerances(spec, not ctx.noise.none)
    return FixedPoint(spec, p, sup, int(M), float(kappa), laws, tables, res, res_s, ierr, tol, tol_s, infos,
                      time.perf_counter() - t0)


def support_with_sigma(sup: Support, sigma_bins: float) -> Support:
    """A copy of ``sup`` with HL-Gauss sigma = ``sigma_bins`` bin widths (item S; the registered value is 0.75)."""
    new = dataclasses.replace(sup)
    object.__setattr__(new, "sigma", float(sigma_bins) * new.width)
    return new


# ---------------------------------------------------------------------------------------------------------------------
# Representation floors
# ---------------------------------------------------------------------------------------------------------------------

def nearest_atom_law(atoms: np.ndarray, x: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Each mass of the law (x, w) moved to its nearest atom (the W1-optimal law on these atoms); points beyond the
    end atoms go to them. A point exactly half-way goes to the lower atom (W1 does not depend on it)."""
    atoms = np.asarray(atoms, dtype=np.float64)
    mids = 0.5 * (atoms[:-1] + atoms[1:])
    idx = np.searchsorted(mids, np.asarray(x, dtype=np.float64), side="left")
    return atoms, np.bincount(idx, weights=np.asarray(w, dtype=np.float64), minlength=atoms.size)


def cramer_law(atoms: np.ndarray, x: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The C51 (Cramer) projection of the law (x, w) onto equally spaced ``atoms`` (``heads.project_np``)."""
    atoms = np.asarray(atoms, dtype=np.float64)
    q, _ = project_np(Support(float(atoms[0]), float(atoms[-1]), int(atoms.size)), np.asarray(x, dtype=np.float64),
                      np.asarray(w, dtype=np.float64))
    return atoms, q


def quantile_law(x: np.ndarray, w: np.ndarray, M: int = N_QUANT) -> Tuple[np.ndarray, np.ndarray]:
    """The W1-optimal M-quantile law of (x, w), x ascending: F^-1(tau_i), tau_i = (2i - 1)/(2M), weight 1/M each."""
    th = law_quantiles(np.asarray(w, dtype=np.float64), np.asarray(x, dtype=np.float64), quantile_taus(M))
    return th, np.full(M, 1.0 / M)


def representation_floors(kind: str, sup: Support, x: np.ndarray, w: np.ndarray, M: int = N_QUANT,
                          value: Optional[float] = None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """The best laws a head of ``kind`` can hold for the law (x, w) (x ascending): name -> (atoms, weights).

    value: 'point' (the point mass at ``value``, the true value); cat: 'nearest' and 'cramer' on the C51 atoms;
    hl: the same on the bin centres; quant: 'quantile' (the W1-optimal M-quantile law)."""
    if kind == "value":
        return {"point": (np.array([float(value)]), np.array([1.0]))}
    if kind in ("cat", "hl"):
        atoms = sup.z if kind == "cat" else sup.centres
        return {"nearest": nearest_atom_law(atoms, x, w), "cramer": cramer_law(atoms, x, w)}
    if kind == "quant":
        return {"quantile": quantile_law(x, w, M)}
    raise ValueError(kind)
