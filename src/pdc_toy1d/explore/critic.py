"""Part B critic: categorical levels, the top-half mean, exact level-k laws, and the tabular critic shared by all arms.

Spec: project.md §4.4 (Definition 2.1, Lemma 2.1), §4.5, §5.3 ("Critic", "Top-half mean"); 1-D sketch §8.4, §8.6;
brief p1d-explore ("Critic").

Level k at (s, a) (Lemma 2.1): r_0 + gamma r_1 + ... + gamma^(k-1) r_(k-1) + gamma^k Q0(s_k, a_k), with the next
actions drawn from pi; a path that ends earlier stops there. Level 0 is Q0 itself.

All arrays are float64. Every function is vectorised over leading dimensions; nothing holds hidden global state.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tasks import Task

N_ATOMS = 101          # project.md §5.3
N_LEVELS = 8           # levels 1 .. 8
STEP = 0.1             # tabular step size (Q0, levels, U)
TARGET_EVERY = 100     # target tables copied every 100 steps
N_NEXT = 4             # N_c next actions drawn from pi per update
TOP_SHARE = 0.5        # top-half mean


# --------------------------------------------------------------------------------------------------------------------
# Atom grid and C51 projections
# --------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Grid:
    """Evenly spaced atoms on [v_min, v_max] (project.md §5.3: 101 atoms on [0, 1] for B, [0, 2] for B2)."""

    v_min: float
    v_max: float
    n: int = N_ATOMS

    @property
    def z(self) -> np.ndarray:
        return np.linspace(self.v_min, self.v_max, self.n)

    @property
    def dz(self) -> float:
        return (self.v_max - self.v_min) / (self.n - 1)

    @classmethod
    def for_task(cls, task: Task, n: int = N_ATOMS) -> "Grid":
        return cls(task.v_min, task.v_max, n)


def _scatter(pos, w, n):
    """Linear (C51) split of weights ``w`` at fractional grid positions ``pos`` (both [rows, M]) -> [rows, n]."""
    rows = pos.shape[0]
    pos = np.clip(pos, 0.0, n - 1.0)
    lo = np.floor(pos).astype(np.int64)
    lo = np.minimum(lo, n - 1)
    frac = pos - lo
    hi = np.minimum(lo + 1, n - 1)
    base = (np.arange(rows, dtype=np.int64) * n)[:, None]
    idx = np.concatenate([(base + lo).ravel(), (base + hi).ravel()])
    wt = np.concatenate([(w * (1.0 - frac)).ravel(), (w * frac).ravel()])
    return np.bincount(idx, weights=wt, minlength=rows * n).reshape(rows, n)


def project_points(values, weights, grid: Grid):
    """C51 projection of the discrete law sum_i weights_i delta(values_i) onto ``grid`` (values clipped to the support).

    ``values``, ``weights``: [..., M]. Returns [..., n].
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.broadcast_to(np.asarray(weights, dtype=np.float64), values.shape)
    lead = values.shape[:-1]
    pos = ((values - grid.v_min) / grid.dz).reshape(-1, values.shape[-1])
    out = _scatter(pos, weights.reshape(pos.shape), grid.n)
    return out.reshape(lead + (grid.n,))


def project_affine(probs, r, g, grid: Grid):
    """C51 projection of the law of r + g Z, where Z ~ ``probs`` on ``grid``.

    ``probs`` [..., L, n]; ``r`` and ``g`` have shape [...] (one shift and scale per leading index, shared by the L
    laws). With g = 0 the result is the projection of delta(r) (a terminal transition).
    """
    probs = np.asarray(probs, dtype=np.float64)
    lead = probs.shape[:-2]
    L, n = probs.shape[-2:]
    r = np.broadcast_to(np.asarray(r, dtype=np.float64), lead)
    g = np.broadcast_to(np.asarray(g, dtype=np.float64), lead)
    pos = (r[..., None] + g[..., None] * grid.z - grid.v_min) / grid.dz           # [..., n]
    pos = np.broadcast_to(pos[..., None, :], lead + (L, n)).reshape(-1, n)
    out = _scatter(pos, probs.reshape(-1, n), n)
    return out.reshape(lead + (L, n))


# --------------------------------------------------------------------------------------------------------------------
# Top-half mean
# --------------------------------------------------------------------------------------------------------------------

def top_share_mean_desc(values_desc, masses_desc, share: float = TOP_SHARE):
    """Mean of the best ``share`` of the probability mass of a law given in DESCENDING order of value.

    The atom at the boundary is split (project.md §5.3). Vectorised over leading dims of [..., M].
    """
    cum = np.cumsum(masses_desc, axis=-1)
    take = np.clip(share - (cum - masses_desc), 0.0, masses_desc)
    return (take * values_desc).sum(axis=-1) / share


def top_half_mean(values, masses, share: float = TOP_SHARE):
    """Top-half mean of a discrete law (atoms ``values`` with ``masses``, any order); [..., M] -> [...]."""
    values = np.asarray(values, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)
    order = np.argsort(-values, axis=-1, kind="stable")
    return top_share_mean_desc(np.take_along_axis(values, order, -1), np.take_along_axis(masses, order, -1), share)


def grid_top_half_mean(probs, grid: Grid, share: float = TOP_SHARE):
    """Top-half mean of categorical laws ``probs`` [..., n] on the ascending ``grid``."""
    return top_share_mean_desc(grid.z[::-1], np.asarray(probs)[..., ::-1], share)


def law_mean(values, masses):
    return (np.asarray(values) * np.asarray(masses)).sum(axis=-1)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


# --------------------------------------------------------------------------------------------------------------------
# Exact level-k laws (Lemma 2.1) for a given pi and Q0
# --------------------------------------------------------------------------------------------------------------------

class ExactLevels:
    """Exact level-k laws of a task for a policy ``pi`` and a table ``Q0`` (the oracles; project.md §5.3).

    Lemma 2.1 lists all action paths (at most 2^k per (s, a) in task B). Both tasks pay a non-zero reward only on a
    transition that ends the episode, so a path still running after j steps has collected 0 so far, and two paths
    that reach the same (state, action) at the same depth have the same future law. The solver therefore pushes the
    probability mass of all paths forward over (state, action) nodes, depth by depth:
    - a terminal transition at depth j (0-based) adds the atom gamma^j * r with the path mass times its probability;
    - the mass left at depth k adds the atoms gamma^k * Q0(s_k, a_k).
    This gives exactly the law of the path enumeration (atoms with equal values may appear twice; the law is the same).

    Two transition models:
    - **true model** (``counts=None``; arm "oracle_model"): every (s, a) is expanded with the task's true outcome
      probabilities and rewards. It knows rewards the agent may never have seen.
    - **data-consistent model** (``counts`` given; arm "oracle"): only pairs the agent has taken (n(s, a) > 0) are
      expanded, with the empirical outcome distribution counts(s, a, o) / n(s, a). In task B every outcome is
      deterministic, so this is the observed transition and reward; in B2 the coin pair uses the observed coin
      outcomes. A pair never taken is not expanded: the path stops there and adds the atom gamma^j * Q0(s_j, a_j).
      Before any visit the law is delta(Q0(s, a)).
    ``tests/p1d/test_explore.py`` checks both against a literal path enumeration, and the true model against Monte
    Carlo.
    """

    def __init__(self, task: Task):
        S, A, O = task.prob.shape
        self.task = task
        self.S, self.A, self.O = S, A, O
        nonterm_src = ~task.terminal_state[:, None, None]
        moving = (~task.terminal) & (task.prob > 0) & nonterm_src
        if np.any(task.reward[moving] != 0.0):
            raise ValueError("ExactLevels assumes rewards only on terminal transitions (true for tasks B and B2)")
        # true model: T[s*A + a, s'] = probability that (s, a) continues to the non-terminal state s'
        T = np.zeros((S * A, S))
        for o in range(O):
            w = (task.prob[:, :, o] * (~task.terminal[:, :, o])).ravel()
            np.add.at(T, (np.arange(S * A), task.next_state[:, :, o].ravel()), w)
        self.T = T
        # outcome-level one-hot: N1[(s*A + a)*O + o, s'] = 1 if outcome o of (s, a) continues to s'
        cont = (~task.terminal).reshape(S * A, O)
        N1 = np.zeros((S * A * O, S))
        N1[np.arange(S * A * O), task.next_state.ravel()] = cont.ravel()
        self.N1, self.cont = N1, cont
        # terminal outcome slots reachable from non-terminal states
        ends = task.terminal & nonterm_src
        s_i, a_i, o_i = np.nonzero(ends)
        self.term_sa = s_i * A + a_i
        self.term_o = o_i
        self.term_p = task.prob[s_i, a_i, o_i]
        self.term_r = task.reward[s_i, a_i, o_i]

    def laws(self, q0, pi, s0, a0, k, counts=None):
        """Exact level-k laws at (s0, a0) for each batch element.

        ``q0``, ``pi``: [B, S, A]; ``s0``, ``a0``: [B]; ``k``: [B] or a scalar (k >= 0); ``counts``: None (true
        model) or [B, S, A, O] outcome counts of the agent's own transitions (data-consistent model). Returns
        ``(values, masses)``, both [B, M]; unused atoms have mass 0.
        """
        q0 = np.asarray(q0, dtype=np.float64)
        pi = np.asarray(pi, dtype=np.float64)
        B = q0.shape[0]
        S, A, O = self.S, self.A, self.O
        g = self.task.gamma
        k = np.broadcast_to(np.asarray(k, dtype=np.int64), (B,))
        kmax = int(k.max()) if B else 0
        m = np.zeros((B, S * A))
        m[np.arange(B), np.asarray(s0) * A + np.asarray(a0)] = 1.0
        final_m = np.where((k == 0)[:, None], m, 0.0)
        q_flat = q0.reshape(B, S * A)
        nt = self.term_sa.size
        vals, mass = [], []
        if counts is None:
            for j in range(kmax):
                live = (j < k)[:, None]
                vals.append(np.broadcast_to((g ** j) * self.term_r, (B, nt)))
                mass.append(np.where(live, m[:, self.term_sa] * self.term_p, 0.0))
                m = ((m @ self.T)[:, :, None] * pi).reshape(B, S * A)
                final_m = np.where((k == j + 1)[:, None], m, final_m)
        else:
            counts = np.asarray(counts, dtype=np.float64).reshape(B, S * A, O)
            n = counts.sum(axis=-1)
            expand = n > 0
            unexp = ~expand
            P = counts / np.maximum(n, 1.0)[..., None]                       # empirical outcome distribution
            Pc = P * self.cont                                                # continuing outcomes
            p_term = P[:, self.term_sa, self.term_o]                          # [B, nt]
            # When Q0 is constant over the unexpanded nodes of each row (true in training: a pair never taken keeps
            # its initial Q0), the stop atoms of one depth share one value and merge into one atom (exact).
            qmin = np.where(unexp, q_flat, np.inf).min(axis=1)
            qmax = np.where(unexp, q_flat, -np.inf).max(axis=1)
            compact = bool(np.all(qmax <= qmin))
            c = np.where(np.isfinite(qmin), qmin, 0.0)
            for j in range(kmax):
                live = (j < k)[:, None]
                me = m * expand
                ms = m * unexp
                vals.append(np.broadcast_to((g ** j) * self.term_r, (B, nt)))
                mass.append(np.where(live, me[:, self.term_sa] * p_term, 0.0))
                if compact:
                    vals.append(((g ** j) * c)[:, None])
                    mass.append(np.where(live, ms.sum(axis=1, keepdims=True), 0.0))
                else:
                    vals.append((g ** j) * q_flat)
                    mass.append(np.where(live, ms, 0.0))
                m_state = (me[:, :, None] * Pc).reshape(B, S * A * O) @ self.N1
                m = (m_state[:, :, None] * pi).reshape(B, S * A)
                final_m = np.where((k == j + 1)[:, None], m, final_m)
        vals.append((g ** k)[:, None] * q_flat)
        mass.append(final_m)
        return np.concatenate(vals, axis=1), np.concatenate(mass, axis=1)

    def stats(self, q0, pi, s0, a0, k, counts=None, share: float = TOP_SHARE):
        """(top-half mean, mean) of the exact level-k laws; each [B]."""
        v, m = self.laws(q0, pi, s0, a0, k, counts)
        return top_half_mean(v, m, share), law_mean(v, m)


def projected_level_tables(task: Task, q0: np.ndarray, pi: np.ndarray, grid: Grid, n_levels: int = N_LEVELS):
    """The noise-free categorical fixed point of the level recursion for a fixed ``pi`` and ``q0`` (both [S, A]).

    Level 1 = Proj( sum_o p_o sum_a' pi(s', a') delta(r + gamma Q0(s', a')) ); level k = Proj( sum_o p_o
    sum_a' pi(s', a') [r + gamma * level_(k-1)(s', a')] ), with Proj the C51 projection and the mixture over exact pi
    weights. This is where the learned levels go in expectation (the CE fixed point p = E[target]). Returns
    [n_levels, S, A, n]. A diagnostic for measurement 1 (it separates the representation floor from learning noise).
    """
    S, A, O = task.prob.shape
    g = task.gamma * (~task.terminal)                                     # [S, A, O]
    s2 = task.next_state                                                  # [S, A, O]
    out = np.zeros((n_levels, S, A, grid.n))
    # level 1
    vals = task.reward[..., None] + g[..., None] * q0[s2]                 # [S, A, O, A']
    w = task.prob[..., None] * pi[s2]                                     # [S, A, O, A']
    out[0] = project_points(vals.reshape(S, A, -1), w.reshape(S, A, -1), grid)
    for lv in range(1, n_levels):
        mix = (pi[s2][..., None] * out[lv - 1][s2]).sum(axis=-2)          # [S, A, O, n]
        proj = project_affine(mix[..., None, :], task.reward, g, grid)[..., 0, :]   # [S, A, O, n]
        out[lv] = (task.prob[..., None] * proj).sum(axis=2)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Tabular critic (vectorised over R independent runs)
# --------------------------------------------------------------------------------------------------------------------

INIT_SPREAD = 0.01     # "delta0" initial levels: mass spread evenly over the atoms other than the one nearest 0
LEVEL_INITS = ("delta0", "uniform")
Q_STEPS = ("const", "1/n")   # Q0 step rule: constant ``step`` (registered) or 1/n(s, a) (mechanism check C1)


def initial_logits(grid: Grid, level_init: str = "delta0") -> np.ndarray:
    """Initial logits [n] of every level: "delta0" (mass 1 - INIT_SPREAD at the atom nearest 0) or "uniform"."""
    if level_init == "uniform":
        return np.zeros(grid.n)
    if level_init != "delta0":
        raise ValueError(f"level_init must be one of {LEVEL_INITS}")
    j0 = int(np.clip(np.rint((0.0 - grid.v_min) / grid.dz), 0, grid.n - 1))
    lg = np.zeros(grid.n)
    lg[j0] = np.log((1.0 - INIT_SPREAD) * (grid.n - 1) / INIT_SPREAD)
    return lg

class TabularCritic:
    """The tabular critic of project.md §5.3, one copy per run, vectorised over ``n_runs``.

    - Q0: mean regression (step 0.1) toward r + gamma * mean_i Qt0(s', a'_i) over N_c = 4 next actions a'_i ~ pi.
    - Levels 1..8 (``levels=True``): logits [R, S, A, K, n]; level 1 target = mixture over i of
      delta(r + gamma Qt0(s', a'_i)), projected; level k >= 2 target = mixture over i of the target level k-1 at
      (s', a'_i), shifted by r and scaled by gamma, projected ("discretise, then mix": the projection is linear, so
      mixing before projecting gives the same vector). Cross-entropy gradient on the logits, step 0.1.
    - Actions-only chain (``actions=True``): U [R, S, A, K], U_0 = Q0; U_k by mean regression (step 0.1) toward
      r + gamma * TopHalf_{a' ~ pi(s')} Ut_(k-1)(s', a') (the top-half mean over pi's action distribution at s').
    - Target tables (Qt0, level probabilities, Ut) are copied from the online tables every 100 steps of each run.
    At a terminal transition every target is r (no bootstrap); a truncation keeps the bootstrap (R9).

    Options for the Part B mechanism checks (DECISIONS 2026-11-20 13:30; the defaults give the registered behaviour):
    - ``q_step``: "const" (step ``step`` for Q0) or "1/n" (Q0's step at (run, s, a) is 1/n, with n the number of
      active updates of that pair, the current one included; Q0 is then the running mean of its targets). Q0 only.
    - ``level_step``: the step of the level-logit update only (None: equal to ``step``).
    - ``fixed_q_target``: None, or an array broadcastable to [R, S, A]. When given, the target table Qt0 is set to it
      at construction and is never overwritten by the target copies (the level and U targets are copied as usual).
      The online Q0 keeps learning, but no target reads it.

    Initial values: Q0 = 0 and U = 0. The levels start at the law of the initial Q0 (``level_init="delta0"``):
    mass ``1 - INIT_SPREAD`` on the atom nearest 0 and ``INIT_SPREAD`` spread evenly over the other atoms (finite
    logits). ``level_init="uniform"`` (zero logits) is the alternative.
    """

    # SPEC-QUESTION: the spec does not fix the initial levels. Zero logits (uniform on [0, 1]) give every unvisited
    # (s, a) a top-half mean of 0.75 against Q0 = 0, an optimistic initialisation that only the learned explorer
    # would get (the oracle and the actions-only chain read Q0 = 0). That would confound discovery (prediction B2).
    # Default "delta0" starts each level at the law of the initial Q0; "uniform" is kept as an option.

    def __init__(self, task: Task, n_runs: int, *, levels: bool = True, actions: bool = False,
                 n_levels: int = N_LEVELS, grid: Grid | None = None, step: float = STEP,
                 target_every: int = TARGET_EVERY, level_init: str = "delta0", q_step: str = "const",
                 level_step: float | None = None, fixed_q_target=None):
        if q_step not in Q_STEPS:
            raise ValueError(f"q_step must be one of {Q_STEPS}")
        S, A = task.n_states, task.n_actions
        self.task, self.R, self.K = task, n_runs, n_levels
        self.grid = grid or Grid.for_task(task)
        self.step, self.target_every = step, target_every
        self.q_step = q_step
        self.level_step = step if level_step is None else float(level_step)
        self.ridx = np.arange(n_runs)
        self.Q = np.zeros((n_runs, S, A))
        self.Qt = np.zeros((n_runs, S, A))
        if q_step == "1/n":
            self.n_q = np.zeros((n_runs, S, A), dtype=np.int64)       # active Q0 updates per (run, s, a)
        self.fixed_q = fixed_q_target is not None
        if self.fixed_q:
            self.Qt[...] = np.broadcast_to(np.asarray(fixed_q_target, dtype=np.float64), (n_runs, S, A))
        self.levels, self.actions = levels, actions
        if levels:
            self.logits = np.zeros((n_runs, S, A, n_levels, self.grid.n))
            self.logits[...] = initial_logits(self.grid, level_init)
            self.Pt = softmax(self.logits)
        if actions:
            self.U = np.zeros((n_runs, S, A, n_levels))
            self.Ut = np.zeros((n_runs, S, A, n_levels))
        self.steps = np.zeros(n_runs, dtype=np.int64)

    # ---- readers -----------------------------------------------------------------------------------------------
    def level_probs(self, s, k):
        """Online level-k probabilities at state ``s`` [R] for both actions; ``k`` [R] in 1..K. Returns [R, A, n]."""
        lg = self.logits[self.ridx, s, :, np.asarray(k) - 1]             # [R, A, n]
        return softmax(lg)

    def all_level_probs(self):
        """Online probabilities of every level, [R, S, A, K, n]."""
        return softmax(self.logits)

    # ---- update ------------------------------------------------------------------------------------------------
    def update(self, active, s, a, r, s2, term, a2, pi_s2):
        """One tabular update per active run for the transition (s, a, r, s2, term).

        ``a2`` [R, N_c]: next actions drawn from pi at s2; ``pi_s2`` [R, A]: pi at s2 (for the actions-only chain).
        ``term`` is True only when the transition enters a terminal state (not for a truncation).
        """
        R, ridx, al = self.R, self.ridx, self.step
        g = self.task.gamma * (~term)                                        # [R]
        act = active
        # Q0
        qn = self.Qt[ridx[:, None], s2[:, None], a2]                         # [R, N_c]
        y = r + g * qn.mean(axis=1)
        q_old = self.Q[ridx, s, a]
        if self.q_step == "1/n":
            self.n_q[ridx, s, a] += act
            aq = 1.0 / np.maximum(self.n_q[ridx, s, a], 1)
        else:
            aq = al
        self.Q[ridx, s, a] = np.where(act, q_old + aq * (y - q_old), q_old)
        # levels
        if self.levels:
            grid = self.grid
            w = np.full(qn.shape, 1.0 / qn.shape[1])
            tgt = np.empty((R, self.K, grid.n))
            tgt[:, 0] = project_points(r[:, None] + g[:, None] * qn, w, grid)
            if self.K > 1:
                src = self.Pt[ridx[:, None], s2[:, None], a2, : self.K - 1].mean(axis=1)   # [R, K-1, n]
                tgt[:, 1:] = project_affine(src, r, g, grid)
            lg = self.logits[ridx, s, a]                                       # [R, K, n]
            p = softmax(lg)
            new = lg - self.level_step * (p - tgt)
            self.logits[ridx, s, a] = np.where(act[:, None, None], new, lg)
        # actions-only chain
        if self.actions:
            prev = np.concatenate([self.Qt[ridx, s2][..., None], self.Ut[ridx, s2, :, : self.K - 1]], axis=-1)  # [R, A, K]
            top = top_half_mean(np.moveaxis(prev, 1, -1), np.broadcast_to(pi_s2[:, None, :], (R, self.K, pi_s2.shape[1])))
            yu = r[:, None] + g[:, None] * top                                 # [R, K]
            u_old = self.U[ridx, s, a]
            self.U[ridx, s, a] = np.where(act[:, None], u_old + al * (yu - u_old), u_old)
        # target copies
        self.steps += act
        c = np.flatnonzero(act & (self.steps % self.target_every == 0))
        if c.size:
            if not self.fixed_q:
                self.Qt[c] = self.Q[c]
            if self.levels:
                self.Pt[c] = softmax(self.logits[c])
            if self.actions:
                self.Ut[c] = self.U[c]
