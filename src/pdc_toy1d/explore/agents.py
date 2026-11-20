"""Part B arms, the training loop, the exploiter evaluation, and the discovery / commitment logic.

Spec: project.md §5.3 ("Arms", "Measurements"); 1-D sketch §8.4-§8.5; brief p1d-explore ("Arms", "Measurements").

Every arm collects data with its own rule and trains the same kind of tabular critic (:class:`TabularCritic`). Every
arm is evaluated with the exploiter (best of 4 candidates from pi, scored by Q0) every 10 episodes, over 20 episodes.

Arm kinds and their per-run parameter:

| kind      | data-collecting rule                                                   | parameter |
|-----------|------------------------------------------------------------------------|-----------|
| exploiter | best of 4 candidates from pi, scored by Q0(s, a)                         | -         |
| egreedy   | the exploiter; with probability 0.1 a uniform valid action instead     | -         |
| count     | best of 4, scored by Q0(s, a) + beta / sqrt(max(n(s, a), 1))            | beta      |
| learned   | best of 4, scored by the top-half mean of the learned level k           | k         |
| oracle    | best of 4, scored by the top-half mean of the exact level-k law for the  | k         |
|           | current pi and the current Q0, DATA-CONSISTENT: only pairs the agent has |           |
|           | taken are expanded, with their observed outcomes; a pair never taken     |           |
|           | stops the path with gamma^j Q0 (see :class:`ExactLevels`)               |           |
| oracle_model | the same with the TRUE model (every pair expanded with the task's     | k         |
|           | true outcomes; knows rewards the agent has not seen). Optional arm.    |           |
| actions   | best of 4, scored by U_k (actions-only chain)                           | k         |

Warm-up (``warmup`` episodes, default 0; measurement 3 uses 200): every action is a uniform valid action, for every
arm; the critic, levels and U_k learn from these episodes as usual, and the data-consistent oracle counts them.

Vectorisation: R runs advance in lock-step, one environment step per iteration; each run resets on its own when its
episode ends and stops when it has finished its episodes. Q0 is snapshotted at every evaluation point; the snapshots
are evaluated in one batched pass after training (the evaluation never changes training).

Randomness: each run has its own NumPy generator, seeded from a key that does not include the arm or T (so seed i of
every arm and temperature shares its random stream: common random numbers). Each run draws a fixed number of
uniforms per step, so a run's result does not depend on which other runs share its batch. Stream keys end in 0
(training), 1 (evaluation) and 2 (the extra candidates of ``n_cand > 4``, mechanism check C2; unused by default).
"""
from __future__ import annotations

import time

import numpy as np

from pdc_wdist import categorical, normalize, w1

from .critic import N_NEXT, TOP_SHARE, ExactLevels, Grid, TabularCritic, grid_top_half_mean, softmax
from .tasks import Task, sample_actions, softmax_policy

ARM_KINDS = ("exploiter", "egreedy", "count", "learned", "oracle", "oracle_model", "actions")
GAP_KINDS = ("learned", "oracle", "oracle_model", "actions")
N_CAND = 4
EPSILON = 0.1
EVAL_EVERY = 10
EVAL_EPISODES = 20
COMMIT_SHARE = 0.9
STREAM_BASE = 20261119

# uniform columns drawn per training step (fixed, so streams stay aligned across batches)
_C_CAND = slice(0, N_CAND)
_C_EPS, _C_EPS_A, _C_ENV = N_CAND, N_CAND + 1, N_CAND + 2
_C_NEXT = slice(N_CAND + 3, N_CAND + 3 + N_NEXT)
_C_START, _C_FIRST = N_CAND + 3 + N_NEXT, N_CAND + 4 + N_NEXT
_C_WARM = N_CAND + 5 + N_NEXT
N_COLS = N_CAND + 6 + N_NEXT


class RunStreams:
    """Per-run uniform streams: ``next()`` returns [R, n_cols]; run r's rows come only from its own generator."""

    def __init__(self, keys, n_cols: int, chunk: int = 256):
        self.rngs = [np.random.default_rng(np.random.SeedSequence([int(x) for x in key])) for key in keys]
        self.n_cols, self.chunk = n_cols, chunk
        self.pos = chunk
        self.buf = None

    def next(self):
        if self.pos == self.chunk:
            self.buf = np.stack([g.random((self.chunk, self.n_cols)) for g in self.rngs])
            self.pos = 0
        out = self.buf[:, self.pos]
        self.pos += 1
        return out


def stream_keys(seeds, *key):
    """Generator keys (STREAM_BASE, *key, seed) for each seed."""
    return [(STREAM_BASE, *key, int(sd)) for sd in seeds]


def _uniform_valid(task: Task, s, u):
    return np.floor(u * task.n_valid[s]).astype(np.int64)


# --------------------------------------------------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------------------------------------------------

class _Scorer:
    """Per-action scores [R, A] at the current states for one arm kind, plus the explorer's gap (or None)."""

    def __init__(self, task: Task, kind: str, params, temps, critic: TabularCritic, track_counts: bool = False):
        self.task, self.kind, self.critic = task, kind, critic
        self.params = np.asarray(params)
        self.temps = np.asarray(temps, dtype=np.float64)
        R = critic.R
        if kind in GAP_KINDS:
            self.k = self.params.astype(np.int64)
        if kind in ("oracle", "oracle_model"):
            self.solver = ExactLevels(task)
            A = task.n_actions
            self.a0 = np.tile(np.arange(A), R)
            self.k2 = np.repeat(self.k, A)
        if kind == "count":
            self.beta = self.params.astype(np.float64)
        # outcome counts n(s, a, o) of the arm's own training transitions (count bonus; data-consistent oracle; the
        # warm-up W1 of the learned arm with ``track_counts``). Counting never changes the scores of other kinds.
        self.track = kind in ("count", "oracle") or track_counts
        if self.track:
            self.counts = np.zeros((R, task.n_states, task.n_actions, task.n_outcomes), dtype=np.int64)

    def scores(self, s, q_s):
        c, task, kind = self.critic, self.task, self.kind
        if kind == "learned":
            p = c.level_probs(s, self.k)                                    # [R, A, n]
            top = grid_top_half_mean(p, c.grid)
            return top, top - p @ c.grid.z
        if kind in ("oracle", "oracle_model"):
            A = task.n_actions
            pi = softmax_policy(c.Q, self.temps[:, None], task.valid[None])  # [R, S, A]
            counts = np.repeat(self.counts, A, axis=0) if kind == "oracle" else None
            top, mean = self.solver.stats(np.repeat(c.Q, A, axis=0), np.repeat(pi, A, axis=0),
                                          np.repeat(s, A), self.a0, self.k2, counts)
            top, mean = top.reshape(-1, A), mean.reshape(-1, A)
            return top, top - mean
        if kind == "actions":
            u = c.U[c.ridx, s, :, self.k - 1]                               # [R, A]
            return u, u - q_s
        if kind == "count":
            n = np.maximum(self.counts[c.ridx, s].sum(axis=-1), 1)
            return q_s + self.beta[:, None] / np.sqrt(n), None
        return q_s, None

    def visit(self, active, s, a, o):
        """Record the arm's own transition (s, a) with outcome o (training steps only, not evaluations)."""
        if self.track:
            self.counts[self.critic.ridx, s, a, o] += active


# --------------------------------------------------------------------------------------------------------------------
# Helpers of the mechanism checks (DECISIONS 2026-11-20 13:30: C2 candidates, C3 warm-up W1)
# --------------------------------------------------------------------------------------------------------------------

def draw_candidates(pi_s, u_cand, u_extra=None):
    """Candidate actions [R, n_cand] drawn from ``pi_s`` [R, A].

    The first N_CAND come from ``u_cand`` [R, N_CAND] (the registered draw, training stream columns ``_C_CAND``); the
    extra ``n_cand - N_CAND`` come from ``u_extra`` [R, n_cand - N_CAND] (a separate stream) with the same rule. So the
    candidates for ``n_cand > N_CAND`` hold the default candidates as their first N_CAND columns.
    """
    cand = sample_actions(pi_s, u_cand)
    if u_extra is None:
        return cand
    return np.concatenate([cand, sample_actions(pi_s, u_extra)], axis=1)


def candidate_choice(cand):
    """True where the candidates ``cand`` [R, M] hold at least 2 distinct actions (the arm has a choice); [R] bool."""
    cand = np.asarray(cand)
    return (cand != cand[:, :1]).any(axis=1)


def level_law_w1(solver: ExactLevels, grid: Grid, probs, q0, pi, s0: int, counts=None, valid_s0=None):
    """W1 between learned level laws and exact level laws at (``s0``, a), for every action a and level k = 1..K.

    ``probs`` [B, A, K, n]: learned level-k probabilities at ``s0`` on ``grid.z``; ``q0``, ``pi`` [B, S, A];
    ``counts``: None (true model, as the arm "oracle_model") or [B, S, A, O] outcome counts (data-consistent model, as
    the arm "oracle"); ``valid_s0`` [A] bool or None. The exact laws come from ``solver.laws`` with the same inputs
    that :class:`_Scorer` passes for the oracles. Returns [B, A, K] float64. NaN where action a is not valid at
    ``s0``, and, for the data-consistent model, where the pair (``s0``, a) has no data (n(s0, a) = 0; the oracle would
    score it by Q0 alone, which is not a law learned from data).
    """
    probs = np.asarray(probs, dtype=np.float64)
    B, A, K, n = probs.shape
    bi = np.repeat(np.arange(B), A * K)                         # flat order (b, a, k)
    a0 = np.tile(np.repeat(np.arange(A), K), B)
    k = np.tile(np.arange(1, K + 1), B * A)
    defined = np.ones(B * A * K, bool)
    if valid_s0 is not None:
        defined &= np.asarray(valid_s0, bool)[a0]
    cnt = None
    if counts is not None:
        cnt = np.asarray(counts)[bi]
        defined &= cnt[np.arange(bi.size), s0, a0].sum(axis=-1) > 0
    out = np.full(B * A * K, np.nan)
    if defined.any():
        d = np.flatnonzero(defined)
        vals, mass = solver.laws(np.asarray(q0)[bi[d]], np.asarray(pi)[bi[d]], np.full(d.size, s0), a0[d], k[d],
                                 None if cnt is None else cnt[d])
        flat = probs.reshape(B * A * K, n)
        z = grid.z
        for j, i in enumerate(d):
            out[i] = w1(categorical(z, flat[i]), normalize(vals[j], mass[j]))
    return out.reshape(B, A, K)


# --------------------------------------------------------------------------------------------------------------------
# Control runs (measurements 2 and 3)
# --------------------------------------------------------------------------------------------------------------------

def run_control(task: Task, kind: str, params, temps, seeds, *, n_episodes: int = 2000, stream_key=(0,),
                eval_every: int = EVAL_EVERY, eval_episodes: int = EVAL_EPISODES, epsilon: float = EPSILON,
                max_steps: int | None = None, level_init: str = "delta0", warmup: int = 0, n_cand: int = N_CAND,
                q_step: str = "const", level_step: float | None = None) -> dict:
    """Train R runs of one arm kind; ``params``, ``temps``, ``seeds`` are per-run arrays of equal length R.

    Returns per-run records (numpy arrays):
    - ``ep_end_state`` [R, E] int16: the last state of each training episode (a terminal state, or the state at
      truncation); ``ep_first_action`` [R, E] int8; ``ep_len`` [R, E] int16; ``ep_return`` [R, E] float32 (discounted);
    - ``eval_goal`` [R, V] int16: evaluation episodes (of ``eval_episodes``) ending in ``task.goal_state`` after
      training episodes 10, 20, ...; ``eval_coin`` [R, V] int16: evaluation episodes whose first action is
      ``task.coin_action``; ``eval_return`` [R, V] float32 (mean discounted return);
    - ``gap_block`` [R, V] float32: the explorer's mean gap at the visited states (mean over the valid actions at
      each step, then over the steps of each block of ``eval_every`` episodes); NaN for arms without a gap. For
      ``learned`` and ``oracle`` the gap is top-half mean - mean of the level-k law; for ``actions`` it is
      U_k - Q0. ``disagree_block`` [R, V]: share of steps where the arm's action differs from the exploiter's choice
      among the same candidates;
    - ``steps`` [R]: environment steps; ``wall_s``: wall-clock seconds (training and evaluation).
    - ``choice_block`` [R, V] float32: share of active steps whose candidates hold at least 2 distinct actions (per
      block, like ``disagree_block``; warm-up steps included); ``q_snap`` [R, V, S, A] float32: Q0 at each evaluation
      point (the snapshots the evaluation uses, there in float64).
    - ``kind == "learned"`` with ``warmup > 0`` only, recorded when each run finishes its ``warmup`` episodes:
      ``warm_levels`` [R, A, K, n] float32, the online level probabilities at ``task.start``; ``warm_w1`` [R, A, K]
      float64, W1(learned level k, exact level k) at (``task.start``, a) under the run's current Q0 and pi with the
      data-consistent model (the run's own outcome counts, as the arm "oracle"); ``warm_w1_model``: the same with the
      true model (as "oracle_model"). NaN where :func:`level_law_w1` gives no law, or if the run never ends its warm-up.

    ``n_episodes`` counts every training episode, the ``warmup`` episodes included (the first ``warmup`` episodes take
    uniform valid actions; see the module docstring).

    Mechanism-check options (defaults reproduce the registered runs exactly): ``n_cand`` >= 4 candidates per step; the
    first 4 come from the training stream as always, the extra ``n_cand - 4`` from the stream
    ``stream_keys(seeds, *stream_key, 2)`` (none is created for ``n_cand = 4``); the evaluation keeps 4 candidates.
    ``q_step`` and ``level_step`` go to :class:`TabularCritic`. None of the new outputs consumes random numbers.
    """
    if kind not in ARM_KINDS:
        raise ValueError(f"unknown arm kind {kind!r}")
    if int(n_cand) != n_cand or n_cand < N_CAND:
        raise ValueError(f"n_cand must be an integer >= {N_CAND}; got {n_cand!r}")
    n_cand = int(n_cand)
    t0 = time.time()
    seeds = np.asarray(seeds)
    R = seeds.size
    temps = np.broadcast_to(np.asarray(temps, dtype=np.float64), (R,)).copy()
    params = np.broadcast_to(np.asarray(params), (R,)).copy()
    S, A, gamma = task.n_states, task.n_actions, task.gamma
    critic = TabularCritic(task, R, levels=(kind == "learned"), actions=(kind == "actions"), level_init=level_init,
                           q_step=q_step, level_step=level_step)
    warm_rec = kind == "learned" and warmup > 0
    scorer = _Scorer(task, kind, params, temps, critic, track_counts=warm_rec)
    streams = RunStreams(stream_keys(seeds, *stream_key, 0), N_COLS)
    xstreams = RunStreams(stream_keys(seeds, *stream_key, 2), n_cand - N_CAND) if n_cand > N_CAND else None
    ridx = critic.ridx
    E, V = n_episodes, n_episodes // eval_every
    rec_end = np.zeros((R, E), np.int16)
    rec_first = np.zeros((R, E), np.int8)
    rec_len = np.zeros((R, E), np.int16)
    rec_ret = np.zeros((R, E), np.float32)
    q_snap = np.zeros((R, V, S, A))
    gap_sum = np.zeros((R, V))
    dis_sum = np.zeros((R, V))
    ch_sum = np.zeros((R, V))
    cnt = np.zeros((R, V))
    has_gap = kind in GAP_KINDS
    if warm_rec:
        warm_solver = ExactLevels(task)
        warm_levels = np.full((R, A, critic.K, critic.grid.n), np.nan, np.float32)
        warm_w1 = np.full((R, A, critic.K), np.nan)
        warm_w1_model = np.full((R, A, critic.K), np.nan)

    s = np.full(R, task.start, np.int64)
    t_ep = np.zeros(R, np.int64)
    ep = np.zeros(R, np.int64)
    disc = np.ones(R)
    ret = np.zeros(R)
    first = np.zeros(R, np.int64)
    n_steps = 0
    while True:
        active = ep < E
        if not active.any():
            break
        if max_steps is not None and n_steps >= max_steps:
            raise RuntimeError(f"run_control: exceeded max_steps={max_steps}")
        n_steps += 1
        u = streams.next()
        q_s = critic.Q[ridx, s]                                              # [R, A]
        valid_s = task.valid[s]
        pi_s = softmax_policy(q_s, temps, valid_s)
        cand = draw_candidates(pi_s, u[:, _C_CAND], None if xstreams is None else xstreams.next())   # [R, n_cand]
        exploit = cand[ridx, np.argmax(np.take_along_axis(q_s, cand, 1), axis=1)]
        score, gap = scorer.scores(s, q_s)
        a = cand[ridx, np.argmax(np.take_along_axis(score, cand, 1), axis=1)]
        if kind == "egreedy":
            a = np.where(u[:, _C_EPS] < epsilon, _uniform_valid(task, s, u[:, _C_EPS_A]), a)
        if warmup > 0:
            a = np.where(ep < warmup, _uniform_valid(task, s, u[:, _C_WARM]), a)
        s2, r, term, o = task.step_o(s, a, u[:, _C_ENV])
        t_ep += active
        trunc = (t_ep >= task.step_limit) & ~term
        pi_s2 = softmax_policy(critic.Q[ridx, s2], temps, task.valid[s2])
        a2 = sample_actions(pi_s2, u[:, _C_NEXT])
        critic.update(active, s, a, r, s2, term, a2, pi_s2)
        scorer.visit(active, s, a, o)
        # bookkeeping
        blk = np.minimum(ep // eval_every, V - 1)
        # (ridx, blk) pairs are unique (one per run), so fancy-index += is exact here
        if has_gap:
            gstep = (gap * valid_s).sum(axis=1) / valid_s.sum(axis=1)
            gap_sum[ridx, blk] += np.where(active, gstep, 0.0)
        dis_sum[ridx, blk] += active & (a != exploit)
        ch_sum[ridx, blk] += active & candidate_choice(cand)
        cnt[ridx, blk] += active
        first = np.where(active & (t_ep == 1), a, first)
        ret += np.where(active, disc * r, 0.0)
        disc *= gamma
        end = active & (term | trunc)
        if end.any():
            e = np.flatnonzero(end)
            k = ep[e]
            rec_end[e, k] = s2[e]
            rec_first[e, k] = first[e]
            rec_len[e, k] = t_ep[e]
            rec_ret[e, k] = ret[e]
            ep[e] += 1
            if warm_rec:
                wr = e[ep[e] == warmup]
                if wr.size:
                    # end of the warm-up: learned levels at the start against the exact laws (no random numbers)
                    lv = softmax(critic.logits[wr, task.start])                 # [w, A, K, n]
                    pi_w = softmax_policy(critic.Q[wr], temps[wr][:, None], task.valid[None])
                    warm_levels[wr] = lv
                    vs = task.valid[task.start]
                    warm_w1[wr] = level_law_w1(warm_solver, critic.grid, lv, critic.Q[wr], pi_w, task.start,
                                               scorer.counts[wr], vs)
                    warm_w1_model[wr] = level_law_w1(warm_solver, critic.grid, lv, critic.Q[wr], pi_w, task.start,
                                                     None, vs)
            snap = e[ep[e] % eval_every == 0]
            if snap.size:
                q_snap[snap, ep[snap] // eval_every - 1] = critic.Q[snap]
        s = np.where(end, task.start, np.where(active, s2, s))
        t_ep[end] = 0
        disc[end] = 1.0
        ret[end] = 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        gap_block = (gap_sum / cnt).astype(np.float32) if has_gap else np.full((R, V), np.nan, np.float32)
        dis_block = (dis_sum / cnt).astype(np.float32)
        ch_block = (ch_sum / cnt).astype(np.float32)
    ev = evaluate_snapshots(task, q_snap, temps, stream_keys(seeds, *stream_key, 1), eval_episodes)
    out = dict(ep_end_state=rec_end, ep_first_action=rec_first, ep_len=rec_len, ep_return=rec_ret,
               eval_goal=ev["goal"], eval_coin=ev["coin"], eval_return=ev["ret"],
               gap_block=gap_block, disagree_block=dis_block, steps=critic.steps.copy(),
               lockstep_iters=n_steps, wall_s=time.time() - t0,
               choice_block=ch_block, q_snap=q_snap.astype(np.float32))
    if warm_rec:
        out.update(warm_levels=warm_levels, warm_w1=warm_w1, warm_w1_model=warm_w1_model)
    return out


def evaluate_snapshots(task: Task, q_snap, temps, keys, n_eps: int = EVAL_EPISODES, n_cand: int = N_CAND,
                       max_batch: int = 1_500_000) -> dict:
    """Evaluate the exploiter (best of ``n_cand`` from softmax(Q0/T), scored by Q0) on every snapshot.

    ``q_snap`` [R, V, S, A]; ``temps`` [R]. Each snapshot runs ``n_eps`` episodes from ``task.start`` up to the step
    limit. Returns ``goal`` [R, V] (episodes ending in ``task.goal_state``), ``coin`` [R, V] (episodes whose first
    action is ``task.coin_action``), ``ret`` [R, V] (mean discounted return).
    """
    R, V = q_snap.shape[:2]
    out = dict(goal=np.zeros((R, V), np.int16), coin=np.zeros((R, V), np.int16), ret=np.zeros((R, V), np.float32))
    per_run = V * n_eps
    step = max(1, max_batch // max(per_run, 1))
    for lo in range(0, R, step):
        hi = min(R, lo + step)
        g, c, rt = _evaluate_chunk(task, q_snap[lo:hi], np.asarray(temps)[lo:hi], keys[lo:hi], n_eps, n_cand)
        out["goal"][lo:hi], out["coin"][lo:hi], out["ret"][lo:hi] = g, c, rt
    return out


def _evaluate_chunk(task, q_snap, temps, keys, n_eps, n_cand):
    R, V, S, A = q_snap.shape
    rngs = [np.random.default_rng(np.random.SeedSequence([int(x) for x in key])) for key in keys]
    per_run = V * n_eps
    Bn = R * per_run
    qflat = q_snap.reshape(R * V, S, A)
    rv = np.repeat(np.arange(R * V), n_eps)                                   # snapshot of each episode
    temp_b = np.repeat(np.asarray(temps, dtype=np.float64), per_run)
    bidx = np.arange(Bn)
    s = np.full(Bn, task.start, np.int64)
    alive = np.ones(Bn, bool)
    ret = np.zeros(Bn)
    first = np.zeros(Bn, np.int64)
    disc = 1.0
    for t in range(task.step_limit):
        u = np.concatenate([g.random((per_run, n_cand + 1)) for g in rngs])  # [Bn, n_cand + 1]
        q_s = qflat[rv, s]
        pi = softmax_policy(q_s, temp_b, task.valid[s])
        cand = sample_actions(pi, u[:, :n_cand])
        a = cand[bidx, np.argmax(np.take_along_axis(q_s, cand, 1), axis=1)]
        s2, r, term = task.step(s, a, u[:, n_cand])
        if t == 0:
            first = a
        ret += np.where(alive, disc * r, 0.0)
        disc *= task.gamma
        s = np.where(alive, s2, s)
        alive &= ~term
        if not alive.any():
            break
    goal = (s == task.goal_state).reshape(R, V, n_eps).sum(-1).astype(np.int16)
    coin = (first == task.coin_action).reshape(R, V, n_eps).sum(-1).astype(np.int16)
    rt = ret.reshape(R, V, n_eps).mean(-1).astype(np.float32)
    return goal, coin, rt


# --------------------------------------------------------------------------------------------------------------------
# Policy evaluation with a fixed pi (measurement 1)
# --------------------------------------------------------------------------------------------------------------------

def run_policy_evaluation(task: Task, pis, seeds, *, n_episodes: int, checkpoints=(), stream_key=(0,),
                          levels_kept=(1, 2, 4, 8), exploring_starts: bool = True, level_init: str = "delta0",
                          actions: bool = False, q_step: str = "const", level_step: float | None = None,
                          fixed_q_target=None) -> dict:
    """Train the critic (Q0, levels 1..8 and, with ``actions=True``, the chain U_1..U_8) on fixed policies ``pis``
    [R, S, A] (one per run).

    Behaviour: each episode starts at a uniform non-terminal state with a uniform valid first action (exploring
    starts, so every (s, a) pair is trained), then follows its fixed pi; step limit and truncation as in training.
    Returns ``Q`` [R, S, A], ``levels`` [R, S, A, len(levels_kept), n] (online probabilities), ``ckpt_levels``
    [R, C, S, A, len(levels_kept), n] at each episode count in ``checkpoints``, ``ckpt_Q`` [R, C, S, A], ``steps``,
    ``wall_s``; and ``U`` [R, S, A, 8] when ``actions=True``.

    ``q_step``, ``level_step`` and ``fixed_q_target`` (None or [R, S, A], for example the exact Q^pi of each run's
    policy) go to :class:`TabularCritic`; their defaults reproduce the registered runs exactly.
    """
    t0 = time.time()
    pis = np.asarray(pis, dtype=np.float64)
    seeds = np.asarray(seeds)
    R = seeds.size
    S, A = task.n_states, task.n_actions
    critic = TabularCritic(task, R, levels=True, actions=actions, level_init=level_init, q_step=q_step,
                           level_step=level_step, fixed_q_target=fixed_q_target)
    kk = np.asarray(levels_kept) - 1
    ridx = critic.ridx
    streams = RunStreams(stream_keys(seeds, *stream_key, 0), N_COLS)
    ckpts = list(checkpoints)
    C = len(ckpts)
    ck_lv = np.zeros((R, C, S, A, kk.size, critic.grid.n))
    ck_q = np.zeros((R, C, S, A))
    nt = task.nonterminal_states

    def fresh_start(u_row):
        if not exploring_starts:
            return np.full(u_row.shape[0], task.start, np.int64), None
        s0 = nt[np.floor(u_row[:, _C_START] * nt.size).astype(np.int64)]
        return s0, _uniform_valid(task, s0, u_row[:, _C_FIRST])

    u = streams.next()
    s, a_first = fresh_start(u)
    t_ep = np.zeros(R, np.int64)
    ep = np.zeros(R, np.int64)
    first_step = np.ones(R, bool)
    while True:
        active = ep < n_episodes
        if not active.any():
            break
        u = streams.next()
        pi_s = pis[ridx, s]
        a = sample_actions(pi_s, u[:, _C_CAND][:, :1])[:, 0]
        if a_first is not None:
            a = np.where(first_step, a_first, a)
        s2, r, term = task.step(s, a, u[:, _C_ENV])
        t_ep += active
        trunc = (t_ep >= task.step_limit) & ~term
        pi_s2 = pis[ridx, s2]
        a2 = sample_actions(pi_s2, u[:, _C_NEXT])
        critic.update(active, s, a, r, s2, term, a2, pi_s2)
        end = active & (term | trunc)
        first_step = end.copy()
        if end.any():
            e = np.flatnonzero(end)
            ep[e] += 1
            for ci, ce in enumerate(ckpts):
                hit = e[ep[e] == ce]
                if hit.size:
                    ck_lv[hit, ci] = softmax(critic.logits[hit][:, :, :, kk])
                    ck_q[hit, ci] = critic.Q[hit]
            s_new, a_new = fresh_start(u)
            s = np.where(end, s_new, np.where(active, s2, s))
            if a_new is not None:
                a_first = np.where(end, a_new, a_first)
        else:
            s = np.where(active, s2, s)
        t_ep[end] = 0
    out = dict(Q=critic.Q.copy(), levels=softmax(critic.logits[:, :, :, kk]), ckpt_levels=ck_lv, ckpt_Q=ck_q,
               steps=critic.steps.copy(), wall_s=time.time() - t0)
    if actions:
        out["U"] = critic.U.copy()
    return out


# --------------------------------------------------------------------------------------------------------------------
# Discovery and commitment (measurement 2)
# --------------------------------------------------------------------------------------------------------------------

def discovery_commitment(ep_reached, eval_goal, *, eval_every: int = EVAL_EVERY, eval_episodes: int = EVAL_EPISODES,
                         share: float = COMMIT_SHARE) -> dict:
    """Discovery and commitment times with censoring flags (project.md §5.3, measurement 2).

    ``ep_reached`` [R, E] bool: training episode i (0-based) reached the goal state. ``eval_goal`` [R, V]: goal counts
    of the evaluations after training episodes eval_every, 2 eval_every, ...

    - discovery time D: the 1-based index of the first training episode that reaches the goal; if none, D = E and
      ``disc_event`` is False (censored at E).
    - commitment time C: from D to the first evaluation at or after episode D whose goal count is >= share *
      eval_episodes (18 of 20), C = e - D. If none, C = E - D, censored. If the goal was never discovered, C = 0,
      censored (the run leaves the risk set at once; it is kept, not dropped).
    - time to commitment from the start: D + C, with the commitment flag; censored at E.
    """
    ep_reached = np.asarray(ep_reached, bool)
    eval_goal = np.asarray(eval_goal)
    R, E = ep_reached.shape
    V = eval_goal.shape[1]
    found = ep_reached.any(axis=1)
    D = np.where(found, np.argmax(ep_reached, axis=1) + 1, E)
    ok = eval_goal >= int(np.ceil(share * eval_episodes - 1e-9))              # [R, V]
    e_at = (np.arange(V) + 1) * eval_every                                    # episode count at each evaluation
    elig = ok & (e_at[None, :] >= D[:, None]) & found[:, None]
    committed = elig.any(axis=1)
    e_first = np.where(committed, e_at[np.argmax(elig, axis=1)], E)
    C = np.where(found, e_first - D, 0)
    return dict(disc_time=D.astype(np.int32), disc_event=found, commit_time=C.astype(np.int32),
                commit_event=committed, t2c_time=np.where(committed, e_first, E).astype(np.int32),
                t2c_event=committed)
