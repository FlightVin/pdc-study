"""Part B tasks: B (the deceptive line) and B2 (choice or luck).

Spec: project.md §5.3 ("Tasks"), §11 row R9; 1-D sketch §8.3; brief p1d-explore ("Tasks").

A task is a small tabular MDP with two action slots and at most two outcomes per (state, action). Every array is
indexed ``[state, action, outcome]``. Valid actions form a prefix of the action slots (action 0 is always valid), so
"a uniform valid action" is ``floor(u * n_valid)``. Invalid action slots copy the dynamics of action 0; they are never
chosen, because a policy puts zero probability on them.

Task B (deceptive line, N states): actions 0 = left, 1 = right, each moves one state. States 0 and N - 1 are terminal;
entering 0 pays 0.1, entering N - 1 pays 1, every other transition pays 0. Start at state 2. gamma = 0.99. Step limit
4N; reaching it is a truncation, so the critic keeps the bootstrap (R9).

Task B2 (choice or luck, path length m = 3): state 0 is the fork; action 0 enters the safe path, action 1 the coin
path. After the fork every move is forced (one valid action). The m-th transition from the fork (the last one of
each path) ends the episode: the safe path pays 1; the coin path pays ``hi`` or 0 with probability 1/2 each
(B2a: hi = 2; B2b: hi = 1.8). All earlier transitions pay 0. The coin is therefore the m-th reward from the fork, and
the level-k law at the fork contains it only for k >= m.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GAMMA = 0.99


@dataclass(frozen=True, eq=False)
class Task:
    """A tabular task with ``S`` states, 2 action slots and ``O`` outcomes per (state, action)."""

    name: str
    gamma: float
    start: int
    step_limit: int
    v_min: float             # support of the categorical levels (project.md §5.3: [0, 1] for B, [0, 2] for B2)
    v_max: float
    valid: np.ndarray        # [S, A] bool, a prefix of the action slots
    next_state: np.ndarray   # [S, A, O] int64
    reward: np.ndarray       # [S, A, O] float64
    terminal: np.ndarray     # [S, A, O] bool: the transition enters a terminal state (episode ends, no bootstrap)
    prob: np.ndarray         # [S, A, O] float64; sums to 1 over O
    terminal_state: np.ndarray  # [S] bool
    goal_state: int = -1     # B: N - 1 (discovery / commitment target); B2: -1
    coin_action: int = -1    # B2: the fork action that enters the coin path; B: -1
    info: dict = field(default_factory=dict)

    @property
    def n_states(self) -> int:
        return self.valid.shape[0]

    @property
    def n_actions(self) -> int:
        return self.valid.shape[1]

    @property
    def n_outcomes(self) -> int:
        return self.prob.shape[2]

    @property
    def n_valid(self) -> np.ndarray:
        """Number of valid actions per state, [S]."""
        return self.valid.sum(axis=1)

    @property
    def nonterminal_states(self) -> np.ndarray:
        return np.flatnonzero(~self.terminal_state)

    def outcome(self, s, a, u):
        """Vectorised outcome index o of (s, a), drawn with uniforms ``u`` in [0, 1) (inverse CDF over O)."""
        s = np.asarray(s)
        a = np.asarray(a)
        if self.n_outcomes == 1:
            return np.zeros(s.shape, dtype=np.int64)
        cum = np.cumsum(self.prob[s, a], axis=-1)                  # [..., O]
        return (np.asarray(u)[..., None] >= cum[..., :-1]).sum(axis=-1).astype(np.int64)

    def step(self, s, a, u):
        """Vectorised transition: states ``s``, actions ``a`` and uniforms ``u`` in [0, 1) pick the outcome.

        Returns ``(s2, r, term)``: next states (int64), rewards (float64), and whether the transition enters a
        terminal state. Truncation by the step limit is the caller's job.
        """
        s2, r, term, _ = self.step_o(s, a, u)
        return s2, r, term

    def step_o(self, s, a, u):
        """As :meth:`step`, and also the outcome index o (the agent's record of what it observed)."""
        s = np.asarray(s)
        a = np.asarray(a)
        o = self.outcome(s, a, u)
        return self.next_state[s, a, o], self.reward[s, a, o], self.terminal[s, a, o], o


def _check(task: Task) -> Task:
    """Consistency checks shared by both constructors."""
    S, A, O = task.prob.shape
    assert task.valid.shape == (S, A) and task.valid[:, 0].all(), "action 0 must be valid everywhere"
    # valid actions form a prefix
    assert np.all(task.valid[:, 1:] <= task.valid[:, :-1]), "valid actions must be a prefix"
    assert np.allclose(task.prob.sum(axis=-1), 1.0)
    assert np.all(task.prob >= 0)
    assert np.all((task.reward >= task.v_min) & (task.reward <= task.v_max))
    return task


def task_B(N: int, gamma: float = GAMMA, r_near: float = 0.1, r_far: float = 1.0, start: int = 2) -> Task:
    """Task B, the deceptive line (project.md §5.3; sketch §8.3)."""
    if N < 4:
        raise ValueError("task B needs N >= 4 (start state 2 must be non-terminal)")
    S, A, O = N, 2, 1
    valid = np.ones((S, A), dtype=bool)
    nxt = np.zeros((S, A, O), dtype=np.int64)
    rew = np.zeros((S, A, O), dtype=np.float64)
    term = np.zeros((S, A, O), dtype=bool)
    prob = np.ones((S, A, O), dtype=np.float64)
    terminal_state = np.zeros(S, dtype=bool)
    terminal_state[[0, N - 1]] = True
    for s in range(S):
        if terminal_state[s]:
            # never acted in; a self-loop that ends at once keeps the arrays finite
            valid[s, 1] = False
            nxt[s, :, 0] = s
            term[s, :, 0] = True
            continue
        for a, d in ((0, -1), (1, +1)):
            s2 = s + d
            nxt[s, a, 0] = s2
            if s2 == 0:
                rew[s, a, 0] = r_near
                term[s, a, 0] = True
            elif s2 == N - 1:
                rew[s, a, 0] = r_far
                term[s, a, 0] = True
    return _check(Task(name=f"B{N}", gamma=gamma, start=start, step_limit=4 * N, v_min=0.0, v_max=1.0,
                       valid=valid, next_state=nxt, reward=rew, terminal=term, prob=prob,
                       terminal_state=terminal_state, goal_state=N - 1, coin_action=-1,
                       info=dict(kind="B", N=N, r_near=r_near, r_far=r_far)))


def task_B2(variant: str, m: int = 3, gamma: float = GAMMA) -> Task:
    """Task B2, choice or luck (project.md §5.3; sketch §8.3; R9). ``variant`` is "a" (coin 2 or 0) or "b" (1.8 or 0).

    States: 0 = fork; 1 .. m-1 = safe path; m .. 2m-2 = coin path; 2m-1 = the terminal end state.
    """
    # SPEC-QUESTION: "each leads into a forced path of m = 3 steps" could mean 3 forced moves after the fork (the coin
    # would then be the 4th reward). The brief also says "the coin is the m-th reward" and "the level at the fork sees
    # the coin only for k >= m"; those two statements fix the path at m transitions counted from the fork (the fork
    # move plus m - 1 forced moves). This reading is used.
    hi = {"a": 2.0, "b": 1.8}[variant]
    if m < 1:
        raise ValueError("m >= 1")
    S, A, O = 2 * m, 2, 2
    end = 2 * m - 1
    valid = np.zeros((S, A), dtype=bool)
    valid[:, 0] = True
    valid[0, 1] = True
    nxt = np.full((S, A, O), end, dtype=np.int64)
    rew = np.zeros((S, A, O), dtype=np.float64)
    term = np.zeros((S, A, O), dtype=bool)
    prob = np.zeros((S, A, O), dtype=np.float64)
    prob[..., 0] = 1.0
    terminal_state = np.zeros(S, dtype=bool)
    terminal_state[end] = True

    safe = [0] + list(range(1, m))          # states visited on the safe path, fork first
    coin = [0] + list(range(m, 2 * m - 1))  # states visited on the coin path, fork first

    def chain(states, first_action, last_rewards, last_probs):
        for i, s in enumerate(states):
            a = first_action if i == 0 else 0
            last = i == len(states) - 1
            if not last:
                nxt[s, a, :] = states[i + 1]
                continue
            nxt[s, a, :] = end
            term[s, a, :] = True
            rew[s, a, : len(last_rewards)] = last_rewards
            prob[s, a, :] = 0.0
            prob[s, a, : len(last_probs)] = last_probs

    chain(safe, 0, [1.0], [1.0])
    chain(coin, 1, [hi, 0.0], [0.5, 0.5])
    # invalid slots copy action 0; the terminal state loops on itself and ends at once
    for s in range(S):
        if not valid[s, 1]:
            nxt[s, 1], rew[s, 1], term[s, 1], prob[s, 1] = nxt[s, 0], rew[s, 0], term[s, 0], prob[s, 0]
    nxt[end] = end
    rew[end] = 0.0
    term[end] = True
    prob[end] = 0.0
    prob[end, :, 0] = 1.0
    return _check(Task(name=f"B2{variant}", gamma=gamma, start=0, step_limit=4 * m, v_min=0.0, v_max=2.0,
                       valid=valid, next_state=nxt, reward=rew, terminal=term, prob=prob,
                       terminal_state=terminal_state, goal_state=-1, coin_action=1,
                       info=dict(kind="B2", variant=variant, m=m, hi=hi, safe_states=safe, coin_states=coin)))


# --------------------------------------------------------------------------------------------------------------------
# Policies and exact values
# --------------------------------------------------------------------------------------------------------------------

def softmax_policy(q, temp, valid):
    """pi = softmax(Q / T) over the valid actions (project.md §5.3). Vectorised over leading dims.

    ``q`` [..., A]; ``temp`` broadcastable to ``q[..., 0]``; ``valid`` [..., A] bool. Invalid actions get 0.
    """
    q = np.asarray(q, dtype=np.float64)
    z = q / np.asarray(temp, dtype=np.float64)[..., None]
    z = np.where(valid, z, -np.inf)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def sample_actions(pi, u):
    """Draw actions from ``pi`` [R, A] with uniforms ``u`` [R, M]; returns [R, M] int64 (inverse CDF)."""
    cum = np.cumsum(pi, axis=-1)[:, None, :-1]            # [R, 1, A-1]
    return (u[..., None] >= cum).sum(axis=-1).astype(np.int64)


def fixed_right_policy(task: Task, p: float) -> np.ndarray:
    """Task B's fixed policy "right with probability p" at every non-terminal state (measurement 1), [S, A]."""
    pi = np.zeros((task.n_states, task.n_actions))
    pi[:, 0] = 1.0
    nt = task.nonterminal_states
    pi[nt, 0] = 1.0 - p
    pi[nt, 1] = p
    return pi


def exact_q(task: Task, pi: np.ndarray) -> np.ndarray:
    """Exact Q^pi [S, A] of a fixed policy ``pi`` [S, A] by a float64 linear solve (no truncation; values are 0 at
    terminal states). Q(s, a) = sum_o p_o (r_o + gamma (1 - term_o) V(s'_o)), V(s) = sum_a pi(s, a) Q(s, a).
    """
    S = task.n_states
    cont = task.prob * (~task.terminal)                         # [S, A, O]
    r_sa = (task.prob * task.reward).sum(axis=-1)               # [S, A]
    P_sa = np.zeros((S, task.n_actions, S))
    for o in range(task.n_outcomes):
        np.add.at(P_sa, (np.arange(S)[:, None], np.arange(task.n_actions)[None, :], task.next_state[:, :, o]),
                  cont[:, :, o])
    P_pi = np.einsum("sa,sat->st", pi, P_sa)
    r_pi = (pi * r_sa).sum(axis=1)
    M = np.eye(S) - task.gamma * P_pi
    ts = task.terminal_state
    M[ts] = 0.0
    M[ts, ts] = 1.0
    r_pi = np.where(ts, 0.0, r_pi)
    V = np.linalg.solve(M, r_pi)
    return r_sa + task.gamma * np.einsum("sat,t->sa", P_sa, V)
