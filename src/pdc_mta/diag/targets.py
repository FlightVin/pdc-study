"""Return and level-k ground-truth bookkeeping for one rollout (project.md §6.7 items 3 and 5; mta-spec §1, §3).

One rollout starts at a saved state s_0. At agent step t = 0, 1, ... the network sees s_t and gives the greedy
action a_t and v_t = the base head's mean at (s_t, a_t) (normalised units); the environment returns the raw reward
r_t and d_t = 1 if a life was lost or the game ended during the step. The rollout ends after the first step with
d_t = 1 (mta-spec §1: d = 1 cuts the return) or after `horizon` steps (truncation, no bootstrap). T = steps taken.

With c = 8 / max(G_bar, 1e-3) (mta-spec §3, the run's final G_bar for the game) and gamma = 0.99:
- full-return GT sample:  G = c * sum_{t<T} gamma^t r_t;
- level-k GT sample (k = 1..L): if d_t = 0 for all t < k, then g_k = c * sum_{t<k} gamma^t r_t + gamma^k v_k;
  otherwise (the segment ended at step j < k with d_j = 1) g_k = c * sum_{t<=j} gamma^t r_t.
The horizon is larger than L, so v_k exists whenever the first branch applies.

`reference_targets` computes both from whole sequences (plain code, for tests). `Accumulator` computes them online,
step by step, the way the rollout workers do; the tests check that the two agree.
"""
from __future__ import annotations

import numpy as np

GAMMA = 0.99
END_HORIZON, END_LIFE, END_GAME = 0, 1, 2   # why a rollout ended


def reward_scale(gbar: float) -> float:
    """c = 8 / max(G_bar, 1) (mta-spec §3; Gbar floor 1.0, DECISIONS 2026-11-20 01:43 and audit 2 row 58)."""
    return 8.0 / max(float(gbar), 1.0)


def reference_targets(rewards, dones, values, gbar: float, horizon: int, n_levels: int, gamma: float = GAMMA):
    """Plain reference. rewards, dones: per step for the whole episode continuation (at least until the rollout
    ends); values[t] = v_t at s_t (values[0] unused). Returns (G, levels (n_levels,), T)."""
    rewards = np.asarray(rewards, np.float64)
    dones = np.asarray(dones, bool)
    values = np.asarray(values, np.float64)
    assert horizon > n_levels
    c = reward_scale(gbar)
    T = 0
    G = 0.0
    for t in range(horizon):
        G += gamma ** t * c * rewards[t]
        T = t + 1
        if dones[t]:
            break
    levels = np.zeros(n_levels)
    for k in range(1, n_levels + 1):
        s = 0.0
        cut = False
        for t in range(k):
            s += gamma ** t * c * rewards[t]
            if dones[t]:
                cut = True
                break
        levels[k - 1] = s if cut else s + gamma ** k * values[k]
    return G, levels, T


class Accumulator:
    """Online bookkeeping of one rollout (same definitions as `reference_targets`).

    Call `value(v)` with v_t before each `step(r, d)` of step t; `step` returns True when the rollout has ended.
    """

    __slots__ = ("c", "gamma", "horizon", "L", "t", "disc", "ret", "levels", "ended", "end_code")

    def __init__(self, gbar: float, horizon: int, n_levels: int, gamma: float = GAMMA):
        assert horizon > n_levels
        self.c = reward_scale(gbar)
        self.gamma = gamma
        self.horizon = horizon
        self.L = n_levels
        self.t = 0
        self.disc = 1.0                 # gamma^t
        self.ret = 0.0                  # c * sum_{i<t} gamma^i r_i
        self.levels = np.full(n_levels, np.nan)
        self.ended = False
        self.end_code = -1

    def value(self, v: float) -> None:
        """v_t at the current state s_t; closes level k = t (bootstrapped) when 1 <= t <= L."""
        t = self.t
        if 1 <= t <= self.L and np.isnan(self.levels[t - 1]):
            self.levels[t - 1] = self.ret + self.disc * float(v)

    def step(self, reward: float, life_loss: bool, game_over: bool) -> bool:
        """Record step t; returns True if the rollout ended (d = 1 or horizon)."""
        assert not self.ended
        self.ret += self.disc * self.c * float(reward)
        self.disc *= self.gamma
        self.t += 1
        d = bool(life_loss or game_over)
        if d:
            # every level k > t - 1 whose window contains this step is cut here: g_k = ret (rewards only)
            for k in range(self.t, self.L + 1):
                self.levels[k - 1] = self.ret
            self.ended = True
            self.end_code = END_GAME if game_over else END_LIFE
        elif self.t >= self.horizon:
            self.ended = True
            self.end_code = END_HORIZON
        return self.ended
