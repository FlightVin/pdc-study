"""Saved states for the diagnostic: greedy episodes of the network (project.md §6.7 item 1, H1 C3).

Per game, `collect_states` plays `n_episodes` episodes at once with the acting head, epsilon = 0.001 (the evaluation
epsilon, mta-spec §3), sticky actions 0.25 and the 27,000-step limit (mta-spec §1). Before each agent step it may keep
the current state as a candidate: the ALE state (`cloneState`, serialised), the 4-frame stack, the life count, the step
count and the agent's previous action. To bound memory, each episode keeps candidates at a stride that doubles
whenever it holds more than 4n of them. At the end all episodes are thinned to the largest stride, and n states are
taken at evenly spaced positions of the concatenated candidate list, so they spread evenly over all visited steps.
# SPEC-QUESTION: the spec does not fix how many greedy episodes supply the states; chosen: 4 (`--episodes`).
"""
from __future__ import annotations

import numpy as np

from .ale_env import MAX_EPISODE_STEPS, N_ACTIONS, STICKY, AtariEnv, task_id


def _seed(*parts) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0] & 0x7FFFFFFF)


def collect_states(game: str, policy, n_states: int = 100, n_episodes: int = 4, eps: float = 0.001,
                   seed: int = 0, sticky: float = STICKY, max_episode_steps: int = MAX_EPISODE_STEPS) -> dict:
    """Play greedy episodes and return n_states saved states (module docstring).

    `policy` follows `policy.py` (set_task / dispatch / fetch). Returns a dict of arrays:
    state (list of bytes), obs (n, 84, 84, 4) uint8, lives, step, episode, prev_action (n,) int;
    episode_return (raw score), episode_length (n_episodes,); stride (int).
    """
    t_id = task_id(game)
    policy.set_task(t_id)
    envs = [AtariEnv(game, seed=_seed(seed, t_id, 1000 + e), sticky=sticky, max_episode_steps=max_episode_steps)
            for e in range(n_episodes)]
    rng = np.random.default_rng([seed, t_id, 7])
    for env in envs:
        env.reset()
    alive = np.ones(n_episodes, bool)
    cands = [[] for _ in range(n_episodes)]
    stride = [1] * n_episodes
    ep_ret = np.zeros(n_episodes)
    ep_len = np.zeros(n_episodes, np.int64)
    obs = np.zeros((n_episodes, 84, 84, 4), np.uint8)
    while alive.any():
        for e in np.flatnonzero(alive):
            env = envs[e]
            obs[e] = env.stack
            if env.steps % stride[e] == 0:
                cands[e].append((env.steps, env.clone(), env.stack.copy(), env.lives, env.prev_action))
                if len(cands[e]) > 4 * n_states:
                    stride[e] *= 2
                    cands[e] = [c for c in cands[e] if c[0] % stride[e] == 0]
        actions, _ = policy.fetch(policy.dispatch(obs))
        for e in np.flatnonzero(alive):
            a = int(actions[e])
            if rng.random() < eps:
                a = int(rng.integers(N_ACTIONS))
            res = envs[e].step(a)
            ep_ret[e] += res.reward
            if res.game_over or res.truncated:
                alive[e] = False
                ep_len[e] = envs[e].steps
    s_max = max(stride)
    pool = [(e,) + c for e in range(n_episodes) for c in cands[e] if c[0] % s_max == 0]
    C = len(pool)
    n = min(n_states, C)
    pick = [pool[int((j + 0.5) * C / n)] for j in range(n)]
    return dict(
        state=[p[2] for p in pick],
        obs=np.stack([p[3] for p in pick]).astype(np.uint8),
        lives=np.array([p[4] for p in pick], np.int64),
        step=np.array([p[1] for p in pick], np.int64),
        episode=np.array([p[0] for p in pick], np.int64),
        prev_action=np.array([p[5] for p in pick], np.int64),
        episode_return=ep_ret,
        episode_length=ep_len,
        stride=int(s_max),
    )


def save_states(path: str, st: dict) -> None:
    """Write the states to an .npz file (ALE states as a zero-padded uint8 matrix plus their lengths)."""
    lens = np.array([len(b) for b in st["state"]], np.int64)
    mat = np.zeros((len(lens), int(lens.max())), np.uint8)
    for i, b in enumerate(st["state"]):
        mat[i, : lens[i]] = np.frombuffer(b, np.uint8)
    arrays = {k: v for k, v in st.items() if k != "state"}
    np.savez_compressed(path, state_bytes=mat, state_len=lens, **arrays)


def load_states(path: str) -> dict:
    """Inverse of `save_states`."""
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["state"] = [d["state_bytes"][i, : d["state_len"][i]].tobytes() for i in range(len(d["state_len"]))]
    del d["state_bytes"], d["state_len"]
    d["stride"] = int(d["stride"])
    return d
