"""States and rollouts through the worker pool (brief pmt-diag; project.md §6.7 items 1, 3, 5).

The policy is a NumPy function of the observation (no JAX), so the tests check the pipeline, not a network.
"""
import json

import numpy as np
import pytest

from pdc_mta.diag.ale_env import AtariEnv, task_id
from pdc_mta.diag.policy import FnPolicy
from pdc_mta.diag.readers import HeadDesc, HeadReader
from pdc_mta.diag.rollouts import EmulatorPool, RolloutConfig, run_rollouts
from pdc_mta.diag.states import collect_states, load_states, save_states
from pdc_mta.diag.targets import reference_targets

READER = HeadReader([HeadDesc("q", "scalar", 1)], acting="q")
GAME = "Breakout"


def _q(obs, task):
    """Deterministic action values from the newest frame: different frames give different values/actions."""
    f = obs[..., -1].astype(np.int64)
    h = (f[:, ::7, ::5].sum(axis=(1, 2)) * 2654435761) % 1000003
    a = np.arange(18)
    return {"q": (((h[:, None] * (a + 1)) % 997) / 997.0 - 0.5 + 0.01 * (a == 1)).astype(np.float64)}


POLICY = FnPolicy(_q, READER)


@pytest.fixture(scope="module")
def states():
    st = collect_states(GAME, POLICY, n_states=3, n_episodes=2, eps=0.001, seed=0, max_episode_steps=400)
    return st


def test_states_are_spread_and_reloadable(states, tmp_path):
    assert len(states["state"]) == 3
    assert states["obs"].shape == (3, 84, 84, 4)
    assert np.all(states["step"] < 400)
    p = tmp_path / "s.npz"
    save_states(str(p), states)
    back = load_states(str(p))
    assert back["state"] == states["state"]
    for k in ("obs", "lives", "step", "episode", "prev_action"):
        np.testing.assert_array_equal(back[k], states[k])
    # the saved stack is what the wrapper shows after a restore
    env = AtariEnv(GAME, seed=99, sticky=0.25)
    env.restore(states["state"][1], states["obs"][1], states["lives"][1], states["prev_action"][1])
    assert (env.stack == states["obs"][1]).all() and env.ale.lives() == states["lives"][1]


def _sequential(state_i, st, cfg, gbar):
    """Plain single-process rollout with sticky actions off: reference for the pool."""
    env = AtariEnv(GAME, seed=5, sticky=0.0, max_episode_steps=None)
    env.restore(st["state"][state_i], st["obs"][state_i], st["lives"][state_i], st["prev_action"][state_i])
    rewards, dones, values = [], [], []
    a0 = None
    for t in range(cfg.horizon + 1):
        a, v = POLICY.dispatch(env.stack[None].copy())
        values.append(float(v[0]))
        if t == cfg.horizon:
            break
        if a0 is None:
            a0 = int(a[0])
        res = env.step(int(a[0]))
        rewards.append(res.reward)
        dones.append(res.life_loss or res.game_over)
        if dones[-1]:
            break
    rewards += [0.0] * (cfg.horizon + 1)
    dones += [False] * (cfg.horizon + 1)
    G, lv, T = reference_targets(rewards, dones, values + [0.0] * cfg.horizon, gbar, cfg.horizon, cfg.n_levels)
    return a0, G, lv, T


def test_pool_matches_sequential_reference_with_sticky_off(states):
    cfg = RolloutConfig(K=5, horizon=40, n_levels=3, sticky=0.0, seed=0)
    with EmulatorPool(2, 2) as pool:
        out = run_rollouts(pool, GAME, states, POLICY, 4.0, cfg)
    for i in range(3):
        a0, G, lv, T = _sequential(i, states, cfg, 4.0)
        np.testing.assert_array_equal(out["a0"][i], a0)
        np.testing.assert_allclose(out["returns"][i], G, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out["levels"][i], np.broadcast_to(lv, (cfg.K, cfg.n_levels)), atol=1e-12)
        np.testing.assert_array_equal(out["length"][i], T)
    assert out["agent_steps"] == int(out["length"].sum())


def test_sticky_rollouts_differ_and_are_deterministic(states):
    cfg = RolloutConfig(K=8, horizon=60, n_levels=3, sticky=0.25, seed=3)
    with EmulatorPool(2, 3) as pool:
        r1 = run_rollouts(pool, GAME, states, POLICY, 4.0, cfg)
    with EmulatorPool(3, 2) as pool:              # a different layout of the same seeds: still deterministic per slot
        r1b = run_rollouts(pool, GAME, states, POLICY, 4.0, cfg)
    with EmulatorPool(2, 3) as pool:
        r2 = run_rollouts(pool, GAME, states, POLICY, 4.0, cfg)
    for k in ("returns", "levels", "length", "end", "a0"):
        np.testing.assert_array_equal(r1[k], r2[k])
    # the first action is the greedy one at the saved stack, in every rollout
    greedy = POLICY.dispatch(states["obs"])[0]
    np.testing.assert_array_equal(r1["a0"], np.broadcast_to(greedy[:, None], r1["a0"].shape))
    # rollouts from one state differ (sticky streams are independent): the values v_k in the level-k GT differ
    n_distinct = [len({tuple(np.round(r1["levels"][i, k], 12)) for k in range(cfg.K)}) for i in range(3)]
    print(json.dumps({"distinct_level_vectors_per_state": n_distinct, "K": cfg.K,
                      "layout_changed_results": bool(not np.array_equal(r1["levels"], r1b["levels"]))}))
    assert max(n_distinct) > 1


def test_single_head_anchor_has_no_level_targets(states):
    cfg = RolloutConfig(K=3, horizon=20, n_levels=0, sticky=0.25, seed=1)
    with EmulatorPool(2, 2) as pool:
        out = run_rollouts(pool, GAME, states, POLICY, 4.0, cfg)
    assert out["levels"].shape == (3, 3, 0)
    assert out["returns"].shape == (3, 3) and np.all(out["length"] >= 1) and np.all(out["length"] <= 20)
