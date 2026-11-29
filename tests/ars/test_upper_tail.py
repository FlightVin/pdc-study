"""Upper-tail behavior amendment: validation gates §12 (2-12) plus the coverage proxy and the launcher flag.

Labelled validation tests (not production results). Gate 1 (160 cells) is tests/ars/test_core.py::test_scope_matrix.
The independent reference for U_rho is a float64 greedy loop written separately from targets.upper_tail_mean.
Bitwise tests need deterministic GPU kernels (ARS_DETERMINISTIC=1).
"""
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from atari_rescale import checkpoint as C  # noqa: E402
from atari_rescale import targets as T  # noqa: E402
from atari_rescale.config import Config  # noqa: E402
from atari_rescale.learner import Learner  # noqa: E402
from atari_rescale import stats as ST  # noqa: E402
from atari_rescale.stats import CoverageProxy, coverage_hash, coverage_key  # noqa: E402

OV = dict(replay_capacity=6_000, min_replay_history=800, target_update_period=400, epsilon_decay_period=1_000,
          ckpt_every_env_steps=10 ** 9, probe_every_env_steps=1_000, diag_every_updates=50,
          diag_heavy_every_updates=200)
ATOMS = np.linspace(-10.0, 10.0, 51)
CENTERS = -10.0 + (np.arange(51) + 0.5) * 20.0 / 51.0
L = 8
LEVELS = tuple(f"level{k}" for k in range(1, L + 1))
DET = pytest.mark.skipif(jax.default_backend() == "gpu" and "--xla_gpu_deterministic_ops=true" not in
                         os.environ.get("XLA_FLAGS", ""), reason="bitwise GPU comparison needs deterministic kernels")
NEW_COUNTERS = ("random_actions", "greedy_actions", "greedy_changed_by_bonus", "counters_started_env_step")


# ---------------------------------------------------------------- helpers
def ref_upper_tail(p, z, rho):
    """Independent float64 reference: walk atoms from the highest return down, taking probability mass until rho
    is used up (a fractional part of the boundary atom). Returns (U, mu, taken mass)."""
    p, z = np.asarray(p, np.float64), np.asarray(z, np.float64)
    order = np.argsort(-z, kind="stable")
    remaining, acc = float(rho), 0.0
    for j in order:
        take = min(p[j], max(remaining, 0.0))
        acc += take * z[j]
        remaining -= take
    return acc / rho, float(np.dot(p, z)), rho - remaining


def make(method="c51", behavior="upper_tail", a=4, arch="plain", key=0, **kw):
    cfg = Config(game="Breakout", method=method, seed=1, arch=arch, behavior=behavior, **kw)
    lr = Learner(cfg, a)
    return cfg, lr, lr.init(jax.random.PRNGKey(key))


def table(masses, n=51):
    """Logit row whose softmax puts the given masses {atom index: weight} (normalized) and exactly 0 elsewhere."""
    row = np.full(n, -1e4, np.float32)
    w = np.array(list(masses.values()), np.float64)
    for i, wi in zip(masses, w / w.max()):
        row[i] = np.float32(np.log(wi))
    return row


def const_params(lr, params, heads):
    """Copy of params with every head kernel zero and head biases = the given logit tables {head: [A, N]}, so the
    logits are state-independent. Heads not given are uniform (zero bias)."""
    out = dict(params)
    names = ("out",) + (LEVELS if lr.cfg.method == "pdc" else ())
    for k in names:
        kern = np.zeros_like(np.asarray(params[k]["kernel"]))
        bias = np.zeros_like(np.asarray(params[k]["bias"])) if k not in heads else \
            np.asarray(heads[k], np.float32).reshape(-1)
        out[k] = {"kernel": jnp.asarray(kern), "bias": jnp.asarray(bias)}
    return out


def sharpen(params, seed=1, scale=30.0, method="pdc"):
    rng = np.random.default_rng(seed)
    out = dict(params)
    for k in ("out",) + (LEVELS if method == "pdc" else ()):
        kern = np.asarray(params[k]["kernel"])
        out[k] = {"kernel": jnp.asarray(scale * (kern + rng.normal(0, 0.02, kern.shape)), jnp.float32),
                  "bias": jnp.asarray(rng.normal(0, 0.5, kern.shape[1]), jnp.float32)}
    return out


def states(seed=0, b=16):
    return np.random.default_rng(seed).integers(0, 256, (b, 84, 84, 4), dtype=np.uint8)


def batch(seed=0, a=4, b=32):
    r = np.random.default_rng(seed)
    return (r.integers(0, 256, (b, 84, 84, 4), dtype=np.uint8), r.integers(0, a, b).astype(np.int32),
            r.normal(0, 3, b).astype(np.float32), r.integers(0, 256, (b, 84, 84, 4), dtype=np.uint8),
            r.random(b) < 0.25)


def cov_state(run):
    """Complete coverage-proxy state as comparable Python values."""
    d = run.coverage.state_dict()
    return (d["cumulative"].tolist(), d["window"].tolist(), d["started_env_step"], d["window_start_env_step"],
            d["carry_new"])


def leaves(t):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(t)]


def flat(tree):
    return np.concatenate([np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(tree)])


def records(path, drop=("time", "seconds", "chunk_seconds")):
    if not os.path.exists(path):
        return []
    return [{k: v for k, v in json.loads(l).items() if k not in drop} for l in open(path)]


class GreedyRng:
    """Stand-in act RNG whose epsilon draw always takes the greedy branch (constructed-case tests only)."""

    def random(self):
        return 0.5

    def integers(self, lo, hi):
        raise AssertionError("random branch must not be taken")


# A ranking split for C51: action 0 is a point mass at 1.2 (mu 1.2, U 1.2); action 1 is 0.5 @ -2.0 and 0.5 @ 3.2
# (mu 0.6, U 3.2); actions 2, 3 are point masses at -5.2. Mean argmax 0, upper-tail argmax 1.
SPLIT = np.stack([table({28: 1}), table({20: 1, 33: 1}), table({12: 1}), table({12: 1})])
# PDC: base means Q0 = centers 28 (1.176), 27 (0.784), 10, 10; level 4 as SPLIT (premium 0 and 2.6).
SPLIT_BASE = np.stack([table({28: 1}), table({27: 1}), table({10: 1}), table({10: 1})])


def split_params(lr, params):
    if lr.cfg.method == "c51":
        return const_params(lr, params, {"out": SPLIT})
    return const_params(lr, params, {"out": SPLIT_BASE, "level4": SPLIT})


# ---------------------------------------------------------------- gate 2
CASES = {
    "point_mass_interior": ({30: 1.0},),
    "point_mass_low_end": ({0: 1.0},),
    "point_mass_high_end": ({50: 1.0},),
    "symmetric": ({20: 0.25, 25: 0.5, 30: 0.25},),
    "asymmetric": ({5: 0.7, 40: 0.2, 45: 0.1},),
    "fractional_boundary_uniform": ({i: 1.0 for i in range(51)},),     # rho needs 25.5 atoms
    "fractional_boundary_two": ({10: 0.3, 20: 0.4, 30: 0.3},),          # atom 20 contributes 0.2 of its 0.4
    "endpoint_mass_top_heavy": ({50: 0.6, 0: 0.4},),                    # U = v_max
    "endpoint_mass_split": ({50: 0.3, 0: 0.7},),
}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("rho", [0.5, 0.25, 1.0])
def test_gate2_upper_tail_matches_independent_reference(name, rho):
    m = CASES[name][0]
    p = np.zeros(51)
    for i, w in m.items():
        p[i] = w
    p /= p.sum()
    u, mu, ws = (np.asarray(x) for x in T.upper_tail_mean(jnp.asarray(p, jnp.float32), jnp.asarray(ATOMS,
                                                                                               jnp.float32), rho))
    ru, rmu, rw = ref_upper_tail(p, ATOMS, rho)
    np.testing.assert_allclose([u, mu, ws], [ru, rmu, rw], atol=2e-5)
    assert abs(float(ws) - rho) <= 1e-5
    w = np.asarray(T.upper_tail_weights(jnp.asarray(p, jnp.float32), rho))
    assert (w >= 0).all() and (w <= p.astype(np.float32) + 1e-7).all()


def test_gate2_near_zero_and_random_distributions():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.full(51, 0.3), size=200)
    p[:50, :10] = 1e-30                                          # near-zero categories
    p[50:100, 40:] = 1e-8
    p[100:110] = 0.0
    p[100:110, 25] = 1.0 - 1e-7
    p[100:110, 50] = 1e-7                                        # tiny mass at the top atom
    p /= p.sum(-1, keepdims=True)
    for rho in (0.5, 0.1, 0.9):
        u, mu, ws = (np.asarray(x) for x in T.upper_tail_mean(jnp.asarray(p, jnp.float32),
                                                              jnp.asarray(ATOMS, jnp.float32), rho))
        ref = np.array([ref_upper_tail(pi, ATOMS, rho) for pi in p])
        np.testing.assert_allclose(u, ref[:, 0], atol=5e-5)
        np.testing.assert_allclose(mu, ref[:, 1], atol=2e-5)
        assert np.max(np.abs(ws - rho)) <= 1e-5
        assert (u >= mu - 1e-5).all()                            # the upper half never has a lower mean
    # batched leading axes [B, A, N] give the same values as a flat batch
    pb = jnp.asarray(p[:200].reshape(50, 4, 51), jnp.float32)
    ub = np.asarray(T.upper_tail_mean(pb, jnp.asarray(ATOMS, jnp.float32), 0.5)[0]).ravel()
    uf = np.asarray(T.upper_tail_mean(jnp.asarray(p[:200], jnp.float32), jnp.asarray(ATOMS, jnp.float32), 0.5)[0])
    np.testing.assert_allclose(ub, uf, atol=1e-6)


# ---------------------------------------------------------------- gate 3
def test_gate3_hand_check_direct_and_through_behavior_scores():
    p = jnp.asarray([0.25, 0.5, 0.25], jnp.float32)
    z = jnp.asarray([-2.0, 0.0, 4.0], jnp.float32)
    u, mu, ws = (float(x) for x in T.upper_tail_mean(p, z, 0.5))
    assert (mu, u, u - mu, ws) == (0.5, 2.0, 1.5, 0.5)
    hand = table({20: 0.25, 25: 0.5, 35: 0.25})                  # atoms -2, 0, 4 on the C51 support
    assert (ATOMS[20], ATOMS[25], ATOMS[35]) == (-2.0, 0.0, 4.0)
    tbl = np.stack([hand, table({12: 1}), table({12: 1}), table({12: 1})])
    s = states(0, 3)
    # C51: S = U = 2
    cfg, lr, st = make("c51")
    prm = const_params(lr, st["online"], {"out": tbl})
    parts = lr.ut_parts(lr.net.apply({"params": prm}, s), cfg.ut_beta, cfg.ut_rho, cfg.pdc_behavior_level)
    np.testing.assert_allclose(np.asarray(parts["mu"])[:, 0], 0.5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(parts["U"])[:, 0], 2.0, atol=1e-6)
    sc = np.asarray(lr.behavior_scores(prm, s))
    np.testing.assert_allclose(sc[:, 0], 2.0, atol=1e-6)
    np.testing.assert_allclose(sc[:, 0] - np.asarray(lr.q_values(prm, s))[:, 0], 1.5, atol=1e-6)
    # PDC: S = Q0 + 1.5 (level 4 = hand-check distribution, base = point mass at a bin center)
    cfg, lr, st = make("pdc")
    prm = const_params(lr, st["online"], {"out": SPLIT_BASE, "level4": tbl})
    q0 = np.asarray(lr.q_values(prm, s))
    np.testing.assert_allclose(q0[:, 0], CENTERS[28], atol=1e-5)
    sc = np.asarray(lr.behavior_scores(prm, s))
    np.testing.assert_allclose(sc[:, 0], q0[:, 0] + 1.5, atol=1e-5)
    parts = lr.ut_parts(lr.net.apply({"params": prm}, s), 1.0, 0.5, 4)
    np.testing.assert_allclose(np.asarray(parts["U"] - parts["mu"])[:, 0], 1.5, atol=1e-6)


# ---------------------------------------------------------------- gate 4
@pytest.mark.parametrize("method", ["c51", "pdc"])
def test_gate4_test_only_beta0_and_rho1_recover_mean_behavior(method):
    s = states(3, 64)
    _, ctl, st = make(method, behavior="mean")
    prm = sharpen(st["online"], method=method)
    q = np.asarray(ctl.q_values(prm, s))
    qs = np.sort(q, -1)
    clear = qs[:, -1] - qs[:, -2] > 1e-4                        # states without a float-level near-tie
    assert clear.mean() > 0.9
    # beta = 0 (TEST-ONLY): S = mu + 0 * (U - mu) = the mean computed inside the behavior program. It equals the
    # q_values program's mean up to float32 reassociation (XLA fuses the same reduction differently; measured max
    # 9.5e-7), and it is bitwise the behavior program's own mean, so the behavior and mean argmaxes always agree.
    _, b0, _ = make(method, ut_beta=0.0)
    s0 = np.asarray(b0.behavior_scores(prm, s))
    np.testing.assert_allclose(s0, q, rtol=0, atol=5e-6)
    sc, qm = (np.asarray(x) for x in b0.behavior_and_mean(prm, s))
    np.testing.assert_array_equal(sc, qm)
    np.testing.assert_array_equal(s0.argmax(-1)[clear], q.argmax(-1)[clear])
    a_s, a_m = (np.asarray(x) for x in b0.behavior_actions(prm, s))
    np.testing.assert_array_equal(a_s, a_m)
    # rho = 1 (TEST-ONLY): U = mu, so the centered bonus is zero (up to float32 rounding of the cumulative sum)
    _, r1, _ = make(method, ut_rho=1.0)
    s1 = np.asarray(r1.behavior_scores(prm, s))
    parts = r1.ut_parts(r1.net.apply({"params": prm}, s), 1.0, 1.0, 4)
    assert np.max(np.abs(np.asarray(parts["U"] - parts["mu"]))) <= 2e-5
    np.testing.assert_allclose(s1, q, atol=2e-5)
    np.testing.assert_array_equal(s1.argmax(-1)[clear], q.argmax(-1)[clear])


# ---------------------------------------------------------------- gate 5
@DET
@pytest.mark.parametrize("method,arch", [("c51", "plain"), ("pdc", "plain"), ("pdc", "layernorm"),
                                         ("c51", "layernorm")])
def test_gate5_behavior_toggle_leaves_targets_losses_grads_updates_bitwise(method, arch):
    _, lm, sm = make(method, behavior="mean", arch=arch, key=5)
    _, lu, su = make(method, behavior="upper_tail", arch=arch, key=5)
    for x, y in zip(leaves(sm), leaves(su)):
        np.testing.assert_array_equal(x, y)
    alpha = np.float32(8.0 / 37.0)
    for step, (diag, heavy) in enumerate([(False, False), (True, False), (True, True), (False, False)]):
        b = batch(step)
        tm = lm._targets(sm["target"], b[3], jnp.asarray(alpha * b[2]), jnp.asarray(b[4]))
        tu = lu._targets(su["target"], b[3], jnp.asarray(alpha * b[2]), jnp.asarray(b[4]))
        for x, y in zip(leaves(tm), leaves(tu)):
            np.testing.assert_array_equal(x, y)
        sm, mm = lm.train_step(sm, b, alpha, diag=diag, heavy=heavy)
        su, mu = lu.train_step(su, b, alpha, diag=diag, heavy=heavy)
        for x, y in zip(leaves(sm), leaves(su)):                 # online, target, Adam moments and count
            np.testing.assert_array_equal(x, y)
        assert set(mu) - set(mm) == {k for k in mu if k.startswith("ut/")}
        assert not any(k.startswith("ut/") for k in mm)
        assert bool(diag) == any(k.startswith("ut/") for k in mu)
        for k in mm:                                             # losses, gradient norms, update norms, ...
            np.testing.assert_array_equal(np.asarray(mm[k]), np.asarray(mu[k]), err_msg=f"step {step} {k}")
        if step == 1:
            sm, su = lm.sync_target(sm), lu.sync_target(su)


# ---------------------------------------------------------------- gate 6
@pytest.mark.parametrize("method", ["c51", "pdc"])
def test_gate6_ranking_split_training_uses_upper_tail_bootstrap_and_eval_use_mean(tmp_path, method, monkeypatch):
    pytest.importorskip("ale_py")
    from atari_rescale import evaluate as E
    from atari_rescale.fastpath import FusedRun
    from atari_rescale.train import Run
    cfg = Config(game="Breakout", method=method, seed=1, behavior="upper_tail", **OV)
    ctl_cfg = Config(game="Breakout", method=method, seed=1, **OV)
    lr = Learner(cfg, 4)
    prm = split_params(lr, lr.init(jax.random.PRNGKey(0))["online"])
    s = states(1, 8)
    np.testing.assert_array_equal(np.asarray(lr.q_values(prm, s)).argmax(-1), 0)          # mean ranking
    np.testing.assert_array_equal(np.asarray(lr.behavior_scores(prm, s)).argmax(-1), 1)   # upper-tail ranking
    # training behavior: reference and fused paths, upper-tail vs control
    got = {}
    for name, c in (("ut", cfg), ("ctl", ctl_cfg)):
        for impl, R in (("ref", Run), ("fused", FusedRun)):
            run = R(c, str(tmp_path / f"{name}-{impl}"))
            run.state = {"online": prm, "target": prm, "opt": run.learner.tx.init(prm)}
            run.act_rng = GreedyRng()
            run.c["training_steps"] = 10 ** 6                    # epsilon = 0.01
            run.stack[...] = s[0]
            if impl == "ref":
                a = run.select_action()
            else:
                run.train_and_act(select=True)                  # no update/sync: _device_q
                a = run.action
                rows, frames = run._writes(4)
                st, run.dframes, a2, chg, _ = run._dev(run.state, run.dframes, rows, frames, np.zeros(32, np.int32),
                                                       np.zeros(32, np.int32), np.zeros(32, np.float32),
                                                       np.zeros(32, np.bool_), np.float32(1.0), run.stack,
                                                       np.bool_(True), do_update=False, want_q=True, diag=False,
                                                       heavy=False)                         # fused update-step call
                assert int(a2) == a and bool(chg) == (name == "ut")
            got[name, impl] = (a, dict(run.c))
    for impl in ("ref", "fused"):
        assert got["ut", impl][0] == 1 and got["ctl", impl][0] == 0
        assert got["ut", impl][1]["greedy_changed_by_bonus"] == 1 and got["ut", impl][1]["greedy_actions"] == 1
        assert got["ctl", impl][1]["greedy_changed_by_bonus"] is None
    # bootstrap selection: mean argmax of the target network (action 0), for the upper-tail configuration
    b = batch(2)
    labels, aux = lr._targets(prm, b[3], jnp.asarray(b[2]), jnp.asarray(b[4]))
    if method == "c51":
        np.testing.assert_allclose(np.asarray(aux["p_next"]), np.tile(np.asarray(jax.nn.softmax(SPLIT[0])),
                                                                          (32, 1)), atol=1e-7)
        np.testing.assert_allclose(np.asarray(aux["q_next_max"]), 1.2, atol=1e-6)
    else:
        np.testing.assert_array_equal(np.asarray(aux["a_star"]), 0)
    # main evaluation: mean argmax (action 0) on every greedy step
    seen = []

    class RecEnv(E.AtariEnv):
        def step(self, a):
            seen.append(a)
            return super().step(a)

    monkeypatch.setattr(E, "AtariEnv", RecEnv)
    ecfg = Config(game="Breakout", method=method, seed=1, behavior="upper_tail", epsilon_eval=0.0,
                  max_episode_steps=30, **OV)
    E.run_episodes(lr, prm, ecfg, 0.0, [11, 12])
    assert len(seen) == 60 and set(seen) == {0}


# ---------------------------------------------------------------- gate 7
def test_gate7_warmup_epsilon_and_act_rng_unchanged_across_behaviors(tmp_path):
    pytest.importorskip("ale_py")
    from atari_rescale.train import Run
    out = {}
    for beh in ("mean", "upper_tail"):
        cfg = Config(game="Breakout", method="c51", seed=1, behavior=beh, **OV)
        r = Run(cfg, str(tmp_path / beh))
        r.act_rng = np.random.default_rng(12345)                 # identical act-RNG streams for the comparison
        c = r.run(max_env_steps=1_600)
        out[beh] = (r, c)
    (rm, cm), (ru, cu) = out["mean"], out["upper_tail"]
    # one epsilon decision per select; the epsilon schedule only depends on training_steps
    for c in (cm, cu):
        assert c["random_actions"] + c["greedy_actions"] == c["training_steps"]
    assert cm["training_steps"] == cu["training_steps"]
    assert (cm["random_actions"], cm["greedy_actions"]) == (cu["random_actions"], cu["greedy_actions"])
    assert rm.act_rng.bit_generator.state == ru.act_rng.bit_generator.state
    # fully random warm-up (epsilon = 1 while training_steps <= min_replay_history): identical actions
    w = OV["min_replay_history"]
    np.testing.assert_array_equal(rm.replay.action[:w], ru.replay.action[:w])
    assert cm["greedy_actions"] > 0 and cm["greedy_changed_by_bonus"] is None
    assert isinstance(cu["greedy_changed_by_bonus"], int) and 0 <= cu["greedy_changed_by_bonus"] <= cu["greedy_actions"]


# ---------------------------------------------------------------- gate 8
@pytest.mark.parametrize("method,game", [("c51", "Breakout"), ("pdc", "Seaquest")])
def test_gate8_fused_matches_reference_upper_tail(tmp_path, method, game):
    pytest.importorskip("ale_py")
    from atari_rescale.fastpath import FusedRun
    from atari_rescale.train import Run
    cfg = Config(game=game, method=method, seed=1, behavior="upper_tail", **OV)
    a = Run(cfg, str(tmp_path / "ref"))
    b = FusedRun(cfg, str(tmp_path / "fused"))
    ca, cb = a.run(max_env_steps=2_500), b.run(max_env_steps=2_500)
    for k in ("env_steps", "training_steps", "updates", "target_copies", "episodes", "sampled_transitions",
              "first_update_training_step", "first_target_copy_training_step") + NEW_COUNTERS:
        assert ca[k] == cb[k], k
    assert ca["greedy_actions"] > 1_000
    n = a.replay.add_count
    for k in ("action", "reward", "terminal", "episode_end", "padding"):
        np.testing.assert_array_equal(getattr(a.replay, k)[:n], getattr(b.replay, k)[:n])
    b.flush_writes()
    np.testing.assert_array_equal(a.replay.frames[:n], np.asarray(b.dframes[:n]))
    np.testing.assert_allclose(flat(a.state["online"]), flat(b.state["online"]), rtol=0, atol=1e-5)
    np.testing.assert_allclose(flat(a.state["target"]), flat(b.state["target"]), rtol=0, atol=1e-5)
    assert cov_state(a) == cov_state(b) and a.first_rewards.first == b.first_rewards.first
    ra = records(os.path.join(a.mdir, "train_diag.jsonl"))
    rb = records(os.path.join(b.mdir, "train_diag.jsonl"))
    assert len(ra) == len(rb) > 0 and all("ut/frac_changed" in x for x in ra)
    for x, y in zip(ra, rb):
        for k in ("ut/U_q", "ut/premium_q", "ut/score_q", "ut/mass_err_max"):
            np.testing.assert_allclose(np.asarray(x[k], float), np.asarray(y[k], float), rtol=1e-3, atol=1e-5)
    assert records(os.path.join(a.mdir, "coverage.jsonl")) == records(os.path.join(b.mdir, "coverage.jsonl"))


@pytest.mark.parametrize("method", ["c51", "pdc"])
def test_gate8_ties_and_pdc_head_indexing_ref_vs_fused(tmp_path, method):
    pytest.importorskip("ale_py")
    from atari_rescale.fastpath import FusedRun
    from atari_rescale.train import Run
    cfg = Config(game="Breakout", method=method, seed=1, behavior="upper_tail", **OV)
    lr = Learner(cfg, 4)
    base = lr.init(jax.random.PRNGKey(0))["online"]
    same = table({20: 1, 33: 1})
    low = table({12: 1})
    cases = {
        "all_tied": (np.stack([same] * 4), 0),
        "tie_1_2": (np.stack([low, same, same, low]), 1),
    }
    rnd = sharpen(base, seed=4, method=method)
    for name, (tbl, expect) in list(cases.items()) + [("random", (None, None))]:
        if tbl is None:
            prm = rnd
        elif method == "c51":
            prm = const_params(lr, base, {"out": tbl})
        else:                                                    # tie in level 4 and in the base head
            prm = const_params(lr, base, {"out": np.stack([table({28: 1})] * 4), "level4": tbl})
        acts = []
        for impl, R in (("ref", Run), ("fused", FusedRun)):
            for j in range(4):
                run = R(cfg, str(tmp_path / f"{name}-{impl}-{j}"))
                run.state = {"online": prm, "target": prm, "opt": run.learner.tx.init(prm)}
                run.act_rng, run.c["training_steps"] = GreedyRng(), 10 ** 6
                run.stack[...] = states(10 + j, 1)[0]
                if impl == "ref":
                    a = run.select_action()
                else:
                    run.train_and_act(select=True)
                    a = run.action
                acts.append((impl, j, a, run.c["greedy_changed_by_bonus"]))
        ref = [(a, ch) for i, j, a, ch in acts if i == "ref"]
        fus = [(a, ch) for i, j, a, ch in acts if i == "fused"]
        assert ref == fus, (name, ref, fus)
        ref = [a for a, _ in ref]
        if expect is not None:
            assert set(ref) == {expect}, (name, ref)


# ---------------------------------------------------------------- gate 9
def test_gate9_pdc_behavior_uses_level4_and_all_levels_train():
    cfg, lr, st = make("pdc")
    assert cfg.pdc_behavior_level == 4
    prm = sharpen(st["online"])
    s = states(5, 16)
    s0 = np.asarray(lr.behavior_scores(prm, s))
    rng = np.random.default_rng(9)

    def bump(name):
        out = dict(prm)
        out[name] = {"kernel": prm[name]["kernel"],
                     "bias": prm[name]["bias"] + jnp.asarray(rng.normal(0, 2.0, prm[name]["bias"].shape), jnp.float32)}
        return out

    assert not np.allclose(np.asarray(lr.behavior_scores(bump("level4"), s)), s0)
    assert not np.allclose(np.asarray(lr.behavior_scores(bump("out"), s)), s0)       # base mean Q0
    for other in ("level3", "level5", "level1", "level8"):
        np.testing.assert_array_equal(np.asarray(lr.behavior_scores(bump(other), s)), s0)
    # direct recomputation with head index 4 on the C51 atoms and the base on HL-Gauss centers
    lg = np.asarray(lr.net.apply({"params": prm}, s), np.float64)
    sm = lambda x: np.exp(x - x.max(-1, keepdims=True)) / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)
    q0 = sm(lg[:, :, 0]) @ CENTERS
    p4 = sm(lg[:, :, 4])
    ref = np.array([[q0[i, a] + (lambda r: r[0] - r[1])(ref_upper_tail(p4[i, a], ATOMS, 0.5))
                     for a in range(4)] for i in range(16)])
    np.testing.assert_allclose(s0, ref, atol=5e-4)
    # all eight levels and the base still receive gradients and Adam updates
    _, m = lr.train_step(st, batch(1), np.float32(0.5), diag=True, heavy=False)
    for h in ("out",) + LEVELS:
        assert float(m[f"grad_l2/{h}"]) > 0 and float(m[f"update_l2/{h}"]) > 0, h
    assert "ut/level_minus_base_mean" in m and "pdc/level8/loss" in m
    assert int(m["ut/mass_violation_count"]) == 0 and np.isfinite(np.asarray(m["ut/bonus_advantage_q"])).all()


def test_ut_summary_bonus_gap_definitions_and_support_guard():
    """Audit UT-F F12 definitions on a constructed case, and the ascending-support guard (audit UT-M2)."""
    cfg, lr, st = make("c51")
    prm = split_params(lr, st["online"])                      # a_S = 1, a_m = 0 on every state
    s = states(2, 5)
    parts = lr.ut_parts(lr.net.apply({"params": prm}, s), 1.0, 0.5, 4)
    d = {k: np.asarray(v) for k, v in lr.ut_summary(parts, 0.5).items()}
    # q = (1.2, 0.6, -5.2, -5.2); bonus = U - mu = (0, 2.6, 0, 0); a_2 = action 1 (second-best mean)
    np.testing.assert_allclose(d["ut/sacrifice_q"], 0.6, atol=1e-5)               # 1.2 - 0.6
    np.testing.assert_allclose(d["ut/bonus_advantage_q"], 2.6, atol=1e-5)         # 2.6 - 0
    np.testing.assert_allclose(d["ut/bonus_over_top2_gap_q"], 0.0, atol=1e-5)     # a_S = a_2: (2.6 - 2.6) / 0.6
    assert float(d["ut/frac_changed"]) == 1.0 and int(d["ut/mass_violation_count"]) == 0
    # all actions tied: no positive top1 - top2 gap -> NaN, never 0
    tie = const_params(lr, st["online"], {"out": np.stack([table({20: 1, 33: 1})] * 4)})
    d2 = lr.ut_summary(lr.ut_parts(lr.net.apply({"params": tie}, s), 1.0, 0.5, 4), 0.5)
    assert np.isnan(np.asarray(d2["ut/bonus_over_top2_gap_q"])).all() and int(d2["ut/n_positive_top2_gap"]) == 0
    np.testing.assert_array_equal(np.asarray(d2["ut/bonus_advantage_q"]), 0.0)
    # descending atoms are refused
    import atari_rescale.learner as LM
    orig = LM.T.c51_support
    try:
        LM.T.c51_support = lambda n, lo, hi: jnp.linspace(hi, lo, n)
        with pytest.raises(AssertionError):
            Learner(Config(game="Breakout", method="c51", seed=1), 4)
    finally:
        LM.T.c51_support = orig


# ---------------------------------------------------------------- gate 10
@pytest.mark.parametrize("method", ["c51", "hlgauss", "pdc"])
@pytest.mark.parametrize("arch", ["plain", "layernorm"])
def test_gate10_controls_behavior_scores_are_q_values_bitwise(method, arch):
    cfg, lr, st = make(method, behavior="mean", arch=arch)
    prm = sharpen(st["online"], method=method)
    s = states(6, 32)
    q = np.asarray(lr.q_values(prm, s))
    np.testing.assert_array_equal(np.asarray(lr.behavior_scores(prm, s)), q)
    a_s, a_m = (np.asarray(x) for x in lr.behavior_actions(prm, s))
    np.testing.assert_array_equal(a_s, q.argmax(-1))
    np.testing.assert_array_equal(a_m, q.argmax(-1))
    _, m = lr.train_step(st, batch(0), np.float32(0.5), diag=True, heavy=True)
    assert not any(k.startswith("ut/") for k in m)
    # unknown behavior / method combinations raise
    object.__setattr__(cfg, "behavior", "bogus")
    with pytest.raises(ValueError):
        lr._behavior_scores(prm, s)
    if method == "hlgauss":
        with pytest.raises(AssertionError):
            Config(game="Breakout", method="hlgauss", seed=1, behavior="upper_tail")
        with pytest.raises(ValueError):
            lr.ut_parts(lr.net.apply({"params": prm}, s), 1.0, 0.5, 4)


@pytest.mark.parametrize("method", ["c51", "pdc"])
@pytest.mark.parametrize("arch", ["plain", "layernorm"])
def test_paired_initialization_every_upper_tail_cell(tmp_path, method, arch):
    """Each upper-tail run's initial online/target parameters and Adam state equal its control's bitwise (review
    P2.8; audit UT-F F16), for every method x architecture with an upper-tail variant."""
    pytest.importorskip("ale_py")
    from atari_rescale.train import Run
    for seed in (1, 2):
        ctl = Run(Config(game="Seaquest", method=method, seed=seed, arch=arch, **OV), str(tmp_path / "c"))
        ut = Run(Config(game="Seaquest", method=method, seed=seed, arch=arch, behavior="upper_tail", **OV),
                 str(tmp_path / "u"))
        assert jax.tree_util.tree_structure(ctl.state) == jax.tree_util.tree_structure(ut.state)
        for x, y in zip(leaves(ctl.state), leaves(ut.state)):
            np.testing.assert_array_equal(x, y)


def test_gate10_control_run_counters_keys_and_metadata(tmp_path):
    pytest.importorskip("ale_py")
    from atari_rescale.train import Run
    ctl = Run(Config(game="Pong", method="pdc", seed=2, arch="layernorm", **OV), str(tmp_path))
    c = ctl.run(max_env_steps=1_100)
    assert c["greedy_changed_by_bonus"] is None and c["random_actions"] + c["greedy_actions"] == c["training_steps"]
    recs = records(os.path.join(ctl.mdir, "train_diag.jsonl"))
    assert recs and not any(k.startswith("ut/") for r in recs for k in r)
    cfgj = json.load(open(os.path.join(ctl.dir, "config.json")))
    assert "behavior" not in cfgj["config"] and "ut_rho" not in cfgj["config"]
    # audit UT-I-4: behavior recorded outside the hashed dict; the hash is unchanged
    assert cfgj["behavior"] == "mean" and "ut_rho" not in cfgj and cfgj["config_hash"] == ctl.cfg.config_hash()
    meta = json.load(open(os.path.join(ctl.model_dir, "model-0000001000.msgpack.json")))
    assert meta["behavior"] == "mean" and "ut_beta" not in meta and meta["config_hash"] == cfgj["config_hash"]


# ---------------------------------------------------------------- gate 11
def test_gate11_evaluation_and_probe_do_not_mutate_state(tmp_path):
    pytest.importorskip("ale_py")
    from atari_rescale.evaluate import Worker
    from atari_rescale.train import Run
    probes = tmp_path / "probes"
    probes.mkdir()
    rng = np.random.default_rng(0)
    np.savez(probes / "Breakout.npz", state=rng.integers(0, 256, (16, 84, 84, 4), dtype=np.uint8),
             action=rng.integers(0, 4, 16).astype(np.int32), reward=rng.normal(0, 2, 16).astype(np.float32),
             next_state=rng.integers(0, 256, (16, 84, 84, 4), dtype=np.uint8), terminal=rng.random(16) < 0.2,
             provenance="test")
    ov = dict(OV, eval_episodes=2, max_episode_steps=2_000)
    roles = {}
    for method, beh in (("c51", "upper_tail"), ("pdc", "upper_tail"), ("c51", "mean"), ("hlgauss", "mean")):
        cfg = Config(game="Breakout", method=method, seed=2, behavior=beh, **ov)
        run = Run(cfg, str(tmp_path))
        run.run(max_env_steps=1_100)
        mdir = tmp_path / cfg.run_id / "models"
        digest = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
        before = {str(p): digest(p) for p in mdir.glob("*")}
        state_before, c_before = jax.device_get(run.state), dict(run.c)
        norm_before = json.dumps(run.norm.state_dict(), default=str, sort_keys=True)
        rng_before = run.act_rng.bit_generator.state
        cov_before = cov_state(run)
        w = Worker(cfg, str(tmp_path), str(probes))
        for wk in w.pending():
            if (wk[0] == "eval" and wk[1] == 0 and wk[2] == 0.0) or (wk[0] == "probe" and wk[1] == 1_000):
                w.do(*wk)
        assert {str(p): digest(p) for p in mdir.glob("*") if str(p) in before} == before
        for x, y in zip(leaves(run.state), leaves(state_before)):
            np.testing.assert_array_equal(x, y)
        assert dict(run.c) == c_before and run.act_rng.bit_generator.state == rng_before
        assert json.dumps(run.norm.state_dict(), default=str, sort_keys=True) == norm_before
        assert cov_state(run) == cov_before
        p = json.load(open(tmp_path / cfg.run_id / "probe" / "probe-0000001000.json"))
        roles[method, beh] = p.get("ut/role")
        if method == "hlgauss":
            assert not any(k.startswith("ut/") for k in p)
            continue
        assert len(p["ut/U_q"]) == 7 and p["ut/mass_err_max"] <= 1e-5 and p["ut/w_min"] >= 0
        assert p["ut/mass_violation_count"] == 0 and len(p["ut/bonus_advantage_q"]) == 7
        assert len(p["ut/bonus_over_top2_gap_q"]) == 7 and len(p["ut/sacrifice_q"]) == 7
        assert sum(p["ut/mean_action_counts"]) == sum(p["ut/upper_tail_action_counts"]) == 16
        assert p["ut/params"]["rho"] == 0.5 and p["ut/params"]["beta"] == 1.0
        assert (p["ut/params"]["pdc_behavior_level"] == 4) == (method == "pdc")
        assert ("ut/level_minus_base_mean" in p) == (method == "pdc")
        ev = [json.loads(l) for l in open(tmp_path / cfg.run_id / "eval" / "eval-0000000000-sticky0.00.jsonl")]
        assert len(ev) == 2 and all(e["run_id"] == cfg.run_id for e in ev)
    assert roles["c51", "upper_tail"].startswith("configured") and roles["c51", "mean"].startswith("control")


# ---------------------------------------------------------------- gate 12
@DET
@pytest.mark.parametrize("method", ["c51", "pdc"])
def test_gate12_interrupt_resume_bitwise_upper_tail(tmp_path, method):
    pytest.importorskip("ale_py")
    from atari_rescale.train import Run
    cfg = Config(game="Qbert", method=method, seed=2, behavior="upper_tail", **OV)
    a = Run(cfg, str(tmp_path / "a"))
    ca = a.run(max_env_steps=2_400)
    b = Run(cfg, str(tmp_path / "b"))
    b.run(max_env_steps=1_300)
    b.write_checkpoint("test")
    del b
    b2 = Run(cfg, str(tmp_path / "b"))
    assert b2.cfg.behavior == "upper_tail"
    cb = b2.run(max_env_steps=2_400)
    assert cb["restarts"] == 1
    skip = ("restarts", "checkpoints", "wall_train_s", "wall_ckpt_s")
    assert {k: v for k, v in ca.items() if k not in skip} == {k: v for k, v in cb.items() if k not in skip}
    assert ca["greedy_changed_by_bonus"] >= 0 and ca["counters_started_env_step"] == 0
    for x, y in zip(leaves(a.state), leaves(b2.state)):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(a.replay.frames, b2.replay.frames)
    np.testing.assert_array_equal(a.replay.action, b2.replay.action)
    assert a.act_rng.bit_generator.state == b2.act_rng.bit_generator.state
    assert a.replay_rng.bit_generator.state == b2.replay_rng.bit_generator.state
    assert cov_state(a) == cov_state(b2)
    assert a.first_rewards.first == b2.first_rewards.first
    assert a.norm.denominator() == b2.norm.denominator() and a.env.frames == b2.env.frames
    for name in ("episodes.jsonl", "train_diag.jsonl", "reward_stats.jsonl", "coverage.jsonl"):
        ra, rb = records(os.path.join(a.mdir, name)), records(os.path.join(b2.mdir, name))
        assert ra == rb and (name != "coverage.jsonl" or len(ra) == 2), name
    # the window interrupted at 1,300 (1,000-2,000) reports the same history-independent count (audit UT-F F1)
    rec = records(os.path.join(b2.mdir, "coverage.jsonl"))
    assert [r["env_steps"] for r in rec] == [1_000, 2_000] and all(r["window_complete"] for r in rec)
    assert rec[1]["distinct_cells_in_window"] == records(os.path.join(a.mdir, "coverage.jsonl"))[1][
        "distinct_cells_in_window"] > 0


def test_gate12_fused_resume_upper_tail(tmp_path):
    pytest.importorskip("ale_py")
    from atari_rescale.fastpath import FusedRun
    cfg = Config(game="Asterix", method="pdc", seed=1, behavior="upper_tail", **OV)
    a = FusedRun(cfg, str(tmp_path / "a"))
    ca = a.run(max_env_steps=2_200)
    b = FusedRun(cfg, str(tmp_path / "b"))
    b.run(max_env_steps=1_100)
    b.write_checkpoint("test")
    del b
    b2 = FusedRun(cfg, str(tmp_path / "b"))
    cb = b2.run(max_env_steps=2_200)
    assert cb["restarts"] == 1
    for k in ("env_steps", "training_steps", "updates", "target_copies", "episodes") + NEW_COUNTERS:
        assert ca[k] == cb[k], k
    np.testing.assert_allclose(flat(a.state["online"]), flat(b2.state["online"]), rtol=0, atol=1e-5)
    assert cov_state(a) == cov_state(b2) and a.first_rewards.first == b2.first_rewards.first
    # audit UT-I-7: the same RNG, replay and log checks as the reference gate
    assert a.act_rng.bit_generator.state == b2.act_rng.bit_generator.state
    assert a.replay_rng.bit_generator.state == b2.replay_rng.bit_generator.state
    n = a.replay.add_count
    assert n == b2.replay.add_count
    for k in ("action", "reward", "terminal", "episode_end", "padding"):
        np.testing.assert_array_equal(getattr(a.replay, k)[:n], getattr(b2.replay, k)[:n])
    a.flush_writes()
    b2.flush_writes()
    np.testing.assert_array_equal(np.asarray(a.dframes[:n]), np.asarray(b2.dframes[:n]))
    for name in ("episodes.jsonl", "reward_stats.jsonl", "coverage.jsonl"):
        assert records(os.path.join(a.mdir, name)) == records(os.path.join(b2.mdir, name)), name
    ra, rb = records(os.path.join(a.mdir, "train_diag.jsonl")), records(os.path.join(b2.mdir, "train_diag.jsonl"))
    assert [r["updates"] for r in ra] == [r["updates"] for r in rb] and len(ra) > 0
    for x, y in zip(ra, rb):
        assert set(x) == set(y)
        for k in ("loss", "ut/U_q", "ut/score_q", "ut/frac_changed"):
            np.testing.assert_allclose(np.asarray(x[k], float), np.asarray(y[k], float), rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("src_beh,dst_beh", [("mean", "upper_tail"), ("upper_tail", "mean")])
def test_gate12_cross_behavior_restore_refused(tmp_path, src_beh, dst_beh):
    pytest.importorskip("ale_py")
    from atari_rescale.migration import MigrationError
    from atari_rescale.train import Run
    src = Config(game="Pong", method="c51", seed=1, behavior=src_beh, **OV)
    r = Run(src, str(tmp_path))
    r.run(max_env_steps=900)
    r.write_checkpoint("test")
    dst = Config(game="Pong", method="c51", seed=1, behavior=dst_beh, **OV)
    assert dst.run_id != src.run_id
    os.symlink(tmp_path / src.run_id, tmp_path / dst.run_id)   # force the same directory to test the guard itself
    with pytest.raises(MigrationError):
        Run(dst, str(tmp_path)).restore()


@DET
@pytest.mark.parametrize("behavior", ["upper_tail", "mean"])
def test_gate12_old_checkpoint_without_new_keys_restores(tmp_path, behavior):
    pytest.importorskip("ale_py")
    from atari_rescale.train import Run
    cfg = Config(game="Breakout", method="c51", seed=1, behavior=behavior, **OV)
    ref = Run(cfg, str(tmp_path / "ref"))                         # uninterrupted run with full coverage history
    ref.run(max_env_steps=3_100)
    a = Run(cfg, str(tmp_path))
    a.run(max_env_steps=1_300)
    a.write_checkpoint("test")
    del a
    ck = C.CheckpointManager(os.path.join(str(tmp_path), cfg.run_id))
    _, path, comp = ck.generations()[0]
    st = pickle.load(open(os.path.join(path, "state.pkl"), "rb"))
    st.pop("coverage"), st.pop("first_reward_events"), st["log_offsets"].pop("coverage.jsonl")
    for k in NEW_COUNTERS:
        st["counters"].pop(k)
    C._fsync_write(os.path.join(path, "state.pkl"), pickle.dumps(st, protocol=5))
    comp["sha256"]["state.pkl"] = C._sha256(os.path.join(path, "state.pkl"))
    C._fsync_write(os.path.join(path, "COMPLETE"), json.dumps(comp).encode())
    b = Run(cfg, str(tmp_path))
    cb = b.run(max_env_steps=3_100)
    assert cb["restarts"] == 1 and cb["counters_started_env_step"] == 1_300
    assert b.coverage.started_env_step == 1_300 and b.first_rewards.started_env_step == 1_300
    selects = cb["training_steps"] - st["counters"]["training_steps"]
    assert cb["random_actions"] + cb["greedy_actions"] == selects
    assert (cb["greedy_changed_by_bonus"] is None) == (behavior == "mean")
    ev = [json.loads(l) for l in open(os.path.join(b.mdir, "events.jsonl"))]
    started = [e for e in ev if e["event"] == "diagnostics_started"]
    assert len(started) == 1 and set(started[0]["parts"]) == {"behavior_counters", "coverage", "first_reward_events"}
    cov = records(os.path.join(b.mdir, "coverage.jsonl"))
    assert [r["env_steps"] for r in cov] == [2_000, 3_000]   # the pre-restore record had no offset: discarded lineage
    first = cov[0]
    assert first["coverage_started_env_step"] == 1_300 and first["counters_started_env_step"] == 1_300
    assert first["window_start_env_step"] == 1_300 and first["window_complete"] is False    # partial window
    # fresh history: the cumulative counts differ, but a complete window after the restart has the same
    # history-independent count as the uninterrupted run (audit UT-F F1)
    rcov = {r["env_steps"]: r for r in records(os.path.join(ref.mdir, "coverage.jsonl"))}
    assert cov[1]["window_complete"] and rcov[3_000]["window_complete"]
    assert cov[1]["distinct_cells_in_window"] == rcov[3_000]["distinct_cells_in_window"] > 0
    assert cov[1]["distinct_cells"] <= rcov[3_000]["distinct_cells"]
    assert cb["env_steps"] == ref.c["env_steps"] and np.array_equal(b.replay.action, ref.replay.action)


# ---------------------------------------------------------------- coverage proxy (review P3.3)
def direct_key(frame):
    out = []
    for i in range(7):
        for j in range(7):
            m = frame[12 * i:12 * i + 12, 12 * j:12 * j + 12].astype(np.float64).mean()
            out.append(int(np.floor(m / 8.0)))       # D-X20: width 8 (32 levels)
    return bytes(out)


def test_coverage_key_matches_direct_numpy():
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (84, 84), dtype=np.uint8) for _ in range(50)]
    frames += [np.full((84, 84), v, np.uint8) for v in (0, 7, 8, 15, 16, 255)]
    edge = np.full((84, 84), 7, np.uint8)
    edge[:12, :12] = 8                                           # block sum exactly 8 * 144 -> level 1
    edge[12:24, :12] = 8
    edge[12, 0] = 7                                              # block sum 8 * 144 - 1 -> level 0
    frames.append(edge)
    for f in frames:
        k = coverage_key(f)
        assert len(k) == 49 and k == direct_key(f) and max(k) <= 31
    assert max(coverage_key(np.full((84, 84), 255, np.uint8))) == 31
    assert coverage_key(edge)[0] == 1 and coverage_key(edge)[7] == 0
    # hashed coverage structure (audit UT-I-3; decision D-X20): blake2b-64 of the exact 49-byte key
    import hashlib as _h
    k0 = coverage_key(frames[0])
    assert coverage_hash(k0) == int.from_bytes(_h.blake2b(k0, digest_size=8).digest(), "little")
    assert ST.COVERAGE_LABEL == "coverage proxy: 7x7 grid of 12x12 blocks, floor(mean/8), blake2b-64 hash"
    assert (ST.COVERAGE_GRID, ST.COVERAGE_BLOCK, ST.COVERAGE_LEVEL_WIDTH) == (7, 12, 8)
    distinct = {direct_key(f) for f in frames}
    cp = CoverageProxy(5)
    for f in frames + frames[:10]:
        cp.add(f)
    assert len(cp.window) == len(distinct)
    st = cp.state_dict()
    assert st["cumulative"].dtype == np.uint64 and st["window"].dtype == np.uint64 and len(st["window"]) == len(distinct)
    cp2 = CoverageProxy()
    cp2.load_state_dict(pickle.loads(pickle.dumps(st)))
    assert cp2.window == cp.window and cp2.started_env_step == 5
    r1 = cp2.take_window(1_005, 1_000)
    assert r1 == {"distinct_cells": len(distinct), "new_cells_window": len(distinct),
                  "distinct_cells_in_window": len(distinct), "window_start_env_step": 5, "window_complete": True}
    for f in frames[:10] + [np.full((84, 84), 100, np.uint8)]:       # 10 old keys + 1 new key
        cp2.add(f)
    r2 = cp2.take_window(2_005, 1_000)
    n_old = len({direct_key(f) for f in frames[:10]})
    assert r2["distinct_cells_in_window"] == n_old + 1 and r2["new_cells_window"] == 1
    assert r2["distinct_cells"] == len(distinct) + 1 and r2["window_complete"]
    assert np.all(np.diff(cp2.cumulative.astype(np.float64)) > 0)          # sorted unique
    # older checkpoint format ([n, 49] uint8 keys) restores by hashing the keys; its window is incomplete
    old = {"keys": np.frombuffer(b"".join(sorted(distinct)), np.uint8).reshape(-1, 49), "new_window": 3,
           "started_env_step": 0}
    cp3 = CoverageProxy()
    cp3.load_state_dict(old, restored_env_step=700)
    assert sorted(cp3.cumulative.tolist()) == sorted(coverage_hash(k) for k in distinct)
    r3 = cp3.take_window(1_000, 1_000)
    assert r3["new_cells_window"] == 3 and r3["window_complete"] is False and r3["window_start_env_step"] == 700
    # per-step cost (vectorized numpy): printed for the optimization log; loose bound only
    t0 = time.perf_counter()
    for i in range(20_000):
        cp.add(frames[i % len(frames)])
    us = (time.perf_counter() - t0) / 20_000 * 1e6
    print(f"coverage proxy cost: {us:.2f} us/step")
    assert us < 200


@DET
@pytest.mark.parametrize("behavior,impl,method", [("upper_tail", "ref", "c51"), ("mean", "ref", "c51"),
                                                  ("mean", "fused", "pdc"), ("upper_tail", "fused", "pdc")])
def test_coverage_proxy_does_not_change_training(tmp_path, behavior, impl, method):
    """Disabling the coverage/first-reward bookkeeping leaves actions, counters and parameters unchanged (controls
    and upper-tail runs; reference and fused paths; audit UT-I-6)."""
    pytest.importorskip("ale_py")
    from atari_rescale import train as TR
    from atari_rescale.fastpath import FusedRun
    R = TR.Run if impl == "ref" else FusedRun
    cfg = Config(game="Breakout", method=method, seed=2, behavior=behavior, **OV)
    a = R(cfg, str(tmp_path / "a"))
    ca = a.run(max_env_steps=1_200)
    b = R(cfg, str(tmp_path / "b"))
    b.coverage.add = lambda obs: None
    b.first_rewards.add = lambda r, s: None
    cb = b.run(max_env_steps=1_200)
    skip = ("wall_train_s", "wall_ckpt_s")
    assert {k: v for k, v in ca.items() if k not in skip} == {k: v for k, v in cb.items() if k not in skip}
    np.testing.assert_array_equal(a.replay.action, b.replay.action)
    np.testing.assert_allclose(flat(a.state["online"]), flat(b.state["online"]), rtol=0, atol=0)
    assert len(a.coverage.all_hashes()) > 0 and "0.0" in a.first_rewards.first


# ---------------------------------------------------------------- launcher flag (run_pack passes --behavior)
def test_cli_behavior_flag_train_and_evaluate(tmp_path):
    pytest.importorskip("ale_py")
    ov = json.dumps(dict(OV, eval_episodes=1, max_episode_steps=300))
    env = dict(os.environ)
    common = ["--game", "Breakout", "--method", "pdc", "--seed", "1", "--arch", "plain", "--behavior", "upper_tail",
              "--run-root", str(tmp_path), "--override", ov]
    out = subprocess.run([sys.executable, "-m", "atari_rescale.train"] + common + ["--env-steps", "60"],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    rid = "ars-pdc-ut-breakout-s1"
    assert json.loads(out.stdout.strip().splitlines()[-1])["run_id"] == rid
    cj = json.load(open(tmp_path / rid / "config.json"))
    assert cj["config"]["behavior"] == "upper_tail" and cj["config"]["run_id"] == rid
    assert (cj["config"]["ut_beta"], cj["config"]["ut_rho"], cj["config"]["pdc_behavior_level"]) == (1.0, 0.5, 4)
    meta = json.load(open(tmp_path / rid / "models" / "model-0000000000.msgpack.json"))
    assert meta["config_hash"] == cj["config_hash"]
    fields = {"behavior": "upper_tail", "ut_beta": 1.0, "ut_rho": 0.5, "pdc_behavior_level": 4}
    assert all(meta[k] == v and cj[k] == v for k, v in fields.items())
    out = subprocess.run([sys.executable, "-m", "atari_rescale.evaluate"] + common, capture_output=True, text=True,
                         env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    ev = [json.loads(l) for l in open(tmp_path / rid / "eval" / "eval-0000000000-sticky0.00.jsonl")]
    assert len(ev) == 1 and ev[0]["run_id"] == rid and ev[0]["config_hash"] == cj["config_hash"]


# ---------------------------------------------------------------- control regression against 908baec (audit UT-I-6)
FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "control_regression_908baec.json")


def _control_regression_module():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "fixtures"))
    try:
        import control_regression
    finally:
        sys.path.pop(0)
    return control_regression


@DET
@pytest.mark.parametrize("case", ["c51-plain-Breakout-s2-ref", "c51-plain-Breakout-s2-fused",
                                  "pdc-layernorm-Seaquest-s1-ref", "pdc-layernorm-Seaquest-s1-fused"])
def test_control_trajectories_equal_pre_amendment_code(tmp_path, case):
    """Mean-behavior controls at the current code reproduce the pre-amendment code (908baec) bitwise over 1,500 steps:
    replay actions and flags, pre-amendment counters, online/target/Adam parameters, RNG states, normalizer and the
    training-diagnostic records. The fixture was produced by tests/ars/fixtures/control_regression.py at 908baec."""
    pytest.importorskip("ale_py")
    cr = _control_regression_module()
    ref = json.load(open(FIXTURE)).get(cr.env_key())
    if ref is None:
        pytest.skip(f"no 908baec reference for {cr.env_key()} (digests are backend, version and CPU-model specific)")
    got = cr.run_case(case, str(tmp_path))
    exp = ref["cases"][case]
    assert ref["source_commit"] == "908baec"
    assert got == exp, {k: (got[k], exp[k]) for k in exp if got.get(k) != exp[k]}
