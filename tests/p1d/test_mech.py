"""Tests for the Part B mechanism-check code (brief p1d-mech; DECISIONS 2026-11-20 13:30 and the 13:32 correction).

Run on a compute node: ``env CUDA_VISIBLE_DEVICES= PYTHONPATH=src python -m pytest -q tests/p1d/test_mech.py``.
"""
import copy
import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from pdc_toy1d.explore import run_partB as rb
from pdc_toy1d.explore.agents import (
    N_CAND,
    candidate_choice,
    draw_candidates,
    level_law_w1,
    run_control,
    run_policy_evaluation,
)
from pdc_toy1d.explore.critic import STEP, ExactLevels, Grid, TabularCritic
from pdc_toy1d.explore.tasks import exact_q, fixed_right_policy, sample_actions, softmax_policy, task_B, task_B2

ROOT = Path(__file__).resolve().parents[2]


def _load_analysis():
    spec = importlib.util.spec_from_file_location("analyze_mech", ROOT / "scripts" / "study2" / "analyze_mech.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AM = _load_analysis()

# keys and dtypes of run_control's output before the mechanism-check code (None: a Python scalar)
OLD_KEYS = {"ep_end_state": np.int16, "ep_first_action": np.int8, "ep_len": np.int16, "ep_return": np.float32,
            "eval_goal": np.int16, "eval_coin": np.int16, "eval_return": np.float32, "gap_block": np.float32,
            "disagree_block": np.float32, "steps": np.int64, "lockstep_iters": None, "wall_s": None}
TASKS = {"B10": lambda: task_B(10), "B2a": lambda: task_B2("a")}


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


def _random_valid_transitions(t, rng, R):
    nt = t.nonterminal_states
    s = nt[rng.integers(0, nt.size, R)]
    a = np.floor(rng.random(R) * t.n_valid[s]).astype(np.int64)
    s2, r, term = t.step(s, a, rng.random(R))
    a2 = np.floor(rng.random((R, 4)) * t.n_valid[s2][:, None]).astype(np.int64)
    pi2 = t.valid[s2] / t.valid[s2].sum(axis=1, keepdims=True)
    return s, a, r, s2, term, a2, pi2


# --------------------------------------------------------------------------------------------------------------------
# Defaults are bit-identical
# --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("task", ["B10", "B2a"])
@pytest.mark.parametrize("kind", ["learned", "oracle"])
def test_run_control_defaults_bit_identical(task, kind):
    t = TASKS[task]()
    kw = dict(n_episodes=60, warmup=20, stream_key=(9, 1))
    seeds = np.arange(3)
    a = run_control(t, kind, 4, 0.05, seeds, **kw)
    b = run_control(t, kind, 4, 0.05, seeds, n_cand=N_CAND, q_step="const", level_step=None, **kw)
    c = run_control(t, kind, 4, 0.05, seeds, level_step=STEP, **kw)
    for other in (b, c):
        assert set(other) == set(a)
        for key in a:
            if key != "wall_s":
                assert _same(a[key], other[key]), key
    for key, dt in OLD_KEYS.items():
        assert key in a, key
        if dt is not None:
            assert a[key].dtype == dt, key
    V = 6
    assert a["ep_end_state"].shape == (3, 60) and a["eval_goal"].shape == (3, V)
    assert a["choice_block"].shape == (3, V) and a["choice_block"].dtype == np.float32
    assert a["q_snap"].shape == (3, V, t.n_states, t.n_actions) and a["q_snap"].dtype == np.float32
    assert ("warm_w1" in a) == (kind == "learned")


def test_run_policy_evaluation_defaults_bit_identical():
    t = task_B(6)
    pis = np.stack([fixed_right_policy(t, p) for p in (0.7, 0.7, 0.9)])
    kw = dict(n_episodes=200, checkpoints=(100, 200), stream_key=(9, 6))
    a = run_policy_evaluation(t, pis, np.arange(3), **kw)
    b = run_policy_evaluation(t, pis, np.arange(3), q_step="const", level_step=None, fixed_q_target=None, **kw)
    c = run_policy_evaluation(t, pis, np.arange(3), level_step=STEP, **kw)
    keys = {"Q", "levels", "ckpt_levels", "ckpt_Q", "steps", "wall_s"}
    assert set(a) == keys and set(b) == keys and set(c) == keys
    for other in (b, c):
        for key in keys - {"wall_s"}:
            assert _same(a[key], other[key]), key


# --------------------------------------------------------------------------------------------------------------------
# Candidates (C2)
# --------------------------------------------------------------------------------------------------------------------

def test_draw_candidates_16_hold_the_default_4():
    rng = np.random.default_rng(0)
    pi = rng.dirichlet([1.0, 1.0], size=200)
    pi[:20] = [1.0, 0.0]
    u4, u12 = rng.random((200, 4)), rng.random((200, 12))
    c4 = draw_candidates(pi, u4)
    c16 = draw_candidates(pi, u4, u12)
    assert np.array_equal(c4, sample_actions(pi, u4))
    assert c16.shape == (200, 16)
    assert np.array_equal(c16[:, :4], c4) and np.array_equal(c16[:, 4:], sample_actions(pi, u12))
    assert np.all(candidate_choice(c16) >= candidate_choice(c4))
    assert not candidate_choice(c16[:20]).any()


def test_candidate_choice_hand_cases():
    c = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0]])
    assert candidate_choice(c).tolist() == [False, True, False, True]


def test_run_control_n_cand_16_draws_from_a_separate_stream():
    """With the whole run in the warm-up every action is uniform, so the candidates never change the trajectory: the
    training stream is untouched by the extra candidates, and the 16 candidates hold a choice at least as often."""
    t = task_B2("a")
    kw = dict(n_episodes=60, warmup=60)
    a = run_control(t, "exploiter", 0, 0.2, np.arange(3), **kw)
    b = run_control(t, "exploiter", 0, 0.2, np.arange(3), n_cand=16, **kw)
    for key in ("ep_end_state", "ep_first_action", "ep_len", "ep_return", "q_snap", "eval_goal", "eval_coin",
                "eval_return", "steps"):
        assert _same(a[key], b[key]), key
    assert np.all(b["choice_block"] >= a["choice_block"]) and (b["choice_block"] > a["choice_block"]).any()
    with pytest.raises(ValueError):
        run_control(t, "exploiter", 0, 0.2, np.arange(2), n_episodes=20, n_cand=3)


@pytest.mark.parametrize("kind,param", [("exploiter", 0), ("count", 0.1), ("learned", 4), ("oracle", 4),
                                        ("actions", 2)])
def test_disagreement_never_exceeds_choice_share(kind, param):
    """P2.0: an arm can differ from the exploiter only at a step whose candidates hold two distinct actions. This holds
    in every block of a run without warm-up and in every block after the warm-up (warm-up actions are uniform, so
    they can differ from the exploiter's choice without a choice among the candidates). Epsilon-greedy is excluded
    for the same reason."""
    for t, n_cand, W in ((task_B(10), 4, 20), (task_B(10), 16, 0), (task_B2("a"), 4, 0), (task_B2("a"), 16, 20)):
        out = run_control(t, kind, param, 0.2, np.arange(3), n_episodes=60, warmup=W, n_cand=n_cand)
        post = slice(W // 10, None)                     # blocks of 10 episodes after the warm-up
        assert np.all(out["disagree_block"][:, post] <= out["choice_block"][:, post]), (t.name, n_cand, W)
        assert np.all((out["choice_block"] >= 0) & (out["choice_block"] <= 1))


def test_choice_share_is_zero_when_pi_has_one_action():
    t = task_B2("a")
    valid = t.valid.copy()
    valid[0, 1] = False                                 # the coin path is never proposed: pi has one action everywhere
    t1 = dataclasses.replace(t, valid=valid)
    for kind, p in (("exploiter", 0), ("learned", 4), ("oracle", 4)):
        out = run_control(t1, kind, p, 0.05, np.arange(3), n_episodes=40, warmup=20)
        assert np.all(out["choice_block"] == 0) and np.all(out["disagree_block"] == 0), kind
        assert np.all(out["ep_first_action"] == 0)
        if kind == "learned":                           # NaN for the invalid action under both models
            for key in ("warm_w1", "warm_w1_model"):
                assert np.isnan(out[key][:, 1]).all() and np.isfinite(out[key][:, 0]).all(), key


# --------------------------------------------------------------------------------------------------------------------
# Critic options (C1, C3)
# --------------------------------------------------------------------------------------------------------------------

def test_q_step_1_over_n_gives_the_running_mean_of_the_targets():
    t = task_B(6)
    rng = np.random.default_rng(2)
    R, c_target = 2, 0.3
    table = np.full((t.n_states, t.n_actions), c_target)          # a constant target table
    c1 = TabularCritic(t, R, levels=True, q_step="1/n", fixed_q_target=table)
    c0 = TabularCritic(t, R, levels=True, fixed_q_target=table)
    targets = [[], []]
    s, a, s2 = np.array([2, 2]), np.array([1, 1]), np.array([3, 3])
    pi2 = np.full((R, 2), 0.5)
    for i in range(250):
        act = np.array([True, i % 3 == 0])
        r = rng.random(R) * 0.1
        term = np.full(R, i % 2 == 0)
        a2 = rng.integers(0, 2, (R, 4))
        for c in (c1, c0):
            c.update(act, s, a, r, s2, term, a2, pi2)
        y = r + t.gamma * (~term) * c_target
        for j in range(R):
            if act[j]:
                targets[j].append(y[j])
            if targets[j]:
                assert c1.Q[j, 2, 1] == pytest.approx(np.mean(targets[j]), rel=1e-12, abs=1e-14)
    assert c1.n_q[0, 2, 1] == 250 and c1.n_q[1, 2, 1] == len(targets[1])
    assert c1.n_q.sum() == 250 + len(targets[1])                   # other pairs are never counted
    # Q0 only: the level tables follow the same targets under both Q0 step rules
    assert np.array_equal(c1.logits, c0.logits) and np.array_equal(c1.Pt, c0.Pt)
    assert not np.allclose(c1.Q, c0.Q)
    with pytest.raises(ValueError):
        TabularCritic(t, 1, q_step="1/sqrt(n)")


def test_fixed_q_target_is_never_overwritten():
    t = task_B(6)
    rng = np.random.default_rng(3)
    R = 3
    fixed = rng.random((R, t.n_states, t.n_actions))
    c = TabularCritic(t, R, levels=True, actions=True, fixed_q_target=fixed)
    plain = TabularCritic(t, R, levels=True, actions=True)
    P0 = c.Pt.copy()
    for _ in range(1000):                                            # 10 target-copy intervals
        tr = _random_valid_transitions(t, rng, R)
        c.update(np.ones(R, bool), *tr)
        plain.update(np.ones(R, bool), *tr)
    assert c.steps.min() == 1000
    assert np.array_equal(c.Qt, fixed)
    assert not np.array_equal(c.Pt, P0)                              # the level targets are still copied
    assert not np.allclose(c.Q, 0.0)                                 # the online Q0 keeps learning
    assert np.array_equal(plain.Qt, plain.Q)                         # without the option, step 1000 copies Q0
    c2 = TabularCritic(t, 2, levels=False, fixed_q_target=fixed[0])  # an [S, A] table is broadcast to every run
    assert np.array_equal(c2.Qt, np.stack([fixed[0], fixed[0]]))


def test_fixed_exact_target_policy_evaluation_learns_q_pi():
    t = task_B(6)
    pi = fixed_right_policy(t, 0.7)
    q = exact_q(t, pi)
    out = run_policy_evaluation(t, pi[None].repeat(2, 0), np.arange(2), n_episodes=3000,
                                fixed_q_target=np.stack([q, q]))
    nt = t.nonterminal_states
    err = np.abs(out["Q"][:, nt] - q[nt][None])
    assert err.mean() < 0.02 and err.max() < 0.06, (err.mean(), err.max())     # step-0.1 noise around Q^pi


def test_level_step_none_equals_step():
    t = task_B2("b")
    rng = np.random.default_rng(4)
    R = 2
    crit = [TabularCritic(t, R, levels=True), TabularCritic(t, R, levels=True, level_step=STEP),
            TabularCritic(t, R, levels=True, level_step=0.01)]
    for _ in range(300):
        tr = _random_valid_transitions(t, rng, R)
        for c in crit:
            c.update(np.ones(R, bool), *tr)
    assert np.array_equal(crit[0].logits, crit[1].logits) and np.array_equal(crit[0].Pt, crit[1].Pt)
    assert not np.allclose(crit[0].logits, crit[2].logits)
    assert np.array_equal(crit[0].Q, crit[2].Q)                      # the level step does not touch Q0


# --------------------------------------------------------------------------------------------------------------------
# Warm-up W1 (C3)
# --------------------------------------------------------------------------------------------------------------------

def test_level_law_w1_is_zero_for_the_exact_law_and_nan_without_data():
    t = task_B2("a", gamma=1.0)            # gamma 1: every exact atom (0, 1, 2) lies on the grid
    grid = Grid.for_task(t)
    z = grid.z
    solver = ExactLevels(t)
    S, A, K = t.n_states, t.n_actions, 8
    q0 = np.zeros((1, S, A))
    pi = softmax_policy(q0, np.full((1, 1), 0.05), t.valid[None])
    counts = np.zeros((1, S, A, t.n_outcomes), np.int64)
    for s in t.nonterminal_states:
        for a in np.flatnonzero(t.valid[s]):
            counts[0, s, a] = np.rint(t.prob[s, a] * 2)               # the coin pair: once 2, once 0
    j = {v: int(np.argmin(np.abs(z - v))) for v in (0.0, 1.0, 2.0)}
    probs = np.zeros((1, A, K, grid.n))
    probs[0, :, :2, j[0.0]] = 1.0          # k = 1, 2: the path has not ended; Q0 = 0
    probs[0, 0, 2:, j[1.0]] = 1.0          # safe path: 1 at the third transition
    probs[0, 1, 2:, j[0.0]] = 0.5          # coin path: 2 or 0
    probs[0, 1, 2:, j[2.0]] = 0.5
    for cnt in (counts, None):
        w = level_law_w1(solver, grid, probs, q0, pi, 0, cnt, t.valid[0])
        assert w.shape == (1, A, K) and np.allclose(w, 0.0, atol=1e-12)
    bad = probs.copy()                     # a learned law that misses the coin: W1 = 0.5 * 2 at k >= 3
    bad[0, 1, 2:] = 0.0
    bad[0, 1, 2:, j[0.0]] = 1.0
    w = level_law_w1(solver, grid, bad, q0, pi, 0, counts, t.valid[0])
    assert np.allclose(w[0, 1, 2:], 1.0) and np.allclose(w[0, 1, :2], 0.0, atol=1e-12)
    assert np.allclose(w[0, 0], 0.0, atol=1e-12)
    c0 = counts.copy()                     # no data at (fork, coin): NaN for the data-consistent law only
    c0[0, 0, 1] = 0
    w = level_law_w1(solver, grid, probs, q0, pi, 0, c0, t.valid[0])
    assert np.isnan(w[0, 1]).all() and np.isfinite(w[0, 0]).all()
    assert np.isfinite(level_law_w1(solver, grid, probs, q0, pi, 0, None, t.valid[0])).all()
    v = t.valid[0].copy()                  # an invalid action: NaN under both models
    v[1] = False
    assert np.isnan(level_law_w1(solver, grid, probs, q0, pi, 0, None, v)[0, 1]).all()


def test_warm_up_w1_is_recorded_for_the_learned_arm():
    t = task_B2("a")
    W = 20
    out = run_control(t, "learned", [1, 8, 1, 8], 0.05, [0, 0, 1, 1], n_episodes=W + 10, warmup=W)
    assert out["warm_levels"].shape == (4, 2, 8, 101) and out["warm_levels"].dtype == np.float32
    assert out["warm_w1"].shape == (4, 2, 8) and out["warm_w1_model"].shape == (4, 2, 8)
    assert np.isfinite(out["warm_w1"]).all() and np.isfinite(out["warm_w1_model"]).all()
    assert np.allclose(out["warm_levels"].sum(-1), 1.0, atol=1e-5)
    # the warm-up is uniform for every k: one seed gives the same levels and distances at every depth (up to the
    # rounding of batched matrix products, which may depend on the row position)
    for key in ("warm_levels", "warm_w1", "warm_w1_model"):
        for i, j in ((0, 1), (2, 3)):
            assert np.allclose(out[key][i], out[key][j], rtol=0, atol=1e-9), key
    # the safe path is deterministic and fully tried after the warm-up: both models give the same law there
    assert np.allclose(out["warm_w1"][:, 0], out["warm_w1_model"][:, 0])
    assert "warm_w1" not in run_control(t, "oracle", 4, 0.05, [0], n_episodes=30, warmup=W)
    assert "warm_w1" not in run_control(t, "learned", 4, 0.05, [0], n_episodes=30)


# --------------------------------------------------------------------------------------------------------------------
# run_partB: names, options, compact files
# --------------------------------------------------------------------------------------------------------------------

def _p(*argv):
    return rb.parse(["--out", "o", "--raw", "r", *argv])


def test_run_partB_untagged_names_are_the_registered_names():
    a1, a2, a3 = _p("--measure", "1"), _p("--measure", "2"), _p("--measure", "3")
    assert rb.m1_name(10, a1) == "m1_N10" and rb.m1_name(20, a1) == "m1_N20"
    assert rb.m2_name("learned", 10, 0.05, a2) == "m2_learned_N10_T0p05"
    assert rb.m2_name("count", 40, 0.2, a2) == "m2_count_N40_T0p2"
    assert rb.m2_name("oracle", 20, 0.02, a2) == "m2_oracle_N20_T0p02"
    assert rb.m3_name("a", "learned", a3) == "m3_B2a_learned" and rb.m3_name("b", "exploiter", a3) == "m3_B2b_exploiter"
    u = _p("--measure", "2", "--level-init", "uniform")
    assert rb.m2_name("learned", 10, 0.05, u) == "m2_learned_N10_T0p05_uniform"
    assert rb.m2_name("oracle", 10, 0.05, u) == "m2_oracle_N10_T0p05"
    for a in (a1, a2, a3):
        assert a.tag is None and rb.non_default_options(a) == [] and rb._mech_meta(a) == {}
    assert a3.k == [1, 2, 4] and a3.warmup == 200 and a2.warmup == 0


def test_run_partB_tag_rules():
    a = _p("--measure", "3", "--q-step", "1/n", "--tag", "q1n")
    assert rb.m3_name("a", "exploiter", a) == "m3_B2a_exploiter_q1n"
    assert rb._mech_meta(a) == dict(tag="q1n", q_step="1/n", level_step=None, fixed_q_target="none", n_cand=4,
                                    eval_n_cand=4)
    a = _p("--measure", "1", "--fixed-q-target", "exact", "--level-step", "0.01", "--tag", "fz001")
    assert rb.m1_name(10, a) == "m1_N10_fz001" and rb.non_default_options(a) == ["level_step", "fixed_q_target"]
    a = _p("--measure", "2", "--n-cand", "16", "--tag", "nc16")
    assert rb.m2_name("learned", 10, 0.2, a) == "m2_learned_N10_T0p2_nc16" and rb._mech_meta(a)["n_cand"] == 16
    a = _p("--measure", "3", "--warmup", "1000", "--tag", "w1000")      # a tag may also mark an existing option
    assert rb.m3_name("a", "learned", a) == "m3_B2a_learned_w1000"
    bad = (["--measure", "3", "--q-step", "1/n"], ["--measure", "2", "--n-cand", "16"],
           ["--measure", "1", "--level-step", "0.01"], ["--measure", "1", "--fixed-q-target", "exact"],
           ["--measure", "2", "--fixed-q-target", "exact", "--tag", "x"],
           ["--measure", "1", "--n-cand", "16", "--tag", "x"], ["--measure", "3", "--n-cand", "3", "--tag", "x"],
           ["--measure", "3", "--tag", "a/b"], ["--measure", "3", "--k", "9"],
           ["--measure", "3", "--level-step", "0", "--tag", "x"])
    for argv in bad:
        with pytest.raises(SystemExit):
            _p(*argv)


def test_block_helpers():
    x = np.arange(50).reshape(2, 25)
    want = np.stack([x[:, :10].sum(1), x[:, 10:].sum(1)], 1)        # the last block keeps the remainder
    assert np.array_equal(rb.block_sums(x, 10, 2), want)
    share = np.array([[0.5, 1.0, 0.0, 0.25]])
    ep_len = np.array([[1] * 10 + [3] * 10 + [2] * 10 + [1] * 10])   # 40 episodes, blocks of 10
    got = rb.coarse_run_share(share, ep_len, 10, coarse=20)
    assert np.allclose(got, [[(0.5 * 10 + 1.0 * 30) / 40, (0.0 * 20 + 0.25 * 10) / 30]])
    assert rb.coarse_run_share(share, ep_len, 10, coarse=30).shape == (1, 1)


def _run(out, raw, *argv):
    assert rb.main(["--out", str(out), "--raw", str(raw), *argv]) == 0


def test_end_to_end_tiny_runs_and_analysis(tmp_path):
    """Tiny versions of every planned run, a second default run that must reproduce the first, the new compact
    arrays against the raw arrays, and the analysis script on the result."""
    ref, new, raw, tab = tmp_path / "ref", tmp_path / "new", tmp_path / "raw", tmp_path / "tables"
    m1 = ["--measure", "1", "--N", "6", "--p", "0.7", "0.99", "--seeds", "2", "--episodes", "60", "--checkpoints", "2"]
    m2 = ["--measure", "2", "--arms", "exploiter", "learned", "oracle", "--N", "10", "--T", "0.05", "0.2",
          "--seeds", "3", "--episodes", "200"]
    m3 = ["--measure", "3", "--arms3", "exploiter", "learned", "oracle", "--k", "1", "4", "8", "--seeds", "3",
          "--episodes", "40"]
    for argv in (m1, m2, m3 + ["--warmup", "20"]):
        _run(ref, raw / "ref", *argv)
        _run(new, raw / "new", *argv)
    _run(new, raw / "new", *m1, "--fixed-q-target", "exact", "--tag", "fz")
    _run(new, raw / "new", *m1, "--fixed-q-target", "exact", "--level-step", "0.01", "--tag", "fz001")
    _run(new, raw / "new", *m2, "--n-cand", "16", "--tag", "nc16")
    _run(new, raw / "new", *m3, "--warmup", "20", "--n-cand", "16", "--tag", "nc16")
    _run(new, raw / "new", *m3, "--warmup", "20", "--q-step", "1/n", "--tag", "q1n")
    _run(new, raw / "new", *m3, "--warmup", "40", "--tag", "w40")

    # compact arrays against the raw arrays (B2a learned: k 1, 4, 8 x 3 seeds; 60 episodes = 6 blocks)
    z = np.load(new / "m3_B2a_learned.npz")
    r = np.load(raw / "new" / "m3_B2a_learned_raw.npz")
    assert z["q_gap_fork"].shape == (3, 3, 6) and z["coin_count_block"].shape == (3, 3, 6)
    assert z["warm_w1"].shape == (3, 3, 2, 8) and z["warm_w1"].dtype == np.float32
    coin = r["ep_first_action"] == 1
    assert np.array_equal(z["coin_count_block"].reshape(9, 6), coin.reshape(9, 6, 10).sum(-1))
    gap = r["q_snap"][:, :, 0, 1] - r["q_snap"][:, :, 0, 0]
    assert np.array_equal(z["q_gap_fork"].reshape(9, 6), gap)
    assert np.array_equal(z["warm_w1"].reshape(9, 2, 8), r["warm_w1"].astype(np.float32), equal_nan=True)
    assert "tag" not in json.loads(str(z["meta"]))
    mt = json.loads(str(np.load(new / "m3_B2a_exploiter_nc16.npz")["meta"]))
    assert mt["tag"] == "nc16" and mt["n_cand"] == 16 and mt["eval_n_cand"] == 4
    z2 = np.load(new / "m2_learned_N10_T0p05.npz")
    assert z2["choice_mean"].shape == (4, 20) and z2["choice_run_blocks"].shape == (4, 3, 2)
    assert json.loads(str(np.load(new / "m1_N6_fz001.npz")["meta"]))["level_step"] == 0.01

    assert AM.main(["--ref", str(ref), "--new", str(new), "--out", str(tab), "--boot", "200", "--warmup-base", "20",
                    "--warmup-long", "40"]) == 0
    res = json.loads((tab / "mech_tables.json").read_text(encoding="utf-8"))
    rep = res["reproduction"]
    assert len(rep) == 13                                  # m1 1 + m2 3 arms x 2 T + m3 2 variants x 3 arms
    assert all(x["status"] == "identical" for x in rep), [(x["name"], x["status"]) for x in rep]
    preds = res["predictions"]
    assert set(preds) == {"P1.1", "P1.2", "P1.3", "P2.0", "P2.1", "P2.2", "P3.1", "P3.2", "P3.3", "P3.4", "P3.5"}
    for pid, p in preds.items():
        assert p["complete"], (pid, p["notes"])
        assert p["verdict"] in ("supported", "refuted", "undecided", "descriptive"), pid
    assert preds["P2.0"]["verdict"] == "supported"
    assert (tab / "mech_tables.md").read_text(encoding="utf-8").count("\n### P") == 11


# --------------------------------------------------------------------------------------------------------------------
# Analysis script: verdict rules at, above and below each threshold
# --------------------------------------------------------------------------------------------------------------------

def test_verdict_p11():
    assert AM.verdict_p11(24, 30) == "supported" and AM.verdict_p11(23, 30) == "undecided"
    assert AM.verdict_p11(15, 30) == "undecided" and AM.verdict_p11(14, 30) == "refuted"
    assert AM.verdict_p11(8, 10) == "supported" and AM.verdict_p11(5, 10) == "undecided"
    assert AM.verdict_p11(4, 10) == "refuted" and AM.verdict_p11(0, 0) == "undecided"


def test_lockin_seed():
    gap = np.array([0.0, 0.0, -0.06, -0.1, 0.0])           # snapshots after episodes 10 .. 50; warm-up 20
    r = AM.lockin_seed(gap, np.array([5, 5, 1, 0, 0]), 20, 10, 50)
    assert r["snap"] == 2 and r["later"] == 0.0 and r["holds"]
    r = AM.lockin_seed(gap, np.array([5, 5, 1, 1, 0]), 20, 10, 50)
    assert r["later"] == pytest.approx(0.05) and not r["holds"]          # 0.05 is not < 0.05
    assert AM.lockin_seed(np.array([-1.0, 0, 0, 0, 0]), np.zeros(5), 20, 10, 50)["snap"] is None   # in the warm-up
    assert AM.lockin_seed(np.array([0, -0.05, 0, 0, 0]), np.zeros(5), 20, 10, 50)["snap"] is None  # not < -0.05
    r = AM.lockin_seed(np.array([0, -0.06, 0, 0, 0]), np.zeros(5), 20, 10, 50)
    assert r["snap"] == 1 and r["holds"]                     # the snapshot at the end of the warm-up counts


def test_verdict_p12_and_p13():
    assert AM.verdict_p12(0.2, 0.1) == "supported"
    assert AM.verdict_p12(0.2, 0.11) == "undecided" and AM.verdict_p12(0.19, 0.0) == "undecided"
    assert AM.verdict_p12(0.05, 0.0) == "undecided" and AM.verdict_p12(0.049, 0.0) == "refuted"
    assert AM.verdict_p12(0.3, None) == "undecided" and AM.verdict_p12(0.01, None) == "refuted"
    assert AM.describe_p13(0.3) == AM.describe_p13(0.7) == "inside [0.3, 0.7]"
    assert AM.describe_p13(0.29) == AM.describe_p13(0.71) == "outside [0.3, 0.7]"


def test_verdict_p20_p21():
    assert AM.verdict_p20(0.0) == "supported" and AM.verdict_p20(1e-6) == "supported"
    assert AM.verdict_p20(2e-6) == "refuted" and AM.verdict_p20(None) == "undecided"
    assert AM.verdict_p21(0.1, 0.19) == "supported" and AM.verdict_p21(0.1, 0.2) == "undecided"
    assert AM.verdict_p21(0.2, 0.5) == "refuted" and AM.verdict_p21(0.19, 0.5) == "undecided"


def test_verdict_p22():
    def row(d, lo, hi, ex):
        return dict(diff=d, lo=lo, hi=hi, exploiter_diff=ex)
    assert AM.verdict_p22([row(0.1, 0.01, 0.2, 0.0)]) == "supported"           # at the threshold
    assert AM.verdict_p22([row(-0.15, -0.3, -0.01, 0.05)]) == "supported"      # a decrease counts
    assert AM.verdict_p22([row(0.099, 0.01, 0.2, 0.0)]) == "refuted"           # no arm moves by 0.1
    assert AM.verdict_p22([row(0.2, -0.01, 0.4, 0.0)]) == "undecided"          # interval includes 0
    assert AM.verdict_p22([row(0.2, 0.1, 0.3, 0.2)]) == "undecided"            # not more than the exploiter
    assert AM.verdict_p22([row(0.2, 0.1, 0.3, 0.19), row(0.01, -0.1, 0.1, 0.19)]) == "supported"
    assert AM.verdict_p22([row(0.2, 0.1, 0.3, float("nan"))]) == "undecided"   # exploiter change unknown
    assert AM.verdict_p22([]) == "undecided"


def test_verdict_p31():
    assert AM.verdict_p31(0.5, 2.0, 0.10, 0.86) == "supported"                 # at both thresholds
    assert AM.verdict_p31(0.51, 2.0, 0.10, 0.86) == "undecided"
    assert AM.verdict_p31(0.5, 2.0, 0.11, 0.86) == "undecided"
    assert AM.verdict_p31(1.01, 2.0, 0.44, 0.86) == "refuted"                  # both above half the registered
    assert AM.verdict_p31(1.0, 2.0, 0.44, 0.86) == "undecided"                 # small exactly at half
    assert AM.verdict_p31(1.01, 2.0, 0.43, 0.86) == "undecided"                # excess exactly at half
    assert AM.verdict_p31(0.4, 2.0, float("nan"), 0.86) == "undecided"


def test_verdict_p33_p34_p35_and_combine():
    for fn in (AM.verdict_p33, AM.verdict_p34):
        assert fn(-0.2, 0.0) == "supported" and fn(-0.2, 0.01) == "undecided"
        assert fn(0.0, 0.3) == "undecided" and fn(0.01, 0.3) == "refuted"
    assert AM.verdict_p35(0.2, 0.4) == "supported" and AM.verdict_p35(0.19, 0.4) == "undecided"
    assert AM.verdict_p35(0.1, 0.2) == "undecided" and AM.verdict_p35(0.1, 0.19) == "refuted"
    assert AM.combine([]) == "undecided" and AM.combine(["supported", "supported"]) == "supported"
    assert AM.combine(["supported", "undecided"]) == "undecided"
    assert AM.combine(["supported", "refuted"]) == "refuted"


def test_m1_cell_stats_hand_case():
    dz = 0.01
    eg = np.array([[[0.0], [0.02]], [[0.04], [0.005]]])                       # [states 2, actions 2, k 1]
    lg = np.zeros((1, 2, 2, 2, 1))                                            # [p, seeds, states, actions, k]
    lg[0, 0, :, :, 0] = [[0.003, 0.03], [0.04, 0.007]]
    lg[0, 1, :, :, 0] = [[0.005, 0.02], [0.06, 0.009]]
    rec = dict(z=dict(k=np.array([1]), learned_gap=lg, exact_gap=eg[None], proj_gap=eg[None],
                      learned_w1=np.zeros((1, 2, 2, 2, 1))), meta={})
    st = AM.m1_cell_stats(rec, 0, dz)
    assert st["small"][0] == pytest.approx(0.6)                              # median of 0.003 .. 0.009, in spacings
    assert np.allclose(st["small_seed"][0], [0.5, 0.7])
    assert st["excess"][0] == pytest.approx(0.25) and np.allclose(st["excess_seed"][0], [0.25, 0.25])


def test_compare_files():
    def rec(name, meta, **z):
        return dict(name=name, path=name, src="x", meta=meta, z={k: np.asarray(v) for k, v in z.items()})
    meta = dict(measure=3, variant="a", arm="learned", seeds=[0, 1], episodes=40, warmup=20, wall_s=1.0,
                steps_total=5, params=[1.0, 2.0])
    x = np.array([[0.1, np.nan], [0.2, 0.3]], np.float32)
    ref = rec("m3_B2a_learned", meta, params=[1.0, 2.0], seeds=[0, 1], x=x)
    same = rec("m3_B2a_learned", dict(meta, wall_s=9.0), params=[1.0, 2.0], seeds=[0, 1], x=x.copy(), y=[1])
    r = AM.compare_files(same, ref)
    assert r["status"] == "identical" and r["new_only"] == ["y"] and r["clock_fields_ignored"] == ["wall_s"]
    x2 = x.copy()
    x2[1, 1] = 0.30001
    r = AM.compare_files(rec("m3_B2a_learned", meta, params=[1.0, 2.0], seeds=[0, 1], x=x2), ref)
    assert r["status"] == "MISMATCH" and r["mismatched"] == ["x"]
    r = AM.compare_files(rec("m3_B2a_learned", meta, params=[1.0, 2.0], seeds=[0, 1], x=x.astype(np.float64)), ref)
    assert r["status"] == "MISMATCH"                                          # dtype matters
    wide = np.concatenate([x, np.array([[0.5, 0.5]], np.float32)])
    sup = rec("m3_B2a_learned", dict(meta, steps_total=8, params=[1.0, 2.0, 4.0]), params=[1.0, 2.0, 4.0],
              seeds=[0, 1], x=wide)
    assert AM.compare_files(sup, ref)["status"] == "identical (registered depths)"
    other = rec("m3_B2a_learned", dict(meta, warmup=40), params=[1.0, 2.0], seeds=[0, 1], x=x)
    assert AM.compare_files(other, ref)["status"].startswith("not compared")
    m = copy.deepcopy(meta)
    m["numpy"] = "0.0"
    assert AM.compare_files(rec("m3_B2a_learned", m, params=[1.0, 2.0], seeds=[0, 1], x=x), ref)["meta_mismatched"] \
        == ["numpy"]
