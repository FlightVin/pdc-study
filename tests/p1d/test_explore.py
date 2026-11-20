"""Tests for pdc_toy1d.explore (brief p1d-explore; spec: project.md §4.4, §4.5, §5.3, §11 R9; 1-D sketch §8)."""
import dataclasses

import numpy as np
import pytest

from pdc_wdist import categorical, normalize, w1
from pdc_toy1d.explore.agents import (
    ARM_KINDS,
    discovery_commitment,
    evaluate_snapshots,
    run_control,
    run_policy_evaluation,
)
from pdc_toy1d.explore.critic import (
    ExactLevels,
    Grid,
    TabularCritic,
    grid_top_half_mean,
    initial_logits,
    project_affine,
    project_points,
    projected_level_tables,
    softmax,
    top_half_mean,
)
from pdc_toy1d.explore.tasks import exact_q, fixed_right_policy, sample_actions, softmax_policy, task_B, task_B2

# project.md §4.5 (= 1-D sketch §8.6): median gap over all non-terminal (state, action) pairs, task B, gamma = 0.99
TABLE_45 = {
    10: {0.5: (0.089, 0.089, 0.132, 0.181), 0.7: (0.018, 0.033, 0.038, 0.051),
         0.9: (0.002, 0.005, 0.009, 0.009), 0.99: (0.000, 0.000, 0.001, 0.001)},
    20: {0.5: (0.033, 0.033, 0.049, 0.070), 0.7: (0.013, 0.024, 0.028, 0.041),
         0.9: (0.002, 0.004, 0.009, 0.014), 0.99: (0.000, 0.000, 0.001, 0.001)},
}
KS = (1, 2, 4, 8)


# --------------------------------------------------------------------------------------------------------------------
# Reference implementations (independent of the package)
# --------------------------------------------------------------------------------------------------------------------

def _enumerate_level(task, q0, pi, s, a, k, counts=None):
    """Literal Lemma 2.1 path enumeration: list of (prob, value) over all action paths and outcomes.

    With ``counts`` [S, A, O] (data-consistent model): a pair with no count stops the path with gamma^j Q0; a pair
    with counts uses the empirical outcome distribution.
    """
    out = []
    g = task.gamma

    def rec(s, a, j, prob, acc):
        if j == k:
            out.append((prob, acc + g ** j * q0[s, a]))
            return
        if counts is not None and counts[s, a].sum() == 0:
            out.append((prob, acc + g ** j * q0[s, a]))
            return
        for o in range(task.n_outcomes):
            po = task.prob[s, a, o] if counts is None else counts[s, a, o] / counts[s, a].sum()
            if po == 0:
                continue
            s2, r, d = task.next_state[s, a, o], task.reward[s, a, o], task.terminal[s, a, o]
            acc2 = acc + g ** j * r
            if d:
                out.append((prob * po, acc2))
                continue
            for a2 in range(task.n_actions):
                if pi[s2, a2] > 0:
                    rec(s2, a2, j + 1, prob * po * pi[s2, a2], acc2)

    rec(s, a, 0, 1.0, 0.0)
    return out


def _gap_ref(law, share=0.5):
    """The gap of the arithmetic oracle (toyB_exact_spread.py): top-share mean - mean, atom split at the boundary."""
    law = sorted(law, key=lambda x: -x[1])
    mean = sum(p * v for p, v in law)
    rem, top = share, 0.0
    for p, v in law:
        t = min(p, rem)
        top += t * v
        rem -= t
        if rem <= 1e-15:
            break
    return top / share - mean


def _random_policy(rng, task):
    pi = rng.random((task.n_states, task.n_actions)) * task.valid
    return pi / pi.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------------------------------------------------
# Task dynamics
# --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("N", [10, 20, 40])
def test_task_B_dynamics(N):
    t = task_B(N)
    assert t.n_states == N and t.start == 2 and t.step_limit == 4 * N and t.gamma == 0.99
    assert t.terminal_state[0] and t.terminal_state[N - 1] and t.terminal_state.sum() == 2
    assert t.goal_state == N - 1
    for s in range(1, N - 1):
        for a, d in ((0, -1), (1, 1)):
            s2, r, term = t.step(np.array([s]), np.array([a]), np.array([0.3]))
            assert s2[0] == s + d
            assert term[0] == (s + d in (0, N - 1))
            assert r[0] == pytest.approx({0: 0.1, N - 1: 1.0}.get(s + d, 0.0))
    # always right from the start reaches N-1 after N-3 steps; always left reaches 0 after 2 steps
    s, n = np.array([2]), 0
    while not t.terminal_state[s[0]]:
        s, r, term = t.step(s, np.array([1]), np.array([0.0]))
        n += 1
    assert (s[0], n, r[0]) == (N - 1, N - 3, 1.0)


def test_task_B_step_limit_truncates_and_keeps_bootstrap():
    # a deterministic oscillating policy never ends; the evaluation stops at the step limit 4N
    t = task_B(10)
    q = np.zeros((1, 1, t.n_states, 2))
    q[0, 0, 2::2, 1] = 1.0     # even states: right
    q[0, 0, 3::2, 0] = 1.0     # odd states: left  -> 2 <-> 3 forever
    ev = evaluate_snapshots(t, q, np.array([1e-3]), [(1, 2, 3)], n_eps=5)
    assert ev["goal"][0, 0] == 0 and ev["ret"][0, 0] == 0.0
    # training with a short step limit: episodes stop at the limit, not at a terminal state
    t3 = dataclasses.replace(t, step_limit=3)
    out = run_control(t3, "exploiter", 0, 0.2, np.arange(3), n_episodes=60)
    assert out["ep_len"].max() == 3
    trunc = (out["ep_len"] == 3) & ~t.terminal_state[out["ep_end_state"]]
    assert trunc.any()
    # truncation keeps the bootstrap: a non-terminal transition at the limit is updated toward r + gamma * Qt
    c = TabularCritic(t, 1, levels=True, actions=True)
    c.Qt[0, 5, :] = 0.5
    c.update(np.array([True]), np.array([4]), np.array([1]), np.array([0.0]), np.array([5]), np.array([False]),
             np.array([[0, 1, 0, 1]]), np.array([[0.5, 0.5]]))
    assert c.Q[0, 4, 1] == pytest.approx(0.1 * 0.99 * 0.5)
    c2 = TabularCritic(t, 1, levels=False)
    c2.Qt[0, 5, :] = 0.5
    c2.update(np.array([True]), np.array([4]), np.array([1]), np.array([0.0]), np.array([5]), np.array([True]),
              np.array([[0, 1, 0, 1]]), np.array([[0.5, 0.5]]))
    assert c2.Q[0, 4, 1] == 0.0          # terminal: no bootstrap


@pytest.mark.parametrize("variant,hi", [("a", 2.0), ("b", 1.8)])
def test_task_B2_dynamics_and_coin(variant, hi):
    t = task_B2(variant)
    m = t.info["m"]
    assert m == 3 and t.start == 0 and t.coin_action == 1 and t.v_max == 2.0
    assert t.valid[0].all() and not t.valid[1:, 1].any()
    rng = np.random.default_rng(0)
    for first, path_rewards in ((0, {1.0}), (1, {hi, 0.0})):
        n = 20000
        s = np.zeros(n, np.int64)
        a = np.full(n, first)
        total = np.zeros(n)
        for j in range(m):
            s, r, term = t.step(s, a, rng.random(n))
            total += r
            assert term.all() == (j == m - 1) and term.any() == (j == m - 1)
            if j < m - 1:
                assert np.all(r == 0.0)
            a = np.zeros(n, np.int64)
        assert set(np.unique(total)) == path_rewards
        if first == 1:
            assert abs((total == hi).mean() - 0.5) < 0.02
    # the level-k law at the fork contains the coin only for k >= m
    sol = ExactLevels(t)
    q0 = exact_q(t, _random_policy(rng, t))
    pi = softmax_policy(q0, np.full(t.n_states, 0.05), t.valid)
    for k in range(1, 6):
        v, w = sol.laws(q0[None], pi[None], [0], [1], k)
        d = normalize(v[0], w[0])
        assert (d.x.size == 1) == (k < m), (k, d)
        if k >= m:
            assert np.allclose(d.x, [0.0, 0.99 ** 2 * hi]) and np.allclose(d.w, [0.5, 0.5])


# --------------------------------------------------------------------------------------------------------------------
# Projections and the top-half mean
# --------------------------------------------------------------------------------------------------------------------

def test_projection_mass_mean_and_clipping():
    grid = Grid(0.0, 1.0)
    rng = np.random.default_rng(1)
    v = rng.random((50, 7)) * 0.98 + 0.01
    w = rng.random((50, 7))
    w /= w.sum(1, keepdims=True)
    p = project_points(v, w, grid)
    assert np.allclose(p.sum(1), 1.0)
    assert np.allclose(p @ grid.z, (v * w).sum(1))               # the mean is kept inside the support
    assert np.allclose(project_points(np.array([[1.7]]), np.ones((1, 1)), grid)[0, -1], 1.0)   # clipped at v_max
    assert np.allclose(project_points(np.array([[-0.3]]), np.ones((1, 1)), grid)[0, 0], 1.0)   # clipped at v_min
    probs = softmax(rng.normal(size=(50, 3, grid.n)))
    r, g = rng.random(50) * 0.01, np.full(50, 0.99)          # r + 0.99 z stays inside [0, 1]: no clipping
    q = project_affine(probs, r, g, grid)
    assert np.allclose(q.sum(-1), 1.0)
    assert np.allclose(q @ grid.z, r[:, None] + 0.99 * (probs @ grid.z))
    q0 = project_affine(probs, np.full(50, 0.1), np.zeros(50), grid)       # terminal: delta(r)
    assert np.allclose(q0[..., 10], 1.0)


def test_top_half_mean_hand_cases():
    assert top_half_mean([0.0, 1.0], [0.5, 0.5]) == pytest.approx(1.0)
    assert top_half_mean([2.0, 0.0, 1.0], [0.4, 0.3, 0.3]) == pytest.approx((0.4 * 2 + 0.1 * 1) / 0.5)   # split atom
    assert top_half_mean([0.0, 10.0], [0.8, 0.2]) == pytest.approx(4.0)        # Z = 0 (0.8) or 10 (0.2)
    assert top_half_mean([3.0], [1.0]) == pytest.approx(3.0)
    assert top_half_mean([1.0, 1.0, 5.0], [0.25, 0.25, 0.5]) == pytest.approx(5.0)    # boundary exactly at an atom
    assert top_half_mean([0.0, 1.0, 2.0, 3.0], [0.25] * 4) == pytest.approx(2.5)
    # vectorised, agrees with the oracle script's rule and with the grid reader
    rng = np.random.default_rng(2)
    grid = Grid(0.0, 1.0)
    for _ in range(50):
        m = rng.integers(1, 12)
        v, w = rng.random(m), rng.random(m)
        w /= w.sum()
        assert top_half_mean(v, w) - (v * w).sum() == pytest.approx(_gap_ref(list(zip(w, v))), abs=1e-12)
    p = softmax(rng.normal(size=(20, grid.n)) * 3)
    assert np.allclose(grid_top_half_mean(p, grid), top_half_mean(np.broadcast_to(grid.z, p.shape), p))


# --------------------------------------------------------------------------------------------------------------------
# Exact level-k laws
# --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("make", [lambda: task_B(6), lambda: task_B(9), lambda: task_B2("b")])
def test_exact_levels_equal_path_enumeration(make):
    t = make()
    rng = np.random.default_rng(3)
    sol = ExactLevels(t)
    for _ in range(3):
        q0 = rng.random((t.n_states, t.n_actions))
        pi = _random_policy(rng, t)
        for k in range(0, 9):
            for s in t.nonterminal_states:
                for a in np.flatnonzero(t.valid[s]):
                    v, w = sol.laws(q0[None], pi[None], [s], [a], k)
                    ref = _enumerate_level(t, q0, pi, s, a, k)
                    assert len(ref) <= 2 ** k * t.n_outcomes
                    d_ref = normalize([x for _, x in ref], [p for p, _ in ref])
                    d = normalize(v[0], w[0])
                    assert np.allclose(d.x, d_ref.x, atol=1e-12) and np.allclose(d.w, d_ref.w, atol=1e-12)


def _random_counts(rng, task, p_visit):
    """Outcome counts of a fictitious agent: each valid non-terminal pair taken with probability p_visit."""
    c = np.zeros(task.prob.shape, dtype=np.int64)
    for s in task.nonterminal_states:
        for a in np.flatnonzero(task.valid[s]):
            if rng.random() < p_visit:
                n = rng.integers(1, 6)
                c[s, a] = rng.multinomial(n, task.prob[s, a])
    return c


@pytest.mark.parametrize("make", [lambda: task_B(7), lambda: task_B2("a"), lambda: task_B2("b")])
def test_data_consistent_levels_equal_path_enumeration(make):
    t = make()
    rng = np.random.default_rng(13)
    sol = ExactLevels(t)
    for trial in range(6):
        counts = _random_counts(rng, t, 0.6)
        q0 = rng.random((t.n_states, t.n_actions))
        if trial % 2:            # the training case: Q0 keeps its initial value 0 on pairs never taken (compact path)
            q0 = np.where(counts.sum(-1) > 0, q0, 0.0)
        pi = _random_policy(rng, t)
        for k in (0, 1, 2, 3, 4, 8):
            for s in t.nonterminal_states:
                for a in np.flatnonzero(t.valid[s]):
                    v, w = sol.laws(q0[None], pi[None], [s], [a], k, counts[None])
                    ref = _enumerate_level(t, q0, pi, s, a, k, counts)
                    d_ref = normalize([x for _, x in ref], [p for p, _ in ref])
                    d = normalize(v[0], w[0])
                    assert np.allclose(d.x, d_ref.x, atol=1e-12) and np.allclose(d.w, d_ref.w, atol=1e-12)


@pytest.mark.parametrize("make", [lambda: task_B(10), lambda: task_B2("b")])
def test_data_consistent_oracle_before_any_visit_scores_q0(make):
    t = make()
    rng = np.random.default_rng(14)
    sol = ExactLevels(t)
    q0 = rng.random((t.n_states, t.n_actions))
    pi = _random_policy(rng, t)
    zero = np.zeros((1,) + t.prob.shape)
    for k in KS:
        for s in t.nonterminal_states:
            for a in np.flatnonzero(t.valid[s]):
                top, mean = sol.stats(q0[None], pi[None], [s], [a], k, zero)
                assert top[0] == pytest.approx(q0[s, a], abs=1e-12) and mean[0] == pytest.approx(q0[s, a], abs=1e-12)
    # the arm itself: at the first step every candidate's score is Q0 (0 at init), so it acts like the exploiter
    from pdc_toy1d.explore.agents import _Scorer
    c = TabularCritic(t, 3, levels=False)
    c.Q[:] = rng.random(c.Q.shape)
    sc = _Scorer(t, "oracle", np.array([1, 4, 8]), np.full(3, 0.2), c)
    s = np.array([t.start] * 3)
    score, gap = sc.scores(s, c.Q[c.ridx, s])
    assert np.allclose(score, c.Q[c.ridx, s]) and np.allclose(gap, 0.0)


@pytest.mark.parametrize("make", [lambda: task_B(10), lambda: task_B2("a"), lambda: task_B2("b")])
def test_data_consistent_oracle_after_full_exploration_equals_true_model(make):
    t = make()
    rng = np.random.default_rng(15)
    sol = ExactLevels(t)
    q0 = rng.random((t.n_states, t.n_actions))
    pi = _random_policy(rng, t)
    counts = np.zeros(t.prob.shape, dtype=np.int64)
    for s in t.nonterminal_states:
        for a in np.flatnonzero(t.valid[s]):
            counts[s, a] = np.rint(t.prob[s, a] * 4 * rng.integers(1, 5))   # empirical frequencies = true ones
    for k in KS:
        for s in t.nonterminal_states:
            for a in np.flatnonzero(t.valid[s]):
                d1 = normalize(*[x[0] for x in sol.laws(q0[None], pi[None], [s], [a], k, counts[None])])
                d0 = normalize(*[x[0] for x in sol.laws(q0[None], pi[None], [s], [a], k)])
                assert np.allclose(d1.x, d0.x, atol=1e-12) and np.allclose(d1.w, d0.w, atol=1e-12)


def test_exact_levels_batched_k_matches_single_k():
    t = task_B(12)
    rng = np.random.default_rng(4)
    sol = ExactLevels(t)
    q0 = rng.random((5, t.n_states, 2))
    pi = np.stack([_random_policy(rng, t) for _ in range(5)])
    s0, a0, k = np.array([2, 5, 10, 1, 7]), np.array([0, 1, 1, 0, 1]), np.array([1, 8, 2, 4, 0])
    top, mean = sol.stats(q0, pi, s0, a0, k)
    for i in range(5):
        t1, m1 = sol.stats(q0[i:i + 1], pi[i:i + 1], s0[i:i + 1], a0[i:i + 1], k[i])
        assert top[i] == pytest.approx(t1[0], abs=1e-12) and mean[i] == pytest.approx(m1[0], abs=1e-12)


def test_exact_level_law_matches_monte_carlo():
    """Exact level-k law vs brute-force Monte Carlo of Lemma 2.1 on a tiny case (B with N = 6; B2a with the coin)."""
    rng = np.random.default_rng(5)
    n = 200_000
    for t, s, a in ((task_B(6), 2, 1), (task_B(6), 3, 0), (task_B2("a"), 0, 1)):
        q0 = rng.random((t.n_states, 2))
        pi = _random_policy(rng, t)
        sol = ExactLevels(t)
        for k in (1, 2, 4):
            ss = np.full(n, s)
            aa = np.full(n, a)
            acc = np.zeros(n)
            alive = np.ones(n, bool)
            for j in range(k):
                s2, r, term = t.step(ss, aa, rng.random(n))
                acc += np.where(alive, t.gamma ** j * r, 0.0)
                alive_next = alive & ~term
                a2 = sample_actions(pi[s2], rng.random((n, 1)))[:, 0]
                ss = np.where(alive_next, s2, ss)
                aa = np.where(alive_next, a2, aa)
                alive = alive_next
            acc += np.where(alive, t.gamma ** k * q0[ss, aa], 0.0)
            v, w = sol.laws(q0[None], pi[None], [s], [a], k)
            ex = normalize(v[0], w[0])
            assert w1(ex, normalize(acc, np.full(n, 1.0 / n))) < 0.01
            assert top_half_mean(v[0], w[0]) == pytest.approx(top_half_mean(acc, np.full(n, 1.0 / n)), abs=0.01)


@pytest.mark.parametrize("N", [10, 20])
def test_table_45_reproduced_to_3_decimals(N):
    t = task_B(N)
    sol = ExactLevels(t)
    nt = t.nonterminal_states
    s0, a0 = np.repeat(nt, 2), np.tile([0, 1], nt.size)
    B = s0.size
    for p, row in TABLE_45[N].items():
        pi = fixed_right_policy(t, p)
        q = exact_q(t, pi)
        for k, want in zip(KS, row):
            top, mean = sol.stats(np.broadcast_to(q, (B,) + q.shape), np.broadcast_to(pi, (B,) + pi.shape), s0, a0, k)
            assert f"{np.median(top - mean):.3f}" == f"{want:.3f}", (N, p, k)


def test_exact_q_matches_level_mean():
    t = task_B(10)
    pi = fixed_right_policy(t, 0.7)
    q = exact_q(t, pi)
    sol = ExactLevels(t)
    for k in KS:
        top, mean = sol.stats(q[None], pi[None], [4], [1], k)
        assert mean[0] == pytest.approx(q[4, 1], abs=1e-12)      # every level has mean Q^pi (sketch §8.6)


# --------------------------------------------------------------------------------------------------------------------
# Learning
# --------------------------------------------------------------------------------------------------------------------

def test_initial_levels():
    grid = Grid(0.0, 1.0)
    p = softmax(initial_logits(grid, "delta0"))
    assert p[0] == pytest.approx(0.99) and p.sum() == pytest.approx(1.0)
    assert np.allclose(softmax(initial_logits(grid, "uniform")), 1.0 / grid.n)


def test_learned_levels_match_oracle_after_long_policy_evaluation():
    """After long policy evaluation the learned levels are close (small W1) to the oracle's exact level-k law.

    The floor is set by the sampling noise of the targets (4 next actions per update, step 0.1): about 0.025 in W1
    for level 1 here (measured 2026-11-19), so the bound is 0.04 on the median and 0.08 on the maximum over (s, a);
    the initial levels are 10x further away.
    """
    t = task_B(6)
    grid = Grid.for_task(t)
    p = 0.6
    pi = fixed_right_policy(t, p)
    out = run_policy_evaluation(t, pi[None].repeat(2, 0), np.arange(2), n_episodes=10000)
    sol = ExactLevels(t)
    q_true = exact_q(t, pi)
    proj = projected_level_tables(t, q_true, pi, grid)
    init = categorical(grid.z, softmax(initial_logits(grid)))
    for r in range(2):
        assert np.abs(out["Q"][r][t.nonterminal_states] - q_true[t.nonterminal_states]).max() < 0.03
        for kk, k in enumerate(KS):
            W_or, W_pr, W_0 = [], [], []
            for s in t.nonterminal_states:
                for a in (0, 1):
                    v, w = sol.laws(out["Q"][r][None], pi[None], [s], [a], k)      # oracle: current pi, learned Q0
                    ex = normalize(v[0], w[0])
                    lp = categorical(grid.z, out["levels"][r, s, a, kk])
                    W_or.append(w1(lp, ex))
                    W_pr.append(w1(lp, categorical(grid.z, proj[k - 1, s, a])))
                    W_0.append(w1(init, ex))
            print(f"seed {r} k={k}: W1(learned, oracle) median {np.median(W_or):.4f} max {np.max(W_or):.4f}; "
                  f"W1(learned, projected) median {np.median(W_pr):.4f}; W1(initial, oracle) median {np.median(W_0):.3f}")
            assert np.median(W_or) < 0.04 and np.max(W_or) < 0.08, (r, k, np.median(W_or), np.max(W_or))
            assert np.median(W_pr) < 0.04, (r, k, np.median(W_pr))
            assert np.median(W_or) < 0.1 * np.median(W_0)


def test_projected_fixed_point_is_close_to_exact():
    t = task_B(10)
    grid = Grid.for_task(t)
    pi = fixed_right_policy(t, 0.5)
    q = exact_q(t, pi)
    proj = projected_level_tables(t, q, pi, grid)
    sol = ExactLevels(t)
    for k in KS:
        for s in t.nonterminal_states:
            for a in (0, 1):
                v, w = sol.laws(q[None], pi[None], [s], [a], k)
                d = categorical(grid.z, proj[k - 1, s, a])
                assert abs((proj[k - 1, s, a] @ grid.z) - q[s, a]) < 1e-9     # the projection keeps the mean
                assert w1(d, normalize(v[0], w[0])) < grid.dz                  # within one atom spacing


def test_actions_only_with_deterministic_pi_equals_q0():
    t = task_B(8)
    pi = fixed_right_policy(t, 1.0)
    # exact recursion: U_k = r + gamma * TopHalf_{pi(s')} U_(k-1)(s', .) collapses to Q^pi for a deterministic pi
    q = exact_q(t, pi)
    U = q.copy()
    for _ in range(8):
        top = top_half_mean(U[t.next_state[..., 0]], pi[t.next_state[..., 0]])
        U = t.reward[..., 0] + t.gamma * (~t.terminal[..., 0]) * top
        assert np.allclose(U[t.nonterminal_states], q[t.nonterminal_states], atol=1e-12)
    # learned: the chain trained with the critic equals the learned Q0
    out = run_policy_evaluation(t, pi[None], np.arange(1), n_episodes=3000, actions=True)
    nt = t.nonterminal_states
    assert np.abs(out["U"][0][nt] - out["Q"][0][nt][..., None]).max() < 1e-6
    assert np.abs(out["Q"][0][nt] - q[nt]).max() < 1e-3


# --------------------------------------------------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------------------------------------------------

ARM_PARAMS = {"exploiter": [0], "egreedy": [0], "count": [0.01, 0.1], "learned": [1, 2, 4, 8],
              "oracle": [1, 2, 4, 8], "oracle_model": [1, 2, 4, 8], "actions": [1, 2, 4, 8]}


@pytest.mark.parametrize("kind", ARM_KINDS)
@pytest.mark.parametrize("make", [lambda: task_B(10), lambda: task_B2("a")])
def test_each_arm_runs_50_episodes(kind, make):
    t = make()
    params = np.repeat(ARM_PARAMS[kind], 2)
    temps = np.tile([0.05, 0.2], len(ARM_PARAMS[kind]))
    seeds = np.arange(params.size)
    out = run_control(t, kind, params, temps, seeds, n_episodes=50)
    R = params.size
    assert out["ep_end_state"].shape == (R, 50) and out["eval_goal"].shape == (R, 5)
    assert np.all(out["ep_len"] >= 1) and np.all(out["ep_len"] <= t.step_limit)
    assert np.all(np.isfinite(out["ep_return"])) and np.all(out["eval_goal"] <= 20) and np.all(out["eval_coin"] <= 20)
    assert np.all(np.isfinite(out["disagree_block"]))
    assert np.isfinite(out["gap_block"]).all() == (kind in ("learned", "oracle", "oracle_model", "actions"))
    if kind == "exploiter":
        assert np.all(out["disagree_block"] == 0)


def test_runs_do_not_depend_on_batch_composition():
    t = task_B(10)
    a = run_control(t, "oracle", [2, 4], [0.2, 0.2], [0, 1], n_episodes=30)
    b = run_control(t, "oracle", [4], [0.2], [1], n_episodes=30)
    for key in ("ep_end_state", "ep_len", "eval_goal", "eval_return"):
        assert np.array_equal(a[key][1], b[key][0]), key


def test_b2_level_explorer_takes_coin_for_k_ge_m():
    """After the warm-up, the oracle explorers with k >= m see the coin's top half (0.99^2 * 1.8) at the fork and take
    the coin path more often than with k < m, which sees only Q0."""
    t = task_B2("b")
    W = 200
    share = {}
    for kind in ("oracle", "oracle_model"):
        for k in (1, 4):
            out = run_control(t, kind, k, 0.05, np.arange(8), n_episodes=W + 400, warmup=W)
            share[kind, k] = (out["ep_first_action"][:, W:] == 1).mean()
    print("coin shares after warm-up:", share)
    for kind in ("oracle", "oracle_model"):
        # best of 4 can pick the coin only when pi proposes it (pi(coin) is about 0.07-0.12 at T = 0.05); measured
        # 2026-11-20: k=4 0.249, k=1 0.058 (8 seeds, 400 post-warm-up episodes)
        assert share[kind, 4] > 0.15 and share[kind, 4] > share[kind, 1] + 0.1, share


def test_warmup_is_uniform_and_shared_across_arms():
    """During the warm-up every arm takes the same uniform fork actions (common random numbers); after it, the arm's
    rule takes over."""
    t = task_B2("b")
    W = 200
    firsts = [run_control(t, kind, p, 0.05, np.arange(6), n_episodes=W + 50, warmup=W)["ep_first_action"]
              for kind, p in (("exploiter", 0), ("oracle", 4), ("learned", 4), ("actions", 2))]
    for f in firsts[1:]:
        assert np.array_equal(f[:, :W], firsts[0][:, :W])
    share = (firsts[0][:, :W] == 1).mean()
    assert abs(share - 0.5) < 0.05, share


# --------------------------------------------------------------------------------------------------------------------
# Discovery and commitment (censoring)
# --------------------------------------------------------------------------------------------------------------------

def test_discovery_and_commitment_censoring():
    E, V = 100, 10
    reached = np.zeros((5, E), bool)
    goal = np.zeros((5, V), int)
    # run 0: discovered in episode 15 (1-based), evaluation after 20 episodes reaches 17/20, after 30: 18/20
    reached[0, 14] = True
    goal[0, 1], goal[0, 2] = 17, 18
    # run 1: never discovered (an evaluation success before discovery must not count)
    goal[1, :] = 20
    # run 2: discovered in episode 1; never committed
    reached[2, 0] = True
    goal[2, :] = 17
    # run 3: discovered in episode 41; the evaluation at 40 (before discovery) is ignored; committed at 50
    reached[3, 40:] = True
    goal[3, 3:] = 20
    # run 4: discovered in the last episode; the evaluation after it reaches 20/20
    reached[4, 99] = True
    goal[4, 9] = 20
    d = discovery_commitment(reached, goal, eval_every=10, eval_episodes=20)
    assert d["disc_time"].tolist() == [15, 100, 1, 41, 100]
    assert d["disc_event"].tolist() == [True, False, True, True, True]
    assert d["commit_time"].tolist() == [15, 0, 99, 9, 0]
    assert d["commit_event"].tolist() == [True, False, False, True, True]
    assert d["t2c_time"].tolist() == [30, 100, 100, 50, 100]
    assert d["t2c_event"].tolist() == [True, False, False, True, True]


def test_kaplan_meier_median():
    from pdc_toy1d.explore.analyze_partB import km_curve, km_median, km_median_batch
    # no censoring: the KM median is the lower sample median (smallest t with S(t) <= 0.5)
    assert km_median([5, 1, 3, 2], [True] * 4) == 2
    assert km_median([1, 2, 3], [True] * 3) == 2
    # censoring keeps the run in the risk set until its time: S = 1 - 1/4 after t=1; censored at 2; then 2 at risk
    # at t=3: S = 0.75 * (1 - 1/2) = 0.375 -> median 3
    assert km_median([1, 2, 3, 4], [True, False, True, True]) == 3
    # never reaches 0.5: infinite (reported as censored at the cap)
    assert np.isinf(km_median([10, 2000, 2000, 2000], [True, False, False, False]))
    # agrees with the explicit KM curve on random censored data, ties included
    rng = np.random.default_rng(6)
    for _ in range(200):
        n = rng.integers(1, 30)
        t = rng.integers(1, 15, n)
        e = rng.random(n) < 0.7
        ts, S = km_curve(t, e)
        below = ts[S <= 0.5 + 1e-12]
        want = below[0] if below.size else np.inf
        assert km_median(t, e) == want
    tt = rng.integers(1, 15, (7, 12))
    ee = rng.random((7, 12)) < 0.6
    assert np.array_equal(km_median_batch(tt, ee), [km_median(a, b) for a, b in zip(tt, ee)])
