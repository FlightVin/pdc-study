"""Tests for the Part A heads, learners and run driver (brief p1d-learn; project.md §5.2, §5.4 step P1.3).

Run on the cluster only: ``scripts/study2/devrun.sh learn 'JAX_PLATFORMS=cpu python -m pytest -q tests/p1d/test_heads_learn.py'``.
"""
import json
import os
import time

import numpy as np
import pytest

from pdc_wdist import categorical, histogram, point, quantiles, summary, w1
from pdc_toy1d.chain import make_variant, true_values
from pdc_toy1d.gt import level_k_laws
from pdc_toy1d.heads import (
    KAPPA,
    LEARNERS,
    N_ATOMS,
    N_QUANT,
    Support,
    build_targets,
    c51_atoms,
    c_m_scale,
    count_below_np,
    head_law,
    hl_encode,
    make_support,
    pc51_direction,
    project_np,
    qr_grad_dense,
    qr_grad_np,
    qr_loss_dense,
    quantile_taus,
    two_hot_np,
)
from pdc_toy1d.run_partA import LawRef, checkpoints, pred_law
from pdc_toy1d.tabular import make_stream, train_tabular

SUP = make_support("C")


# --------------------------------------------------------------------------------------------------------------------
# C51 projection
# --------------------------------------------------------------------------------------------------------------------

def test_projection_conserves_mass_and_mean_inside():
    rng = np.random.default_rng(1)
    atoms = rng.uniform(SUP.vmin, SUP.vmax, size=(50, 37))
    probs = rng.dirichlet(np.ones(37), size=50)
    q, clipped = project_np(SUP, atoms, probs)
    assert q.shape == (50, N_ATOMS)
    assert np.all(q >= 0)
    np.testing.assert_allclose(q.sum(-1), 1.0, atol=1e-12)
    np.testing.assert_allclose(q @ SUP.z, np.sum(atoms * probs, -1), atol=1e-12)
    np.testing.assert_array_equal(clipped, 0.0)
    # the C51 target r + gamma z under a law p, when every shifted atom stays inside
    p = rng.dirichlet(np.ones(N_ATOMS), size=20)
    r = rng.uniform(-0.1, 0.1, size=20)
    disc = np.full(20, 0.9)
    q, clipped = project_np(SUP, c51_atoms(SUP, r, disc), p)
    np.testing.assert_allclose(q.sum(-1), 1.0, atol=1e-12)
    np.testing.assert_allclose(q @ SUP.z, r + 0.9 * (p @ SUP.z), atol=1e-12)
    np.testing.assert_array_equal(clipped, 0.0)


def test_projection_terminal_case_is_two_hot_of_reward():
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.ones(N_ATOMS), size=8)
    r = rng.uniform(-1.2, 1.2, size=8)
    disc = np.zeros(8)                                   # d = 1: gamma (1 - d) = 0
    q, _ = project_np(SUP, c51_atoms(SUP, r, disc), p)
    q2, _ = two_hot_np(SUP, r)
    np.testing.assert_allclose(q, q2, atol=1e-12)
    # two-hot puts all mass on the two neighbours, linearly
    y = SUP.z[40] + 0.25 * SUP.dz
    q3, _ = two_hot_np(SUP, np.array([y]))
    assert np.count_nonzero(q3) == 2
    np.testing.assert_allclose(q3[0, 40], 0.75, atol=1e-12)
    np.testing.assert_allclose(q3[0, 41], 0.25, atol=1e-12)
    q4, _ = two_hot_np(SUP, np.array([SUP.z[17]]))       # exactly on an atom: one-hot
    np.testing.assert_allclose(q4[0, 17], 1.0, atol=1e-9)
    # terminal transitions through build_targets: QR samples all equal r, MSE target r
    dims = {"mse": 1, "qr": N_QUANT, "c51": N_ATOMS}
    for name in ("mse", "qr", "c51"):
        nxt = [np.ones((3, dims[name]))]
        t, _ = build_targets(LEARNERS[name], SUP, nxt, np.array([0.3, -0.4, 1.0]), np.zeros(3))
        if name == "mse":
            np.testing.assert_allclose(t[0], [0.3, -0.4, 1.0])
        elif name == "qr":
            np.testing.assert_allclose(t[0], np.repeat([[0.3], [-0.4], [1.0]], N_QUANT, axis=1))
        else:
            np.testing.assert_allclose(t[0], two_hot_np(SUP, np.array([0.3, -0.4, 1.0]))[0], atol=1e-12)


def test_projection_clips_at_both_ends_and_records_mass():
    atoms = np.array([[-3.0, -1.5, 0.0, 1.5, 2.0]])
    probs = np.array([[0.1, 0.2, 0.3, 0.15, 0.25]])
    q, clipped = project_np(SUP, atoms, probs)
    np.testing.assert_allclose(q[0, 0], 0.3, atol=1e-12)       # -3 clipped to vmin, plus the atom at vmin
    np.testing.assert_allclose(q[0, -1], 0.4, atol=1e-12)      # 2 clipped to vmax, plus the atom at vmax
    np.testing.assert_allclose(q[0, 50], 0.3, atol=1e-12)
    np.testing.assert_allclose(q.sum(), 1.0, atol=1e-12)
    np.testing.assert_allclose(clipped, [0.35], atol=1e-12)    # only the strictly outside atoms count
    # the C51 target of a large reward: shifted atoms beyond vmax
    p = np.full((1, N_ATOMS), 1.0 / N_ATOMS)
    q, clipped = project_np(SUP, c51_atoms(SUP, np.array([1.0]), np.array([0.9])), p)
    expect_out = np.mean(1.0 + 0.9 * SUP.z > SUP.vmax)
    np.testing.assert_allclose(clipped, [expect_out], atol=1e-12)
    assert q[0, -1] >= expect_out


def test_projection_jax_matches_numpy():
    import jax.numpy as jnp
    from pdc_toy1d.mlp import project_jax
    rng = np.random.default_rng(3)
    atoms = rng.uniform(-2.0, 2.0, size=(4, 6, N_ATOMS))
    probs = rng.dirichlet(np.ones(N_ATOMS), size=(4, 6))
    q_np, c_np = project_np(SUP, atoms, probs)
    q_j, c_j = project_jax(SUP, jnp.asarray(atoms, jnp.float32), jnp.asarray(probs, jnp.float32))
    np.testing.assert_allclose(np.asarray(q_j), q_np, atol=2e-6)
    np.testing.assert_allclose(np.asarray(c_j), c_np, atol=2e-6)


# --------------------------------------------------------------------------------------------------------------------
# HL-Gauss
# --------------------------------------------------------------------------------------------------------------------

def test_hl_encoding_mean_inside_and_inward_bias_at_edge():
    sig = SUP.sigma
    y = np.linspace(SUP.vmin + 6 * sig, SUP.vmax - 6 * sig, 997)
    q, out = hl_encode(SUP, y)
    np.testing.assert_allclose(q.sum(-1), 1.0, atol=1e-12)
    assert not np.any(out)
    np.testing.assert_allclose(q @ SUP.centres, y, atol=1e-6)
    # near the edge the renormalised (truncated) Gaussian pulls the mean inward
    for yy, side in ((SUP.vmax, -1), (SUP.vmax - 0.5 * sig, -1), (SUP.vmin, 1), (SUP.vmin + 0.5 * sig, 1)):
        m = (hl_encode(SUP, np.array([yy]))[0] @ SUP.centres)[0]
        assert side * (m - yy) > 0.2 * sig, (yy, m)
    m_edge = (hl_encode(SUP, np.array([SUP.vmax]))[0] @ SUP.centres)[0]
    assert SUP.vmax - m_edge > 0.5 * sig
    # targets beyond the support are clipped into it
    q1, o1 = hl_encode(SUP, np.array([SUP.vmax + 3.0, SUP.vmin - 7.0]))
    q2, _ = hl_encode(SUP, np.array([SUP.vmax, SUP.vmin]))
    np.testing.assert_allclose(q1, q2, atol=1e-15)
    assert np.all(o1)


def test_hl_encoding_jax_matches_numpy():
    import jax.numpy as jnp
    from jax.scipy.special import ndtr
    y = np.linspace(-1.7, 1.7, 41)
    q_np, _ = hl_encode(SUP, y)
    q_j, _ = hl_encode(SUP, jnp.asarray(y, jnp.float32), jnp, ndtr)
    np.testing.assert_allclose(np.asarray(q_j), q_np, atol=1e-5)


# --------------------------------------------------------------------------------------------------------------------
# Preconditioned C51
# --------------------------------------------------------------------------------------------------------------------

def test_pc51_direction_equals_c_m_CtC_and_c_m_is_reproducible():
    m = N_ATOMS
    C = np.tril(np.ones((m, m)))                     # C_ij = 1 if i >= j
    rng = np.random.default_rng(4)
    p = rng.dirichlet(np.ones(m), size=5)
    q = rng.dirichlet(np.ones(m), size=5)
    c_m = c_m_scale(m)
    expect = c_m * (C.T @ C @ (p - q).T).T
    np.testing.assert_allclose(pc51_direction(p, q, c_m), expect, rtol=1e-12, atol=1e-15)
    # c_m is reproducible: recompute from scratch (not the cache) with the same rule
    r = np.random.default_rng(0)
    P = r.dirichlet(np.ones(m), size=10_000)
    Q = r.dirichlet(np.ones(m), size=10_000)
    D = P - Q
    ref = np.mean(np.linalg.norm(D, axis=1)) / np.mean(np.linalg.norm(D @ (C.T @ C).T, axis=1))
    assert c_m == pytest.approx(ref, rel=1e-12)
    assert c_m_scale.__wrapped__(m) == c_m
    print(f"c_m(101) = {c_m:.10g}; c_m(51) = {c_m_scale(51):.10g}")


# --------------------------------------------------------------------------------------------------------------------
# QR loss and gradient
# --------------------------------------------------------------------------------------------------------------------

def _slow_qr(theta, T, tau, kappa):
    """Loop reference: loss = sum_i mean_j rho(T_j - theta_i), gradient by the definition."""
    M, J = theta.size, T.size
    loss, grad = 0.0, np.zeros(M)
    for i in range(M):
        acc_l, acc_g = 0.0, 0.0
        for j in range(J):
            u = T[j] - theta[i]
            w = abs(tau[i] - (1.0 if u < 0 else 0.0))
            hub = 0.5 * u * u if abs(u) <= kappa else kappa * (abs(u) - 0.5 * kappa)
            acc_l += w * hub
            acc_g += -w * max(-kappa, min(kappa, u))
        loss += acc_l / (J * kappa)
        grad[i] = acc_g / (J * kappa)
    return loss, grad


def test_qr_loss_and_gradient_against_slow_reference():
    rng = np.random.default_rng(5)
    for M, J, kappa in ((7, 5, KAPPA), (20, 1, KAPPA), (20, 33, KAPPA), (20, 33, 0.3)):
        tau = quantile_taus(M)
        theta = rng.normal(0, 1.5, size=M)
        T = rng.normal(0, 1.5, size=J)
        T[0] = theta[0]                     # exact ties at u = 0, +kappa and -kappa
        if J > 2:
            T[1] = theta[1] + kappa
            T[2] = theta[2] - kappa
        loss, grad = _slow_qr(theta, T, tau, kappa)
        assert qr_loss_dense(theta, T, tau, kappa) == pytest.approx(loss, rel=1e-12)
        np.testing.assert_allclose(qr_grad_dense(theta, T, tau, kappa), grad, atol=1e-13)
        np.testing.assert_allclose(qr_grad_np(theta, T, tau, kappa), grad, atol=1e-12)
        # finite differences of the loss
        eps = 1e-6
        fd = np.array([(qr_loss_dense(theta + eps * e, T, tau, kappa) - qr_loss_dense(theta - eps * e, T, tau, kappa))
                       / (2 * eps) for e in np.eye(M)])
        np.testing.assert_allclose(fd, grad, atol=1e-6)
    # batched fast gradient = dense gradient
    theta = rng.normal(size=(6, 4, N_QUANT))
    T = rng.normal(size=(6, 4, N_QUANT))
    tau = quantile_taus()
    np.testing.assert_allclose(qr_grad_np(theta, T, tau), qr_grad_dense(theta, T, tau), atol=1e-12)


def test_qr_gradient_jax_matches_numpy():
    import jax.numpy as jnp
    from pdc_toy1d.mlp import qr_grad_jax
    rng = np.random.default_rng(6)
    theta = rng.normal(size=(5, N_QUANT))
    T = rng.normal(size=(5, N_QUANT))
    tau = quantile_taus()
    g = qr_grad_jax(jnp.asarray(theta, jnp.float32), jnp.asarray(T, jnp.float32), jnp.asarray(tau, jnp.float32))
    np.testing.assert_allclose(np.asarray(g), qr_grad_dense(theta, T, tau), atol=1e-5)


def test_count_below_matches_brute_force_with_ties():
    rng = np.random.default_rng(7)
    t = np.sort(rng.integers(-5, 6, size=(9, 30)).astype(float), axis=-1)
    x = rng.integers(-6, 7, size=(9, 17)).astype(float)
    brute = (t[:, None, :] < x[:, :, None]).sum(-1)
    np.testing.assert_array_equal(count_below_np(t, x), brute)


# --------------------------------------------------------------------------------------------------------------------
# Measurements: LawRef must reproduce pdc_wdist.summary
# --------------------------------------------------------------------------------------------------------------------

def test_lawref_matches_pdc_wdist_summary():
    rng = np.random.default_rng(8)
    grid = np.round(np.linspace(-1.5, 1.5, 3001), 12)
    refs = [
        (np.array([0.0]), np.array([1.0])),                                            # point mass (variant D)
        (np.array([-0.9 ** 6, 0.9 ** 6]), np.array([0.5, 0.5])),                       # two-point (variant C)
        (grid, np.exp(-0.5 * (grid / 0.3) ** 2) / np.exp(-0.5 * (grid / 0.3) ** 2).sum()),
    ]
    for rx, rw in refs:
        ref = LawRef(rx, rw)
        for kind in ("value", "hl", "cat", "quant"):
            dim = {"value": 1, "hl": N_ATOMS, "cat": N_ATOMS, "quant": N_QUANT}[kind]
            out = rng.normal(0, 0.7 if kind == "quant" else 2.0, size=(6, dim))
            if kind == "cat":
                out[0] = -800.0
                out[0, 50] = 0.0                                                     # underflowing softmax
            atoms, cum = pred_law(kind, SUP, out)
            res = ref.compare(atoms, cum)
            for i in range(out.shape[0]):
                a_x, a_w = head_law(kind, SUP, out[i])
                d = {"value": lambda: point(a_x[0]), "hl": lambda: histogram(a_x, a_w, renorm=True),
                     "cat": lambda: categorical(a_x, a_w, renorm=True), "quant": lambda: quantiles(out[i])}[kind]()
                s = summary(d, (rx, rw))
                assert res["w1"][i] == pytest.approx(s["w1"], abs=1e-10), kind
                assert res["w2"][i] == pytest.approx(s["w2"], abs=1e-7), kind
                assert res["mean_a"][i] == pytest.approx(s["mean_a"], abs=1e-12)
                assert res["sd_a"][i] == pytest.approx(s["sd_a"], abs=1e-10)
                for qn in ("q10", "q50", "q90"):
                    assert res[qn + "_a"][i] == pytest.approx(s[qn + "_a"], abs=1e-12), (kind, qn)
                    assert ref.q[qn] == pytest.approx(s[qn + "_b"], abs=1e-12)
                assert ref.mean == pytest.approx(s["mean_b"], abs=1e-12)
                assert ref.sd == pytest.approx(s["sd_b"], abs=1e-12)
    # a shifted prediction against the reference = the prediction against the shifted reference
    ref = LawRef(refs[2][0], refs[2][1])
    sref = LawRef(refs[2][0] + 0.123, refs[2][1])
    atoms, cum = pred_law("quant", SUP, rng.normal(size=(3, N_QUANT)))
    np.testing.assert_allclose(ref.compare(atoms - 0.123, cum)["w1"], sref.compare(atoms, cum)["w1"], atol=1e-10)


def test_learned_value_shift_matches_level_k_laws():
    """For acyclic variants the level-k target with any V is the true-V target shifted (run_partA docstring)."""
    p = make_variant("C")
    V0 = true_values(p)
    rng = np.random.default_rng(9)
    V = rng.uniform(-0.3, 0.3, size=p.n_states)
    a = level_k_laws(p, V0, kmax=4)
    b = level_k_laws(p, V, kmax=4)
    z = a.z
    worst = 0.0
    for k in range(1, 5):
        for s in range(p.n_states):
            shift = p.gamma ** k * (V[s + k] - V0[s + k]) if s + k <= p.n_states - 1 else 0.0
            keep = a.probs[k - 1, s] > 0
            keep_b = b.probs[k - 1, s] > 0
            worst = max(worst, w1((z[keep] + shift, a.probs[k - 1, s][keep]),
                                  (z[keep_b], b.probs[k - 1, s][keep_b])))
    assert worst <= 0.005, worst            # within the grid's error constant (gt.py MC_TOL)


# --------------------------------------------------------------------------------------------------------------------
# Streams and checkpoints
# --------------------------------------------------------------------------------------------------------------------

def test_streams_are_prefix_stable_and_checkpoints_have_the_rule_points():
    a = make_stream("S", 3, 2500, 1, "tabular")
    b = make_stream("S", 3, 1200, 1, "tabular")
    for k in a:
        np.testing.assert_array_equal(a[k][:1200], b[k])
    assert set(np.unique(a["s"])) == set(range(20))
    assert np.all(a["sp"][a["d"]] == 20)
    ck = checkpoints(20_000)
    assert len(ck) == 12 and ck[-1] == 20_000 and 18_000 in ck and ck[0] == 10
    assert all(c % 10 == 0 for c in ck)


# --------------------------------------------------------------------------------------------------------------------
# Convergence
# --------------------------------------------------------------------------------------------------------------------

def _hl_floor(sup: Support) -> float:
    """W1 of the HL-Gauss encoding of 0 to the point mass at 0: the sigma floor of A5 (R4)."""
    q, _ = hl_encode(sup, np.array([0.0]))
    return float(np.sum(q[0] * np.abs(sup.centres)))


def _check_floor(name, sup, spec, tables, strict_quant=1e-3):
    gt = LawRef(np.array([0.0]), np.array([1.0]))
    floor = _hl_floor(sup)
    for h, (head, kind) in enumerate(spec.heads):
        atoms, cum = pred_law(kind, sup, tables[h])                       # (N, k)
        res = gt.compare(atoms, cum)
        w, m = np.max(res["w1"]), np.max(np.abs(res["mean_a"]))
        print(f"D {name}:{head} max W1 {w:.2e}, max |mean| {m:.2e}")
        if kind == "value":
            assert w < 1e-3, (name, head, w)
        elif kind == "quant":
            assert w < (strict_quant if head in ("base", "L1") else 5 * strict_quant), (name, head, w)
        elif kind == "cat":
            assert w < sup.dz, (name, head, w)                           # of the order of the atom spacing
        elif kind == "hl":
            assert m < 1e-3, (name, head, m)
            assert w < floor + 0.005, (name, head, w, floor)              # the sigma floor


# (step size, updates). The default initialisation (brief: values 0, logits 0, quantiles 0) is already exact for the
# value and quantile heads on D, so for those this test is the brief's literal criterion only.
D_DEFAULT = {"mse": (0.3, 2000), "qr": (0.3, 2000), "pdc_mseqr_L4": (0.3, 2000), "pdc_mseqr_L8": (0.3, 2000),
             "hlgauss": (3.0, 20000), "c51": (10.0, 6000), "pc51": (30.0, 20000),
             "pdc_hlc51_L4": (3.0, 10000), "pdc_hlc51_L8": (3.0, 10000)}


@pytest.mark.parametrize("name", list(LEARNERS))
def test_tabular_heads_reach_their_floor_on_variant_D(name):
    """A5 (R4) with the default initialisation: MSE and QR W1 < 1e-3; categorical W1 below one atom spacing;
    HL-Gauss mean error < 1e-3 and W1 within 0.005 of the sigma floor."""
    sup = make_support("D")
    spec = LEARNERS[name]
    lr, n = D_DEFAULT[name]
    out = train_tabular("D", spec, sup, [lr], [0], n, [n], init="zero")
    _check_floor(name, sup, spec, [t[-1, 0] for t in out["tables"]])


# The same from a random table, so that convergence is really tested. Extreme quantiles approach from the wrong
# side at a rate proportional to tau (or 1 - tau), so the quantile heads need large steps and many updates; the
# PDC QR levels k >= 2 follow level k - 1 and get 5e-3 (measured 2.7e-3 at level 4 after 20,000 updates).
D_RANDOM = {"mse": (0.3, 6000), "qr": (1.5, 30000), "hlgauss": (3.0, 20000), "c51": (10.0, 6000),
            "pdc_mseqr_L4": (1.0, 20000)}


@pytest.mark.parametrize("name", list(D_RANDOM))
def test_tabular_heads_converge_on_variant_D_from_a_random_table(name):
    sup = make_support("D")
    spec = LEARNERS[name]
    lr, n = D_RANDOM[name]
    out = train_tabular("D", spec, sup, [lr], [0], n, [n], init="random")
    _check_floor(name, sup, spec, [t[-1, 0] for t in out["tables"]])


def _level1_w1(p, spec, sup, tables, lk, own=False):
    """W1 of the level-1 head to the level-1 law at every state; (n_ck, N)."""
    kind = spec.heads[1][1]
    n_ck = tables[1].shape[0]
    w = np.zeros((n_ck, p.n_states))
    for i in range(n_ck):
        atoms, cum = pred_law(kind, sup, tables[1][i, 0])
        for s in range(p.n_states):
            w[i, s] = LawRef(lk.z, lk.probs[0, s]).compare(atoms[s][None], cum[s][None])["w1"][0]
    return w


@pytest.mark.parametrize("name,lr,kappa", [("pdc_hlc51_L4", 0.3, KAPPA), ("pdc_mseqr_L4", 0.02, 0.01)])
def test_tabular_pdc_level1_approaches_level1_law_on_C(name, lr, kappa):
    """The level-1 head, trained only from the learned base (no true V in training), approaches the level-1 law
    Law(r + gamma V_true(s')) on variant C. At the coin state (s = 10) that law is the +-1 coin; elsewhere it is a
    point mass. The QR version uses a small kappa: with the spec's kappa = 1 see the next test."""
    p = make_variant("C")
    sup = make_support("C")
    spec = LEARNERS[name]
    n = 20_000
    out = train_tabular(p, spec, sup, [lr], [0], n, [100, n], init="zero", kappa=kappa)
    lk = level_k_laws(p, true_values(p), kmax=1)
    w = _level1_w1(p, spec, sup, out["tables"], lk)
    print(f"C {name} level 1: mean W1 {w[0].mean():.4f} -> {w[1].mean():.4f}; at s = 10: {w[0, 10]:.4f} -> "
          f"{w[1, 10]:.4f}; max over s != 10: {np.max(np.delete(w[1], 10)):.4f}")
    assert w[1, 10] < 0.1 and w[1, 10] < 0.2 * w[0, 10]
    assert w[1].mean() < 0.05            # left of the coin the learned base's own noise sets the distance


def test_tabular_qr_level1_with_kappa_1_converges_to_the_expectile_point_not_the_coin():
    """Documents the kappa = 1 issue (heads.py docstring): at the coin state the targets are +-1 (plus gamma V(11)),
    the quantile Huber loss is mostly quadratic, and the level-1 quantiles settle near
    theta_i = (2 tau - 1) / max(tau, 1 - tau), with W1 about 0.39 to the coin law, instead of on +-1."""
    p = make_variant("C")
    sup = make_support("C")
    spec = LEARNERS["pdc_mseqr_L4"]
    out = train_tabular(p, spec, sup, [0.05], [0], 10_000, [10_000], init="zero", kappa=1.0)
    lk = level_k_laws(p, true_values(p), kmax=1)
    w = _level1_w1(p, spec, sup, out["tables"], lk)
    tau = quantile_taus()
    fixed = np.where(tau >= 0.5, (2 * tau - 1) / tau, (2 * tau - 1) / (1 - tau))
    w_fixed = LawRef(lk.z, lk.probs[0, 10]).compare(np.sort(fixed)[None], np.arange(1, N_QUANT + 1)[None] / N_QUANT)
    print(f"C kappa=1 level 1 at s = 10: W1 {w[0, 10]:.4f}; the kappa = 1 fixed point has W1 {w_fixed['w1'][0]:.4f}")
    assert abs(w[0, 10] - w_fixed["w1"][0]) < 0.1
    assert w[0, 10] > 0.25


# --------------------------------------------------------------------------------------------------------------------
# MLP stage
# --------------------------------------------------------------------------------------------------------------------

def test_mlp_runs_500_updates_for_every_learner_without_nan():
    from pdc_toy1d.mlp import train_mlp
    sup = make_support("C")
    streams = {}
    for name, spec in LEARNERS.items():
        t0 = time.perf_counter()
        out = train_mlp("C", spec, sup, [1e-3, 3e-3], [0, 0], 500, [100, 500], streams=streams)
        for tab in out["tables"]:
            assert np.all(np.isfinite(tab)), name
        assert np.all(np.isfinite(out["clipped"]))
        # outputs moved away from the initial network
        assert any(np.max(np.abs(t[1] - t[0])) > 1e-4 for t in out["tables"]), name
        print(f"mlp {name}: 500 updates x 2 runs in {time.perf_counter() - t0:.1f} s")


def test_mlp_sharding_over_devices_gives_the_same_runs(tmp_path):
    """Runs split over 3 host devices (with padding: 4 runs -> 6) equal the same runs on this process's devices."""
    import subprocess
    import sys
    from pdc_toy1d.mlp import train_mlp
    args = dict(lrs=[1e-3, 3e-3, 1e-3, 2e-3], seeds=[0, 0, 1, 1])
    code = (
        "import os, sys, numpy as np\n"
        "os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=3'\n"
        "from pdc_toy1d.heads import LEARNERS, make_support\n"
        "from pdc_toy1d.mlp import train_mlp\n"
        f"out = train_mlp('C', LEARNERS['pdc_mseqr_L4'], make_support('C'), {args['lrs']}, {args['seeds']}, 100, [100])\n"
        "assert out['devices'] == 3, out['devices']\n"
        "np.save(sys.argv[1], np.concatenate([t.reshape(-1) for t in out['tables']]))\n"
    )
    path = str(tmp_path / "sharded.npy")
    subprocess.run([sys.executable, "-c", code, path], check=True, env=dict(os.environ, JAX_PLATFORMS="cpu"))
    out = train_mlp("C", LEARNERS["pdc_mseqr_L4"], make_support("C"), args["lrs"], args["seeds"], 100, [100])
    here = np.concatenate([t.reshape(-1) for t in out["tables"]])
    np.testing.assert_allclose(np.load(path), here, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------------------------------------------------
# Driver end to end (tiny)
# --------------------------------------------------------------------------------------------------------------------

def test_driver_sweep_report_and_analysis_end_to_end(tmp_path):
    from pdc_toy1d import gt_run
    from pdc_toy1d import analyze_partA, run_partA
    gt_dir, out, raw, figs = (str(tmp_path / x) for x in ("gt", "out", "raw", "figs"))
    gt_run.run("C", gt_dir, n_episodes=500, seed=0)
    common = ["--variant", "C", "--stage", "tabular", "--gt", os.path.join(gt_dir, "gt_C.npz"), "--out", out,
              "--raw", raw, "--learners", "c51,pdc_mseqr_L4", "--updates", "300"]
    run_partA.main(common + ["--phase", "sweep", "--n-lrs", "2", "--sel-seeds", "0"])
    run_partA.main(common + ["--phase", "report", "--rep-seeds", "100,101,102"])
    for name in ("c51", "pdc_mseqr_L4"):
        with open(os.path.join(out, f"sweep_tabular_C_{name}.json")) as fh:
            sw = json.load(fh)
        assert sw["edge_extended"] in ("low", "high")            # 2 values: the best is always at an edge
        assert len(sw["lrs"]) == 3
        with np.load(os.path.join(out, f"report_tabular_C_{name}.npz")) as z:
            agg = z["agg"]
            assert agg.shape[0] == len(run_partA.METRICS) and agg.shape[1] == 3
            assert np.all(np.isfinite(agg[run_partA.METRICS.index("w1")]))
            if name.startswith("pdc"):
                assert np.all(np.isfinite(agg[run_partA.METRICS.index("w1_own_learned"), :, 1:]))
    analyze_partA.main(["--in", out, "--figs", figs])
    assert os.path.exists(os.path.join(figs, "partA_tabular_C.md"))
    assert os.path.exists(os.path.join(figs, "ladder_tabular_C_pdc_mseqr_L4.png"))
    total = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out))
    print(f"end-to-end: --out holds {len(os.listdir(out))} files, {total / 1e3:.1f} kB")
