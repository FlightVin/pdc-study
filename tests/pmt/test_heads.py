"""Distribution primitives (src/pdc_mta/heads.py) against the loop reference (src/pdc_mta/reference.py).

mta-spec §4. Float64 on the CPU device; tolerance 1e-6 or tighter.
"""
import contextlib
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

from pdc_mta import heads as H
from pdc_mta import reference as R

F64 = jnp.float64
pytestmark = pytest.mark.filterwarnings("ignore:shape requires ndarray:DeprecationWarning")


@contextlib.contextmanager
def f64_cpu():
    with enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        yield


def test_two_hot_exact_at_atoms_and_clipped_at_edges():
    with f64_cpu():
        for m in (11, 51, 101):
            z = H.atoms(m, F64)
            th = np.asarray(H.two_hot(z, z))
            assert np.max(np.abs(th - np.eye(m))) < 1e-12
            out = np.asarray(H.two_hot(jnp.array([-15.0, -10.0, 10.0, 25.0], F64), z))
            np.testing.assert_allclose(out[:, 0], [1, 1, 0, 0], atol=1e-12)
            np.testing.assert_allclose(out[:, -1], [0, 0, 1, 1], atol=1e-12)
        r = np.random.default_rng(0)
        y = r.uniform(-12.0, 12.0, 200)
        z = H.atoms(101, F64)
        th = np.asarray(H.two_hot(jnp.asarray(y), z))
        ref = np.array([R.ref_two_hot(v, 101) for v in y])
        np.testing.assert_allclose(th, ref, atol=1e-12)
        np.testing.assert_allclose(th.sum(-1), 1.0, atol=1e-12)
        np.testing.assert_allclose(th @ np.asarray(z), np.clip(y, -10, 10), atol=1e-12)
        assert np.all(np.count_nonzero(th > 1e-12, axis=-1) <= 2)


def test_project_c51_conserves_mass_and_mean_and_matches_reference():
    with f64_cpu():
        r = np.random.default_rng(1)
        m = 101
        z = H.atoms(m, F64)
        B = 16
        probs = r.dirichlet(np.ones(m), size=B)
        # inside the support: mass and mean conserved
        pos_in = r.uniform(-10.0, 10.0, (B, m))
        q = np.asarray(H.project_c51(jnp.asarray(pos_in), jnp.asarray(probs), z))
        np.testing.assert_allclose(q.sum(-1), 1.0, atol=1e-12)
        np.testing.assert_allclose(q @ np.asarray(z), (probs * pos_in).sum(-1), atol=1e-10)
        assert q.min() >= 0.0
        # Bellman-shaped positions G + boot z, partly outside the support: mass conserved, equals the reference
        G = r.uniform(-15.0, 15.0, B)
        boot = r.choice([0.0, 0.99, 0.99 ** 3], size=B)
        pos = G[:, None] + boot[:, None] * np.asarray(z)[None]
        q = np.asarray(H.project_c51(jnp.asarray(pos), jnp.asarray(probs), z))
        ref = np.array([R.ref_project(pos[b], probs[b], m) for b in range(B)])
        np.testing.assert_allclose(q, ref, atol=1e-12)
        np.testing.assert_allclose(q.sum(-1), 1.0, atol=1e-12)
        # fully outside: all mass on the edge atom
        q = np.asarray(H.project_c51(jnp.full((1, m), 30.0, F64), jnp.asarray(probs[:1]), z))
        np.testing.assert_allclose(q[0, -1], 1.0, atol=1e-12)


def test_hl_gauss_encode_reference_mean_and_edge_bias():
    with f64_cpu():
        m = 101
        sigma = H.hl_sigma(m)
        assert math.isclose(sigma, 0.75 * 20.0 / 101)
        e = H.hl_edges(m, F64)
        c = np.asarray(H.hl_centres(m, F64))
        r = np.random.default_rng(2)
        y = np.concatenate([np.linspace(-10.0, 10.0, 41), r.uniform(-10.0, 10.0, 40)])
        p = np.asarray(H.hl_gauss_encode(jnp.asarray(y), e, sigma))
        ref = np.array([R.ref_hl_encode(v, m, sigma) for v in y])
        np.testing.assert_allclose(p, ref, atol=1e-12)
        np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12)
        assert p.min() >= 0.0
        # mean ~ y well inside the support
        inside = np.abs(y) <= 9.0
        assert np.max(np.abs(p[inside] @ c - y[inside])) < 1e-4
        # the known inward bias at the edge: mean of N(10, sigma) truncated to [-10, 10] = 10 - sigma sqrt(2/pi)
        p_edge = np.asarray(H.hl_gauss_encode(jnp.array([10.0, -10.0, 9.9], F64), e, sigma))
        means = p_edge @ c
        # the continuous truncated-Gaussian bias is sigma sqrt(2/pi) = 0.118; binning onto centres adds about 0.018
        # (the binned mean at y = 10 is 9.863), so the check allows +-50 % around the continuous value
        bias = sigma * math.sqrt(2.0 / math.pi)
        assert 0.5 * bias < 10.0 - means[0] < 1.5 * bias
        assert 0.5 * bias < means[1] + 10.0 < 1.5 * bias
        np.testing.assert_allclose(means[0], -means[1], atol=1e-12)  # symmetric
        assert 0.0 < 9.9 - means[2] < 10.0 - means[0]  # the bias shrinks away from the edge


def test_quantile_huber_matches_reference():
    with f64_cpu():
        r = np.random.default_rng(3)
        B, M = 5, 200
        theta = r.normal(0.0, 2.0, (B, M))  # |T - theta| spans both sides of kappa = 1
        for N in (1, M):
            samples = r.normal(0.5, 2.0, (B, N))
            got = np.asarray(H.quantile_huber(jnp.asarray(theta), jnp.asarray(samples), 1.0))
            ref = np.array([R.ref_quantile_huber(theta[b], samples[b], 1.0) for b in range(B)])
            np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(H.taus(4, F64)), [1 / 8, 3 / 8, 5 / 8, 7 / 8])


def test_ce_and_head_means_match_reference():
    with f64_cpu():
        r = np.random.default_rng(4)
        m = 101
        x = r.normal(0.0, 3.0, (6, m))
        q = r.dirichlet(np.ones(m), size=6)
        got = np.asarray(H.ce(jnp.asarray(x), jnp.asarray(q)))
        np.testing.assert_allclose(got, [R.ref_ce(x[b], q[b]) for b in range(6)], rtol=1e-12)
        zm = np.asarray(H.categorical_mean(jnp.asarray(x), H.atoms(m, F64)))
        cm = np.asarray(H.categorical_mean(jnp.asarray(x), H.hl_centres(m, F64)))
        np.testing.assert_allclose(zm, [R.ref_mean("cat", "atoms", x[b]) for b in range(6)], atol=1e-12)
        np.testing.assert_allclose(cm, [R.ref_mean("cat", "bins", x[b]) for b in range(6)], atol=1e-12)
        np.testing.assert_allclose(np.asarray(H.quantile_mean(jnp.asarray(x))), x.mean(-1), atol=1e-12)
        np.testing.assert_allclose(np.asarray(H.atoms(m, F64)), R.ref_atoms(m), atol=1e-13)
        np.testing.assert_allclose(np.asarray(H.hl_centres(m, F64)), R.ref_centres(m), atol=1e-13)


def test_preconditioner_matrix():
    m = 7
    C = H.precond_matrix(m)
    for i in range(m):
        for j in range(m):
            assert C[i, j] == (1.0 if i >= j else 0.0)
    p = np.random.default_rng(5).dirichlet(np.ones(m))
    np.testing.assert_allclose(C @ p, np.cumsum(p))  # C p is the CDF
    ctc = H.precond_ctc(m)
    for i in range(m):
        for j in range(m):
            assert ctc[i, j] == m - max(i, j)


def test_precond_scale_finite_positive_reproducible(capsys):
    c101 = H.precond_scale(101)
    assert math.isfinite(c101) and c101 > 0.0
    assert H.precond_scale(101) == c101
    assert H.precond_scale.__wrapped__(101) == c101  # recomputed without the cache
    ref = R.ref_precond_scale(101)
    assert abs(c101 - ref) / ref < 1e-10
    c51 = H.precond_scale(51)
    assert math.isfinite(c51) and c51 > 0.0 and c51 != c101
    with capsys.disabled():
        print(f"\n[pmt] c_m (mean ||p-q|| / mean ||C^T C (p-q)||, 1e4 Dirichlet(1) pairs, default_rng(0)): "
              f"c_51 = {c51:.6e}, c_101 = {c101:.6e}")


def test_precond_surrogate_gradient_equals_preconditioned_direction():
    with f64_cpu():
        r = np.random.default_rng(6)
        B, m = 4, 101
        logits = r.normal(0.0, 2.0, (B, m))
        q = r.dirichlet(np.ones(m), size=B)
        c = H.precond_scale(m)
        g = np.asarray(jax.grad(lambda x: jnp.sum(H.precond_surrogate(x, jnp.asarray(q), c)))(jnp.asarray(logits)))
        ref = np.array([R.ref_precond_grad(logits[b], q[b], c) for b in range(B)])
        np.testing.assert_allclose(g, ref, rtol=1e-10, atol=1e-12)
        # sanity of the comparison: the plain CE logit gradient is p - q, and differs from the preconditioned one
        g_ce = np.asarray(jax.grad(lambda x: jnp.sum(H.ce(x, jnp.asarray(q))))(jnp.asarray(logits)))
        p = np.asarray(jax.nn.softmax(jnp.asarray(logits), axis=-1))
        np.testing.assert_allclose(g_ce, p - q, atol=1e-12)
        assert np.max(np.abs(g_ce - g)) > 1e-3
