"""Unit tests for every target and loss (spec §2-§3, PROJECT §6 'pedantic points')."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from pdc_initial import losses as LS


@pytest.mark.parametrize("y", [-8.9, -3.21, 0.0, 0.13, 4.4, 8.9])
def test_hlgauss_mean_inside(y):
    p = LS.hl_gauss(jnp.float32(y))
    assert abs(float(p.sum()) - 1) < 1e-5
    assert abs(float(p @ LS.HL_CENTRES) - y) < 2e-3


def test_hlgauss_mean_near_edge_is_pulled_inward():
    """Property of the paper's truncated encoding (recorded in the deviation table, not a bug): within ~3 sigma
    (0.9) of an edge the encoded mean is biased inward. Measured: |bias| < 0.12 for |y| in [9, 10]."""
    for y in [9.3, 9.5, 9.7, 10.0, -9.5, -10.0]:
        m = float(LS.hl_gauss(jnp.float32(y)) @ LS.HL_CENTRES)
        assert abs(m) < abs(y) and abs(m - y) < 0.3, (y, m)


def test_hlgauss_edge_and_outside():
    # at the edge the truncated Gaussian's mean is pulled inward; it stays a valid distribution
    for y in [-10.0, 10.0, 12.0, -15.0]:
        p = LS.hl_gauss(jnp.float32(y))
        assert abs(float(p.sum()) - 1) < 1e-5 and float(p.min()) >= 0
    m_edge = float(LS.hl_gauss(jnp.float32(10.0)) @ LS.HL_CENTRES)
    assert 9.5 < m_edge < 10.0


def test_hlgauss_matches_paper_listing():
    # paper App. A, written independently with numpy/math
    from math import erf, sqrt
    edges = np.linspace(-10, 10, 52)
    sigma = 0.75 * 20 / 51
    y = 1.234
    cdf = np.array([erf((e - y) / (sqrt(2) * sigma)) for e in edges])
    ref = (cdf[1:] - cdf[:-1]) / (cdf[-1] - cdf[0])
    np.testing.assert_allclose(np.asarray(LS.hl_gauss(jnp.float32(y))), ref, atol=1e-6)


@pytest.mark.parametrize("y", [-10.0, -9.99, -0.2, 0.0, 0.37, 9.99, 10.0, 11.0, -12.0])
def test_twohot_mean(y):
    p = LS.twohot(jnp.float32(y))
    assert abs(float(p.sum()) - 1) < 1e-6
    assert int((p > 0).sum()) <= 2
    assert abs(float(p @ LS.ATOMS) - np.clip(y, -10, 10)) < 1e-4


def _rand_p(k):
    return jax.nn.softmax(jax.random.normal(jax.random.PRNGKey(k), (51,)) * 2)


@pytest.mark.parametrize("r,disc", [(0.0, 0.99), (1.0, 0.99), (-1.0, 0.99), (0.5, 0.0), (1.0, 0.0)])
def test_c51_mass_and_mean(r, disc):
    p = _rand_p(3)
    t = LS.c51_target(jnp.float32(r), jnp.float32(disc), p)
    assert abs(float(t.sum()) - 1) < 1e-5
    assert float(t.min()) >= 0
    exp = np.sum(np.asarray(p) * np.clip(r + disc * np.asarray(LS.ATOMS), -10, 10))
    assert abs(float(t @ LS.ATOMS) - exp) < 1e-4


def test_c51_terminal_is_point_mass_at_r():
    t = LS.c51_target(jnp.float32(0.6), jnp.float32(0.0), _rand_p(5))
    np.testing.assert_allclose(np.asarray(t), np.asarray(LS.twohot(jnp.float32(0.6))), atol=1e-6)


def test_c51_clipping_both_ends():
    p = jnp.zeros(51).at[50].set(1.0)                       # all mass at +10
    t = LS.c51_target(jnp.float32(1.0), jnp.float32(0.99), p)   # 1 + 9.9 = 10.9 -> clipped to 10
    assert abs(float(t[50]) - 1) < 1e-6
    p = jnp.zeros(51).at[0].set(1.0)
    t = LS.c51_target(jnp.float32(-1.0), jnp.float32(0.99), p)
    assert abs(float(t[0]) - 1) < 1e-6


def test_c51_matches_bruteforce():
    p = np.asarray(_rand_p(9)); r, g = 0.3, 0.99
    z = np.linspace(-10, 10, 51); dz = 0.4
    m = np.zeros(51)
    for j in range(51):
        tz = np.clip(r + g * z[j], -10, 10)
        m += p[j] * np.maximum(0, 1 - np.abs(tz - z) / dz)       # note 13 eq. for m_i
    np.testing.assert_allclose(np.asarray(LS.c51_target(jnp.float32(r), jnp.float32(g), jnp.asarray(p))), m,
                               atol=1e-6)


def test_quantile_loss_bruteforce_and_minimiser():
    rng = np.random.default_rng(0)
    th = rng.normal(size=200).astype(np.float32); tg = rng.normal(size=7).astype(np.float32)
    M = 200; tau = (np.arange(M) + 0.5) / M
    tot = 0.0
    for i in range(M):
        acc = 0.0
        for j in range(7):
            u = tg[j] - th[i]
            hub = 0.5 * u * u if abs(u) <= 1 else (abs(u) - 0.5)
            acc += abs(tau[i] - (u < 0)) * hub
        tot += acc / 7
    assert abs(float(LS.quantile_huber(jnp.asarray(th), jnp.asarray(tg))) - tot) < 1e-3
    # gradient descent on many samples recovers quantiles of N(0,1) roughly (Huber kappa=1 shrinks tails)
    samples = jnp.asarray(rng.normal(size=4000).astype(np.float32))
    g = jax.jit(jax.grad(LS.quantile_huber))
    x = jnp.zeros(200)
    for _ in range(3000):
        x = x - 0.5 * g(x, samples)
    assert float(x[100]) > 0 > float(x[99]) or abs(float(x[100])) < 0.05
    assert np.all(np.diff(np.asarray(x)) >= -1e-3)


def test_cross_entropy_minimised_at_target():
    t = LS.hl_gauss(jnp.float32(2.0))
    g = jax.grad(lambda lg: LS.cross_entropy(t, lg))
    lg = jnp.zeros(51)
    for _ in range(2000):
        lg = lg - 1.0 * g(lg)
    np.testing.assert_allclose(np.asarray(jax.nn.softmax(lg)), np.asarray(t), atol=1e-3)
