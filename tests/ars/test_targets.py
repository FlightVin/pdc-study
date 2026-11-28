"""C51 projection and HL-Gauss encoding tests (validation Pass 2)."""
import mpmath
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from atari_rescale import targets as T  # noqa: E402

jax.config.update("jax_enable_x64", False)
SIGMA = 0.75 * 20.0 / 51.0


def hl_reference(y, sigma=SIGMA, bins=51, lo=-10.0, hi=10.0):
    """High-precision Fig. A.1 transform (mpmath, 60 digits)."""
    mpmath.mp.dps = 60
    edges = [mpmath.mpf(lo) + (mpmath.mpf(hi) - mpmath.mpf(lo)) * i / bins for i in range(bins + 1)]
    cdf = [mpmath.ncdf(e, mu=mpmath.mpf(y), sigma=mpmath.mpf(sigma)) for e in edges]
    z = cdf[-1] - cdf[0]
    if z == 0:
        return None
    return np.array([float((cdf[i + 1] - cdf[i]) / z) for i in range(bins)])


@pytest.mark.parametrize("y", [0.0, 0.123, -3.7, 9.8, -9.99, 10.0, -10.0, 10.3, -10.5, 11.0, 12.0, -13.0])
def test_hl_gauss_matches_high_precision(y):
    ref = hl_reference(y)
    got = np.asarray(T.hl_gauss_probs(jnp.array([y], jnp.float32), SIGMA))[0]
    assert np.isclose(got.sum(), 1.0, atol=1e-5)
    assert np.all(got >= 0)
    np.testing.assert_allclose(got, ref, atol=2e-6, rtol=1e-4)


@pytest.mark.parametrize("y", [25.0, -40.0, 100.0, 1e4, -1e6])
def test_hl_gauss_far_outside_is_finite_limit(y):
    got = np.asarray(T.hl_gauss_probs(jnp.array([y], jnp.float32), SIGMA))[0]
    assert np.all(np.isfinite(got)) and np.isclose(got.sum(), 1.0, atol=1e-6)
    ref = hl_reference(y)
    if ref is not None:          # mpmath can still resolve moderately far targets
        np.testing.assert_allclose(got, ref, atol=1e-5)
    edge = -1 if y > 0 else 0
    assert got[edge] > 0.999      # limit of Fig. A.1: all mass on the nearest edge bin


def test_hl_decode_centers():
    c = np.asarray(T.hl_centers())
    assert c.shape == (51,) and np.isclose(c[1] - c[0], 20 / 51) and np.isclose(c[25], 0.0, atol=1e-6)
    p = np.asarray(T.hl_gauss_probs(jnp.array([2.0], jnp.float32), SIGMA))[0]
    assert abs(float(p @ c) - 2.0) < 1e-3


def numpy_project(shifted, probs, support):
    """Reference categorical projection (Bellemare et al. 2017, explicit lower/upper split)."""
    vmin, vmax, n = support[0], support[-1], len(support)
    dz = (vmax - vmin) / (n - 1)
    out = np.zeros(n)
    for x, p in zip(np.clip(shifted, vmin, vmax), probs):
        b = (x - vmin) / dz
        l, u = int(np.floor(b)), int(np.ceil(b))
        if l == u:
            out[l] += p
        else:
            out[l] += p * (u - b)
            out[u] += p * (b - l)
    return out


@pytest.mark.parametrize("r,gamma_m", [(0.0, 0.99), (0.4, 1.0), (0.37, 0.99), (5.0, 0.99), (-15.0, 0.99),
                                       (30.0, 0.0), (0.2, 0.0), (-10.0, 0.0), (10.0, 0.0)])
def test_c51_projection(r, gamma_m):
    sup = np.linspace(-10, 10, 51)
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(51))
    shifted = r + gamma_m * sup
    got = np.asarray(T.c51_project(jnp.array(shifted[None], jnp.float32), jnp.array(p[None], jnp.float32),
                                   jnp.array(sup, jnp.float32)))[0]
    ref = numpy_project(shifted, p, sup)
    assert np.isclose(got.sum(), 1.0, atol=1e-5) and np.all(got >= -1e-7)
    np.testing.assert_allclose(got, ref, atol=2e-5)
