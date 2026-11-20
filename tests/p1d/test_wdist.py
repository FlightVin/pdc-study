"""Tests for pdc_wdist (brief p1d-wdist; spec: next_1d_task_pdc_sketch.md §1, project.md §4.4, §5.4 step P1.1)."""
import time
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import wasserstein_distance

from pdc_wdist import (
    Dist,
    categorical,
    cdf,
    empirical,
    histogram,
    mean,
    normalize,
    point,
    quantile_fn,
    quantiles,
    quantiles_at,
    std,
    summary,
    w1,
    w1_many,
    w2,
)


# --------------------------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------------------------

def _random_weights(rng, n, p_zero=0.2):
    """Random probabilities with some exact zeros (at least one positive)."""
    w = rng.random(n)
    w[rng.random(n) < p_zero] = 0.0
    if not np.any(w > 0):
        w[rng.integers(n)] = 1.0
    return w / w.sum()


def _random_raw(rng):
    """A random raw (x, w) pair: unsorted, with ties and zero weights in some draws."""
    n = int(rng.integers(1, 40))
    kind = int(rng.integers(3))
    if kind == 0:
        x = rng.normal(rng.normal(), rng.uniform(0.1, 3.0), size=n)
    elif kind == 1:
        x = rng.integers(-5, 6, size=n).astype(np.float64)      # many ties, within and across laws
    else:
        x = rng.standard_t(2, size=n) * rng.uniform(0.5, 5.0)  # heavy tails
    return x, _random_weights(rng, n)


def _gauss_grid(mu, sd, spacing=1e-3, width=8.0):
    """N(mu, sd^2) discretised on the grid mu + k*spacing, |k*spacing| <= width*sd (brief test 3)."""
    k = int(round(width * sd / spacing))
    x = mu + spacing * np.arange(-k, k + 1, dtype=np.float64)
    dens = np.exp(-0.5 * ((x - mu) / sd) ** 2)
    return categorical(x, dens, renorm=True)


def _nw_reference(xa, wa, xb, wb):
    """Exact (W1, W2^2) by the monotone (north-west corner) coupling in rational arithmetic.

    Independent of the library: no merging, no cumulative sums in floating point.
    """
    ia = np.argsort(xa, kind="stable")
    ib = np.argsort(xb, kind="stable")
    xa_f = [Fraction(float(v)) for v in np.asarray(xa)[ia]]
    xb_f = [Fraction(float(v)) for v in np.asarray(xb)[ib]]
    wa_f = [Fraction(float(v)) for v in np.asarray(wa)[ia]]
    wb_f = [Fraction(float(v)) for v in np.asarray(wb)[ib]]
    sa, sb = sum(wa_f), sum(wb_f)
    wa_f = [v / sa for v in wa_f]
    wb_f = [v / sb for v in wb_f]
    i = j = 0
    ra, rb = wa_f[0], wb_f[0]
    s1 = Fraction(0)
    s2 = Fraction(0)
    while True:
        m = min(ra, rb)
        dx = xa_f[i] - xb_f[j]
        s1 += m * abs(dx)
        s2 += m * dx * dx
        ra -= m
        rb -= m
        if ra == 0:
            i += 1
            if i == len(xa_f):
                break
            ra = wa_f[i]
        if rb == 0:
            j += 1
            if j == len(xb_f):
                break
            rb = wb_f[j]
    return float(s1), float(s2)


# --------------------------------------------------------------------------------------------------------------------
# Representation
# --------------------------------------------------------------------------------------------------------------------

def test_normalize_sorts_merges_drops_and_renormalises():
    d = normalize([2.0, 0.0, 2.0, 1.0, 5.0], [0.2, 0.3, 0.1, 0.4, 0.0])
    assert isinstance(d, Dist)
    x, w = d  # a plain (x, w) pair
    np.testing.assert_array_equal(x, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(w, [0.3, 0.4, 0.3], rtol=0, atol=1e-15)
    assert x.dtype == np.float64 and w.dtype == np.float64
    assert abs(w.sum() - 1.0) <= 1e-15


def test_normalize_sum_check_and_renorm():
    with pytest.raises(ValueError):
        normalize([0.0, 1.0], [0.5, 0.6])
    normalize([0.0, 1.0], [0.5, 0.5 + 5e-7])  # within 1e-6: accepted
    d = normalize([0.0, 1.0], [2.0, 6.0], renorm=True)
    np.testing.assert_allclose(d.w, [0.25, 0.75], rtol=0, atol=1e-15)
    for bad in ([0.0, 1.0], [1.5, -0.5]), ([np.nan, 1.0], [0.5, 0.5]), ([np.inf, 1.0], [0.5, 0.5]):
        with pytest.raises(ValueError):
            normalize(*bad)
    with pytest.raises(ValueError):
        normalize([0.0, 1.0], [0.0, 0.0], renorm=True)
    with pytest.raises(ValueError):
        normalize([[0.0, 1.0]], [[0.5, 0.5]])  # 2-D input is refused


def test_raw_pairs_are_accepted_by_every_function():
    raw = (np.array([1.0, -1.0, 1.0]), np.array([0.25, 0.5, 0.25]))
    d = normalize(*raw)
    assert w1(raw, d) == 0.0 and w2(raw, d) == 0.0
    assert mean(raw) == mean(d) and std(raw) == std(d)
    assert cdf(raw, 0.0) == 0.5 and quantile_fn(raw, 0.75) == 1.0


# --------------------------------------------------------------------------------------------------------------------
# Brief tests 1-3: known values
# --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("a,b", [(0.0, 1.0), (-3.25, 7.5), (2.0, 2.0), (1e3, -1e3)])
def test_two_point_masses(a, b):
    """Test 1: W1 = W2 = |a - b|."""
    assert w1(point(a), point(b)) == pytest.approx(abs(a - b), rel=1e-15, abs=0)
    assert w2(point(a), point(b)) == pytest.approx(abs(a - b), rel=1e-15, abs=0)


def test_point_against_fair_coin():
    """Test 2 (sketch §1 example): a point mass at 0 against a fair coin on +-1 gives W1 = W2 = 1."""
    p0 = point(0.0)
    coin = categorical([-1.0, 1.0], [0.5, 0.5])
    assert w1(p0, coin) == pytest.approx(1.0, abs=1e-15)
    assert w2(p0, coin) == pytest.approx(1.0, abs=1e-15)
    s = summary(p0, coin)
    assert s["w1"] == pytest.approx(1.0, abs=1e-15) and s["w2"] == pytest.approx(1.0, abs=1e-15)
    assert s["mean_err"] == pytest.approx(0.0, abs=1e-15)
    assert s["sd_a"] == 0.0 and s["sd_b"] == pytest.approx(1.0, abs=1e-15)
    assert s["sd_err"] == pytest.approx(-1.0, abs=1e-15)
    assert (s["q10_a"], s["q50_a"], s["q90_a"]) == (0.0, 0.0, 0.0)
    # The median of the coin is -1: F(-1) = 0.5 >= 0.5 (smallest x with F(x) >= u).
    assert (s["q10_b"], s["q50_b"], s["q90_b"]) == (-1.0, -1.0, 1.0)


@pytest.mark.parametrize("ma,sa,mb,sb", [(0.0, 1.0, 0.5, 1.5), (-1.0, 2.0, 1.0, 0.5), (3.0, 0.7, 3.0, 1.3)])
def test_gaussians_w2(ma, sa, mb, sb):
    """Test 3: for Gaussians W2^2 = dmean^2 + dsd^2 (fine grid, spacing 1e-3, +-8 sd; 1e-3 relative)."""
    a, b = _gauss_grid(ma, sa), _gauss_grid(mb, sb)
    expected = (ma - mb) ** 2 + (sa - sb) ** 2
    assert w2(a, b) ** 2 == pytest.approx(expected, rel=1e-3)
    assert abs(mean(a) - ma) < 1e-9 and abs(std(a) - sa) < 1e-6
    assert abs(mean(b) - mb) < 1e-9 and abs(std(b) - sb) < 1e-6


@pytest.mark.parametrize("ma,mb,sd", [(0.0, 0.3, 1.0), (-2.0, 1.5, 0.5), (1.0, 1.001, 2.0)])
def test_gaussians_equal_sd_w1(ma, mb, sd):
    """Test 3: equal sd gives W1 = |dmean| (and W2 = |dmean|)."""
    a, b = _gauss_grid(ma, sd), _gauss_grid(mb, sd)
    assert w1(a, b) == pytest.approx(abs(ma - mb), rel=1e-3)
    assert w2(a, b) == pytest.approx(abs(ma - mb), rel=1e-3)


# --------------------------------------------------------------------------------------------------------------------
# Brief tests 4-6: random discrete laws against references and identities
# --------------------------------------------------------------------------------------------------------------------

def test_w1_matches_scipy_on_200_random_pairs():
    """Test 4: W1 equals scipy.stats.wasserstein_distance(xa, xb, wa, wb) to 1e-10."""
    rng = np.random.default_rng(12345)
    worst = 0.0
    for _ in range(200):
        xa, wa = _random_raw(rng)
        xb, wb = _random_raw(rng)
        ref = wasserstein_distance(xa, xb, wa, wb)
        got = w1(categorical(xa, wa), categorical(xb, wb))
        worst = max(worst, abs(got - ref) / max(1.0, abs(ref)))
    assert worst <= 1e-10, worst


def test_w1_w2_match_exact_rational_coupling():
    """W1 and W2 equal the exact monotone coupling computed in rational arithmetic (independent reference)."""
    rng = np.random.default_rng(7)
    for _ in range(100):
        xa, wa = _random_raw(rng)
        xb, wb = _random_raw(rng)
        ref1, ref2sq = _nw_reference(xa, wa, xb, wb)
        a, b = categorical(xa, wa), categorical(xb, wb)
        assert abs(w1(a, b) - ref1) <= 1e-10 * max(1.0, ref1)
        assert abs(w2(a, b) - np.sqrt(ref2sq)) <= 1e-10 * max(1.0, np.sqrt(ref2sq))


def test_w2_equal_size_samples():
    """Test 5: two equal-size equal-weight samples give W2 = sqrt(mean((sort(a) - sort(b))^2)) to 1e-10."""
    rng = np.random.default_rng(5)
    for n in (1, 2, 3, 10, 100, 1000, 4096):
        sa = rng.normal(0.3, 1.2, size=n)
        sb = rng.standard_t(3, size=n) - 0.4
        ref = np.sqrt(np.mean((np.sort(sa) - np.sort(sb)) ** 2))
        assert abs(w2(empirical(sa), empirical(sb)) - ref) <= 1e-10 * max(1.0, ref)
        ref1 = np.mean(np.abs(np.sort(sa) - np.sort(sb)))
        assert abs(w1(empirical(sa), empirical(sb)) - ref1) <= 1e-10 * max(1.0, ref1)
    # samples with repeated values (merged atoms)
    sa = rng.integers(0, 4, size=500).astype(float)
    sb = rng.integers(1, 6, size=500).astype(float)
    ref = np.sqrt(np.mean((np.sort(sa) - np.sort(sb)) ** 2))
    assert abs(w2(empirical(sa), empirical(sb)) - ref) <= 1e-10


def test_inequalities_symmetry_triangle():
    """Test 6: |dmean| <= W1 <= W2; W2^2 >= dmean^2 + dsd^2 (project.md §4.4); symmetry; triangle; W(a, a) = 0."""
    rng = np.random.default_rng(99)
    slack = 1e-12
    for _ in range(300):
        a, b, c = (categorical(*_random_raw(rng)) for _ in range(3))
        d1, d2 = w1(a, b), w2(a, b)
        dm = mean(a) - mean(b)
        ds = std(a) - std(b)
        scale = max(1.0, d2)
        assert abs(dm) <= d1 + slack * scale
        assert d1 <= d2 + slack * scale
        assert d2 ** 2 >= dm ** 2 + ds ** 2 - slack * scale ** 2
        assert abs(w1(b, a) - d1) <= slack * scale and abs(w2(b, a) - d2) <= slack * scale
        assert w1(a, c) <= d1 + w1(b, c) + slack * scale
        assert w2(a, c) <= d2 + w2(b, c) + slack * scale
        assert w1(a, a) == 0.0 and w2(a, a) == 0.0


def test_w1_many():
    rng = np.random.default_rng(3)
    la = [categorical(*_random_raw(rng)) for _ in range(5)]
    lb = [categorical(*_random_raw(rng)) for _ in range(5)]
    np.testing.assert_array_equal(w1_many(la, lb), [w1(a, b) for a, b in zip(la, lb)])
    with pytest.raises(ValueError):
        w1_many(la, lb[:4])


# --------------------------------------------------------------------------------------------------------------------
# Brief tests 7-8: quantile function and head readers
# --------------------------------------------------------------------------------------------------------------------

def test_quantile_fn_at_jump_points():
    """Test 7: F^-1(u) = smallest x with F(x) >= u; at u = F(x_i) exactly the result is x_i."""
    d = categorical([0.0, 1.0, 3.0], [0.25, 0.5, 0.25])  # cumulative weights 0.25, 0.75, 1 (exact in binary)
    np.testing.assert_array_equal(quantile_fn(d, [0.25, 0.75, 1.0]), [0.0, 1.0, 3.0])
    eps = 1e-12
    np.testing.assert_array_equal(quantile_fn(d, [0.25 + eps, 0.75 + eps]), [1.0, 3.0])
    np.testing.assert_array_equal(quantile_fn(d, [1e-300, 0.1, 0.25 - eps, 0.5, 0.75 - eps]), [0, 0, 0, 1, 1])
    assert quantile_fn(d, 0.0) == 0.0  # u = 0: the smallest support point (documented choice)
    assert isinstance(quantile_fn(d, 0.5), float)
    # CDF is right-continuous: the jump belongs to the atom.
    np.testing.assert_array_equal(cdf(d, [-1.0, 0.0, 0.5, 1.0 - eps, 1.0, 3.0, 9.0]), [0, 0.25, 0.25, 0.25, 0.75, 1, 1])
    for bad in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError):
            quantile_fn(d, bad)


def test_quantile_fn_galois_property_on_random_laws():
    """For random laws: F^-1(F(x_i)) = x_i at every atom, and F^-1(u) is the smallest atom with F >= u."""
    rng = np.random.default_rng(11)
    for _ in range(100):
        d = categorical(*_random_raw(rng))
        np.testing.assert_array_equal(quantile_fn(d, cdf(d, d.x)), d.x)
        u = rng.random(200)
        q = quantile_fn(d, u)
        assert np.all(cdf(d, q) >= u)
        # the atom just below q has F < u
        idx = np.searchsorted(d.x, q)
        below = np.where(idx > 0, cdf(d, d.x[np.maximum(idx - 1, 0)]), -1.0)
        assert np.all(below < u)


def test_quantiles_reader_sorts_crossing_values():
    """Test 8: QR quantiles are sorted first; F^-1(u) is the ceil(u*m)-th smallest theta (sketch §1)."""
    theta = np.array([3.0, 1.0, 2.0, 0.5, 2.0])  # crossing, with a tie
    d = quantiles(theta)
    np.testing.assert_array_equal(d.x, [0.5, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(d.w, [0.2, 0.2, 0.4, 0.2], rtol=0, atol=1e-15)
    m = theta.size
    srt = np.sort(theta)
    u = (np.arange(1, m + 1) - 0.5) / m
    np.testing.assert_array_equal(quantile_fn(d, u), srt[np.ceil(u * m).astype(int) - 1])
    rng = np.random.default_rng(1)
    th = rng.normal(size=200)
    d = quantiles(th)
    u = rng.uniform(1e-6, 1.0, size=5000)
    u = u[np.abs(u * 200 - np.round(u * 200)) > 1e-9]  # away from the exact multiples of 1/m
    np.testing.assert_array_equal(quantile_fn(d, u), np.sort(th)[np.ceil(u * 200).astype(int) - 1])
    # sorted and unsorted theta give the same law
    assert w1(quantiles(th), quantiles(np.sort(th))) == 0.0


def test_categorical_reader_with_zero_probability_atoms():
    """Test 8: zero-probability atoms are dropped and never returned by the quantile function."""
    z = np.array([0.0, 1.0, 2.0, 3.0])
    p = np.array([0.0, 0.5, 0.0, 0.5])
    d = categorical(z, p)
    np.testing.assert_array_equal(d.x, [1.0, 3.0])
    assert quantile_fn(d, 0.0) == 1.0
    np.testing.assert_array_equal(quantile_fn(d, [0.3, 0.5, 0.5 + 1e-12, 1.0]), [1.0, 1.0, 3.0, 3.0])
    assert w1(d, categorical([1.0, 3.0], [0.5, 0.5])) == 0.0
    # reader = the first z_i whose cumulative probability >= u, checked against a plain loop
    rng = np.random.default_rng(2)
    z = np.linspace(-10, 10, 51)
    p = _random_weights(rng, 51, p_zero=0.5)
    d = categorical(z, p)
    for u in rng.random(300):
        cum = 0.0
        for zi, pi in zip(z, p):
            cum += pi
            if pi > 0 and cum >= u:
                break
        assert quantile_fn(d, u) == zi


def test_point_histogram_empirical_readers():
    assert np.all(quantile_fn(point(2.5), [0.0, 0.3, 1.0]) == 2.5)
    rng = np.random.default_rng(4)
    c = np.linspace(-5, 5, 101)
    p = _random_weights(rng, 101)
    dh, dc = histogram(c, p), categorical(c, p)
    np.testing.assert_array_equal(dh.x, dc.x)
    np.testing.assert_array_equal(dh.w, dc.w)
    s = rng.normal(size=1000)
    de = empirical(s)
    t = rng.normal(size=50)
    np.testing.assert_allclose(cdf(de, t), [(s <= ti).mean() for ti in t], rtol=0, atol=1e-12)


def test_mean_std_quantiles_at():
    rng = np.random.default_rng(6)
    x, w = _random_raw(rng)
    d = categorical(x, w)
    mu = np.sum(x * w)
    assert mean(d) == pytest.approx(mu, abs=1e-12)
    assert std(d) == pytest.approx(np.sqrt(np.sum(w * (x - mu) ** 2)), abs=1e-12)
    np.testing.assert_array_equal(quantiles_at(d), quantile_fn(d, [0.1, 0.5, 0.9]))
    s = summary(d, point(0.0), us=(0.25, 0.75))
    assert set(s) == {"w1", "w2", "mean_a", "mean_b", "mean_err", "sd_a", "sd_b", "sd_err",
                      "q25_a", "q75_a", "q25_b", "q75_b"}


# --------------------------------------------------------------------------------------------------------------------
# Brief test 9: speed
# --------------------------------------------------------------------------------------------------------------------

def test_speed_large_gt_against_head():
    """Test 9: W1 and W2 between a 4e5-atom law and a 200-atom law each take < 1 s."""
    rng = np.random.default_rng(0)
    n = 400_000
    t0 = time.perf_counter()
    gt = categorical(np.linspace(-200.0, 200.0, n), rng.random(n), renorm=True)
    t_build = time.perf_counter() - t0
    head = quantiles(rng.normal(0.0, 20.0, size=200))
    t0 = time.perf_counter()
    d1 = w1(gt, head)
    t_w1 = time.perf_counter() - t0
    t0 = time.perf_counter()
    d2 = w2(gt, head)
    t_w2 = time.perf_counter() - t0
    t0 = time.perf_counter()
    summary(gt, head)
    t_sum = time.perf_counter() - t0
    print(f"\nspeed: build {t_build:.4f} s, w1 {t_w1:.4f} s, w2 {t_w2:.4f} s, summary {t_sum:.4f} s "
          f"(n_gt={gt.x.size}, n_head={head.x.size}, w1={d1:.6f}, w2={d2:.6f})")
    assert np.isfinite(d1) and np.isfinite(d2) and d1 <= d2
    assert t_build < 1.0 and t_w1 < 1.0 and t_w2 < 1.0 and t_sum < 2.0
