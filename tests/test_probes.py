"""Probe regression tests (Step 4)."""
import numpy as np

from pdc_initial.probes import ridge_r2


def test_almost_silent_unit_does_not_blow_up_heldout_r2():
    """A ReLU-like unit that fires on 1 training state but on many test states must not wreck held-out R^2."""
    rng = np.random.default_rng(0)
    n, d = 4000, 64
    ep = np.repeat(np.arange(20), n // 20)
    X = np.maximum(rng.normal(size=(n, d)), 0)
    y = X[:, :8].sum(1) + 0.1 * rng.normal(size=n)
    tr = ep < 14
    te = ~tr
    X[:, -1] = 0.0
    X[np.nonzero(tr)[0][5], -1] = 0.02              # almost silent on training states (old code kept it)
    X[te, -1] = rng.uniform(0, 5, te.sum())          # active on test states
    r2, _ = ridge_r2(X, y, tr, te, ep)
    assert r2 > 0.9, r2


def test_constant_features_give_nan():
    X = np.ones((100, 4)); y = np.arange(100.0)
    tr = np.arange(100) < 70
    r2, pred = ridge_r2(X, y, tr, ~tr)
    assert np.isnan(r2) and pred.shape == (30,)
