"""Network and learner tests (validation Pass 2)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from atari_rescale.config import Config  # noqa: E402
from atari_rescale.learner import Learner  # noqa: E402


def make(method="c51", a=4):
    cfg = Config(game="Breakout", method=method, seed=1)
    lr = Learner(cfg, a)
    return cfg, lr, lr.init(jax.random.PRNGKey(0))


def test_architecture_shapes_and_counts():
    cfg, lr, st = make(a=4)
    _, feats = lr.net.apply({"params": st["online"]}, jnp.zeros((2, 84, 84, 4), jnp.uint8), return_features=True)
    assert feats["conv1"].shape == (2, 21, 21, 32)     # SAME: ceil(84/4)
    assert feats["conv2"].shape == (2, 11, 11, 64)     # ceil(21/2)
    assert feats["conv3"].shape == (2, 11, 11, 64)
    p = st["online"]
    assert p["fc"]["kernel"].shape == (7744, 512) and p["out"]["kernel"].shape == (512, 4 * 51)
    n = sum(x.size for x in jax.tree_util.tree_leaves(p))
    expect = (8 * 8 * 4 * 32 + 32) + (4 * 4 * 32 * 64 + 64) + (3 * 3 * 64 * 64 + 64) + (7744 * 512 + 512) + (512 * 204 + 204)
    assert n == expect
    for layer in ("conv1", "conv2", "conv3", "fc", "out"):
        k = np.asarray(p[layer]["kernel"])
        fan_in = int(np.prod(k.shape[:-1]))
        bound = np.sqrt(3.0 * (1.0 / np.sqrt(3.0)) / fan_in)   # variance_scaling uniform: sqrt(3*scale/fan_in)
        assert np.abs(k).max() <= bound + 1e-7 and np.abs(k).max() > 0.9 * bound
        assert not np.asarray(p[layer]["bias"]).any()


def test_same_init_across_methods():
    _, _, a = make("c51")
    _, _, b = make("hlgauss")
    for x, y in zip(jax.tree_util.tree_leaves(a["online"]), jax.tree_util.tree_leaves(b["online"])):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def batch(seed=0, a=4, b=32, terminal_frac=0.25):
    r = np.random.default_rng(seed)
    s = r.integers(0, 256, (b, 84, 84, 4), dtype=np.uint8)
    s2 = r.integers(0, 256, (b, 84, 84, 4), dtype=np.uint8)
    return (s, r.integers(0, a, b).astype(np.int32), r.normal(0, 3, b).astype(np.float32), s2,
            r.random(b) < terminal_frac)


@pytest.mark.parametrize("method", ["c51", "hlgauss"])
def test_target_uses_target_network_and_mask(method):
    cfg, lr, st = make(method)
    s, a, r, s2, t = batch()
    st2 = dict(st, online=jax.tree_util.tree_map(lambda x: x + 0.01, st["online"]))   # online != target
    lab1, _ = lr._targets(st2["target"], s2, jnp.asarray(r), jnp.asarray(t))
    lab2, _ = lr._targets(st["target"], s2, jnp.asarray(r), jnp.asarray(t))
    np.testing.assert_allclose(np.asarray(lab1), np.asarray(lab2))                  # online params irrelevant
    # terminal rows depend only on the reward
    s2b = np.asarray(s2).copy()
    s2b[t] = 0
    lab3, _ = lr._targets(st["target"], s2b, jnp.asarray(r), jnp.asarray(t))
    np.testing.assert_allclose(np.asarray(lab1)[t], np.asarray(lab3)[t], atol=1e-6)


@pytest.mark.parametrize("method", ["c51", "hlgauss"])
def test_train_step_updates_only_online_and_counts(method):
    cfg, lr, st = make(method)
    new, m = lr.train_step(st, batch(), jnp.float32(8.0), diag=True, heavy=True)
    assert np.isfinite(float(m["loss"]))
    changed = any(not np.array_equal(np.asarray(x), np.asarray(y)) for x, y in
                  zip(jax.tree_util.tree_leaves(new["online"]), jax.tree_util.tree_leaves(st["online"])))
    assert changed
    for x, y in zip(jax.tree_util.tree_leaves(new["target"]), jax.tree_util.tree_leaves(st["target"])):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    assert int(new["opt"][0].count) == 1
    assert float(m["label_mass_sum_maxabs_err"]) < 1e-5
    assert int(m["nonfinite/grads"]) == 0
