"""Learner tests: the stop-gradient equality test (PROJECT §4.3(c)), PDC target wiring, replay stacking."""
import numpy as np
import jax
import jax.numpy as jnp

from pdc import losses as LS
from pdc.learner import Packed, ARMS, REQUIRED_ARMS, td_loss, head_means
from pdc.replay import Replay


def _batch(n, B=32, A=4, seed=0):
    r = np.random.default_rng(seed)
    one = dict(s=r.integers(0, 255, (B, 84, 84, 4), dtype=np.uint8), a=r.integers(0, A, B).astype(np.int32),
               r=np.clip(r.normal(size=B), -1, 1).astype(np.float32), d=(r.random(B) < 0.1).astype(np.float32),
               s2=r.integers(0, 255, (B, 84, 84, 4), dtype=np.uint8))
    return {k: jnp.asarray(np.stack([v] * n)) for k, v in one.items()}


def _leaves(p, name):
    return jax.tree_util.tree_leaves(p["params"][name])


def test_stopgrad_base_follows_mse():
    """Run at full float32 precision: TF32 rounding (GPU default) is amplified by Adam on near-zero gradients.
    With stop-gradient between level heads and trunk, and base acting, the base head and trunk of
    pdc-mse-c51-base-sg follow the mse learner step for step (same seed, same batches)."""
    jax.config.update("jax_default_matmul_precision", "highest")
    ag = Packed([("mse", 0), ("pdc-mse-c51-base-sg", 0), ("pdc-mse-c51-base", 0)], 4)
    fm, fp = ag.fams
    for name in ("trunk", "base"):
        for a, b in zip(_leaves(fm.params, name), _leaves(fp.params, name)):
            np.testing.assert_array_equal(np.asarray(a[0]), np.asarray(b[0]))   # identical init
    key = jax.random.PRNGKey(0)
    for step in range(12):
        ag.update(_batch(3, seed=step), jax.random.fold_in(key, step))
        if step % 4 == 3:
            ag.sync_targets()
    for name in ("trunk", "base"):
        for a, b in zip(_leaves(fm.params, name), _leaves(fp.params, name)):
            d_sg = float(jnp.abs(a[0] - b[0]).max())
            d_nosg = float(jnp.abs(a[0] - b[1]).max())
            assert d_sg < 2e-5, (name, d_sg)
            assert d_nosg > 100 * max(d_sg, 1e-9), (name, d_nosg, d_sg)
    jax.config.update("jax_default_matmul_precision", "default")


def test_without_stopgrad_trunk_differs():
    ag = Packed([("mse", 0), ("pdc-mse-c51-base", 0)], 4)
    for step in range(5):
        ag.update(_batch(2, seed=step), jax.random.PRNGKey(step))
    a = _leaves(ag.fams[0].params, "trunk")[0][0]
    b = _leaves(ag.fams[1].params, "trunk")[0][0]
    assert float(jnp.abs(a - b).max()) > 1e-6


def test_all_arms_finite_and_rand_heads():
    learners = [(a, 0) for a in REQUIRED_ARMS] + [("pdc-mse-c51-base-l1x4", 0)]
    ag = Packed(learners, 6)
    hs = {}
    for step in range(25):
        m = ag.update(_batch(len(learners), A=6, seed=step), jax.random.PRNGKey(step))
        for f, mm in zip(ag.fams, m):
            assert np.all(np.isfinite(np.asarray(mm["loss"])))
            for j, i in enumerate(f.idx):
                hs.setdefault(learners[i][0], set()).add(int(np.asarray(mm["h"])[j]))
    assert hs["pdc-mse-c51-rand"] == {0, 1, 2, 3, 4}, hs["pdc-mse-c51-rand"]
    assert hs["pdc-hlg-qr-rand"] == {0, 1, 2, 3, 4}
    assert hs["pdc-mse-c51-base"] == {0} and hs["mse"] == {0}


def test_pdc_level_targets_by_hand():
    """Level 1 fits twohot(y) of the base target; level 2 fits the projected backup of target level 1 at (s',a');
    a' is the argmax of the acting head's mean in the target net."""
    arm = ARMS["pdc-mse-c51-base"]
    from pdc.nets import QNet
    net = QNet(4, "scalar", "cat", 4)
    p = net.init(jax.random.PRNGKey(1), jnp.zeros((1, 84, 84, 4), jnp.uint8))
    tp = net.init(jax.random.PRNGKey(2), jnp.zeros((1, 84, 84, 4), jnp.uint8))
    b = {k: v[0] for k, v in _batch(1, B=4, seed=3).items()}
    cfg = dict(cat_type=jnp.int32(0), level_sg=jnp.float32(0), dup=jnp.float32(0))
    loss, _ = td_loss(net, p, tp, b, 0, cfg)
    to = net.apply(tp, b["s2"]); o = net.apply(p, b["s"])
    a2 = np.argmax(np.asarray(to["base"][..., 0]), -1)
    disc = 0.99 * (1 - np.asarray(b["d"]))
    y = np.asarray(b["r"]) + disc * np.asarray(to["base"][..., 0])[np.arange(4), a2]
    a = np.asarray(b["a"])
    ref = 0.5 * (np.asarray(o["base"][..., 0])[np.arange(4), a] - y) ** 2
    lev = np.asarray(o["lev"]); tlev = np.asarray(to["lev"])
    for i in range(4):
        t = [np.asarray(LS.twohot(jnp.float32(y[i])))]
        for k in range(1, 4):
            t.append(np.asarray(LS.c51_target(jnp.float32(b["r"][i]), jnp.float32(disc[i]),
                                              jax.nn.softmax(jnp.asarray(tlev[i, k - 1, a2[i]])))))
        for k in range(4):
            ref[i] += float(LS.cross_entropy(jnp.asarray(t[k]), jnp.asarray(lev[i, k, a[i]])))
    assert abs(float(loss) - ref.mean()) < 1e-3 * max(1, abs(ref.mean()))


def test_replay_stacking_and_episode_boundaries():
    rb = Replay(1, 10, [np.random.default_rng(0)])
    # episode 1: frames 1,2,3 (actions at 1,2), final frame 3; episode 2: frames 11,12,...
    fr = lambda v: np.full((1, 84, 84), v, np.uint8)
    rb.write_all(fr(1), 0, 0.0, 0.0, True, np.array([0]))
    rb.write_all(fr(2), 1, 1.0, 1.0, True, np.array([1]))       # terminal transition 2 -> 3
    rb.write_all(fr(3), 0, 0.0, 0.0, False, np.array([2]))      # final frame, not a start
    rb.write_all(fr(11), 2, 0.0, 0.0, True, np.array([0]))
    rb.write_all(fr(12), 3, 0.0, 0.0, True, np.array([1]))
    rb.write_all(fr(13), 3, 0.0, 0.0, True, np.array([2]))
    g = rb.gather(np.array([[1, 3, 4]]))
    s, s2 = g["s"][0, :, 0, 0], g["s2"][0, :, 0, 0]
    np.testing.assert_array_equal(s[0], [0, 0, 1, 2]); np.testing.assert_array_equal(s2[0], [0, 1, 2, 3])
    np.testing.assert_array_equal(s[1], [0, 0, 0, 11]); np.testing.assert_array_equal(s2[1], [0, 0, 11, 12])
    np.testing.assert_array_equal(s[2], [0, 0, 11, 12]); np.testing.assert_array_equal(s2[2], [0, 11, 12, 13])
    assert g["d"][0, 0] == 1.0 and g["r"][0, 0] == 1.0
    ok = rb._ok(0, np.arange(6))
    np.testing.assert_array_equal(ok, [True, True, False, True, True, False])   # 2 final frame; 5 has no successor
