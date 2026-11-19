"""Learner tests: stop-gradient equality (PROJECT §4.3(c)), PDC target wiring, replay stacking, env truncation."""
import numpy as np
import jax
import jax.numpy as jnp

from pdc_initial import losses as LS
from pdc_initial.learner import Packed, ARMS, REQUIRED_ARMS, td_loss, build_stacks, B_MSE
from pdc_initial.nets import QNet
from pdc_initial.replay import Replay


def _batch(n, B=32, A=4, seed=0, stack=4):
    r = np.random.default_rng(seed)
    one = dict(frames=r.integers(0, 255, (B, stack + 1, 84, 84), dtype=np.uint8),
               off=r.integers(0, stack, B).astype(np.int32), a=r.integers(0, A, B).astype(np.int32),
               r=np.clip(r.normal(size=B), -1, 1).astype(np.float32), d=(r.random(B) < 0.1).astype(np.float32))
    return {k: jnp.asarray(np.stack([v] * n)) for k, v in one.items()}


def _fam(ag, name):
    return [f for f in ag.fams if f["name"] == name][0], getattr(ag, f"st_{name}")


def _leaves(st, name, j):
    return [x[j] for x in jax.tree_util.tree_leaves(st["params"]["params"][name])]


def test_stopgrad_base_follows_mse():
    """At full float32 precision (TF32 rounding is amplified by Adam on near-zero gradients), the trunk and base head
    of pdc-mse-c51-base-sg follow the mse learner (same seed, same batches); without stop-gradient they do not."""
    jax.config.update("jax_default_matmul_precision", "highest")
    ag = Packed([("mse", 0), ("pdc-mse-c51-base-sg", 0), ("pdc-mse-c51-base", 0)], 4)
    for name in ("trunk", "q0"):
        st = ag.st_C
        for a, b in zip(_leaves(st, name, 0), _leaves(st, name, 1)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))     # identical init
    for step in range(12):
        ag.update(_batch(3, seed=step), jax.random.PRNGKey(step))
        if step % 4 == 3:
            ag.sync_targets()
    st = ag.st_C
    for name in ("trunk", "q0"):
        for a, b, c in zip(_leaves(st, name, 0), _leaves(st, name, 1), _leaves(st, name, 2)):
            d_sg, d_nosg = float(jnp.abs(a - b).max()), float(jnp.abs(a - c).max())
            assert d_sg < 2e-5, (name, d_sg)
            assert d_nosg > 100 * max(d_sg, 1e-9), (name, d_nosg, d_sg)
    jax.config.update("jax_default_matmul_precision", "default")


def test_init_shared_across_families():
    ag = Packed([("mse", 3), ("qr", 3)], 4)
    a = _leaves(ag.st_C, "trunk", 0)
    b = _leaves(ag.st_Q, "trunk", 0)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_all_arms_finite_and_rand_heads():
    learners = [(a, 0) for a in REQUIRED_ARMS] + [("pdc-mse-c51-base-l1x4", 0), ("pdc-mse-c51-base-sg", 0)]
    ag = Packed(learners, 6)
    hs = {}
    for step in range(25):
        m = ag.update(_batch(len(learners), A=6, seed=step), jax.random.PRNGKey(step))
        for f, mm in zip(ag.fams, m):
            assert np.all(np.isfinite(np.asarray(mm["loss"])))
            for j, i in enumerate(f["idx"]):
                hs.setdefault(learners[i][0], set()).add(int(np.asarray(mm["h"])[j]))
    assert hs["pdc-mse-c51-rand"] == {0, 1, 2, 3, 4}, hs["pdc-mse-c51-rand"]
    assert hs["pdc-hlg-qr-rand"] == {0, 1, 2, 3, 4}
    assert hs["pdc-mse-c51-base"] == {0} and hs["mse"] == {0} and hs["qr"] == {0}
    obs = jnp.asarray(np.random.default_rng(0).integers(0, 255, (len(learners), 84, 84, 4), dtype=np.uint8))
    acts = np.asarray(ag.act(obs, jnp.zeros(len(learners), jnp.int32)))
    assert acts.shape == (len(learners),) and acts.min() >= 0 and acts.max() < 6


def _one(b, j=0):
    s, s2 = build_stacks(b["frames"][j], b["off"][j], 4)
    return dict(s=s, s2=s2, a=b["a"][j], r=b["r"][j], d=b["d"][j])


def test_pdc_level_targets_by_hand_c51_and_qr():
    """c51 levels: level 1 = twohot(y), level k = projected backup of target level k-1 at (s',a').
    qr levels: level 1 = sample y, level k = r + disc * target quantiles of level k-1. a' from head h (here h = 2)."""
    b = _one(_batch(1, B=4, seed=3))
    for fam, base in (("C", B_MSE), ("Q", 2)):
        net = QNet(4, fam, 4)
        p = net.init(jax.random.PRNGKey(1), jnp.zeros((1, 84, 84, 4), jnp.uint8))
        tp = net.init(jax.random.PRNGKey(2), jnp.zeros((1, 84, 84, 4), jnp.uint8))
        cfg = dict(base=jnp.int32(base), has_lev=jnp.int32(1), level_sg=jnp.float32(0), dup=jnp.float32(0))
        h = 2
        loss, _ = td_loss(net, p, tp, b, h, cfg)
        to = jax.tree_util.tree_map(np.asarray, net.apply(tp, b["s2"]))
        o = jax.tree_util.tree_map(np.asarray, net.apply(p, b["s"]))
        lv = to["lev"]
        lmean = (np.asarray(jax.nn.softmax(lv)) @ np.asarray(LS.ATOMS)) if fam == "C" else lv.mean(-1)   # [B,L,A]
        a2 = np.argmax(lmean[:, h - 1], -1)
        if base == B_MSE:
            v = to["q0"][np.arange(4), a2]
        else:
            v = np.asarray(jax.nn.softmax(to["cat0"][np.arange(4), a2])) @ np.asarray(LS.HL_CENTRES)
        disc = 0.99 * (1 - np.asarray(b["d"])); r = np.asarray(b["r"]); a = np.asarray(b["a"])
        y = r + disc * v
        ref = np.zeros(4)
        for i in range(4):
            if base == B_MSE:
                ref[i] = 0.5 * (o["q0"][i, a[i]] - y[i]) ** 2
            else:
                ref[i] = float(LS.cross_entropy(LS.hl_gauss(jnp.float32(y[i])), jnp.asarray(o["cat0"][i, a[i]])))
            for k in range(4):
                if fam == "C":
                    t = LS.twohot(jnp.float32(y[i])) if k == 0 else LS.c51_target(
                        jnp.float32(r[i]), jnp.float32(disc[i]), jax.nn.softmax(jnp.asarray(lv[i, k - 1, a2[i]])))
                    ref[i] += float(LS.cross_entropy(t, jnp.asarray(o["lev"][i, k, a[i]])))
                else:
                    T = np.array([y[i]]) if k == 0 else r[i] + disc[i] * lv[i, k - 1, a2[i]]
                    ref[i] += float(LS.quantile_huber(jnp.asarray(o["lev"][i, k, a[i]]), jnp.asarray(T)))
        assert abs(float(loss) - ref.mean()) < 1e-3 * max(1, abs(ref.mean())), (fam, float(loss), ref.mean())


def test_replay_stacking_and_episode_boundaries():
    rb = Replay(1, 10, [np.random.default_rng(0)])
    fr = lambda v: np.full((1, 84, 84), v, np.uint8)
    rb.write_all(fr(1), 0, 0.0, 0.0, True, np.array([0]))
    rb.write_all(fr(2), 1, 1.0, 1.0, True, np.array([1]))       # terminal transition 2 -> 3
    rb.write_all(fr(3), 0, 0.0, 0.0, False, np.array([2]))      # final frame, not a start
    rb.write_all(fr(11), 2, 0.0, 0.0, True, np.array([0]))
    rb.write_all(fr(12), 3, 0.0, 0.0, True, np.array([1]))
    rb.write_all(fr(13), 3, 0.0, 0.0, True, np.array([2]))
    g = rb.gather(np.array([[1, 3, 4]]))
    s, s2 = build_stacks(jnp.asarray(g["frames"][0]), jnp.asarray(g["off"][0]), 4)
    s, s2 = np.asarray(s)[:, 0, 0], np.asarray(s2)[:, 0, 0]
    np.testing.assert_array_equal(s[0], [0, 0, 1, 2]); np.testing.assert_array_equal(s2[0], [0, 1, 2, 3])
    np.testing.assert_array_equal(s[1], [0, 0, 0, 11]); np.testing.assert_array_equal(s2[1], [0, 0, 11, 12])
    np.testing.assert_array_equal(s[2], [0, 0, 11, 12]); np.testing.assert_array_equal(s2[2], [0, 11, 12, 13])
    assert g["d"][0, 0] == 1.0 and g["r"][0, 0] == 1.0
    np.testing.assert_array_equal(rb._ok(0, np.arange(6)), [True, True, False, True, True, False])
    rb1 = Replay(1, 10, [np.random.default_rng(0)], stack=1)               # frame stack 1 (manipulation)
    rb1.write_all(fr(5), 0, 0.0, 0.0, True, np.array([0])); rb1.write_all(fr(6), 0, 0.0, 0.0, True, np.array([1]))
    g = rb1.gather(np.array([[0]]))
    s, s2 = build_stacks(jnp.asarray(g["frames"][0]), jnp.asarray(g["off"][0]), 1)
    assert int(s[0, 0, 0, 0]) == 5 and int(s2[0, 0, 0, 0]) == 6


def test_env_truncation_is_not_termination():
    from pdc_initial.envs import Envs
    e = Envs("Breakout", 2, [0, 1], max_steps=30)
    seen = False
    for _ in range(31):
        _, _, te, tr, fin = e.step(np.ones(4, np.int32))
        if fin:
            assert all(x[3] for x in fin) and not te.any() and tr.all()
            seen = True
            break
    assert seen


def test_lr_swap_arms_config():
    """C1 control: mse-tb2 and hlgauss-tb1 differ from mse and hlgauss only in lr and eps, in the real packed cfg."""
    names = ["mse", "mse-tb2", "hlgauss", "hlgauss-tb1"]
    ag = Packed([(a, 0) for a in names], 4)
    f, _ = _fam(ag, "C")
    cfg = {k: np.asarray(v) for k, v in f["cfg"].items()}
    assert [ag.learners[i][0] for i in f["idx"]] == names
    np.testing.assert_allclose(cfg["lr"], [6.25e-5, 2.5e-4, 2.5e-4, 6.25e-5], rtol=1e-6)
    np.testing.assert_allclose(cfg["eps"], [1.5e-4, 3.125e-4, 3.125e-4, 1.5e-4], rtol=1e-6)
    assert list(cfg["base"]) == [B_MSE, B_MSE, ARMS["hlgauss"].base, ARMS["hlgauss"].base]
    for k in ("has_lev", "act_rand", "level_sg", "dup"):
        assert not cfg[k].any(), k


def test_lr_swap_pdc_arms_config():
    """C1 control for the PDC base factor: the -tb arms differ from their parents only in lr and eps (real packed cfg)."""
    for lev, fam in (("c51", "C"), ("qr", "Q")):
        names = [f"pdc-mse-{lev}-base", f"pdc-mse-{lev}-base-tb2", f"pdc-hlg-{lev}-base", f"pdc-hlg-{lev}-base-tb1"]
        ag = Packed([(a, 0) for a in names], 4)
        f, _ = _fam(ag, fam)
        cfg = {k: np.asarray(v) for k, v in f["cfg"].items()}
        assert [ag.learners[i][0] for i in f["idx"]] == names
        np.testing.assert_allclose(cfg["lr"], [6.25e-5, 2.5e-4, 2.5e-4, 6.25e-5], rtol=1e-6)
        np.testing.assert_allclose(cfg["eps"], [1.5e-4, 3.125e-4, 3.125e-4, 1.5e-4], rtol=1e-6)
        assert list(cfg["base"]) == [B_MSE, B_MSE, ARMS["hlgauss"].base, ARMS["hlgauss"].base]
        assert list(cfg["has_lev"]) == [1, 1, 1, 1]
        for k in ("act_rand", "level_sg", "dup"):
            assert not cfg[k].any(), k
