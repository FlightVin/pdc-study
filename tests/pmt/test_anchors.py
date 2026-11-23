"""The six anchors (src/pdc_mta/anchors.py, losses.py) against the loop reference, plus the GPU update timing.

mta-spec §3–§4. Reference tests: float64 on the CPU device, a small encoder (channels 8, 16, 16; everything else at
the real values; PDC with L = 3), tolerance 1e-6. The batch covers d = 1 at every position of the 3-step window and
targets beyond and exactly at the support edges.
"""
import contextlib
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.experimental import enable_x64

from pdc_mta import anchors, atari_refs
from pdc_mta import heads as H
from pdc_mta import losses as LS
from pdc_mta import reference as R

SMALL = dict(channels=(8, 16, 16), dtype="float64", L=3)
TOL = 1e-6
pytestmark = pytest.mark.filterwarnings("ignore:shape requires ndarray:DeprecationWarning")
# one row per d pattern: d = 1 at each position of the window, and combinations
DONE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 1, 1], [1, 0, 1]], np.float32)


@contextlib.contextmanager
def f64_cpu():
    with enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        yield


def structured_obs(r, B):
    """Blocky images (6 x 6 blocks of 14 px) plus small noise, different per sample, so features differ by sample.

    (Pure uniform noise gives nearly the same features for every sample, so every sample picks the same action.)
    """
    blocks = np.repeat(np.repeat(r.integers(0, 256, (B, 6, 6, 4)), 14, axis=1), 14, axis=2)
    return np.clip(blocks + r.integers(-8, 9, (B, 84, 84, 4)), 0, 255).astype(np.uint8)


def make_batch(seed, B=8, done=DONE):
    r = np.random.default_rng(seed)
    rew = r.uniform(-3.0, 3.0, (B, 3)).astype(np.float32)
    rew[0] = [12.0, 9.0, 9.0]   # no d: y_3 far above +10 (clipped / projected onto the top atom)
    rew[1, 0] = 10.0            # d_0 = 1: point mass exactly at the top atom
    rew[2] = [-9.0, -9.0, 0.5]  # d_1 = 1: G_3 = -17.9, below -10
    rew[6, 0] = -15.0           # d_0 = 1: point mass clipped to -10
    batch = {
        "obs0": structured_obs(r, B),
        "obs1": structured_obs(r, B),
        "obs3": structured_obs(r, B),
        "act0": r.integers(0, 18, B).astype(np.int32),
        "task": r.integers(0, 26, B).astype(np.int32),
        "rew": rew,
        "done": np.asarray(done[:B], np.float32),
    }
    return {k: jnp.asarray(v) for k, v in batch.items()}


def network_outputs(a, params, tparams, batch, key):
    """Online outputs at augmented s_0, s_1, s_3 and target outputs at s_1, s_3, as float64 NumPy."""
    obs0, obs1, obs3 = a.augment(batch, key)
    f = jax.jit(a.net.apply)
    task = batch["task"]

    def np_(d):
        return {k: np.asarray(v, np.float64) for k, v in d.items()}

    return {"out0": np_(f(params, obs0, task)), "on1": np_(f(params, obs1, task)), "on3": np_(f(params, obs3, task)),
            "tg1": np_(f(tparams, obs1, task)), "tg3": np_(f(tparams, obs3, task))}


def build(anchor, **kw):
    a = anchors.make(anchors.AnchorConfig(anchor=anchor, **dict(SMALL, **kw)))
    return a, a.init(jax.random.PRNGKey(0)), a.init(jax.random.PRNGKey(1))


def run_reference(a, params, tparams, batch, key):
    c = a.cfg
    return R.ref_anchor(c.anchor, network_outputs(a, params, tparams, batch, key), np.asarray(batch["act0"]),
                        np.asarray(batch["rew"], np.float64), np.asarray(batch["done"], np.float64),
                        m=c.m, M=c.M, L=c.L, gamma=c.gamma, sigma_per_bin=c.sigma_per_bin, kappa=c.kappa, c_m=a.c_m,
                        level_n=c.level_n)


@pytest.mark.parametrize("anchor", [1, 2, 3, 4, 5, 6, 7])
def test_anchor_targets_and_losses_match_reference(anchor):
    with f64_cpu():
        a, params, tparams = build(anchor)
        batch = make_batch(10 + anchor)
        key = jax.random.PRNGKey(100 + anchor)
        loss, met = jax.jit(a.loss_fn)(params, tparams, batch, key)
        tg = jax.jit(a.targets)(params, tparams, batch, key)
        ref = run_reference(a, params, tparams, batch, key)
        B = batch["act0"].shape[0]

        np.testing.assert_array_equal(np.asarray(tg["a3"]), ref["a3"])
        if a.pdc:
            np.testing.assert_array_equal(np.asarray(tg["a1"]), ref["a1"])
        for s in a.specs:
            got = np.asarray(tg[s.name]).reshape(B, -1)
            want = np.array(ref["targets"][s.name], np.float64).reshape(B, -1)
            np.testing.assert_allclose(got, want, atol=TOL, rtol=0, err_msg=f"target {s.name}")
            for key_m, key_r in (("loss", "loss"), ("q_pred", "pred"), ("q_target", "tmean")):
                np.testing.assert_allclose(float(met[f"{key_m}/{s.name}"]), ref[key_r][s.name], atol=TOL, rtol=0,
                                           err_msg=f"{key_m}/{s.name}")
            if anchor == 4:
                np.testing.assert_allclose(float(met[f"loss_surrogate/{s.name}"]), ref["opt"][s.name], atol=TOL)
            g = float(met[f"gnorm_feat/{s.name}"])
            assert np.isfinite(g) and g > 0.0
        np.testing.assert_allclose(float(loss), ref["total"], atol=TOL, rtol=0)
        np.testing.assert_allclose(float(met["loss/total"]), ref["total"], atol=TOL, rtol=0)

        # the batch reaches both support edges (C51-type main heads: rows 0 and 1 are point masses at +10)
        if anchor in (2, 4, 7):
            t = np.asarray(tg["main"])
            np.testing.assert_allclose(t[0, -1], 1.0, atol=1e-9)
            np.testing.assert_allclose(t[1, -1], 1.0, atol=1e-9)
            np.testing.assert_allclose(t[6, 0], 1.0, atol=1e-9)

        grads = jax.jit(jax.grad(lambda p: a.loss_fn(p, tparams, batch, key)[0]))(params)
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(grads))
        assert float(optax.global_norm(grads["trunk"])) > 0.0


@pytest.mark.parametrize("anchor", [1, 2, 3, 4, 5, 6])
def test_point_mass_targets_when_terminal_at_first_step(anchor):
    """d_0 = 1 in every row: every target is the closed-form point mass at r~_0, whatever the networks say."""
    with f64_cpu():
        a, params, tparams = build(anchor)
        done = np.tile(np.array([[1, 0, 0]], np.float32), (8, 1))
        done[1::2, 1:] = 1.0  # later flags must not matter
        batch = make_batch(30 + anchor, done=done)
        r0 = np.array([-10.0, -4.0, 0.0, 2.0, 6.0, 10.0, -13.0, 11.0], np.float32)  # atoms and beyond the support
        batch["rew"] = batch["rew"].at[:, 0].set(r0)
        tg = a.targets(params, tparams, batch, jax.random.PRNGKey(5))
        m, M = a.cfg.m, a.cfg.M
        r0c = np.clip(r0.astype(np.float64), -10.0, 10.0)
        two_hot = np.array([R.ref_two_hot(v, m) for v in r0c])
        hl = np.array([R.ref_hl_encode(v, m, H.hl_sigma(m)) for v in r0c])
        assert np.all(two_hot.max(-1) > 1.0 - 1e-9)  # r~_0 lies on an atom (or is clipped to one): one-hot
        for s in a.specs:
            t = np.asarray(tg[s.name])
            if s.kind == "categorical" and s.support == "bins":
                np.testing.assert_allclose(t, hl, atol=1e-9)
            elif s.kind == "categorical":
                np.testing.assert_allclose(t, two_hot, atol=1e-9)
            elif s.kind == "quantile":
                np.testing.assert_allclose(t, np.broadcast_to(r0[:, None], t.shape), atol=1e-12)
            else:
                np.testing.assert_allclose(t, r0, atol=1e-12)
        if a.family == "qr":
            assert np.asarray(tg["main"]).shape == (8, M)


@pytest.mark.parametrize("anchor", [2, 5, 6])
def test_double_q_action_comes_from_online_acting_head(anchor):
    with f64_cpu():
        a, params, tparams = build(anchor)
        batch = make_batch(50 + anchor, done=np.zeros((8, 3), np.float32))
        key = jax.random.PRNGKey(9)
        _, obs1, obs3 = a.augment(batch, key)
        task = batch["task"]
        for s_name, obs in (("a3", obs3), ("a1", obs1)) if a.pdc else (("a3", obs3),):
            on = np.argmax(np.asarray(a.act_values(params, obs, task)), -1)
            tv = np.argmax(np.asarray(a.act_values(tparams, obs, task)), -1)
            assert np.any(on != tv), "online and target argmax agree everywhere; the test would not discriminate"
            np.testing.assert_array_equal(np.asarray(a.targets(params, tparams, batch, key)[s_name]), on)
            np.testing.assert_array_equal(np.asarray(a.targets(tparams, params, batch, key)[s_name]), tv)


def test_random_shift_is_an_edge_padded_crop():
    r = np.random.default_rng(7)
    obs = r.integers(0, 256, (16, 84, 84, 4), dtype=np.uint8)
    out = np.asarray(anchors.random_shift(jnp.asarray(obs), jax.random.PRNGKey(3), 4))
    assert out.shape == obs.shape and out.dtype == np.uint8
    padded = np.pad(obs, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="edge")
    offsets = []
    for b in range(16):
        hits = [(dy, dx) for dy in range(9) for dx in range(9)
                if np.array_equal(padded[b, dy:dy + 84, dx:dx + 84], out[b])]
        assert len(hits) == 1, hits
        offsets.append(hits[0])
    assert len(set(offsets)) > 1
    # loss_fn's augmentation shifts obs0, obs1, obs3 independently
    a = anchors.make(anchors.AnchorConfig(anchor=2, channels=(8, 16, 16)))
    same = jnp.asarray(obs[:8])
    o0, o1, o3 = a.augment({"obs0": same, "obs1": same, "obs3": same}, jax.random.PRNGKey(4))
    assert not np.array_equal(np.asarray(o0), np.asarray(o1)) and not np.array_equal(np.asarray(o0), np.asarray(o3))
    off = anchors.make(anchors.AnchorConfig(anchor=2, channels=(8, 16, 16), augment=False))
    assert all(x is same for x in off.augment({"obs0": same, "obs1": same, "obs3": same}, jax.random.PRNGKey(4)))


def test_anchor4_logit_gradient_through_head_loss():
    """d(batch-mean surrogate)/d(logits) = c_m C^T C (p - q) / B on the chosen action, 0 on other actions."""
    with f64_cpu():
        a, _, _ = build(4)
        spec = a.specs[0]
        r = np.random.default_rng(8)
        B, A, m = 5, 18, a.cfg.m
        x_all = jnp.asarray(r.normal(0.0, 2.0, (B, A, m)))
        act0 = jnp.asarray(r.integers(0, A, B))
        q = r.dirichlet(np.ones(m), size=B)
        g = np.asarray(jax.grad(lambda x: jnp.mean(LS.head_loss(a.family, spec, x, act0, jnp.asarray(q), a.c_m)["opt"]))(
            x_all))
        for b in range(B):
            want = np.array(R.ref_precond_grad(np.asarray(x_all)[b, int(act0[b])], q[b], a.c_m)) / B
            np.testing.assert_allclose(g[b, int(act0[b])], want, rtol=1e-10, atol=1e-14)
            others = np.delete(g[b], int(act0[b]), axis=0)
            assert np.all(others == 0.0)


@pytest.mark.parametrize("anchor", [1, 6])
def test_head_grad_norms_equal_explicit_per_head_gradients(anchor):
    with f64_cpu():
        a, params, tparams = build(anchor, L=2)
        batch = make_batch(60 + anchor)
        key = jax.random.PRNGKey(11)
        norms = jax.jit(a.head_grad_norms)(params, tparams, batch, key)
        obs0, obs1, obs3 = a.augment(batch, key)
        tgt = a._targets(params, tparams, batch, obs1, obs3)
        for s in a.specs:
            def head_loss(p, s=s):
                h = a.net.features(p, obs0, batch["task"])
                return a._head_loss_on_h(s, p, h, batch["act0"], tgt)
            want = float(optax.global_norm(jax.grad(head_loss)(params)["trunk"]))
            np.testing.assert_allclose(float(norms[f"gnorm_shared/{s.name}"]), want, rtol=1e-9)
        if len(a.specs) == 1:  # single head: equals the trunk part of the full loss gradient
            full = jax.grad(lambda p: a.loss_fn(p, tparams, batch, key)[0])(params)
            np.testing.assert_allclose(float(norms["gnorm_shared/main"]), float(optax.global_norm(full["trunk"])),
                                       rtol=1e-9)


def test_atari_refs_table():
    assert len(atari_refs.GAMES) == 26 and set(atari_refs.GAMES) == set(atari_refs.SCORES)
    assert atari_refs.GAMES[0] == "Alien" and atari_refs.GAMES[20] == "Pong" and atari_refs.GAMES[25] == "UpNDown"
    assert atari_refs.SCORES["Asterix"] == (210.0, 8503.3)
    assert atari_refs.hns("Pong", 14.6) == pytest.approx(1.0)
    assert atari_refs.hns("Pong", -20.7) == pytest.approx(0.0)
    assert atari_refs.hns("Breakout", 1.7 + 0.5 * (30.5 - 1.7)) == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------------------------------
# GPU: one jit-compiled loss_fn + AdamW + Polyak update per anchor at the real configuration, batch 256
# ---------------------------------------------------------------------------------------------------------------------
HAS_GPU = any(d.platform == "gpu" for d in jax.devices())


def gpu_batch(B=256, seed=0):
    r = np.random.default_rng(seed)
    done = (r.uniform(size=(B, 3)) < 0.05).astype(np.float32)
    return {
        "obs0": jnp.asarray(r.integers(0, 256, (B, 84, 84, 4), dtype=np.uint8)),
        "obs1": jnp.asarray(r.integers(0, 256, (B, 84, 84, 4), dtype=np.uint8)),
        "obs3": jnp.asarray(r.integers(0, 256, (B, 84, 84, 4), dtype=np.uint8)),
        "act0": jnp.asarray(r.integers(0, 18, B).astype(np.int32)),
        "task": jnp.asarray(r.integers(0, 26, B).astype(np.int32)),
        "rew": jnp.asarray(r.uniform(-1.0, 1.0, (B, 3)).astype(np.float32)),
        "done": jnp.asarray(done),
    }


def time_updates(a, batch, n_warm=3, n=20):
    params = a.init(jax.random.PRNGKey(0))
    tparams = jax.tree_util.tree_map(jnp.copy, params)
    opt = anchors.make_optimizer(1e-4)
    opt_state = opt.init(params)
    upd = jax.jit(anchors.make_update(a, opt), donate_argnums=(0, 1, 2))
    keys = jax.random.split(jax.random.PRNGKey(1), n_warm + n)
    t0 = time.perf_counter()
    params, tparams, opt_state, met = upd(params, tparams, opt_state, batch, keys[0])
    jax.block_until_ready(params)
    t_compile = time.perf_counter() - t0
    for k in keys[1:n_warm]:
        params, tparams, opt_state, met = upd(params, tparams, opt_state, batch, k)
    jax.block_until_ready(params)
    t0 = time.perf_counter()
    for k in keys[n_warm:]:
        params, tparams, opt_state, met = upd(params, tparams, opt_state, batch, k)
    jax.block_until_ready(params)
    dt = (time.perf_counter() - t0) / n
    return dt, t_compile, met, params, tparams


@pytest.mark.skipif(not HAS_GPU, reason="needs a GPU")
def test_gpu_update_time_per_anchor(capsys):
    from pdc_mta.net import param_count

    batch = gpu_batch()
    lines = [f"\n[pmt] device {jax.devices()[0].device_kind}; batch 256; one update = loss_fn + grad + AdamW + Polyak; "
             f"mean of 20 timed updates after 3 warm-up updates; default matmul precision"]
    for anchor in range(1, 7):
        a = anchors.make(anchors.AnchorConfig(anchor=anchor))
        dt, tc, met, params, tparams = time_updates(a, batch)
        assert np.isfinite(float(met["loss/total"])) and np.isfinite(float(met["grad_norm"]))
        n_tr, n_hd = param_count(params["trunk"]), param_count(params["heads"])
        line = (f"[pmt] anchor {anchor} ({a.family}, {len(a.specs)} heads): {dt * 1e3:.1f} ms/update "
                f"(compile+first {tc:.1f} s); params {n_tr + n_hd:,} (trunk {n_tr:,}, heads {n_hd:,})")
        if len(a.specs) > 1:
            hgn = jax.jit(a.head_grad_norms)
            out = hgn(params, tparams, batch, jax.random.PRNGKey(2))
            jax.block_until_ready(out)
            t0 = time.perf_counter()
            for i in range(5):
                out = hgn(params, tparams, batch, jax.random.PRNGKey(3 + i))
            jax.block_until_ready(out)
            assert all(np.isfinite(float(v)) for v in out.values())
            line += f"; head_grad_norms {(time.perf_counter() - t0) / 5 * 1e3:.1f} ms/call"
        lines.append(line)
        del params, tparams
    with jax.default_matmul_precision("highest"):
        a = anchors.make(anchors.AnchorConfig(anchor=2))
        dt, tc, met, params, tparams = time_updates(a, batch, n=10)
        lines.append(f"[pmt] anchor 2 with matmul precision 'highest' (no TF32): {dt * 1e3:.1f} ms/update")
    stats = jax.devices()[0].memory_stats() or {}
    if "peak_bytes_in_use" in stats:
        lines.append(f"[pmt] peak GPU memory of this test process: {stats['peak_bytes_in_use'] / 2**30:.2f} GiB")
    with capsys.disabled():
        print("\n".join(lines))



@pytest.mark.parametrize("anchor", [5, 6])
def test_three_step_levels_match_reference_and_differ_from_one_step(anchor):
    """Owner H7: with level_n = 3 every PDC level target matches the loop reference built on the 3-step window
    (G_3, gamma^3, s_3, a'_3); the base target is unchanged; the level targets differ from the 1-step ones."""
    with f64_cpu():
        a3_, params, tparams = build(anchor, level_n=3)
        a1_, _, _ = build(anchor)
        batch = make_batch(40 + anchor)
        key = jax.random.PRNGKey(400 + anchor)
        tg3 = jax.jit(a3_.targets)(params, tparams, batch, key)
        tg1 = jax.jit(a1_.targets)(params, tparams, batch, key)
        ref = run_reference(a3_, params, tparams, batch, key)
        B = batch["act0"].shape[0]
        np.testing.assert_array_equal(np.asarray(tg3["a1"]), ref["a1"])
        np.testing.assert_array_equal(np.asarray(tg3["a1"]), np.asarray(tg3["a3"]))
        for s in a3_.specs:
            got = np.asarray(tg3[s.name]).reshape(B, -1)
            want = np.array(ref["targets"][s.name], np.float64).reshape(B, -1)
            np.testing.assert_allclose(got, want, atol=TOL, rtol=0, err_msg=f"target {s.name}")
        np.testing.assert_allclose(np.asarray(tg3[a3_.specs[0].name]), np.asarray(tg1[a1_.specs[0].name]), atol=0)
        assert any(not np.allclose(np.asarray(tg3[s.name]), np.asarray(tg1[s.name])) for s in a3_.specs[1:])
        loss, _ = jax.jit(a3_.loss_fn)(params, tparams, batch, key)
        assert np.isfinite(float(loss))


def test_level_n_reaches_the_anchor_from_the_training_config():
    """The training Config's level_n survives coerce_config (AnchorConfig keeps only its own fields) and is checked."""
    from pdc_mta import train as TR
    cfg, _, _ = TR.config_from_args(TR.parse_args(["--anchor", "pdc_hl_c51", "--seed", "1", "--level-n", "3"]))
    assert cfg.level_n == 3 and anchors.coerce_config(cfg).level_n == 3
    cfg1, _, _ = TR.config_from_args(TR.parse_args(["--anchor", "pdc_hl_c51", "--seed", "1"]))
    assert cfg1.level_n == 1 and anchors.coerce_config(cfg1).level_n == 1
    with pytest.raises(AssertionError):
        anchors.AnchorConfig(anchor=5, level_n=2)
