"""LayerNorm architecture checks (scope amendment §9: checks 3-11, 13-15). Labelled validation tests; not production
results. Check 12 (PDC correctness under LayerNorm) is covered by tests/ars/test_pdc.py, parametrized over both archs.
"""
import hashlib
import json
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import flax.linen as nn  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from atari_rescale.config import Config, seed_key  # noqa: E402
from atari_rescale.learner import Learner  # noqa: E402
from atari_rescale.network import LayerNorm  # noqa: E402

LN = ("ln1", "ln2", "ln3", "ln_fc")
LN_OF = {"conv1": "ln1", "conv2": "ln2", "conv3": "ln3", "fc": "ln_fc"}
METHODS = ("c51", "hlgauss", "pdc")
OV = dict(replay_capacity=6_000, min_replay_history=800, target_update_period=400, epsilon_decay_period=1_000,
          ckpt_every_env_steps=10 ** 9, probe_every_env_steps=1_000, diag_every_updates=50,
          diag_heavy_every_updates=200)


class PreAmendmentNetwork(nn.Module):
    """Verbatim copy of ClassificationNetwork at commit b816a05 (before the PDC and LayerNorm changes); check 10."""
    num_actions: int
    num_atoms: int = 51

    @nn.compact
    def __call__(self, x, return_features: bool = False):
        init = nn.initializers.variance_scaling(scale=1.0 / jnp.sqrt(3.0), mode="fan_in", distribution="uniform")
        x = x.astype(jnp.float32) / 255.0
        h1 = nn.relu(nn.Conv(32, (8, 8), (4, 4), padding="SAME", kernel_init=init, name="conv1")(x))
        h2 = nn.relu(nn.Conv(64, (4, 4), (2, 2), padding="SAME", kernel_init=init, name="conv2")(h1))
        h3 = nn.relu(nn.Conv(64, (3, 3), (1, 1), padding="SAME", kernel_init=init, name="conv3")(h2))
        flat = h3.reshape((h3.shape[0], -1))
        feat = nn.relu(nn.Dense(512, kernel_init=init, name="fc")(flat))
        logits = nn.Dense(self.num_actions * self.num_atoms, kernel_init=init, name="out")(feat)
        logits = logits.reshape((-1, self.num_actions, self.num_atoms))
        if return_features:
            return logits, {"conv1": h1, "conv2": h2, "conv3": h3, "fc": feat}
        return logits


def make(method="hlgauss", arch="layernorm", a=4, key=0, game="Breakout"):
    cfg = Config(game=game, method=method, seed=1, arch=arch)
    lr = Learner(cfg, a)
    return cfg, lr, lr.init(jax.random.PRNGKey(key))


def batch(seed=0, a=4, b=32, terminal_frac=0.25):
    r = np.random.default_rng(seed)
    s = r.integers(0, 256, (b, 84, 84, 4), dtype=np.uint8)
    s2 = r.integers(0, 256, (b, 84, 84, 4), dtype=np.uint8)
    return (s, r.integers(0, a, b).astype(np.int32), r.normal(0, 3, b).astype(np.float32), s2,
            r.random(b) < terminal_frac)


def ln_ref(x, gain, bias, eps=1e-5):
    """Independent float64 LayerNorm over the last axis, population variance."""
    x = np.asarray(x, np.float64)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return np.asarray(gain, np.float64) * (x - mu) / np.sqrt(var + eps) + np.asarray(bias, np.float64)


def flat(tree):
    return np.concatenate([np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(tree)])


def leaves_equal(a, b):
    return jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b) and all(
        np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(jax.tree_util.tree_leaves(a),
                                                                     jax.tree_util.tree_leaves(b)))


def randomize_ln(params, seed=0):
    rng = np.random.default_rng(seed)
    out = dict(params)
    for k in LN:
        c = params[k]["gain"].shape[0]
        out[k] = {"gain": jnp.asarray(rng.uniform(0.5, 1.5, c), jnp.float32),
                  "bias": jnp.asarray(rng.normal(0, 0.3, c), jnp.float32)}
    return out


# ---------------------------------------------------------------- checks 3, 4, 5
@pytest.mark.parametrize("method", METHODS)
def test_shapes_four_modules_affine_shapes_and_init(method):
    cfg, lr, st = make(method)
    p = st["online"]
    _, plain_lr, plain_st = make(method, arch="plain")
    assert set(p) - set(plain_st["online"]) == set(LN)                         # exactly four added modules
    assert set(plain_st["online"]) <= set(p)
    for k, c in zip(LN, (32, 64, 64, 512)):
        assert set(p[k]) == {"gain", "bias"}
        assert p[k]["gain"].shape == (c,) and p[k]["bias"].shape == (c,)     # [C] shared across locations
        np.testing.assert_array_equal(np.asarray(p[k]["gain"]), 1.0)
        np.testing.assert_array_equal(np.asarray(p[k]["bias"]), 0.0)
    for k in ("conv1", "conv2", "conv3", "fc"):
        assert "bias" in p[k]                                                 # conv/dense biases kept
    _, feats = lr.net.apply({"params": p}, jnp.zeros((2, 84, 84, 4), jnp.uint8), return_features=True)
    assert feats["conv1"].shape == (2, 21, 21, 32) and feats["conv2"].shape == (2, 11, 11, 64)
    assert feats["conv3"].shape == (2, 11, 11, 64) and feats["fc"].shape == (2, 512)
    assert set(feats["ln"]) == {"conv1", "conv2", "conv3", "fc"}


@pytest.mark.parametrize("method", METHODS)
def test_full_forward_matches_independent_reference(method):
    """Placement and axes: conv (lax, SAME) -> LN over channels -> ReLU, x3; flatten HWC; dense -> LN -> ReLU;
    linear heads. LayerNorm here is the float64 numpy reference; nothing else is normalized."""
    cfg, lr, st = make(method, a=4)
    p = randomize_ln(st["online"], seed=1)
    s = batch(seed=2, b=3)[0]
    got = np.asarray(lr.net.apply({"params": p}, s))
    x = s.astype(np.float32) / 255.0
    for name, stride in (("conv1", 4), ("conv2", 2), ("conv3", 1)):
        z = jax.lax.conv_general_dilated(jnp.asarray(x), p[name]["kernel"], (stride, stride), "SAME",
                                         dimension_numbers=("NHWC", "HWIO", "NHWC"),
                                         precision=jax.lax.Precision.HIGHEST)
        z = np.asarray(z, np.float64) + np.asarray(p[name]["bias"])
        x = np.maximum(ln_ref(z, p[LN_OF[name]]["gain"], p[LN_OF[name]]["bias"]), 0.0).astype(np.float32)
    h = x.reshape(3, -1).astype(np.float64)
    h = np.maximum(ln_ref(h @ np.asarray(p["fc"]["kernel"], np.float64) + np.asarray(p["fc"]["bias"]),
                          p["ln_fc"]["gain"], p["ln_fc"]["bias"]), 0.0)
    heads = ["out"] + ([f"level{k}" for k in range(1, 9)] if method == "pdc" else [])
    for i, k in enumerate(heads):
        ref = (h @ np.asarray(p[k]["kernel"], np.float64) + np.asarray(p[k]["bias"])).reshape(3, 4, 51)
        g = got[:, :, i] if method == "pdc" else got
        np.testing.assert_allclose(g, ref, atol=2e-4, rtol=1e-4)


# ---------------------------------------------------------------- check 6
def test_layernorm_module_reference_ordinary_constant_near_constant():
    rng = np.random.default_rng(0)
    c = 64
    g, b = rng.uniform(0.5, 1.5, c).astype(np.float32), rng.normal(0, 0.3, c).astype(np.float32)
    mod = LayerNorm()
    params = {"params": {"gain": jnp.asarray(g), "bias": jnp.asarray(b)}}
    apply = lambda x: np.asarray(mod.apply(params, jnp.asarray(x, jnp.float32)))
    ordinary = rng.normal(0.7, 2.0, (2, 5, 5, c)).astype(np.float32)
    np.testing.assert_allclose(apply(ordinary), ln_ref(ordinary, g, b), atol=2e-5)
    # Axis: per spatial location over channels only (not over H x W x C).
    over_hwc = ln_ref(ordinary.reshape(2, -1), np.tile(g, 25), np.tile(b, 25)).reshape(ordinary.shape)
    assert np.abs(apply(ordinary) - over_hwc).max() > 1e-2
    constant = np.full((3, c), 0.37, np.float32)
    np.testing.assert_allclose(apply(constant), np.broadcast_to(b, (3, c)), atol=1e-4)     # (x - mu) = 0 -> bias
    near = (0.5 + 1e-3 * rng.normal(size=(3, c))).astype(np.float32)          # variance ~1e-6, comparable to eps
    np.testing.assert_allclose(apply(near), ln_ref(near, g, b), atol=2e-3)
    assert np.abs(ln_ref(near, g, b, eps=1e-6) - ln_ref(near, g, b)).max() > 0.1     # eps is distinguishable
    assert np.abs(apply(near) - ln_ref(near, g, b, eps=1e-6)).max() > 0.1
    zero = np.zeros((1, c), np.float32)
    assert np.isfinite(apply(zero)).all()


# ---------------------------------------------------------------- check 7
@pytest.mark.parametrize("method", ("c51", "pdc"))
def test_batch_independence(method):
    cfg, lr, st = make(method)
    p = randomize_ln(st["online"], seed=3)
    s1 = batch(seed=4, b=8)[0]
    s2 = s1.copy()
    s2[1:] = batch(seed=5, b=8)[0][1:]                                         # same observation 0, other rows differ
    o1 = np.asarray(lr.net.apply({"params": p}, s1))[0]
    o2 = np.asarray(lr.net.apply({"params": p}, s2))[0]
    o3 = np.asarray(lr.net.apply({"params": p}, s1[:1]))[0]
    np.testing.assert_array_equal(o1, o2)
    np.testing.assert_allclose(o1, o3, atol=1e-5)                              # other batch size: float32 only


# ---------------------------------------------------------------- checks 8, 9
@pytest.mark.parametrize("method", METHODS)
def test_param_count_difference_and_paired_init(method):
    for a, game in ((4, "Breakout"), (18, "Seaquest"), (6, "Qbert")):
        key = jax.random.PRNGKey(seed_key("ars-init", game, 1) % (2 ** 31))    # train.py's init key
        lp = Learner(Config(game=game, method=method, seed=1, arch="plain"), a)
        ll = Learner(Config(game=game, method=method, seed=1, arch="layernorm"), a)
        pp, pl = lp.init(key)["online"], ll.init(key)["online"]
        cp, cl = lp.param_counts(pp), ll.param_counts(pl)
        assert cl["total"] - cp["total"] == 1_344 and cl["trunk"] - cp["trunk"] == 1_344
        assert cl["heads"] == cp["heads"]
        for k in pp:                                                           # every plain tensor matches bitwise
            assert leaves_equal(pp[k], pl[k]), (method, game, k)
        print(f"{method} {game} A={a}: plain {cp['total']} layernorm {cl['total']} trunk {cl['trunk']}")


# ---------------------------------------------------------------- check 10
@pytest.mark.parametrize("method", ("c51", "hlgauss"))
def test_plain_equals_pre_amendment_network(method):
    key = jax.random.PRNGKey(seed_key("ars-init", "Breakout", 1) % (2 ** 31))
    cfg = Config(game="Breakout", method=method, seed=1)
    new = Learner(cfg, 4)
    old = Learner(cfg, 4)
    old.net = PreAmendmentNetwork(num_actions=4, num_atoms=51)                 # jitted methods trace self.net lazily
    sn, so = new.init(key), old.init(key)
    assert leaves_equal(sn, so)                                                # same parameter tree and values
    s = batch(seed=7)[0]
    ln_, fn = new.net.apply({"params": sn["online"]}, s, return_features=True)
    lo, fo = old.net.apply({"params": so["online"]}, s, return_features=True)
    np.testing.assert_array_equal(np.asarray(ln_), np.asarray(lo))
    assert set(fn) == set(fo) == {"conv1", "conv2", "conv3", "fc"}
    for i in range(3):
        bt = batch(seed=20 + i)
        sn, mn = new.train_step(sn, bt, np.float32(0.8), diag=True, heavy=(i == 1))
        so, mo = old.train_step(so, bt, np.float32(0.8), diag=True, heavy=(i == 1))
        assert set(mn) == set(mo)
        for k in mn:
            np.testing.assert_array_equal(np.asarray(mn[k]), np.asarray(mo[k]), err_msg=k)
        assert leaves_equal(sn, so)
    lab_n = new._targets(sn["target"], bt[3], jnp.asarray(bt[2]), jnp.asarray(bt[4]))[0]
    lab_o = old._targets(so["target"], bt[3], jnp.asarray(bt[2]), jnp.asarray(bt[4]))[0]
    np.testing.assert_array_equal(np.asarray(lab_n), np.asarray(lab_o))


# ---------------------------------------------------------------- check 13 + diagnostics
@pytest.mark.parametrize("method", METHODS)
def test_ln_params_train_sync_and_diagnostics(method):
    cfg, lr, st = make(method)
    new, m = lr.train_step(st, batch(seed=8), np.float32(1.0), diag=True, heavy=True)
    for k in LN:
        for prm in ("gain", "bias"):
            assert float(m[f"ln/{k}/{prm}_grad_l2"]) > 0 and float(m[f"ln/{k}/{prm}_update_l2"]) > 0
            assert not np.array_equal(np.asarray(new["online"][k][prm]), np.asarray(st["online"][k][prm]))
            np.testing.assert_array_equal(np.asarray(new["target"][k][prm]), np.asarray(st["target"][k][prm]))
            assert len(m[f"ln/{k}/{prm}_q"]) == 5 and int(m[f"ln/{k}/{prm}_nonfinite"]) == 0
        for key in ("grad_l2", "param_l2", "update_l2", "update_ratio"):
            assert f"{key}/{k}" in m
        for key in ("pre_mean", "pre_std", "pre_vec_std_q", "pre_vec_norm_q", "near_zero_var_frac", "post_mean",
                    "post_std", "relu_zero_frac", "nonfinite_pre", "nonfinite_post"):
            v = np.asarray(m[f"heavy/ln/{k}/{key}"])
            assert np.isfinite(v).all(), (k, key)
        assert f"heavy/grad_abs_max/{k}" in m
    np.testing.assert_allclose(float(m[f"heavy/ln/ln1/post_mean"]), 0.0, atol=1e-4)     # gain 1, bias 0 at init
    synced = lr.sync_target(new)
    assert leaves_equal(synced["target"], new["online"])
    _, _, sp = make(method, arch="plain")
    _, mp = Learner(Config(game="Breakout", method=method, seed=1), 4).train_step(sp, batch(seed=8), np.float32(1.0),
                                                                                    diag=True, heavy=True)
    assert not any(k.startswith("ln/") or k.startswith("heavy/ln/") or "/ln" in k for k in mp)   # absent, not 0


# ---------------------------------------------------------------- check 11
@pytest.mark.parametrize("method,game", [("c51", "Breakout"), ("pdc", "Seaquest")])
def test_fused_matches_reference_layernorm(tmp_path, method, game):
    pytest.importorskip("ale_py")
    from atari_rescale.fastpath import FusedRun
    from atari_rescale.train import Run
    cfg = Config(game=game, method=method, seed=1, arch="layernorm", **OV)
    a = Run(cfg, str(tmp_path / "ref"))
    b = FusedRun(cfg, str(tmp_path / "fused"))
    assert a.learner.net.arch == b.learner.net.arch == "layernorm" and set(LN) <= set(a.state["online"])
    ca, cb = a.run(max_env_steps=2_500), b.run(max_env_steps=2_500)
    for k in ("env_steps", "training_steps", "updates", "target_copies", "episodes", "sampled_transitions",
              "first_update_training_step", "first_target_copy_training_step"):
        assert ca[k] == cb[k], k
    n = a.replay.add_count
    for k in ("action", "reward", "terminal", "episode_end", "padding"):
        np.testing.assert_array_equal(getattr(a.replay, k)[:n], getattr(b.replay, k)[:n])
    np.testing.assert_allclose(flat(a.state["online"]), flat(b.state["online"]), rtol=0, atol=1e-5)
    np.testing.assert_allclose(flat(a.state["target"]), flat(b.state["target"]), rtol=0, atol=1e-5)
    ra = [json.loads(l) for l in open(os.path.join(a.dir, "metrics", "train_diag.jsonl"))]
    rb = [json.loads(l) for l in open(os.path.join(b.dir, "metrics", "train_diag.jsonl"))]
    assert len(ra) == len(rb) >= 6
    for x, y in zip(ra, rb):
        for k in ("loss", "grad_l2/all", "grad_l2/ln1", "ln/ln_fc/gain_grad_l2", "update_l2/ln3"):
            np.testing.assert_allclose(x[k], y[k], rtol=1e-3, atol=1e-6, err_msg=f"{k} @ {x['updates']}")
    assert a.norm.denominator() == b.norm.denominator()


# ---------------------------------------------------------------- check 14
def test_evaluation_and_probe_do_not_mutate_state(tmp_path):
    pytest.importorskip("ale_py")
    from atari_rescale.evaluate import Worker
    from atari_rescale.train import Run
    cfg = Config(game="Breakout", method="pdc", seed=1, arch="layernorm",
                 **dict(OV, eval_episodes=2, max_episode_steps=2_000))
    run = Run(cfg, str(tmp_path))
    run.run(max_env_steps=1_100)
    probes = tmp_path / "probes"
    probes.mkdir()
    rng = np.random.default_rng(0)
    np.savez(probes / "Breakout.npz", state=rng.integers(0, 256, (16, 84, 84, 4), dtype=np.uint8),
             action=rng.integers(0, 4, 16).astype(np.int32), reward=rng.normal(0, 2, 16).astype(np.float32),
             next_state=rng.integers(0, 256, (16, 84, 84, 4), dtype=np.uint8), terminal=rng.random(16) < 0.2,
             provenance="test")
    mdir = tmp_path / cfg.run_id / "models"
    digest = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    before = {str(p): digest(p) for p in mdir.glob("*")}
    state_before = jax.device_get(run.state)
    norm_before = json.dumps(run.norm.state_dict(), default=str, sort_keys=True)
    w = Worker(cfg, str(tmp_path), str(probes))
    assert w.learner.net.arch == "layernorm"
    work = w.pending()
    assert ("eval", 0, 0.25) in {(k, s, m) for k, s, m, _ in work}
    for wk in work:
        if (wk[0] == "eval" and wk[1] == 0 and wk[2] == 0.25) or (wk[0] == "probe" and wk[1] == 1_000):
            w.do(*wk)
    assert {str(p): digest(p) for p in mdir.glob("*") if str(p) in before} == before
    assert leaves_equal(jax.device_get(run.state), state_before)
    assert json.dumps(run.norm.state_dict(), default=str, sort_keys=True) == norm_before
    p = json.load(open(tmp_path / cfg.run_id / "probe" / "probe-0000001000.json"))
    for k in LN:
        assert p[f"ln/{k}/near_zero_var_frac"] is not None and 0.0 <= p[f"ln/{k}/near_zero_var_frac"] <= 1.0
        assert p[f"ln/{k}/pre_std"] is not None and len(p[f"ln/{k}/gain_q"]) == 5
    assert "act/conv1" in p and "pdc/level1/greedy_agreement" in p


# ---------------------------------------------------------------- check 15
@pytest.mark.skipif("--xla_gpu_deterministic_ops=true" not in os.environ.get("XLA_FLAGS", ""),
                    reason="bitwise comparison needs deterministic GPU kernels (XLA_FLAGS)")
@pytest.mark.parametrize("method", ("hlgauss", "pdc"))
def test_interrupt_resume_bitwise_layernorm(tmp_path, method):
    pytest.importorskip("ale_py")
    from atari_rescale.train import Run
    cfg = Config(game="Qbert", method=method, seed=2, arch="layernorm", **OV)
    a = Run(cfg, str(tmp_path / "a"))
    ca = a.run(max_env_steps=2_400)
    b = Run(cfg, str(tmp_path / "b"))
    b.run(max_env_steps=1_300)
    b.write_checkpoint("test")
    del b
    b2 = Run(cfg, str(tmp_path / "b"))
    cb = b2.run(max_env_steps=2_400)
    assert cb["restarts"] == 1
    for k in ("env_steps", "training_steps", "updates", "target_copies", "episodes", "sampled_transitions"):
        assert ca[k] == cb[k], k
    assert leaves_equal(jax.device_get(a.state), jax.device_get(b2.state))     # online, target (incl. LN), Adam
    np.testing.assert_array_equal(a.replay.frames, b2.replay.frames)
    assert a.replay.add_count == b2.replay.add_count
    assert a.norm.denominator() == b2.norm.denominator() and a.norm.pending == b2.norm.pending
    assert a.env.frames == b2.env.frames
