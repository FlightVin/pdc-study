"""PDC implementation gates (extension §5). Labelled validation tests; not production results.

Layout under test: logits [batch, action, head, category]; head 0 = HL-Gauss base (parameters "out"), head k = C51
level k (parameters "level<k>"); trunk conv1, conv2, conv3, fc.
"""
import json
import os
import shutil

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from atari_rescale import targets as T  # noqa: E402
from atari_rescale.config import Config, EVAL_POINTS, seed_key  # noqa: E402
from atari_rescale.learner import Learner  # noqa: E402
from atari_rescale.network import PDCNetwork  # noqa: E402

L = 8
H = L + 1
TRUNK = ("conv1", "conv2", "conv3", "fc")
LEVELS = tuple(f"level{k}" for k in range(1, L + 1))
SIGMA = 0.75 * 20.0 / 51.0
ATOMS = np.linspace(-10.0, 10.0, 51)
CENTERS = -10.0 + (np.arange(51) + 0.5) * 20.0 / 51.0

OV = dict(replay_capacity=6_000, min_replay_history=800, target_update_period=400, epsilon_decay_period=1_000,
          ckpt_every_env_steps=10 ** 9, probe_every_env_steps=1_000, diag_every_updates=50,
          diag_heavy_every_updates=200)


# ---------------------------------------------------------------- helpers
ARCHS = ("plain", "layernorm")


def make(a=4, method="pdc", key=0, arch="plain", **kw):
    cfg = Config(game="Breakout", method=method, seed=1, arch=arch, **kw)
    lr = Learner(cfg, a)
    return cfg, lr, lr.init(jax.random.PRNGKey(key))


def batch(seed=0, a=4, b=32, terminal_frac=0.25):
    r = np.random.default_rng(seed)
    s = r.integers(0, 256, (b, 84, 84, 4), dtype=np.uint8)
    s2 = r.integers(0, 256, (b, 84, 84, 4), dtype=np.uint8)
    return (s, r.integers(0, a, b).astype(np.int32), r.normal(0, 3, b).astype(np.float32), s2,
            r.random(b) < terminal_frac)


def sharpen_heads(params, seed=1, scale=30.0):
    """Distinct, non-uniform head distributions: scale and perturb every head kernel (trunk unchanged)."""
    rng = np.random.default_rng(seed)
    out = dict(params)
    for k in ("out",) + LEVELS:
        kern = np.asarray(params[k]["kernel"])
        out[k] = {"kernel": jnp.asarray(scale * (kern + rng.normal(0, 0.02, kern.shape)), jnp.float32),
                  "bias": jnp.asarray(rng.normal(0, 0.5, kern.shape[1]), jnp.float32)}
    return out


def numpy_project(shifted, probs, support=ATOMS):
    """Reference categorical projection (Bellemare et al. 2017, explicit lower/upper split); float64."""
    vmin, vmax, n = support[0], support[-1], len(support)
    dz = (vmax - vmin) / (n - 1)
    out = np.zeros(n)
    for x, p in zip(np.clip(np.asarray(shifted, np.float64), vmin, vmax), probs):
        b = (x - vmin) / dz
        lo, up = int(np.floor(b)), int(np.ceil(b))
        if lo == up:
            out[lo] += p
        else:
            out[lo] += p * (up - b)
            out[up] += p * (b - lo)
    return out


def softmax(x):
    x = np.asarray(x, np.float64)
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def leaves_equal(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y))
               for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def flat(tree):
    return np.concatenate([np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(tree)])


# ---------------------------------------------------------------- architecture
@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("a", [4, 18])
def test_nine_heads_shapes_layout_and_per_head_softmax(a, arch):
    cfg, lr, st = make(a=a, arch=arch)
    p = st["online"]
    assert isinstance(lr.net, PDCNetwork) and lr.net.arch == arch
    tl = set(lr.trunk_layers)
    assert tl == set(TRUNK) | (set() if arch == "plain" else {"ln1", "ln2", "ln3", "ln_fc"})
    assert set(p) == tl | {"out"} | set(LEVELS) and len(set(p) - tl) == 9
    for k in ("out",) + LEVELS:
        assert p[k]["kernel"].shape == (512, a * 51) and p[k]["bias"].shape == (a * 51,)
    s = batch(a=a)[0][:5]
    logits, feats = lr.net.apply({"params": p}, s, return_features=True)
    assert logits.shape == (5, a, H, 51)
    f = np.asarray(feats["fc"], np.float64)
    for h, k in enumerate(("out",) + LEVELS):        # head h of the layout is exactly parameter set k
        ref = (f @ np.asarray(p[k]["kernel"], np.float64) + np.asarray(p[k]["bias"])).reshape(5, a, 51)
        np.testing.assert_allclose(np.asarray(logits[:, :, h]), ref, atol=2e-5)
    probs = np.asarray(jax.nn.softmax(logits, axis=-1))
    np.testing.assert_allclose(probs.sum(-1), 1.0, atol=1e-5)          # normalized per (example, action, head)
    # A change to one head's parameters changes only that head's outputs.
    p2 = dict(p, level3={"kernel": p["level3"]["kernel"] * 5.0, "bias": p["level3"]["bias"] + 1.0})
    lg2 = np.asarray(lr.net.apply({"params": p2}, s))
    for h in range(H):
        same = np.array_equal(lg2[:, :, h], np.asarray(logits[:, :, h]))
        assert same == (h != 3), h


def test_param_counts():
    """Recorded for the report: total, shared trunk and per-head counts vs the standalone network."""
    trunk = (8 * 8 * 4 * 32 + 32) + (4 * 4 * 32 * 64 + 64) + (3 * 3 * 64 * 64 + 64) + (7744 * 512 + 512)
    for a in (4, 18):
        _, lr, st = make(a=a)
        _, lh, sh = make(a=a, method="hlgauss")
        c, cs = lr.param_counts(st["online"]), lh.param_counts(sh["online"])
        head = 512 * a * 51 + a * 51
        assert c["trunk"] == cs["trunk"] == trunk == 4_043_424
        assert c["heads"] == {k: head for k in ("out",) + LEVELS} and cs["heads"] == {"out": head}
        assert c["total"] == trunk + 9 * head and cs["total"] == trunk + head
        print(f"A={a}: pdc total {c['total']} trunk {c['trunk']} per-head {head}; standalone total {cs['total']}")


@pytest.mark.parametrize("arch", ARCHS)
def test_init_trunk_and_base_equal_standalone_hlgauss(arch):
    for a, game in ((4, "Breakout"), (18, "Seaquest")):
        key = jax.random.PRNGKey(seed_key("ars-init", game, 1) % (2 ** 31))     # train.py's method-free init key
        lp = Learner(Config(game=game, method="pdc", seed=1, arch=arch), a)
        pdc = lp.init(key)["online"]
        hl = Learner(Config(game=game, method="hlgauss", seed=1, arch=arch), a).init(key)["online"]
        assert set(pdc) - set(LEVELS) == set(hl)
        for k in lp.trunk_layers + ("out",):
            assert leaves_equal(pdc[k], hl[k]), k                              # bitwise equality
        kernels = [np.asarray(pdc[k]["kernel"]) for k in ("out",) + LEVELS]
        bound = np.sqrt(3.0 * (1.0 / np.sqrt(3.0)) / 512)
        for i, k in enumerate(("out",) + LEVELS):
            assert not np.asarray(pdc[k]["bias"]).any()
            assert np.abs(kernels[i]).max() <= bound + 1e-7 and np.abs(kernels[i]).max() > 0.9 * bound
            for j in range(i):
                assert not np.array_equal(kernels[i], kernels[j])              # independent heads


# ---------------------------------------------------------------- decoding and acting
def test_separate_decoding_and_base_only_acting():
    cfg, lr, st = make()
    p = sharpen_heads(st["online"])
    s = batch()[0][:8]
    probs = softmax(np.asarray(lr.net.apply({"params": p}, s)))                # [B, A, H, N]
    assert not np.allclose(CENTERS, ATOMS)
    for h in range(H):
        vec = CENTERS if h == 0 else ATOMS
        np.testing.assert_allclose(np.asarray(lr.q_values_head(p, s, head=h)), probs[:, :, h] @ vec, atol=2e-5)
    q = np.asarray(lr.q_values(p, s))
    np.testing.assert_allclose(q, probs[:, :, 0] @ CENTERS, atol=2e-5)      # acting value = base mean
    # Level heads do not affect acting values.
    p2 = dict(p)
    for k in LEVELS:
        p2[k] = {"kernel": -3.0 * p[k]["kernel"], "bias": p[k]["bias"] + 7.0}
    np.testing.assert_array_equal(np.asarray(lr.q_values(p2, s)), q)
    # Decoding a level with the base centers would give a different value (the gate is discriminating).
    assert np.abs(probs[:, :, 1] @ CENTERS - probs[:, :, 1] @ ATOMS).max() > 1e-3


def _numpy_targets(lr, cfg, tparams, s2, r, term):
    """Direct numpy construction of the nine PDC targets from the target network's probabilities."""
    probs = softmax(np.asarray(lr.net.apply({"params": tparams}, s2)))           # [B, A, H, N]
    q0 = probs[:, :, 0] @ CENTERS
    a_star = q0.argmax(-1)
    m = 1.0 - term.astype(np.float64)
    out = np.zeros((len(r), H, 51))
    y = r + cfg.gamma * m * q0[np.arange(len(r)), a_star]
    out[:, 0] = np.asarray(T.hl_gauss_probs(jnp.asarray(y, jnp.float32), SIGMA))
    for b in range(len(r)):
        out[b, 1] = numpy_project([y[b]], [1.0])
        for k in range(2, H):
            out[b, k] = numpy_project(r[b] + cfg.gamma * m[b] * ATOMS, probs[b, a_star[b], k - 1])
    return out, probs, a_star, y


@pytest.mark.parametrize("arch", ARCHS)
def test_targets_common_action_level1_and_level_recursion(arch):
    cfg, lr, st = make(arch=arch)
    tp = sharpen_heads(st["target"], seed=3)
    s, a, r, s2, term = batch(seed=5)
    labels, aux = lr._targets(tp, s2, jnp.asarray(r), jnp.asarray(term))
    labels = np.asarray(labels)
    ref, probs, a_star, y = _numpy_targets(lr, cfg, tp, s2, r.astype(np.float64), term)
    assert labels.shape == (32, H, 51)
    # common bootstrap action from the TARGET base
    np.testing.assert_array_equal(np.asarray(aux["a_star"]), a_star)
    np.testing.assert_allclose(np.asarray(aux["scalar_target"]), y, atol=1e-5)
    # base = H(y); level 1 = sharp two-hot of y (not H(y)); level k from target level k-1
    np.testing.assert_allclose(labels[:, 0], ref[:, 0], atol=1e-6)
    np.testing.assert_allclose(labels[:, 1], ref[:, 1], atol=2e-5)
    assert ((labels[:, 1] > 1e-6).sum(-1) <= 2).all()
    assert np.abs(labels[:, 1] - labels[:, 0]).max() > 0.05
    np.testing.assert_allclose(labels[:, 2:], ref[:, 2:], atol=2e-5)
    # Discriminating checks: self-bootstrap and level-argmax bootstrap give different targets.
    m = 1.0 - term
    nt = np.where(~term)[0]
    self_boot = np.array([numpy_project(r[b] + 0.99 * m[b] * ATOMS, probs[b, a_star[b], 3]) for b in nt])
    assert np.abs(self_boot - labels[nt, 3]).max() > 1e-3
    lvl_star = (probs[:, :, 2] @ ATOMS).argmax(-1)
    assert (lvl_star != a_star).any()


def test_terminal_targets_reduce_to_reward():
    cfg, lr, st = make()
    tp = sharpen_heads(st["target"], seed=4)
    _, _, r, s2, _ = batch(seed=6)
    term = np.ones(32, bool)
    lab1 = np.asarray(lr._targets(tp, s2, jnp.asarray(r), jnp.asarray(term))[0])
    lab2 = np.asarray(lr._targets(tp, np.zeros_like(s2), jnp.asarray(r), jnp.asarray(term))[0])
    # independent of s' up to float32 rounding of sum_j p_{k-1}(j|s') = 1 (same tolerance as test_learner.py)
    np.testing.assert_allclose(lab1, lab2, rtol=0, atol=1e-6)
    np.testing.assert_allclose(lab1[:, 0], np.asarray(T.hl_gauss_probs(jnp.asarray(r), SIGMA)), atol=1e-6)
    for b in range(32):
        d = numpy_project([r[b]], [1.0])
        for k in range(1, H):
            np.testing.assert_allclose(lab1[b, k], d, atol=2e-5)


def test_mass_nonnegativity_and_boundaries():
    cfg, lr, st = make()
    tp = sharpen_heads(st["target"], seed=7)
    r = np.array([25.0, -30.0, 9.9, -10.0, 10.0, 0.0, 15.0, -12.0], np.float32)
    s2 = batch(seed=8, b=8)[3]
    for term in (np.ones(8, bool), np.zeros(8, bool)):
        lab = np.asarray(lr._targets(tp, s2, jnp.asarray(r), jnp.asarray(term))[0])
        assert np.isfinite(lab).all() and (lab >= -1e-7).all()
        np.testing.assert_allclose(lab.sum(-1), 1.0, atol=1e-5)
        # beyond +-10: all mass of the C51 levels lands on the edge atom (r=25 / -30 put every location outside)
        np.testing.assert_allclose(lab[0, 1:, -1], 1.0, atol=1e-5)
        np.testing.assert_allclose(lab[1, 1:, 0], 1.0, atol=1e-5)
        assert lab[0, 0, -1] > 0.999 and lab[1, 0, 0] > 0.999                  # HL-Gauss limit at the edge bin
    # terminal +-10 exactly on the edge atoms
    lab = np.asarray(lr._targets(tp, s2, jnp.asarray(r), jnp.asarray(np.ones(8, bool)))[0])
    np.testing.assert_allclose(lab[3, 1:, 0], 1.0, atol=1e-5)
    np.testing.assert_allclose(lab[4, 1:, -1], 1.0, atol=1e-5)


# ---------------------------------------------------------------- gradients and loss
def test_no_gradients_enter_targets():
    cfg, lr, st = make()
    s, a, r, s2, term = batch(seed=9)
    tp = sharpen_heads(st["target"], seed=9)

    def f(tparams):
        labels, _ = lr._targets(tparams, s2, jnp.asarray(r), jnp.asarray(term))
        hl, _, _ = lr._pdc_head_losses(st["online"], s, a, labels)
        return hl[0] + jnp.sum(hl[1:])

    g = jax.grad(f)(tp)
    assert all(not np.asarray(x).any() for x in jax.tree_util.tree_leaves(g))
    # The labels do depend on the target parameters, so the zero gradient is the stop_gradient.
    tp2 = jax.tree_util.tree_map(lambda x: x * 1.1, tp)
    l1 = lr._targets(tp, s2, jnp.asarray(r), jnp.asarray(term))[0]
    l2 = lr._targets(tp2, s2, jnp.asarray(r), jnp.asarray(term))[0]
    assert np.abs(np.asarray(l1) - np.asarray(l2)).max() > 1e-4


@pytest.mark.parametrize("arch", ARCHS)
def test_aux_losses_reach_trunk_and_own_heads_not_base_head(arch):
    cfg, lr, st = make(arch=arch)
    TRUNK = lr.trunk_layers                         # includes the LayerNorm gain/bias for "layernorm"
    s, a, r, s2, term = batch(seed=10)
    labels, _ = lr._targets(sharpen_heads(st["target"]), s2, jnp.asarray(r), jnp.asarray(term))
    nz = lambda t: any(np.asarray(x).any() for x in jax.tree_util.tree_leaves(t))
    g_aux = jax.grad(lambda p: jnp.sum(lr._pdc_head_losses(p, s, a, labels)[0][1:]))(st["online"])
    assert not nz(g_aux["out"])                                                  # exactly zero on the base head
    assert all(nz(g_aux[k]) for k in TRUNK + LEVELS)
    for h in range(1, H):
        gk = jax.grad(lambda p: lr._pdc_head_losses(p, s, a, labels)[0][h])(st["online"])
        assert {k for k in gk if nz(gk[k])} == set(TRUNK) | {f"level{h}"}
    g0 = jax.grad(lambda p: lr._pdc_head_losses(p, s, a, labels)[0][0])(st["online"])
    assert {k for k in g0 if nz(g0[k])} == set(TRUNK) | {"out"}


@pytest.mark.parametrize("arch", ARCHS)
def test_total_loss_one_adam_step_and_target_copy(arch):
    cfg, lr, st = make(arch=arch)
    st = dict(st, target=sharpen_heads(st["target"], seed=11))
    s, a, r, s2, term = batch(seed=11)
    alpha = np.float32(0.7)
    new, m = lr.train_step(st, (s, a, r, s2, term), alpha, diag=True, heavy=True)
    labels = np.asarray(lr._targets(st["target"], s2, jnp.asarray(alpha * r), jnp.asarray(term))[0])
    logits = np.asarray(lr.net.apply({"params": st["online"]}, s), np.float64)
    chosen = logits[np.arange(32), a]                                            # [B, H, N]
    logp = chosen - np.log(np.exp(chosen - chosen.max(-1, keepdims=True)).sum(-1, keepdims=True)) \
        - chosen.max(-1, keepdims=True)
    per_head = (-(labels * logp).sum(-1)).mean(0)                                # nine batch means
    np.testing.assert_allclose(float(m["loss"]), per_head.sum(), rtol=1e-5)
    np.testing.assert_allclose(float(m["loss_base"]), per_head[0], rtol=1e-5)
    np.testing.assert_allclose(float(m["loss_aux_sum"]), per_head[1:].sum(), rtol=1e-5)
    assert float(m["loss_total"]) == float(m["loss"])
    for h in range(H):
        k = "pdc/base" if h == 0 else f"pdc/level{h}"
        np.testing.assert_allclose(float(m[f"{k}/loss"]), per_head[h], rtol=1e-5)
    # one optimizer step: Adam count 1 and the update equals one Adam step on the joint gradient
    assert int(new["opt"][0].count) == 1
    g = jax.grad(lambda p: (lambda hl: hl[0] + jnp.sum(hl[1:]))(lr._pdc_head_losses(p, s, a, jnp.asarray(labels))[0]))(
        st["online"])
    # The update is exactly one bias-corrected Adam step from the stored moments (first step: m_hat = g,
    # v_hat = g^2), and the gradient the step used (mu / (1 - b1)) is the joint gradient of the summed loss
    # (relative tolerance: two XLA programs differ by float32 reassociation).
    adam = new["opt"][0]
    expect = jax.tree_util.tree_map(
        lambda p_, mu, nu: p_ - cfg.learning_rate * (mu / (1 - cfg.adam_b1)) / (
            jnp.sqrt(nu / (1 - cfg.adam_b2)) + cfg.adam_eps), st["online"], adam.mu, adam.nu)
    np.testing.assert_allclose(flat(new["online"]), flat(expect), rtol=2.4e-7, atol=1e-7)   # <= 2 ulp (gains ~1)
    g_used, g_ref = flat(adam.mu) / (1 - cfg.adam_b1), flat(g)
    # Jitted vs eager float32 gradients differ by up to ~4e-4 relative even for standalone HL-Gauss (audit A, A2);
    # the exact one-step check above (<= 2 ulp from the stored moments) is the discriminating one.
    assert np.linalg.norm(g_used - g_ref) <= 2e-3 * np.linalg.norm(g_ref)
    np.testing.assert_allclose(flat(adam.nu), (1 - cfg.adam_b2) * g_used ** 2, rtol=1e-4, atol=1e-12)
    assert leaves_equal(new["target"], st["target"])
    # hard target copy includes every head
    synced = lr.sync_target(new)
    assert set(synced["target"]) == set(lr.trunk_layers) | {"out"} | set(LEVELS)
    assert leaves_equal(synced["target"], new["online"]) and leaves_equal(synced["online"], new["online"])
    # diagnostics present and sane
    for k in ("grad_l2/out", "grad_l2/level8", "param_l2/level1", "update_l2/level4", "hl_frac_below",
              "hl_enc_err_abs_mean", "hl_label_nonfinite", "hl_scalar_clip_count", "pdc/level5/pre_mass_above",
              "pdc/level2/proj_change_signed_mean", "pdc/level7/minus_base_mean", "pdc/base/spread",
              "heavy/grad_abs_max/level3", "heavy/pdc/trunk_grad_cos/aux_sum", "heavy/pdc/trunk_grad_ratio/level8"):
        assert k in m, k
    assert float(m["label_mass_sum_maxabs_err"]) < 1e-5 and int(m["nonfinite/grads"]) == 0


@pytest.mark.parametrize("arch", ARCHS)
def test_heavy_trunk_gradient_diagnostics_match_direct_grads(arch):
    cfg, lr, st = make(arch=arch)
    st = dict(st, target=sharpen_heads(st["target"], seed=12))
    s, a, r, s2, term = batch(seed=12)
    alpha = np.float32(1.3)
    new_h, m = lr.train_step(st, (s, a, r, s2, term), alpha, diag=True, heavy=True)
    new_n, _ = lr.train_step(st, (s, a, r, s2, term), alpha, diag=False)
    # Diagnostics never change the update. The diag and non-diag steps are different XLA programs, so float32
    # fusion may differ in the last bits; the same holds for standalone HL-Gauss (measured here for comparison).
    d_pdc = np.abs(flat(new_h["online"]) - flat(new_n["online"])).max()
    _, lh, sh = make(method="hlgauss", arch=arch)
    bt = (s, a, r, s2, term)
    d_hl = np.abs(flat(lh.train_step(sh, bt, alpha, diag=True, heavy=True)[0]["online"])
                  - flat(lh.train_step(sh, bt, alpha, diag=False)[0]["online"])).max()
    print(f"diag-vs-plain update max |diff|: pdc {d_pdc:.3e}, hlgauss {d_hl:.3e}")
    assert d_pdc <= 1e-7
    labels = lr._targets(st["target"], s2, jnp.asarray(alpha * r), jnp.asarray(term))[0]
    hl = lambda p: lr._pdc_head_losses(p, s, a, labels)[0]
    def tr(g, layers=lr.trunk_layers):
        return np.concatenate([np.asarray(x, np.float64).ravel() for k in layers for x in jax.tree_util.tree_leaves(g[k])])

    gb = tr(jax.grad(lambda p: hl(p)[0])(st["online"]))
    gs = tr(jax.grad(lambda p: jnp.sum(hl(p)[1:]))(st["online"]))
    np.testing.assert_allclose(float(m["heavy/pdc/trunk_grad_l2/base"]), np.linalg.norm(gb), rtol=1e-4)
    np.testing.assert_allclose(float(m["heavy/pdc/trunk_grad_l2/aux_sum"]), np.linalg.norm(gs), rtol=1e-4)
    cos = gb @ gs / (np.linalg.norm(gb) * np.linalg.norm(gs))
    np.testing.assert_allclose(float(m["heavy/pdc/trunk_grad_cos/aux_sum"]), cos, atol=1e-4)
    if arch == "layernorm":                       # affine parameters reported separately from conv/dense
        lnl = ("ln1", "ln2", "ln3", "ln_fc")
        g_all = jax.grad(lambda p: hl(p)[0])(st["online"])
        ga = jax.grad(lambda p: jnp.sum(hl(p)[1:]))(st["online"])
        for grp, layers in (("trunk_wb", TRUNK), ("trunk_ln", lnl)):
            b_, s_ = tr(g_all, layers), tr(ga, layers)
            np.testing.assert_allclose(float(m[f"heavy/pdc/{grp}_grad_l2/base"]), np.linalg.norm(b_), rtol=1e-4)
            np.testing.assert_allclose(float(m[f"heavy/pdc/{grp}_grad_cos/aux_sum"]),
                                       b_ @ s_ / (np.linalg.norm(b_) * np.linalg.norm(s_)), atol=1e-4)
        assert np.linalg.norm(tr(ga, lnl)) > 0                    # LN affine receives the auxiliary gradients
    else:
        assert not any(k.startswith("heavy/pdc/trunk_ln") or k.startswith("heavy/pdc/trunk_wb") for k in m)
    for k in (1, 5, 8):
        gk = tr(jax.grad(lambda p: hl(p)[k])(st["online"]))
        np.testing.assert_allclose(float(m[f"heavy/pdc/trunk_grad_l2/level{k}"]), np.linalg.norm(gk), rtol=1e-4)
        np.testing.assert_allclose(float(m[f"heavy/pdc/trunk_grad_ratio/level{k}"]),
                                   np.linalg.norm(gk) / np.linalg.norm(gb), rtol=1e-4)
    # zero-norm convention: a batch whose base gradient is zero gives NaN (undefined), never a number
    p0 = dict(st["online"], out={"kernel": jnp.zeros_like(st["online"]["out"]["kernel"]),
                                 "bias": jnp.zeros_like(st["online"]["out"]["bias"])})
    st0 = dict(st, online=p0)
    _, m0 = lr.train_step(st0, (s, a, r, s2, term), alpha, diag=True, heavy=True)
    assert float(m0["heavy/pdc/trunk_grad_l2/base"]) == 0.0
    assert np.isnan(float(m0["heavy/pdc/trunk_grad_cos/level1"])) and np.isnan(
        float(m0["heavy/pdc/trunk_grad_ratio/aux_sum"]))


ZERO_AUX_ATOL = 1e-6


@pytest.mark.parametrize("arch", ARCHS)
def test_zero_aux_weight_reproduces_standalone_hlgauss(arch):
    """TEST-ONLY configuration pdc_aux_weight=0.0: the trunk and base-head update equals standalone HL-Gauss from
    identical parameters and batches. Tolerance ZERO_AUX_ATOL = 1e-6 absolute on parameters (float32; the PDC heads are
    one fused matmul, so float32 reassociation can differ in the last bits). Five steps, one target copy."""
    key = jax.random.PRNGKey(seed_key("ars-init", "Breakout", 1) % (2 ** 31))
    cp = Config(game="Breakout", method="pdc", seed=1, pdc_aux_weight=0.0, arch=arch)
    ch = Config(game="Breakout", method="hlgauss", seed=1, arch=arch)
    lp, lh = Learner(cp, 4), Learner(ch, 4)
    sp, sh = lp.init(key), lh.init(key)
    worst_p, worst_l = 0.0, 0.0
    for i in range(5):
        bt = batch(seed=100 + i)
        sp, mp = lp.train_step(sp, bt, np.float32(0.9), diag=True)
        sh, mh = lh.train_step(sh, bt, np.float32(0.9), diag=True)
        for k in lp.trunk_layers + ("out",):
            worst_p = max(worst_p, float(np.abs(flat(sp["online"][k]) - flat(sh["online"][k])).max()))
        worst_l = max(worst_l, abs(float(mp["loss_base"]) - float(mh["loss"])))
        np.testing.assert_allclose(float(mp["loss"]), float(mp["loss_base"]), rtol=0, atol=0)
        for k in ("hl_frac_below", "hl_enc_err_abs_mean", "pred_entropy_mean", "target_entropy_mean"):
            np.testing.assert_allclose(float(mp[k]), float(mh[k]), rtol=1e-5, atol=1e-6)
        if i == 2:
            sp, sh = lp.sync_target(sp), lh.sync_target(sh)
    init = lp.init(key)["online"]
    for k in LEVELS:                                     # zero-weight levels never move
        assert leaves_equal(sp["online"][k], init[k])
    print(f"zero-aux [{arch}]: max |param diff| trunk+base = {worst_p:.3e}; max |loss diff| = {worst_l:.3e}")
    assert worst_p <= ZERO_AUX_ATOL and worst_l <= 1e-5


# ---------------------------------------------------------------- synthetic chain
def _two_hot_centers(v):
    i = int(np.clip(np.searchsorted(CENTERS, v) - 1, 0, 49))
    w = (v - CENTERS[i]) / (CENTERS[i + 1] - CENTERS[i])
    p = np.zeros(51)
    p[i], p[i + 1] = 1.0 - w, w
    return p


@pytest.mark.parametrize("gamma", [1.0, 0.99])
def test_synthetic_fixed_policy_chain_level_recursion(gamma):
    """Chain s0 -> s1 -> ... -> s6 (terminal after the transition from s5), one action, fixed base values.
    Each sweep recomputes every level target from the frozen table of the previous sweep (the target network) and
    writes it into the table. After L sweeps level k at s_t must equal the direct k-step composition of projections;
    with gamma = 1 and values on the atom grid this is the point mass at
      sum_{i=t}^{min(t+k,6)-1} r_i + [t+k < 6] V0(s_{t+k})."""
    cfg = Config(game="Breakout", method="pdc", seed=1, gamma=gamma)
    lr = Learner(cfg, 1)
    r = np.array([0.4, -0.8, 1.2, 0.0, 0.8, -0.4])
    term = np.array([False] * 5 + [True])
    v0 = np.array([2.0, 1.6, -0.4, 0.8, 1.2, 0.4, 0.0])
    rng = np.random.default_rng(0)
    table = np.zeros((7, 1, H, 51))
    for st in range(7):
        table[st, 0, 0] = _two_hot_centers(v0[st])
        table[st, 0, 1:] = rng.dirichlet(np.ones(51), size=L)
    init = table.copy()
    for _ in range(L):
        labels, _ = lr._pdc_targets(jnp.asarray(table[1:], jnp.float32), jnp.asarray(r, jnp.float32),
                                    jnp.asarray(term))
        table[:6, 0, 1:] = np.asarray(labels)[:, 1:]
    # direct numpy recursion
    m = 1.0 - term
    base_mean = np.array([table[st, 0, 0] @ CENTERS for st in range(7)])
    lvl = {1: np.array([numpy_project([r[t] + gamma * m[t] * base_mean[t + 1]], [1.0]) for t in range(6)])}
    for k in range(2, H):
        prev = np.concatenate([lvl[k - 1], init[6:, 0, k - 1]], axis=0)        # s6 row: never used (m = 0)
        lvl[k] = np.array([numpy_project(r[t] + gamma * m[t] * ATOMS, prev[t + 1]) for t in range(6)])
    for k in range(1, H):
        np.testing.assert_allclose(table[:6, 0, k], lvl[k], atol=3e-5)
        if gamma == 1.0:
            for t in range(6):
                g = r[t:min(t + k, 6)].sum() + (v0[t + k] if t + k < 6 else 0.0)
                d = np.zeros(51)
                d[int(round((g + 10.0) / 0.4))] = 1.0
                np.testing.assert_allclose(table[t, 0, k], d, atol=1e-4)


# ---------------------------------------------------------------- end-to-end paths (real ALE)
def _diag_records(run_dir):
    return [json.loads(l) for l in open(os.path.join(run_dir, "metrics", "train_diag.jsonl"))]


def test_fused_matches_reference_pdc(tmp_path):
    pytest.importorskip("ale_py")
    from atari_rescale.fastpath import FusedRun
    from atari_rescale.train import Run
    cfg = Config(game="Breakout", method="pdc", seed=1, **OV)
    a = Run(cfg, str(tmp_path / "ref"))
    b = FusedRun(cfg, str(tmp_path / "fused"))
    ca, cb = a.run(max_env_steps=2_500), b.run(max_env_steps=2_500)
    for k in ("env_steps", "training_steps", "updates", "target_copies", "episodes", "sampled_transitions",
              "first_update_training_step", "first_target_copy_training_step"):
        assert ca[k] == cb[k], k
    assert ca["sampled_transitions"] == cfg.batch_size * ca["updates"]          # one minibatch per update
    assert ca["updates"] > 300 and ca["target_copies"] >= 3
    n = a.replay.add_count
    for k in ("action", "reward", "terminal", "episode_end"):
        np.testing.assert_array_equal(getattr(a.replay, k)[:n], getattr(b.replay, k)[:n])
    assert set(a.state["online"]) == set(TRUNK) | {"out"} | set(LEVELS)
    np.testing.assert_allclose(flat(a.state["online"]), flat(b.state["online"]), rtol=0, atol=1e-5)
    np.testing.assert_allclose(flat(a.state["target"]), flat(b.state["target"]), rtol=0, atol=1e-5)
    ra, rb = _diag_records(a.dir), _diag_records(b.dir)
    assert len(ra) == len(rb) >= 6 and [x["updates"] for x in ra] == [x["updates"] for x in rb]
    keys = ["loss", "loss_base", "loss_aux_sum", "loss_total", "scalar_target_q", "pdc/level8/target_mean",
            "pdc/level1/target_mean", "pdc/base/target_mean", "grad_l2/all", "grad_l2/out", "grad_l2/level8",
            "update_l2/all", "update_l2/level1"]
    for x, y in zip(ra, rb):
        for k in keys:
            np.testing.assert_allclose(np.asarray(x[k], float), np.asarray(y[k], float), rtol=1e-3, atol=1e-5,
                                       err_msg=f"{k} at update {x['updates']}")
    heavy = [x for x in ra if "heavy/pdc/trunk_grad_cos/aux_sum" in x]
    assert len(heavy) == ca["updates"] // cfg.diag_heavy_every_updates
    for x in heavy:
        for k in range(1, L + 1):
            c = x[f"heavy/pdc/trunk_grad_cos/level{k}"]
            assert c is None or -1.0 - 1e-5 <= c <= 1.0 + 1e-5


def test_checkpoint_resume_preserves_all_heads_and_optimizer(tmp_path):
    pytest.importorskip("ale_py")
    from atari_rescale.fastpath import FusedRun
    cfg = Config(game="Breakout", method="pdc", seed=2, **OV)
    a = FusedRun(cfg, str(tmp_path / "a"))
    ca = a.run(max_env_steps=2_200)
    b = FusedRun(cfg, str(tmp_path / "b"))
    b.run(max_env_steps=1_100)
    b.write_checkpoint("test")
    saved = jax.device_get(b.state)
    assert int(saved["opt"][0].count) > 0
    del b
    r = FusedRun(cfg, str(tmp_path / "b"))
    assert r.restore()
    got = jax.device_get(r.state)
    assert set(got["online"]) == set(got["target"]) == set(TRUNK) | {"out"} | set(LEVELS)
    assert jax.tree_util.tree_structure(got) == jax.tree_util.tree_structure(saved)
    assert leaves_equal(got, saved)                                              # online, target and Adam state
    del r
    b2 = FusedRun(cfg, str(tmp_path / "b"))                                     # restores the same generation
    cb = b2.run(max_env_steps=2_200)
    assert cb["restarts"] == 1
    for k in ("env_steps", "training_steps", "updates", "target_copies", "episodes"):
        assert ca[k] == cb[k], k
    np.testing.assert_allclose(flat(a.state["online"]), flat(b2.state["online"]), rtol=0, atol=1e-5)
    np.testing.assert_allclose(flat(a.state["opt"]), flat(b2.state["opt"]), rtol=0, atol=1e-5)


def test_worker_builds_pdc_and_aux_items_only_for_pdc_at_50m(tmp_path):
    pytest.importorskip("ale_py")
    from atari_rescale.evaluate import AUX_STEP, Worker, eval_seeds
    from atari_rescale.train import Run
    assert AUX_STEP == max(EVAL_POINTS) == 50_000_000
    ov = dict(OV, eval_episodes=2, max_episode_steps=3_000)
    probes = tmp_path / "probes"
    probes.mkdir()
    rng = np.random.default_rng(0)
    np.savez(probes / "Breakout.npz", state=rng.integers(0, 256, (16, 84, 84, 4), dtype=np.uint8),
             action=rng.integers(0, 4, 16).astype(np.int32), reward=rng.normal(0, 2, 16).astype(np.float32),
             next_state=rng.integers(0, 256, (16, 84, 84, 4), dtype=np.uint8), terminal=rng.random(16) < 0.2,
             provenance="test")
    items = {}
    for method in ("pdc", "hlgauss"):
        cfg = Config(game="Breakout", method=method, seed=1, **ov)
        Run(cfg, str(tmp_path)).run(max_env_steps=20)                           # writes model-0
        mdir = tmp_path / cfg.run_id / "models"
        for ext in ("", ".json"):
            shutil.copy(mdir / f"model-0000000000.msgpack{ext}", mdir / f"model-{AUX_STEP:010d}.msgpack{ext}")
        w = Worker(cfg, str(tmp_path), str(probes))
        items[method] = (w, w.pending())
    w, work = items["pdc"]
    assert isinstance(w.learner.net, PDCNetwork) and set(w.template) >= set(LEVELS)
    aux = sorted((k, s, m) for k, s, m, _ in work if k.startswith("auxlevel"))
    assert aux == sorted((f"auxlevel{k}", AUX_STEP, m) for k in range(1, L + 1) for m in (0.25, 0.0))
    assert not any(k.startswith("auxlevel") for k, *_ in items["hlgauss"][1])
    # run one diagnostic readout and the PDC probe
    path = [p for k, s, m, p in work if k == "auxlevel3" and m == 0.0][0]
    w.do("auxlevel3", AUX_STEP, 0.0, path)
    f = tmp_path / w.cfg.run_id / "eval" / f"auxlevel3-{AUX_STEP:010d}-sticky0.00.jsonl"
    recs = [json.loads(x) for x in open(f)]
    assert len(recs) == 2 and all(x["kind"] == "aux50m_diagnostic" and x["head"] == 3 for x in recs)
    assert [x["seed"] for x in recs] == eval_seeds("Breakout", 0.0, "aux50m", 2)
    assert os.path.exists(str(f) + ".DONE")
    assert ("auxlevel3", AUX_STEP, 0.0) not in {(k, s, m) for k, s, m, _ in w.pending()}
    w.do("probe", 0, None, path)
    p = json.load(open(tmp_path / w.cfg.run_id / "probe" / "probe-0000000000.json"))
    assert "hl_frac_below" in p and "c51_mass_below" not in p
    for k in range(1, L + 1):
        assert 0.0 <= p[f"pdc/level{k}/greedy_agreement"] <= 1.0 and f"pdc/level{k}/minus_base_mean" in p
