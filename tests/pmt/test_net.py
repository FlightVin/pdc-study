"""The network (src/pdc_mta/net.py) and the real generated configuration of each anchor (mta-spec §2, §4)."""
import math
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pdc_mta import anchors
from pdc_mta import heads as H
from pdc_mta.net import param_count

# Expected head sets at the centre values (mta-spec §4): (name, kind, size, support)
EXPECTED = {
    1: [("main", "categorical", 101, "bins")],
    2: [("main", "categorical", 101, "atoms")],
    3: [("main", "quantile", 200, None)],
    4: [("main", "categorical", 101, "atoms")],
    5: [("base", "categorical", 101, "bins")] + [(f"L{k}", "categorical", 101, "atoms") for k in range(1, 9)],
    6: [("base", "scalar", 1, None)] + [(f"L{k}", "quantile", 200, None) for k in range(1, 9)],
    7: [("main", "categorical", 101, "atoms")],
}


pytestmark = pytest.mark.filterwarnings("ignore:shape requires ndarray:DeprecationWarning")


def obs_batch(B=3, seed=0):
    r = np.random.default_rng(seed)
    return (jnp.asarray(r.integers(0, 256, (B, 84, 84, 4), dtype=np.uint8)),
            jnp.asarray(np.array([0, 13, 25][:B], np.int32)))


@pytest.mark.parametrize("anchor", [1, 2, 3, 4, 5, 6])
def test_real_configuration_shapes_and_param_count(anchor, capsys):
    a = anchors.make(anchors.AnchorConfig(anchor=anchor))
    c = a.cfg
    # the real generated configuration: centre values of mta-spec §2–§4
    assert (c.m, c.M, c.L, c.gamma, c.kappa, c.sigma_per_bin) == (101, 200, 8, 0.99, 1.0, 0.75)
    assert c.channels == (128, 256, 256) and (c.n_tasks, c.embed_dim, c.width, c.depth) == (26, 32, 512, 1)  # one block (audit 3 row 36)
    assert c.n_actions == 18 and c.augment and c.pad == 4 and c.dtype == "float32"
    assert [(s.name, s.kind, s.size, s.support) for s in a.specs] == EXPECTED[anchor]
    assert a.acting == EXPECTED[anchor][0][0]
    assert math.isclose(a.sigma, 0.75 * 20 / 101)
    if anchor == 4:
        assert a.c_m == H.precond_scale(101) and math.isfinite(a.c_m) and a.c_m > 0
    else:
        assert a.c_m is None

    params = a.init(jax.random.PRNGKey(0))
    tr = params["trunk"]
    assert tr["task_embed"]["embedding"].shape == (26, 32)
    assert tr["dense_0"]["kernel"].shape == (11 * 11 * 256 + 32, 512)
    assert "dense_1" not in tr  # one Dense-512 block (audit 3 row 36)
    assert set(tr) == {"encoder", "task_embed", "ln_in", "dense_0", "ln_0"}  # one block (audit 3 row 36)
    convs = [x.shape for path, x in jax.tree_util.tree_leaves_with_path(tr["encoder"])
             if jax.tree_util.keystr(path).endswith("['kernel']")]
    assert len(convs) == 15  # 3 stacks x (1 conv + 2 blocks x 2 convs)
    assert sorted({s[-1] for s in convs}) == [128, 256]
    assert all(x.dtype == jnp.float32 for x in jax.tree_util.tree_leaves(params))

    obs, task = obs_batch()
    out = jax.jit(a.net.apply)(params, obs, task)
    assert set(out) == {s.name for s in a.specs}
    for s in a.specs:
        want = (3, 18) if s.kind == "scalar" else (3, 18, s.size)
        assert out[s.name].shape == want, (s.name, out[s.name].shape)
        assert bool(jnp.all(jnp.isfinite(out[s.name])))
    means = a.head_means(params, obs, task)
    assert all(v.shape == (3, 18) for v in means.values())
    np.testing.assert_allclose(np.asarray(a.act_values(params, obs, task)), np.asarray(means[a.acting]), rtol=1e-6)

    n_tr, n_hd = param_count(params["trunk"]), param_count(params["heads"])
    with capsys.disabled():
        print(f"\n[pmt] anchor {anchor} ({a.family}): {n_tr + n_hd:,} parameters (trunk {n_tr:,}, "
              f"heads {n_hd:,}, {len(a.specs)} head(s))")


@pytest.mark.parametrize("anchor", [3, 5, 6])
def test_dueling_identity(anchor):
    """out(a) = V + A(a) - mean_a A(a): the mean over actions of out equals V for every head, atom and quantile."""
    a = anchors.make(anchors.AnchorConfig(anchor=anchor, channels=(8, 16, 16), L=3))
    params = a.init(jax.random.PRNGKey(1))
    obs, task = obs_batch()
    h = a.net.features(params, obs, task)
    out = a.net.heads(params, h)
    vals = a.net.head_values(params, h)
    for s in a.specs:
        o = out[s.name] if s.kind != "scalar" else out[s.name][..., None]
        np.testing.assert_allclose(np.asarray(o.mean(axis=1)), np.asarray(vals[s.name]), atol=1e-5)
        assert float(jnp.max(jnp.abs(o - o.mean(axis=1, keepdims=True)))) > 0.0  # A is not trivially zero


def test_task_embedding_unit_norm_and_used():
    a = anchors.make(anchors.AnchorConfig(anchor=2, channels=(8, 16, 16)))
    params = a.init(jax.random.PRNGKey(2))
    e = np.asarray(a.net.embedding_table(params))
    assert e.shape == (26, 32)
    np.testing.assert_allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-6)
    assert np.linalg.matrix_rank(e) > 1
    obs, _ = obs_batch(B=2)
    h0 = a.net.features(params, obs, jnp.array([0, 0]))
    h1 = a.net.features(params, obs, jnp.array([0, 7]))
    np.testing.assert_allclose(np.asarray(h0[0]), np.asarray(h1[0]))
    assert not np.allclose(np.asarray(h0[1]), np.asarray(h1[1]))  # the task id changes the features


def test_make_accepts_dict_and_attribute_configs():
    a = anchors.make({"anchor": 5, "L": 4, "lr": 3e-4, "seed": 1})
    assert [s.name for s in a.specs] == ["base", "L1", "L2", "L3", "L4"]
    b = anchors.make(types.SimpleNamespace(anchor="c51_precond", m=51, channels=[8, 16, 16]))
    assert b.cfg.anchor == 4 and b.specs[0].size == 51 and b.cfg.channels == (8, 16, 16)
    assert b.c_m == H.precond_scale(51)
    with pytest.raises(AssertionError):
        anchors.AnchorConfig(anchor=8)  # 7 is the twohot ablation (owner H6)


# ------------------------------------------------------------------------------------------------ audit 2 row 14
# The REAL generated configuration: the anchor that Trainer builds from the run Config (train.py:
# A.make(dataclasses.replace(cfg, feat_grad_norms=False))), for every anchor name the CLI accepts. Checked field by
# field against the spec, and against anchors.AnchorConfig defaults so the two default sets cannot drift apart.
SPEC_FIELDS = dict(m=101, M=200, L=8, sigma_per_bin=0.75, gamma=0.99, kappa=1.0, channels=(128, 256, 256), n_tasks=26,
                   embed_dim=32, width=512, depth=1, n_actions=18, augment=True, pad=4, dtype="float32")
NAME_TO_NUMBER = {"hl": 1, "c51": 2, "qr": 3, "c51_precond": 4, "pdc_hl_c51": 5, "pdc_mse_qr": 6, "twohot": 7}


@pytest.mark.parametrize("name", ["hl", "c51", "qr", "c51_precond", "pdc_hl_c51", "pdc_mse_qr", "twohot"])
def test_trainer_generated_configuration(name):
    import dataclasses

    from pdc_mta import config as C

    assert set(C.ANCHORS) == set(NAME_TO_NUMBER)
    cfg = C.Config(anchor=name)
    a = anchors.make(dataclasses.replace(cfg, feat_grad_norms=False))      # exactly as Trainer does
    c = a.cfg
    assert c.anchor == NAME_TO_NUMBER[name]
    for k, v in SPEC_FIELDS.items():
        assert getattr(c, k) == v, (name, k, getattr(c, k), v)
    assert (cfg.vmin, cfg.vmax) == (-10.0, 10.0)
    assert [(s.name, s.kind, s.size, s.support) for s in a.specs] == EXPECTED[NAME_TO_NUMBER[name]]
    assert math.isclose(a.sigma, 0.75 * 20 / 101)
    assert (a.c_m is not None) == (name == "c51_precond")
    # no drift between the run Config and the anchor module's own defaults
    d = anchors.coerce_config(anchors.AnchorConfig(anchor=NAME_TO_NUMBER[name]))
    for k in SPEC_FIELDS:
        assert getattr(d, k) == getattr(c, k), (name, k)
    # the network actually built has one Dense-512 block
    tr = jax.eval_shape(a.init, jax.random.PRNGKey(0))["trunk"]
    assert set(tr) == {"encoder", "task_embed", "ln_in", "dense_0", "ln_0"}
    assert tr["dense_0"]["kernel"].shape == (11 * 11 * 256 + 32, 512)
