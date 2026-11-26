"""Study-3 checkpoint diagnostics (src/pdc_mta/diag3.py; project.md §14).

Known-answer tests for the primitives (C51 coverage before projection, HL-Gauss clipping, cosine / zero-norm handling,
effective rank), consistency of compute() with the production loss and targets (float64, CPU), isolation (no change to
params, optimiser state, target params or training randomness), the three families on both networks, the trainer hook
with n = 1024 windows (output size), and one test on the real study-3 anchor (IMPALA 128/256/256, m = 101 on [-10, 10]).
"""
import contextlib
import dataclasses
import json
import os
import types

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.experimental import enable_x64

from pdc_mta import anchors, diag3
from pdc_mta import heads as H

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
SMALL = dict(channels=(4, 8, 8), n_tasks=1, L=8, m=101)
HAS_NATURE = "net" in {f.name for f in dataclasses.fields(anchors.AnchorConfig)}
NETS = ["impala", pytest.param("nature", marks=pytest.mark.skipif(
    not HAS_NATURE, reason="Group B network not yet in net.py/anchors.AnchorConfig (dms-core)"))]


@contextlib.contextmanager
def f64_cpu():
    with enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        yield


def structured_obs(r, B):
    blocks = np.repeat(np.repeat(r.integers(0, 256, (B, 6, 6, 4)), 14, axis=1), 14, axis=2)
    return np.clip(blocks + r.integers(-8, 9, (B, 84, 84, 4)), 0, 255).astype(np.uint8)


def make_batch(seed, B=8, special=True):
    """Windows with rewards that put targets beyond, at and inside the support edges (rows 0-3, d_0 = 1)."""
    r = np.random.default_rng(seed)
    rew = r.uniform(-2.0, 2.0, (B, 3)).astype(np.float32)
    done = (r.uniform(size=(B, 3)) < 0.1).astype(np.float32)
    if special:
        rew[0, 0], rew[1, 0], rew[2, 0], rew[3, 0] = 12.0, -15.0, 10.0, 3.0
        done[:4] = [1.0, 0.0, 0.0]
    b = {"obs0": structured_obs(r, B), "obs1": structured_obs(r, B), "obs3": structured_obs(r, B),
         "act0": r.integers(0, 18, B).astype(np.int32), "task": np.zeros(B, np.int32), "rew": rew, "done": done}
    return {k: jnp.asarray(v) for k, v in b.items()}


def build(anchor, **kw):
    a = anchors.make(anchors.AnchorConfig(anchor=anchor, **dict(SMALL, **kw)))
    p = a.init(jax.random.PRNGKey(0))
    t = jax.tree_util.tree_map(lambda x: x + 0.01 * jnp.sin(x * 7.0 + 1.0), p)   # target != online
    return a, p, t


def opt_state_after_one_step(a, p, t, batch):
    tx = optax.inject_hyperparams(optax.adamw)(learning_rate=1e-4, b1=0.9, b2=0.999, eps=1.5e-4, weight_decay=1e-4)
    st = tx.init(p)
    g = jax.grad(lambda pp: a.loss_fn(pp, t, batch, jax.random.PRNGKey(5))[0])(p)
    _, st = tx.update(g, st, p)
    return tx, st


CFG = types.SimpleNamespace(batch_size=8, adam_eps=1.5e-4, weight_decay=1e-4, lr=1e-4, gbar_floor=1.0)


def np_tree(t):
    return [np.array(x, copy=True) for x in jax.tree_util.tree_leaves(t)]


# ------------------------------------------------------------------------------------------------ primitives
def test_c51_coverage_known_answer():
    with f64_cpu():
        z = H.atoms(101, jnp.float64)
        pos = jnp.array([[-12.0, -5.0, 11.0], [0.0, 1.0, 2.0]])
        pr = jnp.array([[0.2, 0.5, 0.3], [0.25, 0.5, 0.25]])
        proj = H.project_c51(pos, pr, z)
        c = {k: np.asarray(v) for k, v in diag3.c51_coverage(pos, pr, z, proj).items()}
        np.testing.assert_allclose(c["mass_below"], [0.2, 0.0], atol=1e-12)
        np.testing.assert_allclose(c["mass_above"], [0.3, 0.0], atol=1e-12)
        np.testing.assert_allclose(c["mean_before"], [-1.6, 1.0], atol=1e-12)
        np.testing.assert_allclose(c["mean_after"], [-1.5, 1.0], atol=1e-12)   # -12 -> -10, 11 -> 10
        np.testing.assert_allclose(c["recon_err"], [0.0, 0.0], atol=1e-12)
        # a point exactly at the edge is not outside the support
        e = diag3.c51_coverage(jnp.array([[10.0]]), jnp.array([[1.0]]), z, H.two_hot(jnp.array([10.0]), z))
        assert float(e["mass_above"][0]) == 0.0 and float(e["mean_after"][0]) == pytest.approx(10.0)


def test_hl_clip_known_answer():
    with f64_cpu():
        c = {k: np.asarray(v) for k, v in diag3.hl_clip(jnp.array([12.0, -15.0, 10.0, 3.0])).items()}
        np.testing.assert_array_equal(c["clipped"], [1, 1, 0, 0])
        np.testing.assert_allclose(c["clip_mag"], [2.0, 5.0, 0.0, 0.0])
        assert c["clipped"].mean() == 0.5


def test_cosine_and_zero_norm_handling():
    r = diag3.cosine_stats([1.0, 0.0, -2.0, 0.0], [1.0, 0.0, 4.0, 1.0], [1.0, 1.0, 1.0, 0.0])
    assert r["per_chunk"] == [1.0, None, -1.0, None]
    assert r["zero_norm"] == 2 and r["n"] == 4 and r["mean"] == 0.0
    r = diag3.cosine_stats([0.0], [0.0], [0.0])
    assert r["mean"] is None and r["zero_norm"] == 1


def test_effective_rank_known_matrix():
    r = np.random.default_rng(0)
    n, d = 300, 64
    X = r.normal(size=(n, 5))
    Q, _ = np.linalg.qr(X - X.mean(0))             # (n, 5) orthonormal, centred columns
    V, _ = np.linalg.qr(r.normal(size=(d, 5)))
    for s, want in (([1, 1, 1, 1, 1], 5.0), ([1, 1, 0, 0, 0], 2.0),
                    ([3, 1, 0, 0, 0], float(np.exp(-(0.75 * np.log(0.75) + 0.25 * np.log(0.25)))))):
        F = Q @ np.diag(s) @ V.T + 7.0             # a constant offset is removed by centring
        assert diag3.effective_rank(F) == pytest.approx(want, rel=1e-9)
    assert np.isnan(diag3.effective_rank(np.ones((10, 4))))
    # study-2 dormancy rule: units with mean |h| <= 0.025 x the average unit
    F = np.ones((10, 4))
    F[:, 0] = 0.01
    assert np.mean(diag3.dormant_scores(F) <= diag3.DORMANT_TAU) == 0.25


# ------------------------------------------------------------------------------------------------ compute()
@pytest.mark.parametrize("family", ["hl", "c51", "pdc_hl_c51"])
def test_compute_matches_production_loss_and_targets_f64(family):
    with f64_cpu():
        a, p, t = build(family, dtype="float64", L=3)
        batch = make_batch(1)
        tx, st = opt_state_after_one_step(a, p, t, batch)
        key = jax.random.PRNGKey(11)
        rec = diag3.compute(a, CFG, p, t, st, batch, np.array([4.0]), key)
        loss, met = a.loss_fn(p, t, batch, key)
        arr = rec["arrays"]
        tot = sum(float(np.mean(arr[f"{s.name}/loss"])) for s in a.specs)
        assert tot == pytest.approx(float(loss), rel=1e-9, abs=1e-12)
        tg = a.targets(p, t, batch, key)
        for s in a.specs:
            assert float(np.mean(arr[f"{s.name}/target_mean_a0"])) == pytest.approx(float(met[f"q_target/{s.name}"]),
                                                                                     rel=1e-9, abs=1e-12)
            h = rec["heads"][s.name]
            if s.support == "atoms":
                assert h["c51_coverage"]["recon_max_err"] < 1e-9
                after = np.sum(np.asarray(tg[s.name]) * np.asarray(H.atoms(s.size, jnp.float64)), -1)
                inside = (arr[f"{s.name}/mass_below"] == 0) & (arr[f"{s.name}/mass_above"] == 0)
                assert inside.sum() >= 1   # projection conserves the mean inside the support
                np.testing.assert_allclose(arr[f"{s.name}/mean_before"][inside], after[inside], atol=1e-9)
            if s.support == "bins":
                assert "hl_clip" in h and h["hl_clip"]["clip_frac"] >= 2 / 8     # rows 0 and 1
            assert h["spread"]["std_greedy"]["n"] == 8
        # total gradient of the diagnostic batch equals jax.grad of the production loss (one chunk = whole batch)
        g = jax.grad(lambda pp: a.loss_fn(pp, t, batch, key)[0])(p)
        assert rec["grads"]["all"]["l2_mean"] == pytest.approx(float(optax.global_norm(g)), rel=1e-5)
        if a.pdc:
            sg = rec["pdc"]["shared_grad"]
            assert sg["check_rel_err_total_vs_base_plus_levels"] < 1e-9
            assert set(sg["cos_base_level"]) == {"L1", "L2", "L3"}
            assert len(rec["pdc"]["levels"]) == 3
        assert rec["optimizer"]["count"] == 1 and rec["optimizer"]["modules"]["all"]["adamw_step_proxy_l2"] > 0
        assert rec["nonfinite"] == {"losses": 0, "activations": 0, "gradients": 0, "params": 0, "target_params": 0}
        json.dumps({k: v for k, v in rec.items() if k != "arrays"})


def test_compute_leaves_state_and_training_randomness_unchanged():
    with f64_cpu():
        a, p, t = build("pdc_hl_c51", dtype="float64", L=3)
        batch = make_batch(2)
        tx, st = opt_state_after_one_step(a, p, t, batch)
        train_key = jax.random.PRNGKey(123)
        before = [np_tree(x) for x in (p, t, st)]
        sample_before = np.asarray(jax.random.randint(jax.random.fold_in(train_key, 7), (16,), 0, 1000))
        upd_before = np_tree(tx.update(jax.grad(lambda pp: a.loss_fn(pp, t, batch, train_key)[0])(p), st, p)[0])
        diag3.compute(a, CFG, p, t, st, batch, np.array([2.0]), jax.random.PRNGKey(9))
        after = [np_tree(x) for x in (p, t, st)]
        for b_, a_ in zip(before, after):
            for x, y in zip(b_, a_):
                assert x.dtype == y.dtype and np.array_equal(x, y)
        assert np.array_equal(sample_before,
                              np.asarray(jax.random.randint(jax.random.fold_in(train_key, 7), (16,), 0, 1000)))
        upd_after = np_tree(tx.update(jax.grad(lambda pp: a.loss_fn(pp, t, batch, train_key)[0])(p), st, p)[0])
        for x, y in zip(upd_before, upd_after):
            assert np.array_equal(x, y)


@pytest.mark.parametrize("net", NETS)
@pytest.mark.parametrize("family", ["hl", "c51", "pdc_hl_c51"])
def test_families_on_both_networks(family, net):
    kw = {"net": net} if HAS_NATURE else {}
    a, p, t = build(family, **kw)
    batch = make_batch(3, B=16)
    cfg = types.SimpleNamespace(**dict(vars(CFG), batch_size=8))
    probe = structured_obs(np.random.default_rng(4), 12)
    rec = diag3.compute(a, cfg, p, t, None, batch, np.array([3.0]), jax.random.PRNGKey(1), probe_obs=probe)
    assert rec["n_chunks"] == 2 and rec["net"] == net
    groups = set(rec["module_groups"])
    heads = {f"head/{s.name}" for s in a.specs}
    assert heads <= groups
    if net == "impala":
        assert {"encoder", "embedding", "torso"} <= groups
        assert any(k.endswith(":in") and "ln" in k for k in rec["activations"])     # before LayerNorm
        assert rec["embedding"] is not None
    else:
        assert {"encoder", "torso"} <= groups and "embedding" not in groups
    assert rec["features"]["dim"] == 512 and rec["features"]["n"] == 16
    assert rec["probe"]["n"] == 12 and rec["probe"]["features"]["n"] == 12
    for s in a.specs:
        h = rec["heads"][s.name]
        assert ("c51_coverage" in h) == (s.support == "atoms")
        assert ("hl_clip" in h) == (s.support == "bins")
        assert h["c51_coverage"]["mass_above_mean"] >= 1 / 16 if s.support == "atoms" else True
    if a.pdc:
        assert len(rec["pdc"]["shared_grad"]["cos_base_level"]) == 8
    else:
        assert rec["pdc"] is None
    assert rec["grads"]["shared"]["l2_b256"] > 0 and rec["nonfinite"]["gradients"] == 0


# ------------------------------------------------------------------------------------------------ trainer hook
class FakeTrainer:
    """The trainer surface diag3.run uses: cfg, anchor, K, seeds, lrs, step, learner (stacked), gbar_eff(),
    sample_windows(k, n, key), run_dir(k)."""

    def __init__(self, anchor, cfg, root, K=2):
        self.cfg, self.anchor, self.K, self.seeds, self.lrs, self.step = cfg, anchor, K, [1, 2][:K], [1e-4] * K, 25000
        tx = optax.inject_hyperparams(optax.adamw)(learning_rate=1e-4, b1=0.9, b2=0.999, eps=1.5e-4, weight_decay=1e-4)
        ls = []
        for k in range(K):
            p = anchor.init(jax.random.PRNGKey(k))
            ls.append(dict(params=p, target=p, opt=tx.init(p)))
        self.learner = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *ls)
        self.root = root
        self.calls = []

    def gbar_eff(self):
        return np.array([[5.0], [7.0]])[:self.K]

    def sample_windows(self, k, n, key):
        self.calls.append((k, n, np.asarray(key)))
        seed = int(np.asarray(jax.random.randint(key, (), 0, 2 ** 30)))
        return make_batch(seed, B=n, special=False)

    def run_dir(self, k):
        return os.path.join(self.root, f"s{self.seeds[k]}-lr0.0001")


def test_run_hook_n1024_writes_compact_outputs_and_leaves_trainer_unchanged(tmp_path):
    a = anchors.make(anchors.AnchorConfig(anchor="pdc_hl_c51", **SMALL))
    cfg = types.SimpleNamespace(diag_windows=1024, games=("Breakout",), batch_size=256, diag_probe=False,
                                adam_eps=1.5e-4, weight_decay=1e-4, lr=1e-4, gbar_floor=1.0)
    tr = FakeTrainer(a, cfg, str(tmp_path))
    before = np_tree(tr.learner)
    recs = diag3.run(tr, 3)
    after = np_tree(tr.learner)
    assert all(np.array_equal(x, y) for x, y in zip(before, after))
    # sampling keys: fold_in(PRNGKey(seed), 0xD1A6 + eval_index), split, first half
    for k, (kk, n, kd) in enumerate(tr.calls):
        want = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(tr.seeds[k]), 0xD1A6 + 3))[0]
        assert kk == k and n == 1024 and np.array_equal(kd, np.asarray(want))
    for k in range(2):
        d = tr.run_dir(k)
        lines = [json.loads(x) for x in open(os.path.join(d, "diag.jsonl"))]
        assert len(lines) == 1 and lines[0]["eval_index"] == 3 and lines[0]["seed"] == tr.seeds[k]
        assert lines[0]["n_windows"] == 1024 and lines[0]["n_chunks"] == 4 and lines[0]["gbar"]["current"] == [
            [5.0], [7.0]][k]
        npz = os.path.join(d, "diag3", "e03.npz")
        size = os.path.getsize(npz)
        print(f"diag3 npz bytes (pdc_hl_c51, n=1024): {size}; jsonl line bytes: "
              f"{len(open(os.path.join(d, 'diag.jsonl')).read())}; compute seconds {lines[0]['runtime']['seconds']}")
        assert size < 300_000
        z = np.load(npz)
        assert z["base__loss"].shape == (1024,) and z["q"].shape == (1024, 18) and z["L8__mass_above"].dtype == np.float16
    assert recs[0]["pdc"]["shared_grad"]["per_chunk"]["base_l2"].__len__() == 4


# ------------------------------------------------------------------------------------------------ real anchor
def test_real_study3_anchor_coverage_and_clip():
    """anchors.make with the real study-3 settings (IMPALA 128/256/256, m = 101 on [-10, 10], L = 8, one game)."""
    a = anchors.make(anchors.AnchorConfig(anchor="pdc_hl_c51", n_tasks=1))
    assert a.cfg.m == 101 and a.cfg.channels == (128, 256, 256) and a.cfg.L == 8
    p = a.init(jax.random.PRNGKey(0))
    batch = make_batch(5, B=8)
    rec = diag3.compute(a, CFG, p, p, None, batch, np.array([1.0]), jax.random.PRNGKey(2))
    arr = rec["arrays"]
    # base HL target y_3 for rows 0..3 (d_0 = 1) is the first reward: 12, -15, 10, 3
    np.testing.assert_allclose(arr["base/y3"][:4], [12.0, -15.0, 10.0, 3.0], rtol=1e-6)
    hl = rec["heads"]["base"]["hl_clip"]
    assert hl["clip_frac"] >= 0.25 and hl["clip_mag_clipped_only"]["max"] == pytest.approx(5.0, rel=1e-6)
    # every level: rows 0..3 have all mass at the first reward (b = 0) before projection
    for k in range(1, 9):
        mb, ma = arr[f"L{k}/mass_below"], arr[f"L{k}/mass_above"]
        np.testing.assert_allclose(ma[:4], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(mb[:4], [0.0, 1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(arr[f"L{k}/mean_before"][:4], [12.0, -15.0, 10.0, 3.0], rtol=1e-5)
        assert rec["heads"][f"L{k}"]["c51_coverage"]["recon_max_err"] < 1e-5
    assert rec["heads"]["L3"]["semantics"] == "c51_level3_1step_recursive_on_L2_horizon3"


def test_probe_loader():
    got = diag3.load_probe_obs("Breakout")
    if got is None:
        pytest.skip(f"study-1 probe file absent: {os.path.basename(diag3.probe_path('Breakout'))}")
    obs, prov = got
    print("probe provenance:", json.dumps(prov))
    assert obs.shape == (1024, 84, 84, 4) and obs.dtype == np.uint8 and prov["n_file"] >= 1024
    assert prov["meta"]["ref_arm"] == "mse" and "ref_ckpt" not in prov["meta"]


def test_write_outputs_npz_root(tmp_path, monkeypatch):
    """DMS_DIAG_NPZ_ROOT moves only the .npz to <root>/<run>/<seed dir>/diag3/; diag.jsonl stays in run_dir."""
    import json, os
    from pdc_mta import diag3
    run_dir = tmp_path / "res" / "dms-b-hl-breakout-s1" / "s1-lr0.0001"
    run_dir.mkdir(parents=True)
    root = tmp_path / "s3diag"
    monkeypatch.setenv("DMS_DIAG_NPZ_ROOT", str(root))
    rec = diag3.write_outputs(str(run_dir), 3, {"eval_index": 3, "arrays": {"x": np.arange(4.0)}})
    want = root / "dms-b-hl-breakout-s1" / "s1-lr0.0001" / "diag3" / "e03.npz"
    assert want.exists() and rec["npz"]["path"] == str(want)
    assert not (run_dir / "diag3" / "e03.npz").exists()
    line = json.loads((run_dir / "diag.jsonl").read_text().splitlines()[-1])
    assert line["eval_index"] == 3 and line["npz"]["path"] == str(want)
