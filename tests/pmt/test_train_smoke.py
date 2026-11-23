"""Smoke and equivalence tests of src/pdc_mta/train.py with a tiny stub anchor (pmt-loop brief, "Tests").

- the full loop for 2,000 joint steps on the GPU, the compact files, a checkpoint with the replay, and a resume whose
  next step gives parameters identical to an uninterrupted run (determinism given the seed);
- fused and overlapped step modes agree; K = 2 packed runs agree with 2 single runs;
- SIGUSR1 and $AE_PREEMPT_FLAG save a checkpoint and exit 143; the run resumes and finishes;
- the horizon-check PIT, the value bias and the score summaries on known inputs.
Set PMT_REAL_ANCHOR=1 to also time the real anchors (c51, pdc_hl_c51) on the GPU.
"""
import dataclasses
import gc
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from pdc_mta import config as C
from pdc_mta import logging_utils as LU
from pdc_mta import train as TR

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================================================ stub anchor
class Spec:
    def __init__(self, name, kind, size=1, support=None):
        self.name, self.kind, self.size, self.support = name, kind, size, support


class StubAnchor:
    """PDC-like stub (anchor-6 shape) for loop tests: linear heads on 12 x 12 average-pooled frames + a task
    embedding. base: scalar Q, 3-step double-Q target; levels L1..L<L>: M quantiles regressed on the 1-step y_1."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.L, self.M, self.A = cfg.L, cfg.M, cfg.n_actions
        self.specs = (Spec("base", "scalar"),) + tuple(Spec(f"L{k}", "quantile", cfg.M) for k in range(1, cfg.L + 1))
        self.net = self
        self.F = 12 * 12 * 4 + 8
        self.O = self.A * (1 + self.L * self.M)

    def init(self, rng):
        k1, k2 = jax.random.split(rng)
        return {"W": 0.01 * jax.random.normal(k1, (self.F, self.O)), "b": jnp.zeros((self.O,)),
                "emb": jax.random.normal(k2, (26, 8))}

    def embedding_table(self, params, n):
        e = params["emb"][:n]
        return e / jnp.linalg.norm(e, axis=-1, keepdims=True)

    def apply(self, params, obs, task):
        B = obs.shape[0]
        x = obs.astype(jnp.float32).reshape(B, 12, 7, 12, 7, 4).mean(axis=(2, 4)).reshape(B, -1) / 255.0
        e = params["emb"][task]
        e = e / jnp.linalg.norm(e, axis=-1, keepdims=True)
        y = jnp.concatenate([x, e], -1) @ params["W"] + params["b"]
        out = {"base": y[:, :self.A]}
        lev = y[:, self.A:].reshape(B, self.L, self.A, self.M)
        for k in range(self.L):
            out[f"L{k + 1}"] = lev[:, k]
        return out

    def act_values(self, params, obs, task):
        return self.apply(params, obs, task)["base"]

    def head_means(self, params, obs, task):
        return {k: (v if v.ndim == 2 else v.mean(-1)) for k, v in self.apply(params, obs, task).items()}

    def loss_fn(self, params, target, batch, key, cfg):
        g = cfg.gamma
        rew, done, task, a0 = batch["rew"], batch["done"], batch["task"], batch["act0"]
        ar = jnp.arange(a0.shape[0])
        alive = jnp.concatenate([jnp.ones_like(done[:, :1]), 1.0 - done[:, :-1]], axis=1)
        G3 = sum((g ** i) * alive[:, i] * rew[:, i] for i in range(3))
        sg = jax.lax.stop_gradient
        a3 = jnp.argmax(self.act_values(sg(params), batch["obs3"], task), -1)
        y3 = sg(G3 + g ** 3 * (1.0 - done[:, 2]) * self.act_values(target, batch["obs3"], task)[ar, a3])
        a1 = jnp.argmax(self.act_values(sg(params), batch["obs1"], task), -1)
        y1 = sg(rew[:, 0] + g * (1.0 - done[:, 0]) * self.act_values(target, batch["obs1"], task)[ar, a1])
        out0 = self.apply(params, batch["obs0"], task)
        q = out0["base"][ar, a0]
        base = 0.5 * jnp.mean((q - y3) ** 2)
        taus = (2.0 * jnp.arange(1, self.M + 1) - 1.0) / (2.0 * self.M)
        lv = 0.0
        for k in range(1, self.L + 1):
            th = out0[f"L{k}"][ar, a0]
            u = y1[:, None] - th
            hub = jnp.where(jnp.abs(u) <= 1.0, 0.5 * u ** 2, jnp.abs(u) - 0.5)
            lv = lv + jnp.mean(jnp.abs(taus - (u < 0)) * hub)
        return base + lv, {"loss/base": base, "loss/levels": lv, "q_pred/base": jnp.mean(q)}

    def head_grad_norms(self, params, target, batch, key):
        g = jax.grad(lambda e: self.loss_fn({**params, "emb": e}, target, batch, key, self.cfg)[0])(params["emb"])
        return {"gnorm_shared/base": jnp.sqrt(jnp.sum(g * g))}


def make_cfg(**kw):
    base = dict(anchor="pdc_mse_qr", L=2, M=8, learning_starts=200, steps=2000, eval_games=2, eval_max_steps=200,
                probe_windows=40, log_every=500, diag_every=500, ckpt_every=10 ** 7, eval_every=10 ** 7)
    base.update(kw)
    return C.Config(**base)


def trainer(cfg, seeds, root, **kw):
    return TR.Trainer(cfg, seeds, out=str(root / "out"), anchor=StubAnchor(cfg), wandb_mode="disabled",
                      max_gpu_used_gb=None, **kw)


def leaves(tree):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(tree)]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


# ============================================================================================ unit tests
def test_pit_categorical_calibrated_and_not():
    m, n = 21, 20000
    z = jnp.linspace(-10.0, 10.0, m)
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(0), 4)
    logits = jax.random.normal(k1, (n, m)) * 2.0
    j = jax.random.categorical(k2, logits)
    # y on an atom drawn from p: the randomised PIT is exactly uniform
    pit = np.asarray(TR.pit_categorical(logits, z[j], z, k3))
    assert pit.min() >= 0 and pit.max() <= 1 and LU.ks_uniform(pit) < 0.015
    # y half-way between atoms 5 and 6 rounds to either with probability 1/2; with p = 1/2 on each atom the PIT is
    # U(0, 0.5) or U(0.5, 1) with probability 1/2 each, i.e. Uniform(0, 1)
    pm =jnp.full((n, m), -1e9).at[:, 5].set(0.0).at[:, 6].set(0.0)       # p = 1/2 on atoms 5 and 6
    pit_mid = np.asarray(TR.pit_categorical(pm, jnp.full((n,), (z[5] + z[6]) / 2), z, k4))
    assert LU.ks_uniform(pit_mid) < 0.015
    # a miscalibrated target is detected
    shifted = jnp.clip(z[j] + 4.0, -10.0, 10.0)
    assert LU.ks_uniform(np.asarray(TR.pit_categorical(logits, shifted, z, k3))) > 0.1


def test_pit_quantile_calibrated_and_not():
    from scipy.stats import norm

    M, n = 50, 20000
    rng = np.random.default_rng(0)
    mu = rng.normal(size=n)
    sd = rng.uniform(0.5, 2.0, size=n)
    taus = (2 * np.arange(1, M + 1) - 1) / (2 * M)
    theta = mu[:, None] + sd[:, None] * norm.ppf(taus)[None, :]
    theta = theta[:, rng.permutation(M)]  # unsorted on purpose
    y = mu + sd * rng.normal(size=n)
    pit = np.asarray(TR.pit_quantile(jnp.asarray(theta, jnp.float32), jnp.asarray(y, jnp.float32),
                                     jax.random.PRNGKey(1)))
    assert pit.min() >= 0 and pit.max() <= 1
    assert LU.ks_uniform(pit) < 0.02
    pit_bad = np.asarray(TR.pit_quantile(jnp.asarray(theta, jnp.float32), jnp.asarray(y + sd, jnp.float32),
                                         jax.random.PRNGKey(1)))
    assert LU.ks_uniform(pit_bad) > 0.2


def test_value_bias_known_trajectories():
    g = 0.99
    traj = [dict(run=0, task=0, game=0, q=np.array([1.0, 1.0, 1.0]), r=np.array([1.0, 0.0, 1.0]),
                 d=np.array([False, True, False]), truncated=False)]
    vb = LU.value_bias(traj, np.array([8.0, 1.0]), g, 8.0, 1e-3, n_tasks=2)
    # segments [0, 1] (d at 1) and [2]: G = [1, 0, 1]; bias = mean(q - G) = 1/3
    assert vb["bias"][0] == pytest.approx(1.0 / 3.0, rel=1e-4) and vb["n"] == [3, 0] and vb["bias"][1] is None
    # Gbar scales the rewards: Gbar = 4 -> r~ = 2 r
    vb2 = LU.value_bias(traj, np.array([4.0, 1.0]), g, 8.0, 1e-3, n_tasks=2)
    assert vb2["G"][0] == pytest.approx(4.0 / 3.0, rel=1e-4)
    # truncated game: states within the margin of the cap are left out
    tr = [dict(run=0, task=1, game=0, q=np.zeros(10), r=np.zeros(10), d=np.zeros(10, bool), truncated=True)]
    assert LU.value_bias(tr, np.array([1.0, 1.0]), g, 8.0, 1e-3, n_tasks=2, trunc_margin=3)["n"] == [0, 7]


def test_wandb_offline_run_logs_metrics_and_table(tmp_path, monkeypatch):
    """Offline W&B (no network, no key): init with id/resume, metrics, a table, finish; files land in wb_dir."""
    monkeypatch.setenv("WANDB_MODE", "offline")
    msgs = []
    wb = LU.WandbRun("offline", "pdc-study", "pmt-test", "test-run", {"a": 1}, "pmt-test-offline-0001",
                     str(tmp_path / "wb"), log=msgs.append)
    assert wb.mode == "offline" and wb.run is not None, msgs
    wb.log_metrics({"x": 1.0, "y": None}, step=1)
    wb.log_table("emb", ["game", "e0"], [["Pong", 0.5]], step=2)
    wb.finish()
    files = [f for _, _, fs in os.walk(tmp_path / "wb") for f in fs]
    assert any(f.endswith(".wandb") for f in files), files
    assert not msgs, msgs


def test_scores_iqm_ks():
    eps = [(950, 0, 10.0, 5, "over"), (990, 0, 20.0, 5, "over"), (500, 1, 3.0, 5, "over"), (10, 0, 99.0, 5, "over")]
    ts = LU.training_scores(eps, steps=1000, n_tasks=3)
    assert ts["score"][0] == 15.0 and ts["n"][0] == 2 and not ts["fallback"][0]
    assert ts["score"][1] == 3.0 and ts["fallback"][1]
    assert np.isnan(ts["score"][2])
    assert LU.iqm([1, 2, 3, 4, 5, 6, 7, 100]) == pytest.approx(4.5)
    assert LU.ks_uniform(np.linspace(0.0005, 0.9995, 1000)) < 0.002


# ============================================================================================ loop tests
def _cli(args, env_extra=None, timeout=1800):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(REPO, "src"), REPO, env.get("PYTHONPATH", "")])
    env.update(env_extra or {})
    cmd = [sys.executable, "-m", "pdc_mta.train"] + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)


STUB_ARGS = ["--anchor", "pdc_mse_qr", "--L", "2", "--M", "8", "--wandb", "disabled", "--max-gpu-used-gb", "0",
             "--anchor-impl", "tests.pmt.test_train_smoke:StubAnchor"]


def test_smoke_2000_steps_files_checkpoint_and_identical_resume(tmp_path):
    """The CLI end to end, in fresh processes with deterministic XLA ops: a 2,000-step run writes the files and a
    checkpoint with the replay; resuming it for one step gives parameters bitwise equal to an uninterrupted
    2,001-step run (determinism given the seed; GPU scatter-adds are non-deterministic without the flag)."""
    cap = int(os.environ.get("PMT_SMOKE_CAPACITY", 100_000))
    ck, ck2, outA, outB = tmp_path / "ck", tmp_path / "ck2", tmp_path / "A", tmp_path / "B"
    args = STUB_ARGS + ["--seed", "0", "--learning-starts", "200", "--replay-capacity", cap, "--log-every", "500",
                        "--diag-every", "500", "--eval-every", "10000000", "--eval-games", "2",
                        "--eval-max-steps", "200", "--probe-windows", "40", "--deterministic"]
    t0 = time.time()
    p = _cli(args + ["--steps", "2000", "--out", outA, "--ckpt", ck, "--ckpt-replay"])
    wall = time.time() - t0
    assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
    root = outA / "s0-lr0.0001"
    curve = read_jsonl(root / "curve.jsonl")
    assert [c["step"] for c in curve] == [500, 1000, 1500, 2000]
    summ = json.load(open(root / "summary.json"))
    print(f"\n[smoke] capacity {cap}: 2000 joint steps, process wall {wall:.1f} s (incl. start-up, compile, eval, "
          f"checkpoint); bin sps {[c['sps'] for c in curve]}; per-step env {curve[-1]['time']['env']} s, "
          f"GPU wait {curve[-1]['time']['wait']} s, store {curve[-1]['time']['store']} s, host "
          f"{curve[-1]['time']['host']} s; GPU memory {summ['gpu']} GB; host peak {summ['host_peak_gb']} GB")
    assert curve[-1]["upd"] == 500 and "loss/base" in curve[-1]["m"] and "loss" in curve[-1]["m"]
    assert curve[-1]["m"]["replay/n_invalid"] == 0
    assert "diag" in curve[-1] and len(curve[-1]["diag"]["task/loss"]) == 26
    # per-head gradient norms every 1000 updates = every 500 joint steps, in their own jitted function
    assert [c["gn"]["gnorm_shared/base"][0][0] for c in curve] == [500, 1000, 1500, 2000]
    assert len(curve[-1]["gbar"]) == 26 and len(curve[-1]["ret"]) == 26
    eps = read_jsonl(root / "episodes.jsonl")
    assert len(eps) > 26 and all(len(e) == 5 for e in eps)
    ev = read_jsonl(root / "eval.jsonl")
    assert len(ev) == 1 and ev[0]["step"] == 2000
    assert np.array(ev[0]["score"]).shape == (26, 2)
    assert len(ev[0]["value_bias"]["bias"]) == 26
    hz = ev[0]["horizon"]
    assert np.array(hz["ks"]).shape == (26, 2) and np.array(hz["share"]).shape == (26, 2)
    assert all(s[0] == 1.0 for s in hz["share"])  # level 1 needs no matched action
    assert np.array(ev[0]["embedding"]).shape == (26, 8)
    assert summ["status"] == "done" and len(summ["train_score"]) == 26
    conf = json.load(open(root / "config.json"))
    assert conf["cfg"]["anchor"] == "pdc_mse_qr" and "deterministic_ops=true" in conf["xla_flags"]
    size = sum(os.path.getsize(root / f) for f in os.listdir(root))
    per_bin = os.path.getsize(root / "curve.jsonl") / len(curve)
    proj = per_bin * 100 + os.path.getsize(root / "episodes.jsonl") * 50 + os.path.getsize(root / "eval.jsonl") * 2
    print(f"[smoke] files {size / 1e3:.1f} kB; projected for 100k steps (100 bins, 50x the games, 2 evals): "
          f"{proj / 1e6:.2f} MB")
    assert size < 1.5e6 and proj < 1.5e6
    # checkpoint: latest only, with a frame chunk
    man = TR.latest_checkpoint(str(ck))
    assert man["step"] == 2000 and man["has_replay"] and man["chunks"] == ["frames-000000000-000002000.npz"]
    assert sorted(os.listdir(ck)) == ["LATEST", "ckpt-000002000", "frames-000000000-000002000.npz"]
    ck_mb = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(ck) for f in fs) / 1e6
    print(f"[smoke] checkpoint with replay (2000 steps x 26 games of frames): {ck_mb:.1f} MB")
    # resume for one more joint step ...
    p = _cli(args + ["--steps", "2001", "--out", outA, "--ckpt", ck, "--ckpt-replay"])
    assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
    assert "resumed from ckpt-000002000" in p.stdout
    assert [c["step"] for c in read_jsonl(root / "curve.jsonl")] == [500, 1000, 1500, 2000, 2001]
    # ... equals an uninterrupted run of 2001 steps
    p = _cli(args + ["--steps", "2001", "--out", outB, "--ckpt", ck2])
    assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
    with np.load(ck / "ckpt-000002001" / "learner.npz") as za, np.load(ck2 / "ckpt-000002001" / "learner.npz") as zb:
        assert sorted(za.files) == sorted(zb.files) and len(za.files) > 3
        for f in za.files:
            assert np.array_equal(za[f], zb[f]), f"resumed next-step state differs from the uninterrupted run: {f}"


def test_resume_without_replay_refills_before_learning(tmp_path):
    cfg = make_cfg(replay_capacity=3000, steps=300, learning_starts=100)
    ck = tmp_path / "ck"
    tr = trainer(cfg, [2], tmp_path, ckpt_dir=str(ck))
    r = tr.run()
    assert r["step"] == 300 and not TR.latest_checkpoint(str(ck))["has_replay"]
    del tr
    tr2 = trainer(dataclasses.replace(cfg, steps=360), [2], tmp_path, ckpt_dir=str(ck))
    r2 = tr2.run()
    assert r2["step"] == 360 and r2["count"] == 60
    curve = read_jsonl(tmp_path / "out" / "s2-lr0.0001" / "curve.jsonl")
    assert curve[-1]["upd"] == 0  # 60 new transitions < learning_starts: no update after the resume


def test_fused_and_overlap_modes_agree(tmp_path):
    out = {}
    for fused in (True, False):
        cfg = make_cfg(replay_capacity=3000, steps=400, learning_starts=150, fused=fused, eval_max_steps=20,
                       eval_games=1)
        tr = trainer(cfg, [5], tmp_path / str(fused))
        r = tr.run()
        curve = read_jsonl(tmp_path / str(fused) / "out" / "s5-lr0.0001" / "curve.jsonl")
        print(f"\n[modes] fused={fused}: sps per bin {[c['sps'] for c in curve]}, "
              f"env {curve[-1]['time']['env']} s/step, wait {curve[-1]['time']['wait']} s/step")
        out[fused] = (leaves(r["params"]), r["episodes"])
        del tr, r
        gc.collect()
    assert out[True][1] == out[False][1]
    for a, b in zip(out[True][0], out[False][0]):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_packed_runs_equal_single_runs(tmp_path):
    """K = 2 packed runs (different seeds and learning rates) equal 2 single runs: identical env trajectories, and
    parameters after the first 2 joint steps of learning (4 AdamW + Polyak updates) equal within float rounding.
    (Over hundreds of updates, batched-vs-single GEMM rounding and GPU scatter-add atomics drift by ~1e-5.)"""
    seeds, lrs = [0, 1], [1e-4, 3e-4]
    cfg = make_cfg(replay_capacity=3000, steps=152, learning_starts=150, eval_max_steps=20, eval_games=1,
                   diag_every=0)
    trK = trainer(cfg, seeds, tmp_path / "K", lrs=lrs)
    rK = trK.run()
    pK, tK, epK = rK["params"], rK["target"], rK["episodes"]
    del trK, rK
    gc.collect()
    for k, (s, lr) in enumerate(zip(seeds, lrs)):
        tr = trainer(cfg, [s], tmp_path / f"single{k}", lrs=[lr])
        r = tr.run()
        assert epK[k] == r["episodes"][0]
        init = leaves(TR.tree_index(tr._init_learner()["params"], 0))
        got = leaves(TR.tree_index(pK, k)) + leaves(TR.tree_index(tK, k))
        want = leaves(TR.tree_index(r["params"], 0)) + leaves(TR.tree_index(r["target"], 0))
        moved = max(float(np.max(np.abs(a - b))) for a, b in zip(want, init + init))
        assert moved > 1e-4  # the updates did change the parameters
        for a, b in zip(got, want):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)
        del tr, r
        gc.collect()


def _wait_curve(path, min_step, proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise AssertionError(f"process ended early with {proc.returncode}:\n{proc.stdout.read()[-3000:]}")
        if os.path.exists(path):
            lines = read_jsonl(path)
            if lines and lines[-1]["step"] >= min_step:
                return lines[-1]["step"]
        time.sleep(1.0)
    raise AssertionError("timeout waiting for curve lines")


def test_preemption_sigusr1_and_flag_file_then_resume(tmp_path):
    ck, out, flag = tmp_path / "ck", tmp_path / "out", tmp_path / "preempt-flag"
    base = [sys.executable, "-m", "pdc_mta.train", "--anchor", "pdc_mse_qr", "--L", "2", "--M", "8", "--seed", "3",
            "--learning-starts", "100", "--replay-capacity", "3000", "--ckpt", str(ck), "--ckpt-replay",
            "--out", str(out), "--wandb", "disabled", "--max-gpu-used-gb", "0",
            "--anchor-impl", "tests.pmt.test_train_smoke:StubAnchor", "--log-every", "100", "--diag-every", "0",
            "--eval-every", "10000000", "--eval-games", "1", "--eval-max-steps", "30", "--probe-windows", "10"]
    env = dict(os.environ, AE_PREEMPT_FLAG=str(flag))
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(REPO, "src"), REPO, env.get("PYTHONPATH", "")])
    curve = out / "s3-lr0.0001" / "curve.jsonl"
    # 1) SIGUSR1 -> checkpoint, exit 143
    p = subprocess.Popen(base + ["--steps", "100000"], cwd=REPO, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    _wait_curve(curve, 300, p)
    p.send_signal(signal.SIGUSR1)
    log1, _ = p.communicate(timeout=600)
    assert p.returncode == 143, log1[-3000:]
    s1 = TR.latest_checkpoint(str(ck))["step"]
    assert s1 >= 300 and "preemption" in TR.latest_checkpoint(str(ck))["reason"]
    # 2) resume; the preemption flag file -> checkpoint, exit 143
    p = subprocess.Popen(base + ["--steps", "100000"], cwd=REPO, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    _wait_curve(curve, s1 + 200, p)
    flag.write_text(str(int(time.time())))
    log2, _ = p.communicate(timeout=600)
    assert p.returncode == 143, log2[-3000:]
    assert f"resumed from ckpt-{s1:09d}" in log2
    s2 = TR.latest_checkpoint(str(ck))["step"]
    assert s2 > s1
    flag.unlink()
    # 3) resume to the end; the final evaluation also acts with every level head
    p = subprocess.run(base + ["--steps", str(s2 + 50), "--eval-all-heads"], cwd=REPO, env=env, capture_output=True,
                       text=True, timeout=900)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    ev = read_jsonl(out / "s3-lr0.0001" / "eval.jsonl")
    assert ev[-1]["step"] == s2 + 50 and sorted(ev[-1]["heads"]) == ["L1", "L2"]
    assert all(len(h["mean"]) == 26 for h in ev[-1]["heads"].values())
    steps = [c["step"] for c in read_jsonl(curve)]
    assert steps == sorted(steps) and len(set(steps)) == len(steps) and steps[-1] == s2 + 50
    summ = json.load(open(out / "s3-lr0.0001" / "summary.json"))
    assert summ["status"] == "done" and summ["step"] == s2 + 50
    assert sorted(f for f in os.listdir(ck) if f.startswith("ckpt-")) == [f"ckpt-{s2 + 50:09d}"]


def test_eval_all_heads_only_at_final_point(tmp_path):
    """--eval-all-heads acts with every level head at the FINAL evaluation point only (project.md §6.6: "evaluate the
    final networks once per head"); intermediate points evaluate the acting head only."""
    cfg = make_cfg(steps=600, learning_starts=200, eval_every=300, eval_all_heads=True, eval_max_steps=30)
    r = trainer(cfg, [0], tmp_path).run()
    assert r["status"] == "done"
    ev = read_jsonl(tmp_path / "out" / "s0-lr0.0001" / "eval.jsonl")
    assert [e["step"] for e in ev] == [300, 600]
    assert "heads" not in ev[0]
    assert sorted(ev[1]["heads"]) == ["L1", "L2"] and all(len(h["mean"]) == 26 for h in ev[1]["heads"].values())


def test_fresh_start_drops_the_lines_of_an_aborted_attempt(tmp_path):
    """A requeue that was preempted before its first checkpoint starts again at step 0. The lines of the aborted
    attempt must not stay in the run's files (DECISIONS 2026-11-20 04:33: they used to be appended to)."""
    cfg = make_cfg(steps=600, learning_starts=200, log_every=100, eval_every=300, eval_max_steps=30,
                   replay_capacity=3000)      # small buffer: the default 18.3 GB one runs out of GPU memory in-suite
    run_dir = tmp_path / "out" / "s0-lr0.0001"
    run_dir.mkdir(parents=True)
    (run_dir / "curve.jsonl").write_text(json.dumps({"step": 300, "stale": True}) + "\n")
    (run_dir / "episodes.jsonl").write_text(json.dumps([250, 0, 1.0, 10, "stale"]) + "\n")
    (run_dir / "eval.jsonl").write_text(json.dumps({"step": 300, "stale": True}) + "\n")
    r = trainer(cfg, [0], tmp_path).run()
    assert r["status"] == "done"
    curve = read_jsonl(run_dir / "curve.jsonl")
    steps = [c["step"] for c in curve]
    assert curve and not any(c.get("stale") for c in curve)
    assert steps == sorted(steps) and len(set(steps)) == len(steps) and steps[-1] == 600
    eps = read_jsonl(run_dir / "episodes.jsonl")
    assert eps and all(e[-1] != "stale" for e in eps)
    ev = read_jsonl(run_dir / "eval.jsonl")
    assert [e["step"] for e in ev] == [300, 600] and not any(e.get("stale") for e in ev)


# ============================================================================================ real anchors (opt-in)
@pytest.mark.skipif(os.environ.get("PMT_REAL_ANCHOR") != "1", reason="set PMT_REAL_ANCHOR=1 to time real anchors")
@pytest.mark.parametrize("anchor,fused", [("c51", True), ("c51", False), ("pdc_hl_c51", True)])
def test_real_anchor_throughput(tmp_path, anchor, fused):
    steps = int(os.environ.get("PMT_REAL_STEPS", 400))
    cfg = C.Config(anchor=anchor, steps=steps, learning_starts=100, log_every=50, diag_every=200, gradnorm_every=200,
                   eval_every=10 ** 7, eval_games=1, eval_max_steps=10, probe_windows=4, fused=fused)
    tr = TR.Trainer(cfg, [0], out=str(tmp_path / "out"), wandb_mode="disabled", max_gpu_used_gb=None)
    r = tr.run()
    curve = read_jsonl(tmp_path / "out" / "s0-lr0.0001" / "curve.jsonl")
    late = [c for c in curve if c["t0"] >= 200 and "diag" not in c and "gn" not in c]
    assert any("gn" in c for c in curve) and any("diag" in c for c in curve)
    marks = [(c["step"], c["sps"], ("gn" if "gn" in c else "") + ("+diag" if "diag" in c else "")) for c in curve
             if c["t0"] >= 200]
    print(f"\n[real] {anchor} fused={fused}: bins (end step, sps, extra work) {marks}")
    print(f"[real] {anchor} fused={fused}: learning-phase sps without diagnostics {[c['sps'] for c in late]}; "
          f"env {late[-1]['time']['env']} s/step, wait {late[-1]['time']['wait']} s/step; GPU {LU.gpu_mem_gb()}; "
          f"loss {late[-1]['m'].get('loss')}")
    assert r["status"] == "done"
    del tr, r
    gc.collect()


def test_sticky_and_noop_flags_reach_the_real_env_pools():
    """Owner H7: --sticky / --noop-max set the generated Config, and the training and evaluation pools built from it
    (envs.make_pool, used by TrainEnvs and run_eval) carry those values. Defaults stay 0.25 and 1."""
    from pdc_mta import envs as E

    def pool_cfg(cfg):
        env = E.make_pool("Pong", 0, 1, 1000, cfg)
        spec = getattr(env, "spec", None)
        c = getattr(spec, "config", None)
        if c is None:
            c = getattr(env, "config", None)
        get = (lambda k: c[k]) if isinstance(c, dict) else (lambda k: getattr(c, k))
        out = (float(get("repeat_action_probability")), int(get("noop_max")))
        env.close()
        return out

    cfg, _, _ = TR.config_from_args(TR.parse_args(["--anchor", "c51", "--seed", "1", "--lr", "1e-4"]))
    assert (cfg.sticky, cfg.noop_max) == (0.25, 1)
    assert pool_cfg(cfg) == (0.25, 1)
    cfg, _, _ = TR.config_from_args(TR.parse_args(["--anchor", "c51", "--seed", "1", "--lr", "1e-4",
                                                   "--sticky", "0", "--noop-max", "30"]))
    assert (cfg.sticky, cfg.noop_max) == (0.0, 30)
    assert pool_cfg(cfg) == (0.0, 30)
