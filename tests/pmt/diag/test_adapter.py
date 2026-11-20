"""adapter.load_run on checkpoints of real tiny `python -m pdc_mta.train` runs (brief pmt-adapter).

Each case trains a real anchor for a few hundred joint steps in a fresh process (`pdc_mta.train.main` with the test
flags of test_train_smoke.py), writes a checkpoint, and records in that training process the head means of the final
ONLINE and TARGET params on a fixed observation batch, a checksum of every online parameter leaf, and
`Trainer.gbar_eff()`. This process then loads the checkpoint with `load_run` and checks:
- the head means of the loaded params (read by the HeadReader) equal the training process's online head means, and
  differ from its target head means (the test can tell online from target);
- every loaded parameter leaf has the training process's checksum (same tree paths);
- G_bar per game equals max(gbar_eff, gbar_floor) of the training process and of the manifest's host state;
- the reader's heads, levels, acting and base heads follow the saved anchor, m, M and L.
The small cases change the network (critic depth 2, narrow encoder) through a config hook in the training process, so
`load_run` must honour the saved config; the c51 case is the unmodified CLI with the full-size network.
"""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# The training process: pdc_mta.train.main with two test hooks. ADAPTER_TEST_CFG (JSON) overrides Config fields that
# the CLI cannot set; after Trainer.run returns, the final state is recorded to ADAPTER_TEST_REC.
HELPER = r"""
import dataclasses, json, os, sys
import numpy as np
import jax
import jax.numpy as jnp
from pdc_mta import train as TR

ov = json.loads(os.environ.get("ADAPTER_TEST_CFG") or "{}")
if ov:
    _cfa = TR.config_from_args
    def cfa(a):
        cfg, seeds, lrs = _cfa(a)
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in ov.items()}
        return dataclasses.replace(cfg, **kw), seeds, lrs
    TR.config_from_args = cfa

_run = TR.Trainer.run
def run(self, *args, **kw):
    res = _run(self, *args, **kw)
    with np.load(os.environ["ADAPTER_TEST_OBS"]) as z:
        obs, task = jnp.asarray(z["obs"]), jnp.asarray(z["task"])
    hm = jax.jit(self.anchor.head_means)
    rec = {"gbar_eff": np.asarray(self.gbar_eff(), np.float64), "depth": np.int64(self.cfg.depth)}
    with jax.default_matmul_precision("highest"):
        for k in range(self.K):
            for which in ("params", "target"):
                p = TR.tree_index(res[which], k)
                for h, v in hm(p, obs, task).items():
                    rec[f"{which}/{k}/{h}"] = np.asarray(v, np.float64)
            for path, x in jax.tree_util.tree_flatten_with_path(TR.tree_index(res["params"], k))[0]:
                x = np.asarray(x, np.float64)
                rec[f"sum/{k}/{jax.tree_util.keystr(path)}"] = np.array([x.sum(), (x * x).sum()])
    np.savez(os.environ["ADAPTER_TEST_REC"], **rec)
    return res
TR.Trainer.run = run
sys.exit(TR.main(sys.argv[1:]))
"""

SMALL_NET = {"depth": 2, "channels": [16, 32, 32], "width": 64}
CASES = {
    # name: (anchor name, anchor id, CLI args, config overrides, seeds)
    "c51-full": ("c51", 2, ["--m", "51"], None, "0"),
    "pdc_mse_qr-depth2-K2": ("pdc_mse_qr", 6, ["--L", "3", "--M", "16", "--lr", "1e-4,3e-4"], SMALL_NET, "0,1"),
    "pdc_hl_c51-depth2": ("pdc_hl_c51", 5, ["--L", "2", "--m", "21"], SMALL_NET, "3"),
}
ATOL = 2e-4          # float32 forward on the GPU (training process) vs the CPU (here), both at full precision


def _has_gpu():
    import jax

    return any(d.platform == "gpu" for d in jax.devices())


def _obs_batch():
    rng = np.random.default_rng(0)
    obs = rng.integers(0, 256, (6, 84, 84, 4), dtype=np.uint8)
    obs[3:] //= 8                                     # some dark frames as well
    return obs, np.array([0, 5, 11, 20, 20, 25], np.int32)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train each case once (lazily); returns case -> (ckpt dir, record dict, obs, task)."""
    cache = {}

    def get(case):
        if case in cache:
            return cache[case]
        if not _has_gpu():
            pytest.skip("pdc_mta.train needs a GPU")
        name, _, extra, ov, seeds = CASES[case]
        root = tmp_path_factory.mktemp(case)
        obs, task = _obs_batch()
        np.savez(root / "obs.npz", obs=obs, task=task)
        env = dict(os.environ, ADAPTER_TEST_OBS=str(root / "obs.npz"), ADAPTER_TEST_REC=str(root / "rec.npz"),
                   ADAPTER_TEST_CFG=json.dumps(ov or {}))
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(REPO, "src"), REPO, env.get("PYTHONPATH", "")])
        args = ["--anchor", name, "--seed", seeds, "--steps", "100000", "--stop-after", "200",
                "--learning-starts", "100", "--replay-capacity", "1000", "--ckpt", str(root / "ck"),
                "--out", str(root / "out"), "--wandb", "disabled", "--max-gpu-used-gb", "0", "--diag-every", "0",
                "--gradnorm-every", "0", "--log-every", "100", "--eval-every", "10000000"] + extra
        p = subprocess.run([sys.executable, "-c", HELPER] + args, cwd=REPO, env=env, capture_output=True, text=True,
                           timeout=1800)
        assert p.returncode == 0, (p.stdout + p.stderr)[-4000:]
        with np.load(root / "rec.npz") as z:
            rec = {k: z[k] for k in z.files}
        cache[case] = (str(root / "ck"), rec, obs, task)
        return cache[case]

    return get


def _cpu_head_means(apply, params, reader, obs, task):
    import jax

    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu), jax.default_matmul_precision("highest"):
        out = apply(jax.device_put(params, cpu), jax.device_put(obs, cpu), jax.device_put(task, cpu))
    out = {k: np.asarray(v, np.float64) for k, v in out.items()}
    return {h: reader.head_mean(h, out, np) for h in reader.names}


@pytest.mark.parametrize("case", list(CASES))
def test_load_run_equals_training_process(trained, case):
    import jax

    from pdc_mta import train as TR
    from pdc_mta.diag.adapter import load_run

    ck, rec, obs, task = trained(case)
    name, anchor_id, extra, ov, seeds = CASES[case]
    man = TR.latest_checkpoint(ck)
    host = man["host"]
    assert man["reason"] == "stopped" and man["step"] == 200
    assert host["cfg"]["depth"] == int(rec["depth"]) == (ov or {}).get("depth", 1)
    K = len(seeds.split(","))
    for k in range(K):
        apply, params, reader, gbar = load_run(ck, anchor_id, run=k)
        # reader: heads and levels follow the saved anchor and L
        cfg = host["cfg"]
        if name.startswith("pdc"):
            assert reader.names == ("base",) + tuple(f"L{i}" for i in range(1, cfg["L"] + 1))
            assert reader.acting == reader.base == "base" and reader.n_levels == cfg["L"]
        else:
            assert reader.names == ("main",) and reader.acting == reader.base == "main" and reader.n_levels == 0
        size = {"c51": cfg["m"], "pdc_hl_c51": cfg["m"], "pdc_mse_qr": cfg["M"]}[name]
        assert reader.by_name[reader.names[-1]].size == size
        # parameters: same tree paths and the same values as the training process's final online params
        flat = jax.tree_util.tree_flatten_with_path(params)[0]
        sums = {key[len(f"sum/{k}/"):]: v for key, v in rec.items() if key.startswith(f"sum/{k}/")}
        assert sorted(jax.tree_util.keystr(p) for p, _ in flat) == sorted(sums)
        for p, x in flat:
            x = np.asarray(x, np.float64)
            np.testing.assert_allclose([x.sum(), (x * x).sum()], sums[jax.tree_util.keystr(p)], rtol=1e-12,
                                       atol=1e-12)
        # head means: loaded == training-process online; online != target
        means = _cpu_head_means(apply, params, reader, obs, task)
        err = max(float(np.max(np.abs(means[h] - rec[f"params/{k}/{h}"]))) for h in reader.names)
        sep = min(float(np.max(np.abs(rec[f"target/{k}/{h}"] - rec[f"params/{k}/{h}"]))) for h in reader.names)
        print(f"\n[adapter] {case} run {k}: max |loaded - online| head mean {err:.2e}; "
              f"min over heads of max |target - online| {sep:.2e}")
        assert err < ATOL, err
        assert sep > 10 * ATOL, sep
        # G_bar: the training process's gbar_eff with the replay floor, and the manifest's host state
        want = np.maximum(rec["gbar_eff"][k], cfg["gbar_floor"])
        np.testing.assert_allclose([gbar[g] for g in cfg["games"]], want, rtol=1e-12, atol=0)
        seen = np.asarray(host["gbar_seen"][k], bool)
        alt = np.where(seen, host["gbar_max"][k], np.maximum(cfg["gbar_init"], host["rmax_seen"][k]))
        np.testing.assert_allclose(want, np.maximum(alt, cfg["gbar_floor"]), rtol=1e-12, atol=0)
        print(f"[adapter] {case} run {k}: G_bar games with a completed segment {int(seen.sum())}/26; "
              f"range {min(gbar.values()):.3f}..{max(gbar.values()):.3f}")


def test_load_run_refuses_mismatches(trained, tmp_path):
    from pdc_mta.diag.adapter import load_run

    ck, _, _, _ = trained("pdc_hl_c51-depth2")
    with pytest.raises(ValueError, match="anchor"):
        load_run(ck, 6)
    with pytest.raises(ValueError, match="run 1"):
        load_run(ck, 5, run=1)
    with pytest.raises(FileNotFoundError):
        load_run(str(tmp_path / "nothing"), 5)
    # a manifest whose config says depth 1 does not describe the depth-2 network: refused, not silently misloaded
    bad = tmp_path / "bad"
    shutil.copytree(ck, bad)
    name = open(bad / "LATEST").read().strip()
    mp = bad / name / "manifest.json"
    man = json.load(open(mp))
    man["host"]["cfg"]["depth"] = 1
    man["host"]["state_cfg"]["depth"] = 1
    json.dump(man, open(mp, "w"))
    with pytest.raises(ValueError, match="does not match"):
        load_run(str(bad), 5)


def test_final_gbar_semantics():
    """G_bar = max(gbar_eff, floor 1): the segment max when seen, else max(1, largest |r|); old checkpoints without
    rmax_seen use gbar_init before the first completed segment."""
    from pdc_mta import config as C
    from pdc_mta.diag.adapter import final_gbar

    cfg = C.Config()
    G = cfg.n_games
    gmax = np.zeros((2, G))
    seen = np.zeros((2, G), bool)
    rmax = np.zeros((2, G))
    gmax[0, :3], seen[0, :3] = [5.0, 0.25, 0.0], True       # seen: 5; below the floor -> 1; zero -> 1
    rmax[0, 3:6] = [3.0, 0.5, 0.0]                           # not seen: max(1, |r|max) = 3, 1, 1
    gmax[0, 3] = 99.0                                        # ignored while not seen
    gmax[1, 0], seen[1, 0], rmax[1, 1] = 7.0, True, 2.0
    host = dict(gbar_max=gmax.tolist(), gbar_seen=seen.tolist(), rmax_seen=rmax.tolist())
    g0 = final_gbar(host, cfg, 0)
    assert [g0[x] for x in cfg.games[:6]] == [5.0, 1.0, 1.0, 3.0, 1.0, 1.0]
    assert all(g0[x] == 1.0 for x in cfg.games[6:])
    g1 = final_gbar(host, cfg, 1)
    assert [g1[x] for x in cfg.games[:3]] == [7.0, 2.0, 1.0]
    old = dict(gbar_max=gmax.tolist(), gbar_seen=seen.tolist())  # commit 9719612 format: no rmax_seen
    g_old = final_gbar(old, cfg, 0)
    assert [g_old[x] for x in cfg.games[:6]] == [5.0, 1.0, 1.0, 1.0, 1.0, 1.0]
