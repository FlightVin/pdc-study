"""Extension plumbing: retention rule (D-X3), probe builder (D-X11), architecture-mismatch rejection, recipe layout,
run_pack matrix guard. Labeled validation tests (not production results)."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("ale_py")

from atari_rescale import retention  # noqa: E402
from atari_rescale.config import Config  # noqa: E402
from atari_rescale.evaluate import Worker  # noqa: E402
from atari_rescale.train import Run  # noqa: E402

OV = dict(replay_capacity=6_000, min_replay_history=800, target_update_period=400, epsilon_decay_period=1_000,
          ckpt_every_env_steps=10 ** 9, probe_every_env_steps=1_000, diag_every_updates=50,
          diag_heavy_every_updates=200)
REPO = os.path.join(os.path.dirname(__file__), "..", "..")


def test_retention_decisions():
    assert retention.decide(10_000_000) == retention.decide(50_000_000) == "keep"
    assert retention.decide(0) == retention.decide(11_000_000) == retention.decide(45_000_000) == "online_only"
    assert retention.decide(250_000) == retention.decide(45_250_000) == retention.decide(9_750_000) == "delete"


def test_retention_applied_only_after_probe_and_evals(tmp_path):
    import flax.serialization as fs
    cfg = Config(game="Pong", method="hlgauss", seed=1)
    w = Worker(cfg, str(tmp_path), str(tmp_path / "probes"))
    params = w.learner.init(jax.random.PRNGKey(0))
    md = tmp_path / cfg.run_id / "models"
    md.mkdir(parents=True, exist_ok=True)
    blob = fs.msgpack_serialize({"online": jax.device_get(params["online"]), "target": jax.device_get(params["target"])})
    for step in (1_250_000, 1_000_000, 10_000_000):
        (md / f"model-{step:010d}.msgpack").write_bytes(blob)
        (md / f"model-{step:010d}.msgpack.json").write_text(json.dumps({"env_steps": step}))
    w.apply_retention()                                   # nothing written yet -> nothing thinned
    assert all((md / f"model-{s:010d}.msgpack").exists() for s in (1_250_000, 1_000_000, 10_000_000))
    for step in (1_250_000, 1_000_000, 10_000_000):
        (tmp_path / cfg.run_id / "probe" / f"probe-{step:010d}.json").write_text("{}")
    w.apply_retention()                                   # 1M and 10M are eval points without DONE yet
    assert not (md / "model-0001250000.msgpack").exists()
    assert json.loads((md / "model-0001250000.msgpack.json").read_text())["retention"] == "deleted"
    assert (md / "model-0001000000.msgpack").exists() and "retention" not in json.loads(
        (md / "model-0001000000.msgpack.json").read_text())
    for step in (1_000_000, 10_000_000):
        for m in cfg.eval_sticky_modes:
            open(w._eval_file(step, m) + ".DONE", "w").write("{}")
    w.apply_retention()
    d = fs.msgpack_restore((md / "model-0001000000.msgpack").read_bytes())
    assert set(d) == {"online"}
    np.testing.assert_array_equal(d["online"]["fc"]["kernel"], np.asarray(params["online"]["fc"]["kernel"]))
    assert set(fs.msgpack_restore((md / "model-0010000000.msgpack").read_bytes())) == {"online", "target"}
    w.apply_retention()                                   # idempotent
    log = [json.loads(l) for l in open(tmp_path / cfg.run_id / "eval" / "retention.jsonl")]
    assert [(r["env_steps"], r["action"]) for r in log] == [(1_250_000, "delete"), (1_000_000, "online_only")]


@pytest.mark.parametrize("method,arch,builds", [("c51", "plain", True), ("c51", "layernorm", False),
                                                ("hlgauss", "plain", False)])
def test_only_plain_c51_seed1_builds_probe(tmp_path, method, arch, builds):
    cfg = Config(game="Pong", method=method, seed=1, arch=arch, **OV)
    Run(cfg, str(tmp_path)).run(max_env_steps=1_100)
    assert os.path.exists(tmp_path / "probes" / "Pong.npz") == builds


def test_layernorm_run_rejects_plain_checkpoint(tmp_path):
    plain = Config(game="Pong", method="c51", seed=1, **OV)
    r = Run(plain, str(tmp_path))
    r.run(max_env_steps=900)
    r.write_checkpoint("test")
    ln = Config(game="Pong", method="c51", seed=1, arch="layernorm", **OV)
    # Different run ids keep the directories apart; force the same directory to test the guard itself.
    os.symlink(tmp_path / plain.run_id, tmp_path / ln.run_id)
    from atari_rescale.migration import MigrationError
    with pytest.raises(MigrationError):
        Run(ln, str(tmp_path)).restore()


def test_recipe_layout_and_run_pack_guard(tmp_path):
    out = subprocess.run([sys.executable, os.path.join(REPO, "scripts/ars/make_recipes_arx.py"), str(tmp_path)],
                         capture_output=True, text=True, check=True).stdout
    assert "32 recipes covering 96 runs" in out
    specs = []
    for f in sorted(os.listdir(tmp_path)):
        txt = open(tmp_path / f).read()
        specs += txt.split("--runs ")[1].split(" ")[0].split(",")
    assert len(specs) == 96 == len(set(specs)) and all(s.split(":")[3] in ("1", "2") for s in specs)
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts/ars/run_pack.py"), "--run-root", str(tmp_path),
                        "--label", "x", "--runs", "Pong:c51:plain:3"], capture_output=True, text=True)
    assert r.returncode != 0 and "not in the production matrix" in r.stderr


def test_quarantine_outputs_beyond_restore_point(tmp_path):
    """I-X2 / D-X15: after a kill without a signal checkpoint, outputs after the restore point are moved aside
    (not deleted) before the restart; earlier outputs and the checkpointed metric logs stay."""
    from atari_rescale.recovery import quarantine, restore_point
    ov = dict(OV, ckpt_every_env_steps=1_000, probe_every_env_steps=500)
    cfg = Config(game="Pong", method="hlgauss", seed=2, **ov)
    Run(cfg, str(tmp_path)).run(max_env_steps=2_700)          # gens at 1000, 2000; killed (no checkpoint) at 2700
    rd = tmp_path / cfg.run_id
    assert restore_point(str(rd)) == 2_000
    assert (rd / "models" / "model-0000002500.msgpack").exists()
    for s in (1_500, 2_500):
        (rd / "eval").mkdir(exist_ok=True)
        (rd / "probe").mkdir(exist_ok=True)
        (rd / "eval" / f"eval-{s:010d}-sticky0.25.jsonl.DONE").write_text("{}")
        (rd / "probe" / f"probe-{s:010d}.json").write_text("{}")
    m = quarantine(str(rd))
    assert sorted(m["files"]) == sorted(["models/model-0000002500.msgpack", "models/model-0000002500.msgpack.json",
                                         "eval/eval-0000002500-sticky0.25.jsonl.DONE", "probe/probe-0000002500.json"])
    assert (rd / m["dest"] / "models" / "model-0000002500.msgpack").exists()       # moved, not deleted
    assert (rd / "eval" / "eval-0000001500-sticky0.25.jsonl.DONE").exists()
    assert quarantine(str(rd))["files"] == []                                        # idempotent
    rec = [json.loads(l) for l in open(rd / "recovery.jsonl")]
    assert len(rec) == 1 and rec[0]["restore_point"] == 2_000 and rec[0]["n_files"] == 4
    c = Run(cfg, str(tmp_path)).run(max_env_steps=2_700)
    assert c["restarts"] == 1 and (rd / "models" / "model-0000002500.msgpack").exists()
    eps = [json.loads(l) for l in open(rd / "metrics" / "episodes.jsonl")]
    assert [e["episode"] for e in eps] == list(range(1, len(eps) + 1))             # no duplicated records


def test_quarantine_without_checkpoint_restarts_clean(tmp_path):
    from atari_rescale.recovery import quarantine
    cfg = Config(game="Breakout", method="c51", seed=2, **OV)  # short random episodes (Pong's exceed 900 steps)
    Run(cfg, str(tmp_path)).run(max_env_steps=900)            # no checkpoint (ckpt_every is huge)
    rd = tmp_path / cfg.run_id
    n_before = sum(1 for _ in open(rd / "metrics" / "episodes.jsonl"))
    assert n_before >= 1
    m = quarantine(str(rd))
    assert m["restore_point"] is None and "metrics/episodes.jsonl" in m["files"]
    assert not (rd / "metrics" / "episodes.jsonl").exists()
    c = Run(cfg, str(tmp_path)).run(max_env_steps=900)
    assert c["restarts"] == 0
    eps = [json.loads(l) for l in open(rd / "metrics" / "episodes.jsonl")]
    assert [e["episode"] for e in eps] == list(range(1, len(eps) + 1)) and len(eps) == n_before


def test_quarantine_refuses_milestone_tree(tmp_path):
    from atari_rescale.recovery import quarantine
    d = tmp_path / "pdc-study" / "ars" / "runs" / "ars-c51-breakout-s1"
    d.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="milestone"):
        quarantine(str(d))
