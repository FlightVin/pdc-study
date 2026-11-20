"""run_diag command line: --measure-rate on Pong with a random-init stand-in network; resumable runs."""
import json
import os
import subprocess
import sys

import pytest


def _run(args, timeout=900, cpu=False):
    env = dict(os.environ)
    if cpu:   # tiny stand-in: run on the CPU backend, independent of the shared GPU's free memory
        env["JAX_PLATFORMS"] = "cpu"
    r = subprocess.run([sys.executable, "-m", "pdc_mta.diag.run_diag"] + args, capture_output=True, text=True,
                       timeout=timeout, env=env)
    assert r.returncode == 0, r.stderr[-4000:]
    return r.stdout


def _has_gpu():
    import jax

    return any(d.platform == "gpu" for d in jax.devices())


@pytest.mark.parametrize("tiny", [True, False])
def test_measure_rate_on_pong_with_random_init_standin(tiny):
    if not tiny and not _has_gpu():
        pytest.skip("full-size stand-in only on a GPU")
    args = ["--standin", "--anchor", "5", "--measure-rate", "--games", "Pong", "--K", "8", "--horizon", "50",
            "--workers", "2", "--slots", "16"] + (["--tiny"] if tiny else [])
    out = _run(args, cpu=tiny)
    line = [ln for ln in out.splitlines() if ln.startswith("{")][-1]
    res = json.loads(line)
    print(line)
    assert res["game"] == "Pong" and res["states"] == 5
    # Pong has no lives and no game over within 50 steps: every rollout runs the full horizon
    assert res["rollout_agent_steps"] == 5 * 8 * 50
    assert res["agent_steps_per_s"] > 0 and res["forward_only_samples_per_s"] > 0
    assert res["emulator_only_agent_steps_per_s"] > 0


def test_run_is_resumable_and_writes_a_compact_table(tmp_path):
    out, raw = tmp_path / "out", tmp_path / "raw"
    args = ["--standin", "--tiny", "--anchor", "6", "--games", "Pong,Boxing", "--states", "3", "--K", "4",
            "--horizon", "20", "--episodes", "1", "--max-episode-steps", "300", "--workers", "2", "--slots", "8",
            "--out", str(out), "--raw", str(raw)]
    _run(args, cpu=True)
    rows = json.load(open(out / "table.json"))["rows"]
    assert len(rows) == 2 * (1 + 2 * 8)                 # base + 8 levels x (full, level) per game
    assert {r["game"] for r in rows} == {"Pong", "Boxing"}
    assert (out / "table.csv").exists()
    assert os.path.getsize(out / "table.json") < 1.5e6
    mtimes = {p: os.path.getmtime(raw / p) for p in ("Pong.npz", "Boxing.npz")}
    log = _run(args, cpu=True)
    assert log.count("done, skipped") == 2
    assert all(os.path.getmtime(raw / p) == t for p, t in mtimes.items())
