"""Short labeled smoke tests with real ALE (validation Pass 2/3). Not production results.

Overrides shrink replay warm-up and capacity so schedule boundaries occur within a few thousand steps.
"""
import json
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("ale_py")

from atari_rescale.config import Config  # noqa: E402
from atari_rescale.train import Run  # noqa: E402

OV = dict(replay_capacity=6_000, min_replay_history=800, target_update_period=400, epsilon_decay_period=1_000,
          ckpt_every_env_steps=10 ** 9, probe_every_env_steps=1_000, diag_every_updates=50,
          diag_heavy_every_updates=200)


def flat(tree):
    return np.concatenate([np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(tree)])


@pytest.mark.parametrize("method", ["c51", "hlgauss"])
def test_schedule_counts(tmp_path, method):
    cfg = Config(game="Breakout", method=method, seed=1, **OV)
    run = Run(cfg, str(tmp_path))
    c = run.run(max_env_steps=3_000)
    assert c["env_steps"] == 3_000
    assert c["sampled_transitions"] == 32 * c["updates"]
    # one train-check per begin_episode and per non-final step: an episode of L env steps gives L checks, plus 1
    # for the begin_episode of the episode in progress (none if the cutoff fell on an episode end)
    assert c["training_steps"] - c["env_steps"] in (0, 1)
    f = c["first_update_training_step"]
    assert f % 4 == 0 and f <= 800 + 4
    assert c["first_target_copy_training_step"] % 400 == 0
    # updates = number of multiples of 4 in [f, training_steps)
    assert c["updates"] == len(range(f, c["training_steps"], 4))
    ev = [json.loads(l) for l in open(tmp_path / cfg.run_id / "metrics" / "events.jsonl")]
    assert all(e["event"] in ("scale_change", "checkpoint", "probe_built") for e in ev)
    assert os.path.exists(tmp_path / cfg.run_id / "models" / "model-0000000000.msgpack")


@pytest.mark.skipif("--xla_gpu_deterministic_ops=true" not in os.environ.get("XLA_FLAGS", ""),
                    reason="bitwise comparison needs deterministic GPU kernels (XLA_FLAGS)")
def test_interrupt_resume_matches_uninterrupted(tmp_path):
    cfg = Config(game="Qbert", method="hlgauss", seed=2, **OV)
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
    np.testing.assert_array_equal(flat(a.state["online"]), flat(b2.state["online"]))
    np.testing.assert_array_equal(a.replay.frames, b2.replay.frames)
    assert a.norm.denominator() == b2.norm.denominator() and a.norm.pending == b2.norm.pending
    assert a.env.frames == b2.env.frames
