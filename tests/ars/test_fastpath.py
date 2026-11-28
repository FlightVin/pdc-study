"""Equivalence of the fused device path (C1 + C2) with the reference path (validation Pass 4)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("ale_py")

from atari_rescale.config import Config  # noqa: E402
from atari_rescale.fastpath import FusedRun  # noqa: E402
from atari_rescale.train import Run  # noqa: E402

OV = dict(replay_capacity=6_000, min_replay_history=800, target_update_period=400, epsilon_decay_period=1_000,
          ckpt_every_env_steps=10 ** 9, probe_every_env_steps=1_000, diag_every_updates=50,
          diag_heavy_every_updates=200)


def flat(tree):
    return np.concatenate([np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(tree)])


@pytest.mark.parametrize("method,game", [("c51", "Breakout"), ("hlgauss", "Seaquest")])
def test_fused_matches_reference(tmp_path, method, game):
    cfg = Config(game=game, method=method, seed=1, **OV)
    a = Run(cfg, str(tmp_path / "ref"))
    b = FusedRun(cfg, str(tmp_path / "fused"))
    ca, cb = a.run(max_env_steps=2_500), b.run(max_env_steps=2_500)
    for k in ("env_steps", "training_steps", "updates", "target_copies", "episodes", "sampled_transitions",
              "first_update_training_step", "first_target_copy_training_step"):
        assert ca[k] == cb[k], k
    n = a.replay.add_count
    assert n == b.replay.add_count
    for k in ("action", "reward", "terminal", "episode_end", "padding"):
        np.testing.assert_array_equal(getattr(a.replay, k)[:n], getattr(b.replay, k)[:n])
    b.flush_writes()
    np.testing.assert_array_equal(a.replay.frames[:n], np.asarray(b.dframes[:n]))
    pa, pb = flat(a.state["online"]), flat(b.state["online"])
    # Same arithmetic in a different XLA program: allow float32 reassociation differences only.
    np.testing.assert_allclose(pa, pb, rtol=0, atol=1e-5)
    np.testing.assert_allclose(flat(a.state["target"]), flat(b.state["target"]), rtol=0, atol=1e-5)
    assert a.norm.denominator() == b.norm.denominator()


def test_fused_resume(tmp_path):
    cfg = Config(game="Asterix", method="c51", seed=2, **OV)
    a = FusedRun(cfg, str(tmp_path / "a"))
    ca = a.run(max_env_steps=2_200)
    b = FusedRun(cfg, str(tmp_path / "b"))
    b.run(max_env_steps=1_100)
    b.write_checkpoint("test")
    del b
    b2 = FusedRun(cfg, str(tmp_path / "b"))
    cb = b2.run(max_env_steps=2_200)
    assert cb["restarts"] == 1
    for k in ("env_steps", "training_steps", "updates", "target_copies", "episodes"):
        assert ca[k] == cb[k], k
    a.flush_writes()
    b2.flush_writes()
    np.testing.assert_array_equal(np.asarray(a.dframes), np.asarray(b2.dframes))
    np.testing.assert_allclose(flat(a.state["online"]), flat(b2.state["online"]), rtol=0, atol=1e-5)
