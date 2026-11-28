"""Diagnostic: separate data-path differences from GPU nondeterminism in the resume test (not a production script)."""
import sys, tempfile, os
import numpy as np, jax
from atari_rescale.config import Config
from atari_rescale.train import Run
OV = dict(replay_capacity=6_000, min_replay_history=800, target_update_period=400, epsilon_decay_period=1_000,
          ckpt_every_env_steps=10 ** 9, probe_every_env_steps=1_000, diag_every_updates=50, diag_heavy_every_updates=200)
flat = lambda t: np.concatenate([np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(t)])
cfg = Config(game="Qbert", method="hlgauss", seed=2, **OV)
d = tempfile.mkdtemp()
a = Run(cfg, d + "/a"); a.run(2400)
a2 = Run(cfg, d + "/a2"); a2.run(2400)
print("A vs A2 params equal:", np.array_equal(flat(a.state["online"]), flat(a2.state["online"])),
      "maxdiff", np.abs(flat(a.state["online"]) - flat(a2.state["online"])).max())
print("A vs A2 replay equal:", np.array_equal(a.replay.frames, a2.replay.frames), np.array_equal(a.replay.action, a2.replay.action))
b = Run(cfg, d + "/b"); b.run(1300); b.write_checkpoint("t"); del b
b2 = Run(cfg, d + "/b"); b2.run(2400)
for k in ("frames", "action", "reward", "terminal", "padding"):
    x, y = getattr(a.replay, k), getattr(b2.replay, k)
    eq = np.array_equal(x, y)
    print("A vs B2", k, eq, "" if eq else np.argwhere((x != y).reshape(len(x), -1).any(1))[:5].ravel())
print("A vs B2 params maxdiff", np.abs(flat(a.state["online"]) - flat(b2.state["online"])).max())
