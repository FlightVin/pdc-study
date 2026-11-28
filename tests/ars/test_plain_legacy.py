"""Plain c51/hlgauss: the current learner equals the completed 10M study's learner (commit e072643) bitwise
(audit A, finding A1; amendment §9 check 10). Same initial parameters, same minibatches, same scale; compares the
updated online/target/optimizer state, every legacy metric (normal, diag and heavy steps), q-values and the target
copy. Needs deterministic GPU kernels for a bitwise comparison on GPU (CPU is deterministic)."""
import importlib
import os
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from atari_rescale.config import Config  # noqa: E402
from atari_rescale.learner import Learner  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
legacy = importlib.import_module("legacy_e072643.learner")

DET = pytest.mark.skipif(jax.default_backend() == "gpu" and "--xla_gpu_deterministic_ops=true" not in
                         os.environ.get("XLA_FLAGS", ""), reason="bitwise GPU comparison needs deterministic kernels")


def leaves(t):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(t)]


@DET
@pytest.mark.parametrize("method", ["c51", "hlgauss"])
@pytest.mark.parametrize("game,na", [("Breakout", 4), ("Seaquest", 18)])
def test_plain_learner_bitwise_equal_to_e072643(method, game, na):
    cfg = Config(game=game, method=method, seed=1)
    new, old = Learner(cfg, na), legacy.Learner(cfg, na)
    key = jax.random.PRNGKey(123)
    sn, so = new.init(key), old.init(key)
    for a, b in zip(leaves(sn), leaves(so)):
        np.testing.assert_array_equal(a, b)
    rng = np.random.default_rng(7)
    for step, (diag, heavy) in enumerate([(False, False), (True, False), (True, True), (False, False)]):
        s = rng.integers(0, 256, (32, 84, 84, 4), dtype=np.uint8)
        s2 = rng.integers(0, 256, (32, 84, 84, 4), dtype=np.uint8)
        a = rng.integers(0, na, 32).astype(np.int32)
        r = rng.choice([0.0, 1.0, 25.0, -3.0, 300.0], 32).astype(np.float32)
        t = rng.random(32) < 0.1
        alpha = np.float32(8.0 / 37.0)
        sn, mn = new.train_step(sn, (s, a, r, s2, t), alpha, diag=diag, heavy=heavy)
        so, mo = old.train_step(so, (s, a, r, s2, t), alpha, diag=diag, heavy=heavy)
        for x, y in zip(leaves(sn), leaves(so)):
            np.testing.assert_array_equal(x, y)
        assert set(mo) <= set(mn), set(mo) - set(mn)
        for k in mo:
            np.testing.assert_array_equal(np.asarray(mn[k]), np.asarray(mo[k]), err_msg=f"step {step} metric {k}")
        np.testing.assert_array_equal(np.asarray(new.q_values(sn["online"], s)),
                                      np.asarray(old.q_values(so["online"], s)))
        if step == 1:
            sn, so = new.sync_target(sn), old.sync_target(so)
    assert set(mn) == set(mo), set(mn) ^ set(mo)          # plain runs emit exactly the legacy metric keys
    assert not any(k.startswith(("ln/", "pdc/", "heavy/pdc/", "heavy/ln/")) for k in mn)
