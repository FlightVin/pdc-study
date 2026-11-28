"""Extension §6: explicit horizon migration and faithful continuation past an earlier horizon.

Labeled validation tests (not production results). The bitwise tests need deterministic GPU kernels.
"""
import dataclasses
import json
import os
import pickle

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("ale_py")

from atari_rescale import checkpoint as C  # noqa: E402
from atari_rescale import migration  # noqa: E402
from atari_rescale.config import Config, legacy_hash, production_configs, is_continuation  # noqa: E402
from atari_rescale.fastpath import FusedRun  # noqa: E402
from atari_rescale.train import Run  # noqa: E402

# config_hash stored in each completed run's gen-0010000000/state.pkl (read 2026-11-28 08:57 EST, standby 11309136).
MILESTONE_HASHES = {
    "ars-c51-asterix-s1": "ba13c8fe585ef7c2", "ars-c51-asterix-s2": "7adc97f0b5844146",
    "ars-c51-breakout-s1": "8aa3523ea2bcd34a", "ars-c51-breakout-s2": "f940283817458108",
    "ars-c51-qbert-s1": "6c22ebc46be2b9a5", "ars-c51-qbert-s2": "d5e9a66cf4091c3e",
    "ars-c51-seaquest-s1": "611f094e9121dcc7", "ars-c51-seaquest-s2": "7589588869968753",
    "ars-hlgauss-asterix-s1": "4f170c910041144c", "ars-hlgauss-asterix-s2": "af26986ca12f3c67",
    "ars-hlgauss-breakout-s1": "4a9828805c09e1d9", "ars-hlgauss-breakout-s2": "eb29507630680bb3",
    "ars-hlgauss-qbert-s1": "949005b703bb87ce", "ars-hlgauss-qbert-s2": "1be32dc3792b4894",
    "ars-hlgauss-seaquest-s1": "0d3801e273779de0", "ars-hlgauss-seaquest-s2": "e307881d654e7c02",
}

OV = dict(replay_capacity=6_000, min_replay_history=800, target_update_period=400, epsilon_decay_period=1_000,
          ckpt_every_env_steps=10 ** 9, probe_every_env_steps=1_000, diag_every_updates=50,
          diag_heavy_every_updates=200)
DET = pytest.mark.skipif("--xla_gpu_deterministic_ops=true" not in os.environ.get("XLA_FLAGS", ""),
                         reason="bitwise comparison needs deterministic GPU kernels (XLA_FLAGS)")


def test_legacy_hash_reproduces_milestone():
    """Every shared setting of the 16 continuations equals the completed study's resolved configuration."""
    conts = [c for c in production_configs() if is_continuation(c)]
    assert sorted(c.run_id for c in conts) == sorted(MILESTONE_HASHES)
    for c in conts:
        assert legacy_hash(c.legacy_10m_dict()) == MILESTONE_HASHES[c.run_id], c.run_id
        assert c.config_hash() != MILESTONE_HASHES[c.run_id]
        old, new = c.legacy_10m_dict(), c.to_dict()
        diff = {k for k in set(old) | set(new) if old.get(k) != new.get(k)}
        assert diff == {"total_env_steps", "eval_points", "final_eval_points"}, diff


def flat(tree):
    return np.concatenate([np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(tree)])


def records(path, drop=("time", "seconds", "chunk_seconds")):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        r = json.loads(line)
        out.append({k: v for k, v in r.items() if k not in drop})
    return out


def legacy_schema(run_dir):
    """Rewrite the newest generation as the completed study wrote it (no pending_after_horizon / horizon keys)."""
    ck = C.CheckpointManager(run_dir)
    _, path, comp = ck.generations()[0]
    st = pickle.load(open(os.path.join(path, "state.pkl"), "rb"))
    pend = st.pop("pending_after_horizon")
    st.pop("horizon")
    C._fsync_write(os.path.join(path, "state.pkl"), pickle.dumps(st, protocol=5))
    comp["sha256"]["state.pkl"] = C._sha256(os.path.join(path, "state.pkl"))
    C._fsync_write(os.path.join(path, "COMPLETE"), json.dumps(comp).encode())
    return pend


@DET
@pytest.mark.parametrize("impl", ["ref", "fused"])
@pytest.mark.parametrize("cut", ["mid_episode", "episode_end"])
def test_horizon_continuation_matches_uninterrupted(tmp_path, monkeypatch, impl, cut):
    """A run completed at a short horizon, migrated to a longer one, equals one uninterrupted run (bitwise)."""
    R = FusedRun if impl == "fused" else Run
    long_cfg = Config(game="Breakout", method="hlgauss", seed=1, total_env_steps=2_600, **OV)
    a = R(long_cfg, str(tmp_path / "a"))
    ca = a.run()
    ends = [e["env_steps"] for e in records(str(tmp_path / "a" / long_cfg.run_id / "metrics" / "episodes.jsonl"))]
    if cut == "episode_end":
        h = [e for e in ends if 1_000 < e < 2_400][0]
    else:
        h = [e for e in range(1_300, 2_400) if e not in ends and e - 1 not in ends][0]
    short_cfg = dataclasses.replace(long_cfg, total_env_steps=h)
    b = R(short_cfg, str(tmp_path / "b"))
    b.run()
    rd = os.path.join(str(tmp_path / "b"), short_cfg.run_id)
    assert os.path.exists(os.path.join(rd, "TRAIN_DONE"))
    pend = legacy_schema(rd)
    assert pend == ("begin_episode" if cut == "episode_end" else "select")
    del b
    # Make the test configuration eligible for the (otherwise unchanged) migration code path.
    monkeypatch.setattr(migration, "LEGACY_HORIZON", h)
    monkeypatch.setattr(migration, "is_continuation", lambda c: True)
    monkeypatch.setattr(Config, "legacy_10m_dict", lambda self: short_cfg.to_dict())
    with pytest.raises(migration.MigrationError):           # refused without the seeding record
        R(long_cfg, str(tmp_path / "b")).restore()
    json.dump({"run_id": long_cfg.run_id, "source_config_hash": short_cfg.config_hash(),
               "new_config_hash": long_cfg.config_hash()}, open(os.path.join(rd, "CONTINUATION.json"), "w"))
    b2 = R(long_cfg, str(tmp_path / "b"))
    cb = b2.run()
    ev = records(os.path.join(rd, "metrics", "events.jsonl"))
    mig = [e for e in ev if e["event"] == "config_migration"]
    hc = [e for e in ev if e["event"] == "horizon_continuation"]
    assert len(mig) == 1 and mig[0]["pending_after_horizon"] == pend and mig[0]["from_env_steps"] == h
    assert len(hc) == 1 and hc[0]["work"] == pend
    for k in ("env_steps", "training_steps", "updates", "target_copies", "episodes", "sampled_transitions",
              "segments_ended", "first_update_training_step", "first_target_copy_training_step"):
        assert ca[k] == cb[k], k
    assert cb["restarts"] == 0 and cb["wall_train_s"] > 0
    for part in ("online", "target", "opt"):
        np.testing.assert_array_equal(flat(a.state[part]), flat(b2.state[part]))
    for k in ("action", "reward", "terminal", "episode_end", "padding"):
        np.testing.assert_array_equal(getattr(a.replay, k), getattr(b2.replay, k))
    if impl == "ref":
        np.testing.assert_array_equal(a.replay.frames, b2.replay.frames)
    else:
        np.testing.assert_array_equal(np.asarray(a.dframes), np.asarray(b2.dframes))
    assert a.norm.state_dict()["m"] == b2.norm.state_dict()["m"] and a.norm.pending == b2.norm.pending
    assert a.norm.events == b2.norm.events
    assert a.env.frames == b2.env.frames and a.act_rng.bit_generator.state == b2.act_rng.bit_generator.state
    assert a.replay_rng.bit_generator.state == b2.replay_rng.bit_generator.state
    ra, rb = str(tmp_path / "a" / long_cfg.run_id / "metrics"), os.path.join(rd, "metrics")
    for name in ("episodes.jsonl", "train_diag.jsonl", "reward_stats.jsonl"):
        assert records(os.path.join(ra, name)) == records(os.path.join(rb, name)), name


def test_migration_refuses_other_cases(tmp_path):
    cfg = Config(game="Breakout", method="c51", seed=1)
    state = {"config_hash": "0000000000000000", "counters": {"env_steps": 10_000_000}, "ep": {"step": 3}}
    meta = {"add_count": 10, "capacity": 100, "episode_end": np.zeros(100, bool), "terminal": np.zeros(100, bool)}
    with pytest.raises(migration.MigrationError, match="legacy 10M hash"):
        migration.check(cfg, str(tmp_path), state, meta)
    state["config_hash"] = MILESTONE_HASHES[cfg.run_id]
    with pytest.raises(migration.MigrationError, match="CONTINUATION.json"):
        migration.check(cfg, str(tmp_path), state, meta)
    with pytest.raises(migration.MigrationError, match="not a continuation"):
        migration.check(Config(game="Pong", method="c51", seed=1), str(tmp_path), state, meta)
    with pytest.raises(migration.MigrationError, match="not a continuation"):
        migration.check(Config(game="Breakout", method="c51", seed=3), str(tmp_path), state, meta)
    bad = dict(state, counters={"env_steps": 9_750_000})
    json.dump({"run_id": cfg.run_id, "source_config_hash": state["config_hash"], "new_config_hash": cfg.config_hash()},
              open(tmp_path / "CONTINUATION.json", "w"))
    with pytest.raises(migration.MigrationError, match="expected exactly"):
        migration.check(cfg, str(tmp_path), bad, meta)
    with pytest.raises(migration.MigrationError, match="extension schema"):
        migration.check(cfg, str(tmp_path), dict(state, horizon=10_000_000), meta)
    ok = migration.check(cfg, str(tmp_path), state, meta)
    assert ok["pending_after_horizon"] == "select" and ok["new_horizon"] == 50_000_000
    meta["episode_end"][9] = True
    assert migration.check(cfg, str(tmp_path), state, meta)["pending_after_horizon"] == "begin_episode"
