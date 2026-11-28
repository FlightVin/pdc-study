"""Explicit configuration migration for continuing a completed 10M run to the 50M horizon (extension §6).

A checkpoint whose configuration hash differs from the current one is accepted ONLY when all of these hold:
1. The run is one of the 16 continuations (c51/hlgauss, original four games, seeds 1-2).
2. The checkpoint's stored hash equals the hash of `Config.legacy_10m_dict()`, i.e. the completed study's resolved
   configuration with every shared setting identical; only the horizon, evaluation schedule and extension metadata
   differ.
3. The checkpoint is at exactly the legacy horizon (10,000,000 env steps) and carries no `horizon` key (legacy schema).
4. The run directory holds CONTINUATION.json (written by scripts/ars/seed_continuation.py) that names this checkpoint's
   hash, generation and source path.
Anything else raises; there is no global switch that disables the compatibility check.

The completed study stopped at the horizon after storing the last transition and running its train-check. The
uninterrupted loop would next select an action (episode still running) or begin a new episode (episode ended exactly at
the horizon). Legacy checkpoints do not record which; it is derived from the replay row of the last transition.
"""
import json
import os

from .config import is_continuation, legacy_hash

LEGACY_HORIZON = 10_000_000


class MigrationError(RuntimeError):
    pass


def legacy_pending(state, meta):
    """Work skipped at the legacy horizon: "begin_episode" if the last stored transition ended its episode."""
    add_count, cap = int(meta["add_count"]), int(meta["capacity"])
    last = (add_count - 1) % cap
    ended = bool(meta["episode_end"][last]) or bool(meta["terminal"][last])
    if ended:
        return "begin_episode"
    if int(state["ep"]["step"]) <= 0:
        raise MigrationError("episode still running at the horizon but ep.step == 0")
    return "select"


def check(cfg, run_dir, state, meta, gen_path=None):
    old = state["config_hash"]
    new = cfg.config_hash()
    if not is_continuation(cfg):
        raise MigrationError(f"config changed since checkpoint ({old} -> {new}) and {cfg.run_id} is not a continuation")
    expect = legacy_hash(cfg.legacy_10m_dict())
    if old != expect:
        raise MigrationError(f"checkpoint hash {old} != legacy 10M hash {expect}: a shared setting differs")
    if "horizon" in state:
        raise MigrationError("checkpoint already uses the extension schema; refusing a second migration")
    env_steps = int(state["counters"]["env_steps"])
    if env_steps != LEGACY_HORIZON:
        raise MigrationError(f"legacy checkpoint at {env_steps} env steps, expected exactly {LEGACY_HORIZON}")
    path = os.path.join(run_dir, "CONTINUATION.json")
    if not os.path.exists(path):
        raise MigrationError(f"missing {path}: continuation not seeded by seed_continuation.py")
    with open(path) as fh:
        cont = json.load(fh)
    if cont.get("source_config_hash") != old or cont.get("run_id") != cfg.run_id:
        raise MigrationError(f"CONTINUATION.json does not match checkpoint ({cont.get('source_config_hash')}, "
                             f"{cont.get('run_id')})")
    if cont.get("new_config_hash") != new:
        raise MigrationError(f"CONTINUATION.json new hash {cont.get('new_config_hash')} != current {new}")
    if gen_path is not None and "source_complete_sha256" in cont:     # the exact milestone generation (audit B11)
        import hashlib
        with open(os.path.join(gen_path, "COMPLETE"), "rb") as fh:
            got = hashlib.sha256(fh.read()).hexdigest()
        if got != cont["source_complete_sha256"] or os.path.basename(gen_path) != cont.get("source_generation"):
            raise MigrationError(f"restored generation {gen_path} is not the recorded 10M milestone generation")
    return {"old_config_hash": old, "new_config_hash": new, "old_horizon": LEGACY_HORIZON,
            "new_horizon": cfg.total_env_steps, "from_env_steps": env_steps,
            "pending_after_horizon": legacy_pending(state, meta),
            "source_run_dir": cont.get("source_run_dir"), "source_generation": cont.get("source_generation"),
            "source_complete_sha256": cont.get("source_complete_sha256"),
            "source_git_commit": state.get("git_commit")}
