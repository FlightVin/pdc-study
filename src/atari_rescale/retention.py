"""Storage retention for lightweight evaluation models of the 50M extension (decision D-X3).

Measured 2026-11-28: /data/user_data/vineethb has 177 GB free of 500 GB. Keeping every 250K model (online + target)
for 72 runs to 50M would need about 550 GB. Evaluations and probe diagnostics are computed from every 250K model as
before; only the model FILES are thinned, and only after everything that reads them is written:
- 10M and 50M models: kept in full (online + target).
- other multiples of 1M: rewritten online-only (enough to re-run an evaluation; the probe needed the target).
- all other 250K models: deleted.
A model is processed only when its probe file exists and, if it is an evaluation point, every evaluation file of that
point has its .DONE marker (including PDC auxiliary-head readouts at 50M, which are kept anyway). Training
checkpoints, metrics, evaluations and probes are never touched. Run directories of the completed 10M study are never
passed here: continuations write models only into their own extension directory.
"""
import json
import os

import flax.serialization as fs

from .checkpoint import atomic_write_bytes, atomic_write_json

KEEP_FULL = (10_000_000, 50_000_000)


def decide(step: int) -> str:
    if step in KEEP_FULL:
        return "keep"
    if step % 1_000_000 == 0:
        return "online_only"
    return "delete"


def apply(path: str, step: int, log=None) -> str:
    """Apply the retention decision to one model file (idempotent). Returns the action taken."""
    from .recovery import MILESTONE_MARK
    if MILESTONE_MARK in os.path.realpath(path):
        raise RuntimeError(f"refusing retention inside the 10M milestone tree: {path}")   # audit B14
    action = decide(step)
    meta_path = path + ".json"
    if action == "keep" or not os.path.exists(path):
        return "none"
    with open(meta_path) as fh:
        meta = json.load(fh)
    if meta.get("retention") == action:
        return "none"
    if action == "online_only":
        with open(path, "rb") as fh:
            d = fs.msgpack_restore(fh.read())
        if "target" in d:
            atomic_write_bytes(path, fs.msgpack_serialize({"online": d["online"]}))
        meta["retention"] = "online_only"
        atomic_write_json(meta_path, meta)
    else:
        os.remove(path)
        meta["retention"] = "deleted"
        atomic_write_json(meta_path, meta)      # metadata (counters, scale, hash) stays as the record
    if log is not None:
        log({"event": "model_retention", "env_steps": step, "action": action})
    return action
