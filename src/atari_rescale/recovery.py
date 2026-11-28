"""Quarantine of outputs from a discarded lineage before a run restarts (incident I-X2; decision D-X15).

A run that is killed without a signal checkpoint (Babel preemption: GraceTime=0, children SIGKILLed about 1 s after
SIGTERM; also scancel) restarts from its newest verified checkpoint at env step E. Outputs that the killed process
wrote for steps after E belong to a lineage that no longer exists:
- models/model-<step>.msgpack(.json) with step > E (the restarted run will save new models at those steps);
- eval/eval-<step>-*, eval/auxlevel<k>-<step>-* and probe/probe-<step>.json with step > E (the evaluation worker skips
  steps whose output exists, so stale outputs would be credited to the new lineage);
- TRAIN_DONE / EVAL_DONE written after E.
If no verified checkpoint exists, the run restarts from scratch; then every metric log, model, evaluation, probe and
liveness file is from the discarded lineage.
Nothing is deleted: files move to <run>/discarded/<UTC time>-from-<E>/ with a manifest, and a line is appended to
<run>/recovery.jsonl (never truncated by restore). Metric logs of a checkpointed run are not moved: restore truncates
them to the checkpoint's log offsets. Idempotent. Refuses to act inside the read-only 10M milestone tree.
"""
import glob
import json
import os
import re
import shutil
import time

from .checkpoint import CheckpointManager

MILESTONE_MARK = os.sep + os.path.join("pdc-study", "ars", "runs") + os.sep
_STEP = re.compile(r"(?:model|eval|probe|auxlevel\d+)-(\d{10})")


def _step_of(name):
    m = _STEP.search(name)
    return int(m.group(1)) if m else None


def restore_point(run_dir):
    """Env step of the newest verified generation (what Run.restore will load), or None."""
    if not os.path.isdir(os.path.join(run_dir, "ckpt")):
        return None
    ck = CheckpointManager.__new__(CheckpointManager)
    ck.dir = os.path.join(run_dir, "ckpt")
    gens = ck.generations(verify=True)
    return gens[0][0] if gens else None


def quarantine(run_dir, now=None):
    """Move outputs beyond the restore point into discarded/. Returns the manifest dict (empty 'files' if none)."""
    real = os.path.realpath(run_dir) + os.sep
    if MILESTONE_MARK in real:
        raise RuntimeError(f"refusing to quarantine inside the 10M milestone tree: {run_dir}")
    if not os.path.isdir(run_dir):
        return {"files": []}
    e = restore_point(run_dir)
    moves = []
    if e is None:
        for sub in ("metrics", "models", "eval", "probe"):
            for p in sorted(glob.glob(os.path.join(run_dir, sub, "*"))):
                moves.append(p)
        for f in ("liveness.json", "TRAIN_DONE", "EVAL_DONE"):
            if os.path.exists(os.path.join(run_dir, f)):
                moves.append(os.path.join(run_dir, f))
    else:
        for sub in ("models", "eval", "probe"):
            for p in sorted(glob.glob(os.path.join(run_dir, sub, "*"))):
                s = _step_of(os.path.basename(p))
                if s is not None and s > e:
                    moves.append(p)
        for f in ("TRAIN_DONE", "EVAL_DONE"):
            p = os.path.join(run_dir, f)
            if os.path.exists(p):
                with open(p) as fh:
                    d = json.load(fh)
                done_at = int(d.get("counters", {}).get("env_steps", -1)) if f == "TRAIN_DONE" else None
                if f == "EVAL_DONE" or done_at != e:
                    moves.append(p)
    if not moves:
        return {"files": [], "restore_point": e}
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now or time.time()))
    dest = os.path.join(run_dir, "discarded", f"{stamp}-from-{e if e is not None else 'scratch'}")
    os.makedirs(dest, exist_ok=True)
    rel = []
    for p in moves:
        r = os.path.relpath(p, run_dir)
        os.makedirs(os.path.dirname(os.path.join(dest, r)), exist_ok=True)
        shutil.move(p, os.path.join(dest, r))
        rel.append(r)
    man = {"restore_point": e, "time": time.time(), "dest": os.path.relpath(dest, run_dir), "files": rel,
           "reason": "outputs written after the restore point by a process that ended without a checkpoint"}
    with open(os.path.join(dest, "MANIFEST.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    with open(os.path.join(run_dir, "recovery.jsonl"), "a") as fh:
        fh.write(json.dumps({k: v for k, v in man.items() if k != "files"} | {"n_files": len(rel)}) + "\n")
    return man


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    a = ap.parse_args(argv)
    for d in a.run_dirs:
        m = quarantine(d)
        print(json.dumps({"run_dir": d, "restore_point": m.get("restore_point"), "moved": len(m["files"])}))


if __name__ == "__main__":
    main()
