"""Seed the 16 continuation run directories from the completed 10M milestone (extension §2, §6). Run on a compute node.

For each continuation run id, from SRC=<ars>/runs/<run_id> (read only) to DST=<arx>/runs/<run_id>:
- verify SRC/ckpt/gen-0010000000 (COMPLETE checksums) and that it is SRC's newest generation;
- copy that generation directory into DST/ckpt/ (the continuation never writes into SRC);
- hard-link SRC's replay chunks into DST/ckpt/chunks/. Chunk files are never modified in place: new chunks get new
  names and are written by atomic rename; retention in DST unlinks only DST's links. The milestone inodes stay intact;
- copy SRC/metrics/*.jsonl (DST appends to its own copies; restore truncates them to the checkpoint's log offsets);
- copy SRC/config.json to DST/config-10m.json; copy the game's common probe to <arx>/runs/probes/;
- write DST/CONTINUATION.json (source path, generation, hashes, linked chunk inodes).
Idempotent: a run whose CONTINUATION.json already exists is verified and skipped. Never deletes anything.

Usage: python scripts/ars/seed_continuation.py --src-root $ARS/runs --dst-root $ARX/runs [--dry-run]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from atari_rescale.checkpoint import CheckpointManager, atomic_write_json  # noqa: E402
from atari_rescale.config import Config, legacy_hash, production_configs, is_continuation  # noqa: E402

GEN = "gen-0010000000"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def seed(cfg: Config, src_root, dst_root, dry):
    rid = cfg.run_id
    src, dst = os.path.join(src_root, rid), os.path.join(dst_root, rid)
    cont_path = os.path.join(dst, "CONTINUATION.json")
    src_gen = os.path.join(src, "ckpt", GEN)
    gens = CheckpointManager.__new__(CheckpointManager)
    gens.dir = os.path.join(src, "ckpt")
    verified = gens.generations(verify=True)          # read-only listing with checksum verification
    if not verified or os.path.basename(verified[0][1]) != GEN:
        raise SystemExit(f"{rid}: newest verified source generation is not {GEN}: {[v[1] for v in verified]}")
    with open(os.path.join(src_gen, "COMPLETE")) as fh:
        complete = json.load(fh)
    import pickle
    with open(os.path.join(src_gen, "state.pkl"), "rb") as fh:
        st = pickle.load(fh)
    old = st["config_hash"]
    expect = legacy_hash(cfg.legacy_10m_dict())
    if old != expect:
        raise SystemExit(f"{rid}: source hash {old} != legacy hash {expect}")
    if os.path.exists(cont_path):
        with open(cont_path) as fh:
            c = json.load(fh)
        assert c["source_config_hash"] == old and c["new_config_hash"] == cfg.config_hash(), c
        print(f"{rid}: already seeded (verified CONTINUATION.json)")
        return
    if os.path.exists(os.path.join(dst, "ckpt")) and os.listdir(os.path.join(dst, "ckpt")):
        raise SystemExit(f"{rid}: {dst}/ckpt exists without CONTINUATION.json; inspect manually")
    lo = max(0, complete["add_count"] - complete["capacity"])
    chunks = [n for n in sorted(os.listdir(os.path.join(src, "ckpt", "chunks"))) if n.endswith(".zst")]
    live = [n for n in chunks if int(n[len("frames-"):-len(".zst")].split("-")[1]) > lo]
    print(f"{rid}: hash {old} -> {cfg.config_hash()}; link {len(live)}/{len(chunks)} chunks; add_count "
          f"{complete['add_count']}")
    if dry:
        return
    os.makedirs(os.path.join(dst, "ckpt", "chunks"), exist_ok=True)
    os.makedirs(os.path.join(dst, "metrics"), exist_ok=True)
    tmp = os.path.join(dst, "ckpt", f".seed-{GEN}")
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    shutil.copytree(src_gen, tmp)
    for f, h in complete["sha256"].items():
        assert sha256(os.path.join(tmp, f)) == h, f
    os.replace(tmp, os.path.join(dst, "ckpt", GEN))
    linked = {}
    for n in live:
        s, d = os.path.join(src, "ckpt", "chunks", n), os.path.join(dst, "ckpt", "chunks", n)
        if not os.path.exists(d):
            os.link(s, d)
        assert os.stat(s).st_ino == os.stat(d).st_ino
        linked[n] = os.stat(s).st_ino
    for n in sorted(os.listdir(os.path.join(src, "metrics"))):
        shutil.copy2(os.path.join(src, "metrics", n), os.path.join(dst, "metrics", n))
    shutil.copy2(os.path.join(src, "config.json"), os.path.join(dst, "config-10m.json"))
    probe_src = os.path.join(src_root, "probes", f"{cfg.game}.npz")
    probe_dst = os.path.join(dst_root, "probes", f"{cfg.game}.npz")
    os.makedirs(os.path.dirname(probe_dst), exist_ok=True)
    if not os.path.exists(probe_dst):
        shutil.copy2(probe_src, probe_dst)
    assert sha256(probe_src) == sha256(probe_dst)
    atomic_write_json(cont_path, {
        "run_id": rid, "source_run_dir": src, "source_generation": GEN,
        "source_complete_sha256": sha256(os.path.join(src_gen, "COMPLETE")),
        "source_state_sha256": complete["sha256"]["state.pkl"], "source_env_steps": complete["env_steps"],
        "source_add_count": complete["add_count"], "source_config_hash": old, "source_git_commit": st["git_commit"],
        "new_config_hash": cfg.config_hash(), "new_horizon": cfg.total_env_steps, "linked_chunks": linked,
        "milestone_commit": "e072643", "time": time.time()})
    print(f"{rid}: seeded")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--dst-root", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--runs", default=None, help="comma-separated run ids (validation copies); default all 16")
    a = ap.parse_args()
    assert os.path.realpath(a.src_root) != os.path.realpath(a.dst_root)
    runs = [c for c in production_configs() if is_continuation(c)]
    assert len(runs) == 16
    if a.runs:
        want = set(a.runs.split(","))
        runs = [c for c in runs if c.run_id in want]
        assert len(runs) == len(want), want
    for c in runs:
        seed(c, a.src_root, a.dst_root, a.dry_run)


if __name__ == "__main__":
    main()
