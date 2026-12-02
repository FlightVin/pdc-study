"""Atomic, versioned checkpoints with append-only replay frame chunks (project.md §13).

Layout under <run_dir>/ckpt/:
  gen-<env_steps:010d>/state.pkl     learner state, counters, RNGs, env/agent state, normalizer, stats, log offsets
  gen-<env_steps:010d>/replay_meta.npz  replay action/reward/flags arrays (compressed)
  gen-<env_steps:010d>/COMPLETE      JSON with sha256 of every file in the generation (written last)
  chunks/frames-<a:012d>-<b:012d>.zst  replay frames for add_count range [a, b) (written once, shared by generations)
A generation is used only if COMPLETE exists and every checksum matches. Writes go to a tmp directory, are fsynced,
then renamed. At least `keep` verified generations are retained; chunks not covered by a retained generation's live
replay range are deleted afterwards.
"""
import errno
import hashlib
import io
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np

try:
    import zstandard
except ImportError:  # pragma: no cover - required in production (manifest records the version)
    zstandard = None


def _sha256(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------ transient storage errors (checklist 0.23; I-X10..I-X12)
# Errno 512 is the kernel's ERESTARTSYS surfacing from the NFS client on /data/user_data (I-X10). The others are the
# transient classes named in checklist 0.23. Anything else (ENOSPC, EACCES, ...) is raised at once.
TRANSIENT_ERRNOS = frozenset({512, errno.EIO, errno.ESTALE, errno.EXDEV, errno.EINTR})
RETRY_DELAYS_S = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0)   # 7 retries after the first attempt; about 91 s in total
_sleep = time.sleep                                     # indirection so tests can avoid real waits


def is_transient(exc) -> bool:
    return isinstance(exc, OSError) and exc.errno in TRANSIENT_ERRNOS


def retry_transient(op, what, cleanup=None, delays=None):
    """Run op() and return its result. On a transient OSError, call cleanup() (errors ignored), wait and run op() again
    from the start. op must be safe to repeat from scratch. Re-raise the last error when the retries are exhausted, and
    any other exception at once. Each retry prints one line to stderr; nothing is written to the run's metric logs, so
    a run that needed a retry keeps byte-identical metric files."""
    delays = RETRY_DELAYS_S if delays is None else delays
    attempt = 0
    while True:
        try:
            return op()
        except OSError as exc:
            if not is_transient(exc) or attempt >= len(delays):
                raise
            if cleanup is not None:
                try:
                    cleanup()
                except OSError:
                    pass
            print(f"[storage-retry] {what}: errno {exc.errno} ({exc.strerror}); retry {attempt + 1}/{len(delays)} "
                  f"in {delays[attempt]:.0f} s", file=sys.stderr, flush=True)
            _sleep(delays[attempt])
            attempt += 1


def _fsync_write_once(path, data: bytes):
    with open(path, "wb") as fh:                         # "wb" truncates: every attempt rewrites the file from scratch
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def _fsync_write(path, data: bytes):
    retry_transient(lambda: _fsync_write_once(path, data), f"write {path}")


def atomic_write_bytes(path, data: bytes):
    tmp = f"{path}.tmp.{os.getpid()}"

    def once():
        _fsync_write_once(tmp, data)
        os.replace(tmp, path)

    def cleanup():
        if os.path.exists(tmp):
            os.unlink(tmp)

    try:
        retry_transient(once, f"atomic write {path}", cleanup=cleanup)
    except BaseException:
        try:                                             # leave no tmp file behind when the write finally fails
            cleanup()
        except OSError:
            pass
        raise


def atomic_write_json(path, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=1, default=float).encode())


CHUNK_COPY_BLOCK = 16_384      # frames per device->host copy when writing a replay chunk (about 115 MB)


class CheckpointManager:
    def __init__(self, run_dir, keep=2, zstd_level=3, threads=4):
        self.dir = os.path.join(run_dir, "ckpt")
        self.chunk_dir = os.path.join(self.dir, "chunks")
        os.makedirs(self.chunk_dir, exist_ok=True)
        self.keep, self.level, self.threads = keep, zstd_level, threads

    # ------------------------------------------------------------- frames
    def write_chunk(self, frames, capacity, a, b):
        """Save frames for add_count range [a, b). Returns (path, seconds, bytes)."""
        if b <= a:
            return None, 0.0, 0
        t0 = time.time()
        pos = np.arange(a, b) % capacity
        # Copy in blocks (incident I-X3): reading 250K frames from the GPU replay as one array needed a 1.65 GiB device
        # temporary, which failed under the per-trainer memory cap after allocator fragmentation. Same bytes.
        frame_shape = np.asarray(frames[pos[0]:pos[0] + 1]).shape[1:]        # host array or device-row view
        arr = np.empty((b - a,) + tuple(frame_shape), np.uint8)
        for s in range(0, b - a, CHUNK_COPY_BLOCK):
            blk = pos[s:s + CHUNK_COPY_BLOCK]
            if blk[0] < blk[-1] and blk[-1] - blk[0] == len(blk) - 1:
                arr[s:s + len(blk)] = frames[blk[0]:blk[-1] + 1]
            else:
                arr[s:s + len(blk)] = frames[blk]
        raw = arr.tobytes()
        comp = zstandard.ZstdCompressor(level=self.level, threads=self.threads).compress(raw)
        path = os.path.join(self.chunk_dir, f"frames-{a:012d}-{b:012d}.zst")
        atomic_write_bytes(path, comp)
        return path, time.time() - t0, len(comp)

    def chunks(self):
        out = []
        for name in sorted(os.listdir(self.chunk_dir)):
            if name.startswith("frames-") and name.endswith(".zst"):
                a, b = name[len("frames-"):-len(".zst")].split("-")
                out.append((int(a), int(b), os.path.join(self.chunk_dir, name)))
        return out

    def load_frames(self, frames, capacity, add_count, screen=84):
        lo = max(0, add_count - capacity)
        covered = lo
        for a, b, path in self.chunks():
            if b <= lo or a >= add_count:
                continue
            with open(path, "rb") as fh:
                raw = zstandard.ZstdDecompressor().decompress(fh.read())
            arr = np.frombuffer(raw, np.uint8).reshape(b - a, screen, screen)
            s = max(a, lo)
            e = min(b, add_count)
            frames[np.arange(s, e) % capacity] = arr[s - a:e - a]
            if s <= covered:
                covered = max(covered, e)
        if covered < add_count:
            raise RuntimeError(f"replay frames missing: covered up to {covered}, need {add_count}")

    def discard_chunks_after(self, add_count):
        """Remove chunks that start at or after add_count (written after the generation being restored)."""
        removed = []
        for a, b, path in self.chunks():
            if a >= add_count:
                os.remove(path)
                removed.append(os.path.basename(path))
            elif b > add_count:
                raise RuntimeError(f"chunk {path} straddles restored add_count {add_count}")
        return removed

    # -------------------------------------------------------- generations
    def write_generation(self, env_steps, state: dict, replay_meta: dict):
        name = f"gen-{env_steps:010d}"
        final = os.path.join(self.dir, name)
        tmp = os.path.join(self.dir, f".tmp-{name}-{os.getpid()}")
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        os.makedirs(tmp)
        _fsync_write(os.path.join(tmp, "state.pkl"), pickle.dumps(state, protocol=5))
        bio = io.BytesIO()
        np.savez_compressed(bio, **{k: np.asarray(v) for k, v in replay_meta.items()})
        _fsync_write(os.path.join(tmp, "replay_meta.npz"), bio.getvalue())
        sums = {f: _sha256(os.path.join(tmp, f)) for f in ("state.pkl", "replay_meta.npz")}
        _fsync_write(os.path.join(tmp, "COMPLETE"), json.dumps(
            {"env_steps": env_steps, "sha256": sums, "time": time.time(),
             "add_count": int(replay_meta["add_count"]), "capacity": int(replay_meta["capacity"])}).encode())
        old = None
        if os.path.exists(final):                 # same step written again: move the old one aside first (audit B4)
            old = os.path.join(self.dir, f".old-{name}-{os.getpid()}")
            os.replace(final, old)
        os.replace(tmp, final)
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
        return final

    def generations(self, verify=True):
        """Verified generations, newest first: list of (env_steps, path, complete_dict)."""
        out = []
        for name in sorted(os.listdir(self.dir), reverse=True):
            if not name.startswith("gen-"):
                continue
            path = os.path.join(self.dir, name)
            comp = os.path.join(path, "COMPLETE")
            if not os.path.exists(comp):
                continue
            with open(comp) as fh:
                c = json.load(fh)
            if verify and any(_sha256(os.path.join(path, f)) != h for f, h in c["sha256"].items()):
                continue
            out.append((int(c["env_steps"]), path, c))
        return out

    def load_generation(self, path):
        with open(os.path.join(path, "state.pkl"), "rb") as fh:
            state = pickle.load(fh)
        with np.load(os.path.join(path, "replay_meta.npz"), allow_pickle=False) as z:
            meta = {k: z[k] for k in z.files}
        return state, meta

    def prune(self):
        """Keep the newest `keep` verified generations; drop unreferenced chunks and stale tmp dirs."""
        gens = self.generations(verify=False)
        keepers = gens[:self.keep]
        for _, path, _ in gens[self.keep:]:
            shutil.rmtree(path, ignore_errors=True)
        for name in os.listdir(self.dir):
            if name.startswith((".tmp-", ".old-")):
                shutil.rmtree(os.path.join(self.dir, name), ignore_errors=True)
        if not keepers:
            return
        lo = min(max(0, c["add_count"] - c["capacity"]) for _, _, c in keepers)
        for a, b, path in self.chunks():
            if b <= lo:
                os.remove(path)
