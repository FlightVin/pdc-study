"""Storage-write retry (checklist 0.23; incidents I-X10..I-X12): fault-injection tests.

Transient OSErrors (errno 512 = ERESTARTSYS from the NFS client, EIO, ESTALE, EXDEV, EINTR) are injected into the
low-level calls that the trainer's metric logs and the atomic writes use. Each test checks that the written bytes equal
those of a run without faults, that a partial write leaves no trace, that retries are bounded and re-raise, and that
non-transient errors are raised at once."""
import errno
import json
import os

import numpy as np
import pytest

from atari_rescale import checkpoint as C
from atari_rescale import train as T


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(C, "_sleep", lambda s: waits.append(s))
    return waits


def oserr(code):
    return OSError(code, os.strerror(code) if code != 512 else "Unknown error 512")


class Faults:
    """Wrap a function so that the calls listed in `fail_on` (1-based call numbers) raise OSError(code)."""

    def __init__(self, fn, fail_on, code=512, partial=False):
        self.fn, self.fail_on, self.code, self.partial, self.n = fn, set(fail_on), code, partial, 0

    def __call__(self, *a, **k):
        self.n += 1
        if self.n in self.fail_on:
            if self.partial:                    # write half of the buffer, then fail (a torn write)
                fd, buf = a[0], a[1]
                half = bytes(buf[: max(1, len(buf) // 2)])
                if len(a) > 2:
                    os.pwrite(fd, half, a[2])
                else:
                    os.write(fd, half)
            raise oserr(self.code)
        return self.fn(*a, **k)


# ------------------------------------------------------------------ retry_transient
@pytest.mark.parametrize("code", sorted(C.TRANSIENT_ERRNOS))
def test_transient_errno_is_retried(code, no_sleep):
    calls = []

    def op():
        calls.append(1)
        if len(calls) < 3:
            raise oserr(code)
        return "ok"

    assert C.retry_transient(op, "t") == "ok"
    assert len(calls) == 3 and no_sleep == list(C.RETRY_DELAYS_S[:2])


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EACCES, errno.ENOENT, errno.EROFS])
def test_non_transient_errno_raises_at_once(code, no_sleep):
    calls = []

    def op():
        calls.append(1)
        raise oserr(code)

    with pytest.raises(OSError) as ei:
        C.retry_transient(op, "t")
    assert ei.value.errno == code and len(calls) == 1 and no_sleep == []


def test_retries_are_bounded_and_reraise(no_sleep):
    calls = []

    def op():
        calls.append(1)
        raise oserr(512)

    with pytest.raises(OSError) as ei:
        C.retry_transient(op, "t")
    assert ei.value.errno == 512
    assert len(calls) == len(C.RETRY_DELAYS_S) + 1 and no_sleep == list(C.RETRY_DELAYS_S)


def test_other_exceptions_pass_through(no_sleep):
    with pytest.raises(ValueError):
        C.retry_transient(lambda: (_ for _ in ()).throw(ValueError("x")), "t")
    assert no_sleep == []


# ------------------------------------------------------------------ atomic writes
@pytest.mark.parametrize("target,fail_on", [("os.fsync", [1]), ("os.fsync", [1, 2]), ("os.replace", [1]),
                                            ("os.replace", [1, 2, 3])])
def test_atomic_write_bytes_survives_transient_faults(tmp_path, monkeypatch, target, fail_on):
    path = tmp_path / "f.json"
    data = json.dumps({"a": list(range(1000))}).encode()
    mod, name = target.split(".")
    monkeypatch.setattr(os, name, Faults(getattr(os, name), fail_on))
    C.atomic_write_bytes(str(path), data)
    assert path.read_bytes() == data
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]          # no tmp file left behind


def test_atomic_write_bytes_exhausted_reraises_and_keeps_old_file(tmp_path, monkeypatch):
    path = tmp_path / "f.json"
    path.write_bytes(b"old")
    monkeypatch.setattr(os, "replace", Faults(os.replace, range(1, 100)))
    with pytest.raises(OSError):
        C.atomic_write_bytes(str(path), b"new")
    assert path.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]


def test_fsync_write_rewrites_from_scratch(tmp_path, monkeypatch):
    path = tmp_path / "state.pkl"
    data = bytes(range(256)) * 1000
    monkeypatch.setattr(os, "fsync", Faults(os.fsync, [1, 2]))
    C._fsync_write(str(path), data)
    assert path.read_bytes() == data


def test_write_generation_with_faults_is_verified(tmp_path, monkeypatch):
    mgr = C.CheckpointManager(str(tmp_path))
    meta = {"add_count": np.int64(5), "capacity": np.int64(10), "actions": np.arange(10, dtype=np.int32)}
    monkeypatch.setattr(os, "fsync", Faults(os.fsync, [1, 3, 5]))
    mgr.write_generation(1000, {"x": 1}, meta)
    gens = mgr.generations(verify=True)
    assert [g[0] for g in gens] == [1000]


# ------------------------------------------------------------------ trainer metric logs
class LogOnly:
    """The trainer's log methods on a bare object: exactly the code paths of train.Worker, nothing else."""
    log = T.Worker.log
    _write_log = T.Worker._write_log
    flush_logs = T.Worker.flush_logs

    def __init__(self, mdir):
        self.mdir = mdir
        self._logs, self._log_pending, self._log_good, self._log_dirty = {}, {}, {}, set()


def records(n, seed=0):
    rng = np.random.default_rng(seed)
    return [{"env_steps": i * 250, "x": float(rng.normal()), "pad": "p" * int(rng.integers(0, 400))} for i in range(n)]


def reference_bytes(recs):
    return b"".join((json.dumps(r, default=float) + "\n").encode() for r in recs)


def write_all(w, recs, flush_every=None):
    for i, r in enumerate(recs):
        w.log("episodes.jsonl", r)
        if flush_every and (i + 1) % flush_every == 0:
            w.flush_logs()
    w.flush_logs()


def test_log_bytes_equal_reference_without_faults(tmp_path):
    recs = records(3000)
    w = LogOnly(str(tmp_path))
    write_all(w, recs, flush_every=700)
    assert (tmp_path / "episodes.jsonl").read_bytes() == reference_bytes(recs)


def test_log_appends_after_existing_content(tmp_path):
    (tmp_path / "episodes.jsonl").write_bytes(b'{"old": 1}\n')
    recs = records(10)
    w = LogOnly(str(tmp_path))
    write_all(w, recs)
    assert (tmp_path / "episodes.jsonl").read_bytes() == b'{"old": 1}\n' + reference_bytes(recs)


@pytest.mark.parametrize("target,fail_on,partial", [
    ("pwrite", [1], False), ("pwrite", [2, 3], True), ("pwrite", [5], True),
    ("fsync", [1], False), ("fsync", [2, 4], False), ("open", [1, 2], False)])
def test_log_survives_transient_faults_byte_identical(tmp_path, monkeypatch, target, fail_on, partial):
    recs = records(3000, seed=1)
    monkeypatch.setattr(os, target, Faults(getattr(os, target), fail_on, partial=partial))
    w = LogOnly(str(tmp_path))
    write_all(w, recs, flush_every=500)
    assert (tmp_path / "episodes.jsonl").read_bytes() == reference_bytes(recs)


def test_log_torn_write_leaves_no_partial_line(tmp_path, monkeypatch):
    recs = records(50, seed=2)
    w = LogOnly(str(tmp_path))
    for r in recs[:20]:
        w.log("events.jsonl", r)
    w.flush_logs()
    monkeypatch.setattr(os, "pwrite", Faults(os.pwrite, [1], partial=True))
    for r in recs[20:]:
        w.log("events.jsonl", r)
    w.flush_logs()
    text = (tmp_path / "events.jsonl").read_bytes()
    assert text == reference_bytes(recs)
    assert all(json.loads(l) for l in text.decode().splitlines())


def test_log_exhausted_reraises_and_keeps_pending(tmp_path, monkeypatch):
    recs = records(30, seed=3)
    w = LogOnly(str(tmp_path))
    for r in recs[:10]:
        w.log("events.jsonl", r)
    w.flush_logs()
    real = os.fsync
    monkeypatch.setattr(os, "fsync", Faults(real, range(1, 100)))
    for r in recs[10:]:
        w.log("events.jsonl", r)
    with pytest.raises(OSError):
        w.flush_logs()
    monkeypatch.setattr(os, "fsync", real)       # storage recovers: the next flush writes everything exactly once
    w.flush_logs()
    assert (tmp_path / "events.jsonl").read_bytes() == reference_bytes(recs)


def test_log_non_transient_error_raises_at_once(tmp_path, monkeypatch, no_sleep):
    w = LogOnly(str(tmp_path))
    w.log("events.jsonl", {"a": 1})
    monkeypatch.setattr(os, "fsync", Faults(os.fsync, [1], code=errno.ENOSPC))
    with pytest.raises(OSError) as ei:
        w.flush_logs()
    assert ei.value.errno == errno.ENOSPC and no_sleep == []


def test_log_buffer_writes_at_same_granularity(tmp_path):
    w = LogOnly(str(tmp_path))
    big = {"pad": "q" * 1000}
    n = T.LOG_BUFFER_BYTES // len((json.dumps(big) + "\n").encode()) + 1
    for _ in range(n):
        w.log("train_diag.jsonl", big)
    assert (tmp_path / "train_diag.jsonl").stat().st_size >= T.LOG_BUFFER_BYTES     # written before any flush
    assert w._log_pending["train_diag.jsonl"] == 0 and "train_diag.jsonl" in w._log_dirty
