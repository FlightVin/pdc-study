"""Single-writer guard per run directory and role (audit B1; extension §8 "protection against duplicate writers").

`acquire(run_dir, role)` takes an exclusive, non-blocking POSIX record lock (fcntl.lockf) on <run_dir>/.<role>.lock and
keeps it for the life of the process; the kernel/NFS lock manager releases it when the process dies (including
SIGKILL). A second trainer (role "trainer") or evaluation worker (role "evaluator") for the same run fails at once
with DuplicateWriter, naming the holder. The holder description is written into the lock file for diagnosis only.
"""
import fcntl
import json
import os
import socket
import time

_HELD = []          # keep file objects alive for the process lifetime


class DuplicateWriter(RuntimeError):
    pass


def acquire(run_dir, role):
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, f".{role}.lock")
    fh = open(path, "a+")
    try:
        fcntl.lockf(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError) as e:
        fh.seek(0)
        holder = fh.read().strip()
        fh.close()
        raise DuplicateWriter(f"{role} lock on {run_dir} is held by another process: {holder or 'unknown'}") from e
    fh.seek(0)
    fh.truncate()
    fh.write(json.dumps({"role": role, "host": socket.gethostname(), "pid": os.getpid(),
                         "job": os.environ.get("SLURM_JOB_ID"), "time": time.time()}))
    fh.flush()
    _HELD.append(fh)
    return path
