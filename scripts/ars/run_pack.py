"""Launch the runs of one Slurm job (one or more independent runs sharing a GPU) plus their evaluation workers.

Each run is an independent process (own parameters, optimizer, replay, RNGs, counters, normalizer). The launcher:
- forwards SIGTERM/SIGUSR1 to trainers (they checkpoint and exit 143) and stops evaluation workers;
- samples GPU/CPU/memory every 60 s to <run-root>/system/<job-label>.jsonl;
- exits 0 when every trainer wrote TRAIN_DONE and every worker finished; 143 after a signal stop; 1 on any failure.
No automatic retry: a failed child stops the job for inspection.

Usage: python scripts/ars/run_pack.py --run-root R --label L --runs Breakout:c51:plain:1,Pong:pdc:layernorm:2
(run spec Game:method:arch:seed; the legacy 3-field form Game:method:seed means arch plain)
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

PY = sys.executable


def gpu_sample():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return [dict(zip(("index", "name", "util", "mem_used_mb", "mem_total_mb"), [x.strip() for x in l.split(",")]))
                for l in out.strip().splitlines()]
    except Exception as e:  # noqa: BLE001 - diagnostics only
        return {"error": str(e)}


def proc_sample(pids):
    out = {}
    for name, pid in pids.items():
        try:
            with open(f"/proc/{pid}/stat") as fh:
                f = fh.read().split()
            with open(f"/proc/{pid}/status") as fh:
                rss = [l for l in fh if l.startswith("VmRSS")][0].split()[1]
            out[name] = {"utime_s": int(f[13]) / os.sysconf("SC_CLK_TCK"), "stime_s": int(f[14]) / os.sysconf("SC_CLK_TCK"),
                         "rss_mb": int(rss) / 1024}
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--git-commit", default=os.environ.get("ARS_GIT_COMMIT", "unknown"))
    ap.add_argument("--impl", default="fused", choices=("ref", "fused"))
    ap.add_argument("--test-env-steps", type=int, default=None, help="TESTS ONLY: stop trainers early")
    ap.add_argument("--test-override", default=None, help="TESTS ONLY: JSON config overrides")
    a = ap.parse_args()
    runs = []
    for r in a.runs.split(","):            # Game:method:seed | Game:method:arch:seed | Game:method:arch:seed:ut
        f = r.split(":")
        if len(f) == 3:
            f = [f[0], f[1], "plain", f[2]]
        if len(f) == 4:
            f = f + ["mean"]
        elif len(f) == 5:
            assert f[4] == "ut", r
            f[4] = "upper_tail"
        runs.append(tuple(f))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
    from atari_rescale.config import Config, SEEDS
    assert len(set(runs)) == len(runs), f"duplicate run in --runs: {runs}"     # audit B1
    for game, method, arch, seed, beh in runs:      # refuse anything outside the production matrix (e.g. seed 3)
        assert int(seed) in SEEDS, f"seed {seed} is not in the production matrix {SEEDS}"
        Config(game=game, method=method, seed=int(seed), arch=arch, behavior=beh)
    os.makedirs(os.path.join(a.run_root, "system"), exist_ok=True)
    os.makedirs(os.path.join(a.run_root, "logs"), exist_ok=True)
    sysf = open(os.path.join(a.run_root, "system", f"{a.label}.jsonl"), "a", buffering=1)
    env = dict(os.environ, ARS_GIT_COMMIT=a.git_commit)
    # GPU memory policy for packed processes (decision D-X13; allocator settings only, numerics unchanged).
    # Without caps each JAX process may grow its cache to 75 % of the GPU; 3 trainers + 3 evaluation workers then
    # exhausted a 46 GB L40S at the first probe (canary 11309985, 10:41). Trainers: at most 25 % of the GPU each
    # (measured need about 8-9 GB: 7.06 GB replay + parameters, optimizer, workspace). Evaluation workers: the
    # on-demand "platform" allocator, which returns memory after each evaluation or probe.
    # ARS_TRAIN_MEM_FRACTION overrides the per-trainer cap for denser packing (decision D-X18); default 0.25.
    frac = os.environ.get("ARS_TRAIN_MEM_FRACTION", "0.25")
    assert 0.05 <= float(frac) <= 0.9, frac
    env_train = dict(env, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=frac)
    env_eval = dict(env, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_ALLOCATOR="platform")
    trainers, workers, logs = {}, {}, []
    from atari_rescale.recovery import quarantine
    for game, method, arch, seed, beh in runs:
        rid = Config(game=game, method=method, seed=int(seed), arch=arch, behavior=beh).run_id
        # Before any process of this run starts: move outputs beyond the restore point aside (I-X2, D-X15).
        q = quarantine(os.path.join(a.run_root, rid))
        sysf.write(json.dumps({"time": time.time(), "event": "quarantine", "run": rid,
                               "restore_point": q.get("restore_point"), "moved": len(q["files"]),
                               "dest": q.get("dest")}) + "\n")
        common = ["--game", game, "--method", method, "--seed", seed, "--arch", arch, "--behavior", beh,
                  "--run-root", a.run_root] + \
            (["--override", a.test_override] if a.test_override else [])
        lt = open(os.path.join(a.run_root, "logs", f"{rid}.train.log"), "a")
        le = open(os.path.join(a.run_root, "logs", f"{rid}.eval.log"), "a")
        logs += [lt, le]
        trainers[rid] = subprocess.Popen([PY, "-m", "atari_rescale.train", *common, "--git-commit", a.git_commit,
                                          "--impl", a.impl] + (["--env-steps", str(a.test_env_steps)] if a.test_env_steps else []),
                                         stdout=lt, stderr=subprocess.STDOUT, env=env_train)
        workers[rid] = subprocess.Popen([PY, "-m", "atari_rescale.evaluate", *common, "--follow"],
                                        stdout=le, stderr=subprocess.STDOUT, env=env_eval)
    stop = {"sig": None}

    def on_signal(signum, frame):  # noqa: ARG001
        stop["sig"] = signum
        for p in trainers.values():
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_signal)
    flag = os.environ.get("AE_PREEMPT_FLAG")
    last = 0.0
    rc_t, rc_w = {}, {}
    while True:
        if flag and os.path.exists(flag) and stop["sig"] is None:
            on_signal(signal.SIGUSR1, None)
        for rid, p in trainers.items():
            if rid not in rc_t and p.poll() is not None:
                rc_t[rid] = p.returncode
        for rid, p in workers.items():
            if rid not in rc_w and p.poll() is not None:
                rc_w[rid] = p.returncode
        bad = {k: v for k, v in rc_t.items() if v not in (0, 143)} | {k: v for k, v in rc_w.items() if v != 0}
        if bad or (stop["sig"] is not None and len(rc_t) == len(trainers)):
            for p in list(trainers.values()) + list(workers.values()):
                if p.poll() is None:
                    p.send_signal(signal.SIGTERM)
            for p in list(trainers.values()) + list(workers.values()):
                try:
                    p.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    p.kill()
            sysf.write(json.dumps({"time": time.time(), "event": "exit", "trainers": rc_t, "workers": rc_w,
                                   "signal": stop["sig"], "bad": bad}) + "\n")
            return 1 if bad else 143
        if a.test_env_steps and len(rc_t) == len(trainers) and all(v == 0 for v in rc_t.values()):
            for p in workers.values():          # TESTS ONLY: early-stopped trainers never write TRAIN_DONE
                if p.poll() is None:
                    p.send_signal(signal.SIGTERM)
                    p.wait(timeout=600)
            sysf.write(json.dumps({"time": time.time(), "event": "exit-test", "trainers": rc_t}) + "\n")
            return 0
        if len(rc_t) == len(trainers) and len(rc_w) == len(workers):
            sysf.write(json.dumps({"time": time.time(), "event": "exit", "trainers": rc_t, "workers": rc_w}) + "\n")
            return 0
        now = time.time()
        if now - last >= 60:
            pids = {f"train:{k}": p.pid for k, p in trainers.items()} | {f"eval:{k}": p.pid for k, p in workers.items()}
            sysf.write(json.dumps({"time": now, "job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename,
                                   "gpu": gpu_sample(), "procs": proc_sample(pids),
                                   "load": os.getloadavg()}) + "\n")
            last = now
        time.sleep(5)


if __name__ == "__main__":
    sys.exit(main())
