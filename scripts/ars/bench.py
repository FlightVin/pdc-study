"""Benchmark one run's training loop (labelled test; not a production result).

Measures end-to-end agent steps/s over a steady-state window after warm-up, then a synchronized phase breakdown.
Usage: python scripts/ars/bench.py --game Breakout --method c51 --warm 20000 --measure 20000 [--profile]
Prints one JSON line.
"""
import argparse
import json
import os
import tempfile
import time

import jax
import numpy as np

from atari_rescale.config import Config
from atari_rescale.train import Run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="Breakout")
    ap.add_argument("--method", default="c51")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--arch", default="plain", choices=("plain", "layernorm"))
    ap.add_argument("--behavior", default="mean", choices=("mean", "upper_tail"))
    ap.add_argument("--warm", type=int, default=24_000)
    ap.add_argument("--measure", type=int, default=20_000)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--impl", default="ref", choices=("ref", "fused"))
    ap.add_argument("--no-diag", action="store_true", help="benchmark only: disable per-1k-update diagnostics")
    a = ap.parse_args()
    extra = dict(diag_every_updates=10 ** 9, diag_heavy_every_updates=10 ** 9) if a.no_diag else {}
    cfg = Config(game=a.game, method=a.method, seed=a.seed, arch=a.arch, behavior=a.behavior,
                 ckpt_every_env_steps=10 ** 9, ckpt_every_seconds=10 ** 9, **extra)
    if a.impl == "fused":
        from atari_rescale.fastpath import FusedRun
        run = FusedRun(cfg, tempfile.mkdtemp(prefix="ars-bench-"))
    else:
        run = Run(cfg, tempfile.mkdtemp(prefix="ars-bench-"))
    t0 = time.time()
    run.run(max_env_steps=a.warm)
    jax.block_until_ready(run.state["online"])
    t_warm = time.time() - t0
    prof = {}
    if a.profile:
        def wrap(obj, name, sync=False):
            f = getattr(obj, name)
            prof[name] = [0.0, 0]

            def g(*args, **kw):
                s = time.perf_counter()
                out = f(*args, **kw)
                if sync:
                    jax.block_until_ready(out)
                prof[name][0] += time.perf_counter() - s
                prof[name][1] += 1
                return out
            setattr(obj, name, g)
        wrap(run.env, "step")
        wrap(run.replay, "sample_indices")
        wrap(run.replay, "gather")
        wrap(run.replay, "add")
        wrap(run.learner, "train_step", sync=True)
        # The functions training actually calls for greedy actions (audit UT-I-5): the reference path calls
        # behavior_scores (mean) or behavior_and_mean (upper-tail); the fused path calls the jitted _dev_q (whose body
        # is FusedRun._greedy) on steps without an update, and _dev (update + greedy) otherwise.
        wrap(run.learner, "behavior_scores", sync=True)
        wrap(run.learner, "behavior_and_mean", sync=True)
        if a.impl == "fused":
            wrap(run, "_dev_q", sync=True)
            wrap(run, "_dev", sync=True)
        wrap(run.norm, "observe")
    u0, s0 = run.c["updates"], run.c["env_steps"]
    t1 = time.time()
    run.run(max_env_steps=a.warm + a.measure)
    jax.block_until_ready(run.state["online"])
    dt = time.time() - t1
    steps = run.c["env_steps"] - s0
    out = {"tag": a.tag, "impl": a.impl, "no_diag": a.no_diag, "game": a.game, "method": a.method, "arch": a.arch,
           "behavior": a.behavior, "greedy_actions": run.c["greedy_actions"], "steps": steps, "seconds": dt,
           "steps_per_s": steps / dt, "updates_per_s": (run.c["updates"] - u0) / dt,
           "frames_per_s": None, "warm_seconds": t_warm, "profile": a.profile,
           "device": str(jax.devices()[0].device_kind), "host": os.uname().nodename,
           "xla_flags": os.environ.get("XLA_FLAGS", ""),
           "phases": {k: {"s": v[0], "n": v[1], "us_per_call": 1e6 * v[0] / max(v[1], 1)} for k, v in prof.items()}}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
