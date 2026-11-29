"""Control-regression driver (audit UT-I-6): digests of short mean-behavior control runs.

The same driver runs against the pre-amendment code (commit 908baec) and the current code. Equal digests show that the
upper-tail amendment left control trajectories unchanged: replay actions/rewards/flags, the counters that existed
before the amendment, online/target/Adam parameters (bitwise), RNG states, the normalizer and the training-diagnostic
records.

How control_regression_908baec.json was produced (2026-11-28, CPU standby 11309978, JAX_PLATFORMS=cpu):
  git archive 908baec src scripts | ssh babel 'mkdir -p ~/ae-pdc/work/ars-908baec && tar -x -C ~/ae-pdc/work/ars-908baec'
  cp tests/ars/fixtures/control_regression.py to ~/ae-pdc/work/ars-908baec/
  srun --jobid=11309978 --overlap bash -lc "cd ~/ae-pdc/work/ars-908baec && source scripts/ars/env.sh &&
      export JAX_PLATFORMS=cpu ARS_SOURCE_COMMIT=908baec && python control_regression.py out.json"
A digest is only comparable on the same backend, jax/jaxlib version and (CPU backend) CPU model; the test skips otherwise.
Entries (all produced by this driver with the 908baec source tree): INTEL(R) XEON(R) GOLD 6530 (babel-y5-16, standby
11309978, the original fixture) and AMD EPYC 7763 64-Core Processor (babel-v5-32, standby 11315270, 2026-11-28 23:12;
on that node 31c5b70 gave identical digests in all four cases, I-X6). Add a GPU entry by
running the same command on a GPU node (without JAX_PLATFORMS=cpu, with ARS_DETERMINISTIC=1).
"""
import hashlib
import json
import os
import sys
import tempfile

import jax
import numpy as np

OV = dict(replay_capacity=6_000, min_replay_history=800, target_update_period=400, epsilon_decay_period=1_000,
          ckpt_every_env_steps=10 ** 9, probe_every_env_steps=1_000, diag_every_updates=50,
          diag_heavy_every_updates=200)
STEPS = 1_500
CASES = {"c51-plain-Breakout-s2-ref": ("c51", "plain", "Breakout", 2, "ref"),
         "c51-plain-Breakout-s2-fused": ("c51", "plain", "Breakout", 2, "fused"),
         "pdc-layernorm-Seaquest-s1-ref": ("pdc", "layernorm", "Seaquest", 1, "ref"),
         "pdc-layernorm-Seaquest-s1-fused": ("pdc", "layernorm", "Seaquest", 1, "fused")}
OLD_COUNTERS = ("env_steps", "training_steps", "updates", "target_copies", "sampled_transitions", "episodes",
                "segments_ended", "first_update_training_step", "first_target_copy_training_step",
                "first_update_env_step")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def tree_sha(tree):
    return sha(b"".join(np.ascontiguousarray(np.asarray(x)).tobytes() for x in jax.tree_util.tree_leaves(tree)))


def cpu_model():
    """First 'model name' of /proc/cpuinfo. XLA:CPU code generation depends on the host instruction set (AVX-512 or
    not), so CPU digests are comparable only on the same CPU model (incident I-X6, 2026-11-28)."""
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def env_key():
    import jaxlib
    key = f"{jax.default_backend()}|jax {jax.__version__}|jaxlib {jaxlib.__version__}"
    return key + (f"|{cpu_model()}" if jax.default_backend() == "cpu" else "")


def run_case(name, root):
    from atari_rescale.config import Config
    method, arch, game, seed, impl = CASES[name]
    cfg = Config(game=game, method=method, seed=seed, arch=arch, **OV)
    if impl == "fused":
        from atari_rescale.fastpath import FusedRun as R
    else:
        from atari_rescale.train import Run as R
    run = R(cfg, root)
    c = run.run(max_env_steps=STEPS)
    n = run.replay.add_count
    state = jax.device_get(run.state)
    recs = []
    for line in open(os.path.join(run.mdir, "train_diag.jsonl")):
        recs.append({k: v for k, v in json.loads(line).items() if k != "time"})
    return {"config_hash": cfg.config_hash(), "run_id": cfg.run_id, "add_count": int(n),
            "counters": {k: c[k] for k in OLD_COUNTERS},
            "replay": {k: sha(np.ascontiguousarray(getattr(run.replay, k)[:n]).tobytes())
                       for k in ("action", "reward", "terminal", "episode_end")},
            "online": tree_sha(state["online"]), "target": tree_sha(state["target"]), "opt": tree_sha(state["opt"]),
            "act_rng": sha(json.dumps(run.act_rng.bit_generator.state, sort_keys=True, default=str).encode()),
            "replay_rng": sha(json.dumps(run.replay_rng.bit_generator.state, sort_keys=True, default=str).encode()),
            "denominator": run.norm.denominator(),
            "train_diag": sha(json.dumps(recs, sort_keys=True).encode()), "train_diag_records": len(recs)}


def main(out):
    res = {}
    for name in CASES:
        res[name] = run_case(name, tempfile.mkdtemp(prefix="ars-ctlreg-"))
        print(name, res[name]["counters"], flush=True)
    blob = {env_key(): {"source_commit": os.environ.get("ARS_SOURCE_COMMIT", "unknown"), "steps": STEPS, "cases": res}}
    with open(out, "w") as fh:
        json.dump(blob, fh, indent=1, sort_keys=True)


if __name__ == "__main__":
    main(sys.argv[1])
