"""Training loop for one run (Dopamine step order; project.md §6–§13; source_audit.md §5).

Per episode (Dopamine run_experiment.py / rainbow_agent.py behavior):
  begin_episode(obs): zero stack, push obs, train-check, select action.
  step(r, obs):       push obs, store (prev frame, action, r, terminal=False), train-check, select action.
  end_episode(r, t):  store (prev frame, action, r, terminal=t, episode_end=True); no train-check.
train-check: if replay.add_count > min_replay_history: update when training_steps % 4 == 0; hard target copy when
training_steps % 8000 == 0. training_steps += 1 (begin_episode and step only). Epsilon uses training_steps.
The horizon counts environment transitions (env_steps). The cutoff stores the last transition and runs its
train-check, then stops without inventing a terminal or a completed normalization segment. The work the uninterrupted
loop would do next (select the next action, or begin the next episode) is recorded as `pending_after_horizon` and done
first when a run continues to a longer horizon (extension §6; migration.py).

Usage: python -m atari_rescale.train --game Breakout --method c51 --seed 1 --run-root /path [--env-steps N]
"""
import argparse
import json
import os
import resource
import signal
import socket
import sys
import time

import jax
import numpy as np

from . import __version__
from .checkpoint import CheckpointManager, atomic_write_bytes, atomic_write_json, retry_transient
from .config import Config, EVAL_POINTS, FINAL_EVAL_POINTS, seed_key
from . import migration
from .env import AtariEnv, rom_md5
from .learner import Learner
from .normalizer import RewardNormalizer
from .replay import ReplayBuffer
from .stats import COVERAGE_LABEL, CoverageProxy, FirstRewardEvents, RewardStats

LOG_BUFFER_BYTES = 1 << 16   # same write granularity as the former buffered file objects (buffering=1 << 16)
LOGS = ("train_diag.jsonl", "episodes.jsonl", "events.jsonl", "reward_stats.jsonl", "system.jsonl", "coverage.jsonl")
# Behavior counters (upper-tail amendment §11). Missing in checkpoints written before the amendment: restore starts
# them at 0 and records counters_started_env_step (the window they cover).
BEHAVIOR_COUNTERS = ("random_actions", "greedy_actions", "greedy_changed_by_bonus")


def behavior_fields(cfg):
    """Behavior identity recorded OUTSIDE the hashed config dict (audit UT-I-4): control hashes stay unchanged."""
    d = {"behavior": cfg.behavior}
    if cfg.behavior == "upper_tail":
        d.update(ut_beta=cfg.ut_beta, ut_rho=cfg.ut_rho)
        if cfg.method == "pdc":
            d["pdc_behavior_level"] = cfg.pdc_behavior_level
    return d


def epsilon_at(training_steps, cfg):
    steps_left = cfg.epsilon_decay_period + cfg.min_replay_history - training_steps
    bonus = (1.0 - cfg.epsilon_train) * steps_left / cfg.epsilon_decay_period
    return cfg.epsilon_train + min(max(bonus, 0.0), 1.0 - cfg.epsilon_train)


def to_py(x):
    if isinstance(x, dict):
        return {k: to_py(v) for k, v in x.items()}
    a = np.asarray(x)
    if a.ndim == 0:
        v = a.item()
        return None if isinstance(v, float) and not np.isfinite(v) else v
    return [None if (isinstance(v, float) and not np.isfinite(v)) else v for v in a.tolist()]


def versions():
    import flax
    import optax
    import cv2
    import ale_py
    out = {"atari_rescale": __version__, "python": sys.version.split()[0], "numpy": np.__version__,
           "jax": jax.__version__, "jaxlib": jax.lib.__version__ if hasattr(jax.lib, "__version__") else None,
           "flax": flax.__version__, "optax": optax.__version__, "opencv": cv2.__version__,
           "ale_py": ale_py.__version__}
    try:
        import zstandard
        out["zstandard"] = zstandard.__version__
    except ImportError:
        out["zstandard"] = None
    return out


class Run:
    def __init__(self, cfg: Config, run_root: str, git_commit: str = "unknown"):
        self.cfg = cfg
        self.dir = os.path.join(run_root, cfg.run_id)
        self.mdir = os.path.join(self.dir, "metrics")
        self.model_dir = os.path.join(self.dir, "models")
        for d in (self.dir, self.mdir, self.model_dir):
            os.makedirs(d, exist_ok=True)
        self.git_commit = git_commit
        self.impl = "ref"
        self.ckpt = CheckpointManager(self.dir, keep=cfg.ckpt_generations)
        self.stop_flag = False
        self.stop_reason = None

        # Independent RNG streams per purpose.
        self.env = AtariEnv(cfg.game, seed_key("ars-train-env", cfg.game, cfg.seed) % (2 ** 31 - 1), cfg.sticky_train,
                            cfg.frame_skip, cfg.screen_size)
        self.act_rng = np.random.default_rng(seed_key("ars-act", cfg.run_id))
        self.replay_rng = np.random.default_rng(seed_key("ars-replay", cfg.run_id))
        self.learner = Learner(cfg, self.env.num_actions)
        # Same initial tensors for C51 and HL-Gauss at a given game/seed (key excludes the method).
        init_key = jax.random.PRNGKey(seed_key("ars-init", cfg.game, cfg.seed) % (2 ** 31))
        self.state = self.learner.init(init_key)
        self.replay = ReplayBuffer(cfg.replay_capacity, cfg.stack_size, cfg.screen_size)
        self.norm = RewardNormalizer(cfg.norm_numerator, cfg.norm_gamma, cfg.norm_floor)
        self.step_stats = RewardStats(seed_key("ars-diag-step", cfg.run_id))
        self.frame_stats = RewardStats(seed_key("ars-diag-frame", cfg.run_id))
        self.env.frame_stats = self.frame_stats

        # Counters.
        self.c = {"env_steps": 0, "training_steps": 0, "updates": 0, "target_copies": 0, "sampled_transitions": 0,
                  "episodes": 0, "segments_ended": 0, "first_update_training_step": None,
                  "first_target_copy_training_step": None, "first_update_env_step": None, "checkpoints": 0,
                  "restarts": 0, "wall_train_s": 0.0, "wall_ckpt_s": 0.0}
        self.c.update(self._new_behavior_counters(0))
        # Discovery measures (amendment §11; review P3.3). Every run, controls included; no RNG, no effect on learning.
        self.coverage = CoverageProxy(0)
        self.first_rewards = FirstRewardEvents(0)
        self.ep = {"step": 0, "ret_raw": 0.0, "ret_clip": 0.0}
        self.stack = np.zeros((cfg.screen_size, cfg.screen_size, cfg.stack_size), np.uint8)
        self.action = 0
        self.last_chunk_add = 0
        self.last_ckpt_time = time.time()
        self.last_ckpt_step = -1
        self.next_model_step = 0
        self.pending_after_horizon = None   # None | "select" | "begin_episode" (work skipped at the horizon cutoff)
        self._wall_mark = None              # wall_train_s accounting (informational; D15 fix)
        self._logs = {}            # metric log name -> list of encoded lines not yet written
        self._log_pending = {}     # name -> bytes in self._logs[name]
        self._log_good = {}        # name -> file size after this process's last successful write (None: not yet read)
        self._log_dirty = set()    # names written since their last fsync

    # ------------------------------------------------------------ logging
    def log(self, name, rec):
        line = (json.dumps(rec, default=float) + "\n").encode()
        if name not in self._logs:
            self._logs[name], self._log_pending[name] = [], 0
        self._logs[name].append(line)
        self._log_pending[name] += len(line)
        if self._log_pending[name] >= LOG_BUFFER_BYTES:
            self._write_log(name, fsync=False)

    def _write_log(self, name, fsync):
        """Append the pending lines of one metric log, retrying transient storage errors (checklist 0.23).
        Each attempt first truncates the file back to the size after the last successful write, which removes a partial
        line left by a failed attempt, and then writes all pending lines again. The file is owned by this trainer
        (one trainer per run directory), so nothing else appends to it."""
        path = os.path.join(self.mdir, name)
        data = b"".join(self._logs.get(name, ()))
        if not data and not (fsync and name in self._log_dirty):
            return
        good = self._log_good.get(name)

        def once():
            nonlocal good
            fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o666)
            try:
                size = os.fstat(fd).st_size
                if good is None:
                    good = size                          # first write in this process: append after existing content
                elif size != good:
                    os.ftruncate(fd, good)               # drop a partial line from a failed attempt
                view, off = memoryview(data), 0
                while off < len(view):
                    off += os.pwrite(fd, view[off:], good + off)
                if fsync:
                    os.fsync(fd)
            finally:
                os.close(fd)

        retry_transient(once, f"log {path}")
        self._log_good[name] = good + len(data)
        self._logs[name], self._log_pending[name] = [], 0
        if fsync:
            self._log_dirty.discard(name)
        elif data:
            self._log_dirty.add(name)

    def flush_logs(self):
        for name in list(self._logs):
            self._write_log(name, fsync=True)

    def log_offsets(self):
        self.flush_logs()
        return {n: os.path.getsize(os.path.join(self.mdir, n)) if os.path.exists(os.path.join(self.mdir, n)) else 0
                for n in LOGS}

    # ------------------------------------------------------------ agent pieces
    def push(self, obs):
        # In-place shift (same result as np.roll(-1) then overwrite; O1 in optimization_log.md).
        self.stack[..., :-1] = self.stack[..., 1:]
        self.stack[..., -1] = obs

    def _new_behavior_counters(self, started):
        """greedy_changed_by_bonus is None (not 0) for mean-behavior controls: the quantity is undefined there."""
        return {"random_actions": 0, "greedy_actions": 0,
                "greedy_changed_by_bonus": 0 if self.cfg.behavior == "upper_tail" else None,
                "counters_started_env_step": int(started)}

    def select_action(self):
        """Reference action selection. The epsilon draw comes first (random(), then integers() on the random branch);
        behavior scores consume no RNG. Non-random actions use the training behavior scores (upper-tail amendment §6):
        "mean" = exactly the mean action values; "upper_tail" = S, with the mean argmax from the same forward pass
        counted in greedy_changed_by_bonus. np.argmax keeps first-index tie-breaking."""
        eps = epsilon_at(self.c["training_steps"], self.cfg)
        if self.act_rng.random() <= eps:
            self.c["random_actions"] += 1
            return int(self.act_rng.integers(0, self.env.num_actions))
        self.c["greedy_actions"] += 1
        if self.cfg.behavior == "mean":
            q = self.learner.behavior_scores(self.state["online"], self.stack[None])
            return int(np.argmax(np.asarray(q)[0]))
        sc, q = self.learner.behavior_and_mean(self.state["online"], self.stack[None])
        a, a_mean = int(np.argmax(np.asarray(sc)[0])), int(np.argmax(np.asarray(q)[0]))
        self.c["greedy_changed_by_bonus"] += int(a != a_mean)
        return a

    def train_check(self):
        cfg, c = self.cfg, self.c
        if self.replay.add_count > cfg.min_replay_history:
            if c["training_steps"] % cfg.update_period == 0:
                idx = self.replay.sample_indices(self.replay_rng, cfg.batch_size)
                s, a, r, s2, t = self.replay.gather(idx)
                alpha = np.float32(self.norm.alpha())
                n = c["updates"] + 1
                diag = n % cfg.diag_every_updates == 0
                heavy = n % cfg.diag_heavy_every_updates == 0
                self.state, m = self.learner.train_step(self.state, (s, a, r, s2, t), alpha, diag=diag, heavy=heavy)
                c["updates"] = n
                c["sampled_transitions"] += cfg.batch_size
                if c["first_update_training_step"] is None:
                    c["first_update_training_step"] = c["training_steps"]
                    c["first_update_env_step"] = c["env_steps"]
                if diag:
                    rec = {k: v for k, v in to_py(jax.device_get(m)).items()}
                    rec.update(updates=n, env_steps=c["env_steps"], training_steps=c["training_steps"],
                               denominator=self.norm.denominator())
                    self.log("train_diag.jsonl", rec)
            if c["training_steps"] % cfg.target_update_period == 0:
                self.state = self.learner.sync_target(self.state)
                c["target_copies"] += 1
                if c["first_target_copy_training_step"] is None:
                    c["first_target_copy_training_step"] = c["training_steps"]
        c["training_steps"] += 1

    # Frame-storage hooks (host replay here; fastpath.FusedRun keeps frames on the device).
    def gather_host(self, idx):
        return self.replay.gather(idx)

    def frames_for_chunk(self):
        return self.replay.frames

    def frames_buffer_for_restore(self):
        return self.replay.frames

    def frames_restored(self, buf):
        pass

    def train_and_act(self, select=True):
        """Dopamine order: train-check (update / target copy), then select the next action. Overridden by the
        fused device path (fastpath.py), which performs the same decisions in one device call."""
        self.train_check()
        if select:
            self.action = self.select_action()

    def begin_episode(self):
        obs = self.env.reset()
        self.stack.fill(0)
        self.push(obs)
        self.ep = {"step": 0, "ret_raw": 0.0, "ret_clip": 0.0}
        self.train_and_act(select=True)

    # ------------------------------------------------------------ models / checkpoints
    def save_model(self, step):
        """Lightweight model for evaluation and probes: online + target params and the current normalizer scale."""
        import flax.serialization as fs
        blob = fs.msgpack_serialize({"online": jax.device_get(self.state["online"]),
                                     "target": jax.device_get(self.state["target"])})
        path = os.path.join(self.model_dir, f"model-{step:010d}.msgpack")
        atomic_write_bytes(path, blob)
        atomic_write_json(path + ".json", {
            "env_steps": step, "counters": dict(self.c), "denominator": self.norm.denominator(),
            "alpha": self.norm.alpha(), "config_hash": self.cfg.config_hash(), "git_commit": self.git_commit,
            "impl": self.impl, "time": time.time(), "job": os.environ.get("SLURM_JOB_ID"),
            **behavior_fields(self.cfg)})

    def _account_wall(self):
        """Add the loop's wall time since the last mark to counters.wall_train_s (informational; never read by
        learning). Fixes D15: the completed study initialized this counter and never incremented it."""
        now = time.time()
        if self._wall_mark is not None:
            self.c["wall_train_s"] += now - self._wall_mark
        self._wall_mark = now

    def write_checkpoint(self, reason):
        self._account_wall()
        t0 = time.time()
        rp = self.replay
        _, chunk_s, chunk_bytes = self.ckpt.write_chunk(self.frames_for_chunk(), rp.capacity, self.last_chunk_add,
                                                        rp.add_count)
        self.last_chunk_add = rp.add_count
        state = {
            "learner": jax.device_get(self.state), "counters": dict(self.c), "ep": dict(self.ep),
            "stack": self.stack.copy(), "action": self.action,
            "act_rng": self.act_rng.bit_generator.state, "replay_rng": self.replay_rng.bit_generator.state,
            "env": self.env.get_state(), "norm": self.norm.state_dict(),
            "step_stats": self.step_stats.state_dict(), "frame_stats": self.frame_stats.state_dict(),
            "next_model_step": self.next_model_step, "log_offsets": self.log_offsets(),
            "pending_after_horizon": self.pending_after_horizon, "horizon": self.cfg.total_env_steps,
            "coverage": self.coverage.state_dict(), "first_reward_events": self.first_rewards.state_dict(),
            "config_hash": self.cfg.config_hash(), "git_commit": self.git_commit,
        }
        self.c["checkpoints"] += 1
        state["counters"]["checkpoints"] = self.c["checkpoints"]
        path = self.ckpt.write_generation(self.c["env_steps"], state, rp.meta_state())
        self.ckpt.prune()
        dt = time.time() - t0
        self.c["wall_ckpt_s"] += dt
        self.last_ckpt_time = time.time()
        self.last_ckpt_step = self.c["env_steps"]
        self.log("events.jsonl", {"event": "checkpoint", "reason": reason, "env_steps": self.c["env_steps"],
                                  "path": os.path.basename(path), "seconds": dt, "chunk_seconds": chunk_s,
                                  "chunk_bytes": chunk_bytes, "time": time.time()})
        self.flush_logs()

    def restore(self):
        gens = self.ckpt.generations(verify=True)
        if not gens:
            return False
        env_steps, path, comp = gens[0]
        state, meta = self.ckpt.load_generation(path)
        mig = None
        if state["config_hash"] != self.cfg.config_hash():
            # Only the explicit, recorded horizon migration is accepted (raises otherwise; no global bypass).
            mig = migration.check(self.cfg, self.dir, state, meta, gen_path=path)
        self.ckpt.discard_chunks_after(int(meta["add_count"]))
        self.replay.load_meta_state(meta)
        buf = self.frames_buffer_for_restore()
        self.ckpt.load_frames(buf, self.replay.capacity, self.replay.add_count, self.cfg.screen_size)
        self.frames_restored(buf)
        self.last_chunk_add = self.replay.add_count
        self.state = jax.device_put(state["learner"])
        self.c = dict(state["counters"])
        restored_step = int(self.c["env_steps"])
        init_diag = []
        if any(k not in self.c for k in BEHAVIOR_COUNTERS):
            # Checkpoint written before the behavior counters existed: count from here and record the window.
            for k, v in self._new_behavior_counters(restored_step).items():
                self.c.setdefault(k, v)
            self.c["counters_started_env_step"] = restored_step
            init_diag.append("behavior_counters")
        if state.get("coverage") is not None:
            self.coverage.load_state_dict(state["coverage"], restored_env_step=restored_step)
        else:
            self.coverage = CoverageProxy(restored_step)
            init_diag.append("coverage")
        if state.get("first_reward_events") is not None:
            self.first_rewards.load_state_dict(state["first_reward_events"])
        else:
            self.first_rewards = FirstRewardEvents(restored_step)
            init_diag.append("first_reward_events")
        self.ep, self.stack, self.action = dict(state["ep"]), state["stack"], state["action"]
        self.act_rng.bit_generator.state = state["act_rng"]
        self.replay_rng.bit_generator.state = state["replay_rng"]
        self.env.set_state(state["env"])
        self.norm.load_state_dict(state["norm"])
        self.step_stats.load_state_dict(state["step_stats"])
        self.frame_stats.load_state_dict(state["frame_stats"])
        self.next_model_step = state["next_model_step"]
        self.last_ckpt_step = int(state["counters"]["env_steps"])    # never rewrite the restored generation (audit B4)
        self.pending_after_horizon = (mig["pending_after_horizon"] if mig is not None
                                      else state.get("pending_after_horizon"))
        offsets = dict(state["log_offsets"])
        for name in LOGS:
            # A log the checkpoint's code did not write (coverage.jsonl before the upper-tail amendment): anything in
            # it was written after this checkpoint by a discarded lineage.
            offsets.setdefault(name, 0)
        for name, off in offsets.items():                   # drop records from steps that will be redone
            p = os.path.join(self.mdir, name)
            if os.path.exists(p) and os.path.getsize(p) > off:
                with open(p, "r+b") as fh:
                    fh.truncate(off)
            self._log_good.pop(name, None)                 # the next write re-reads the file size
        self.c["restarts"] += 1
        if init_diag:
            self.log("events.jsonl", {"event": "diagnostics_started", "parts": init_diag, "env_steps": restored_step,
                                      "time": time.time()})
        if mig is not None:
            self.c["restarts"] -= 1          # a horizon migration is a continuation, not a restart after interruption
            self.log("events.jsonl", dict(mig, event="config_migration", time=time.time(),
                                          job=os.environ.get("SLURM_JOB_ID"), host=socket.gethostname()))
            if not os.path.exists(os.path.join(self.dir, "config.json")):
                self.write_config_json(migrated_from=mig)
            return True
        self.log("events.jsonl", {"event": "restart", "from_generation": os.path.basename(path), "impl": self.impl,
                                  "env_steps": env_steps, "restarts": self.c["restarts"],
                                  "job": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(),
                                  "time": time.time()})
        return True

    # ------------------------------------------------------------ main loop
    def liveness(self, t_start, steps_start):
        dt = time.time() - t_start
        rec = {"time": time.time(), "env_steps": self.c["env_steps"], "updates": self.c["updates"],
               "episodes": self.c["episodes"], "frames": self.env.frames, "denominator": self.norm.denominator(),
               "steps_per_s_attempt": (self.c["env_steps"] - steps_start) / max(dt, 1e-9),
               "job": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(), "pid": os.getpid(),
               "restarts": self.c["restarts"], "checkpoints": self.c["checkpoints"],
               "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
               "cpu_user_s": resource.getrusage(resource.RUSAGE_SELF).ru_utime}
        atomic_write_json(os.path.join(self.dir, "liveness.json"), rec)

    def maybe_build_probe(self):
        """Common per-game probe: built once by the C51 seed-1 run from its own replay at the first probe point,
        with a separate RNG; it never touches training state. Other runs of the game read the same file."""
        cfg = self.cfg
        # Only the PLAIN c51 seed-1 run builds the probe: with two architectures, a second eligible builder would
        # race on the same file (scope amendment; decision D-X11).
        # Upper-tail runs never build it: the probe must come from the mean-behavior control's replay (audit UT-I-1).
        if not (cfg.method == "c51" and cfg.seed == 1 and cfg.arch == "plain" and cfg.behavior == "mean"
                and self.c["env_steps"] == cfg.probe_every_env_steps):
            return
        root = os.path.join(os.path.dirname(self.dir), "probes")
        os.makedirs(root, exist_ok=True)
        path = os.path.join(root, f"{cfg.game}.npz")
        if os.path.exists(path):
            return
        rng = np.random.default_rng(seed_key("ars-probe", cfg.game))
        idx = self.replay.sample_indices(rng, 1024)
        s, a, r, s2, t = self.gather_host(idx)
        import io
        bio = io.BytesIO()
        np.savez_compressed(bio, state=s, action=a, reward=r, next_state=s2, terminal=t, indices=idx,
                            provenance=json.dumps({"run_id": cfg.run_id, "env_steps": self.c["env_steps"],
                                                   "add_count": self.replay.add_count,
                                                   "rng": "seed_key('ars-probe', game)", "n": 1024,
                                                   "config_hash": cfg.config_hash(), "git_commit": self.git_commit}))
        atomic_write_bytes(path, bio.getvalue())
        self.log("events.jsonl", {"event": "probe_built", "path": path, "env_steps": self.c["env_steps"],
                                  "time": time.time()})

    def end_of_step_bookkeeping(self):
        cfg, c = self.cfg, self.c
        self.maybe_build_probe()
        if c["env_steps"] >= self.next_model_step and self.next_model_step <= cfg.total_env_steps:
            self.save_model(self.next_model_step)
            if self.next_model_step % cfg.probe_every_env_steps == 0:
                self.log("reward_stats.jsonl", {"env_steps": c["env_steps"], "agent_step": self.step_stats.summary(),
                                                "frame": self.frame_stats.summary(), "frames": self.env.frames})
                cov = self.coverage.take_window(c["env_steps"], cfg.probe_every_env_steps)
                self.log("coverage.jsonl", {
                    "env_steps": c["env_steps"], "proxy": COVERAGE_LABEL, **cov,
                    "coverage_started_env_step": self.coverage.started_env_step,
                    "first_reward_events": dict(self.first_rewards.first),
                    "first_reward_events_started_env_step": self.first_rewards.started_env_step,
                    **{k: c[k] for k in BEHAVIOR_COUNTERS + ("counters_started_env_step",)}})
            self.next_model_step += cfg.probe_every_env_steps
        if (c["env_steps"] % cfg.ckpt_every_env_steps == 0 or time.time() - self.last_ckpt_time > cfg.ckpt_every_seconds
                or self.stop_flag):
            self.write_checkpoint("signal" if self.stop_flag else "schedule")

    def run(self, max_env_steps=None):
        cfg = self.cfg
        total = cfg.total_env_steps if max_env_steps is None else min(max_env_steps, cfg.total_env_steps)
        started = getattr(self, "_started", False)   # a second run() call in one process continues in place
        if not started:
            from .locks import acquire
            acquire(self.dir, "trainer")     # exactly one trainer per run directory (audit B1)
        # Outputs of a discarded lineage are quarantined by run_pack before any process of this run starts
        # (recovery.py); doing it here again would race the evaluation worker (audit B2).
        resumed = False if started else self.restore()
        if not started:
            # One line per process start (fresh or restored): the code version of every segment of this run's lineage
            # (deep review 2, F-D2.1; config.json records only the first segment). Never truncated by restore.
            with open(os.path.join(self.dir, "code_segments.jsonl"), "a") as fh:
                fh.write(json.dumps({"time": time.time(), "git_commit": self.git_commit, "impl": self.impl,
                                     "job": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(),
                                     "env_steps": self.c["env_steps"], "resumed": bool(resumed)}) + "\n")
        self._started = True
        c = self.c                      # bind after restore (restore replaces the counter dict)
        if not resumed and not started:
            self.write_config_json()
            self.save_model(0)
            self.next_model_step = cfg.probe_every_env_steps
            self.begin_episode()
        if self.pending_after_horizon is not None and c["env_steps"] < cfg.total_env_steps:
            # Continuation past an earlier horizon: do exactly the work the uninterrupted loop did at that step.
            kind, self.pending_after_horizon = self.pending_after_horizon, None
            if kind == "select":
                self.action = self.select_action()
            elif kind == "begin_episode":
                self.begin_episode()
            else:
                raise RuntimeError(f"unknown pending_after_horizon {kind!r}")
            self.log("events.jsonl", {"event": "horizon_continuation", "work": kind, "env_steps": c["env_steps"],
                                      "training_steps": c["training_steps"], "action": self.action,
                                      "time": time.time()})
        self._wall_mark = time.time()
        t_start, steps_start, last_live = time.time(), c["env_steps"], 0.0
        while c["env_steps"] < total and not self.stop_flag:
            prev_frame = self.stack[..., -1].copy()
            obs, r, game_over, life_lost = self.env.step(self.action)
            c["env_steps"] += 1
            self.coverage.add(obs)                       # discovery measures: read-only, no RNG
            self.first_rewards.add(r, c["env_steps"])
            self.ep["step"] += 1
            self.ep["ret_raw"] += r
            self.ep["ret_clip"] += float(np.clip(r, -1.0, 1.0))
            self.step_stats.add(r)
            cap = self.ep["step"] >= cfg.max_episode_steps
            seg_end = game_over or life_lost or cap
            cause = "game_over" if game_over else ("truncation" if cap else "life_loss")
            old_d = self.norm.denominator()
            new_d = self.norm.observe(r, seg_end, cause, c["env_steps"])
            if seg_end:
                c["segments_ended"] += 1
            if new_d != old_d:
                self.log("events.jsonl", dict(self.norm.events[-1], event="scale_change",
                                              updates=c["updates"], time=time.time()))
            if game_over or cap:
                self.replay.add(prev_frame, self.action, r, terminal=game_over, episode_end=True)
                c["episodes"] += 1
                self.log("episodes.jsonl", {"env_steps": c["env_steps"], "episode": c["episodes"],
                                            "length": self.ep["step"], "return_raw": self.ep["ret_raw"],
                                            "return_clipped": self.ep["ret_clip"],
                                            "termination": "game_over" if game_over else "truncation",
                                            "frames": self.env.frames, "time": time.time()})
                if c["env_steps"] < cfg.total_env_steps:     # an early (test) stop still prepares the next step
                    self.begin_episode()
                else:
                    self.pending_after_horizon = "begin_episode"
            else:
                self.push(obs)
                self.replay.add(prev_frame, self.action, r, terminal=False)
                more = c["env_steps"] < cfg.total_env_steps
                self.train_and_act(select=more)
                if not more:
                    self.pending_after_horizon = "select"
            self.end_of_step_bookkeeping()
            now = time.time()
            if now - last_live >= 30:
                self.liveness(t_start, steps_start)
                last_live = now
        self._account_wall()
        if self.stop_flag and self.last_ckpt_step != c["env_steps"]:
            self.write_checkpoint("signal")         # the signal arrived after this step's bookkeeping (audit B5)
        if c["env_steps"] >= cfg.total_env_steps:
            if self.last_ckpt_step != c["env_steps"]:
                self.write_checkpoint("final")
            atomic_write_json(os.path.join(self.dir, "TRAIN_DONE"), {"counters": c, "time": time.time()})
        self.liveness(t_start, steps_start)
        self.flush_logs()
        return c

    def write_config_json(self, migrated_from=None):
        cfg = self.cfg
        atomic_write_json(os.path.join(self.dir, "config.json"),
                          {"config": cfg.to_dict(), "config_hash": cfg.config_hash(), "git_commit": self.git_commit,
                           "impl": self.impl, "versions": versions(), "rom_md5": rom_md5(cfg.game),
                           "action_meanings": self.env.action_meanings(), "num_actions": self.env.num_actions,
                           "eval_points": EVAL_POINTS,
                           "final_eval_points": {str(k): v for k, v in FINAL_EVAL_POINTS.items()},
                           "param_counts": self.learner.param_counts(self.state["online"]),
                           "migrated_from": migrated_from, **behavior_fields(cfg)})

    def handle_signal(self, signum, frame):  # noqa: ARG002
        self.stop_flag = True
        self.stop_reason = signal.Signals(signum).name


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arch", default="plain", choices=("plain", "layernorm"))
    ap.add_argument("--behavior", default="mean", choices=("mean", "upper_tail"))
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--env-steps", type=int, default=None, help="stop early (tests); config horizon unchanged")
    ap.add_argument("--override", default="{}", help="JSON config overrides (tests only)")
    ap.add_argument("--git-commit", default=os.environ.get("ARS_GIT_COMMIT", "unknown"))
    ap.add_argument("--impl", default="ref", choices=("ref", "fused"))
    a = ap.parse_args(argv)
    cfg = Config(game=a.game, method=a.method, seed=a.seed, arch=a.arch, behavior=a.behavior,
                 **json.loads(a.override))
    if a.impl == "fused":
        from .fastpath import FusedRun
        run = FusedRun(cfg, a.run_root, a.git_commit)
    else:
        run = Run(cfg, a.run_root, a.git_commit)
    for s in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(s, run.handle_signal)
    c = run.run(a.env_steps)
    print(json.dumps({"run_id": cfg.run_id, "counters": c, "stop": run.stop_reason}, default=float))
    return 143 if run.stop_flag and c["env_steps"] < cfg.total_env_steps else 0


if __name__ == "__main__":
    sys.exit(main())
