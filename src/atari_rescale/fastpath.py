"""Optimized, semantically equivalent training path (optimization candidates C1 + C2; optimization_log.md).

C1: replay frames live on the GPU (uint8 [capacity, 84, 84]); the host keeps only replay metadata and samples indices
    with the same validity rules and RNG stream as the reference path. Each step uploads at most 4 rows.
C2: one jitted device call per agent step applies pending frame writes, then (if scheduled) the update on the
    device-gathered minibatch, then (if scheduled) the hard target copy, then (if the action is greedy) the greedy
    action of the current stack with the updated parameters. Order and inputs are those of Run.train_check followed
    by Run.select_action; only the place where the arithmetic runs changes. Greedy actions use the training behavior
    scores (learner._behavior_scores / _behavior_actions; upper-tail amendment §8), never evaluation or targets.
Equivalence: tests/ars/test_fastpath.py compares states, actions, counters and parameters with the reference path.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np

from .replay import ReplayBuffer
from .train import Run, epsilon_at, to_py

SMALL_WRITES = 4    # bucket for steps with a device call (at most 4 rows since the previous call)
BIG_WRITES = 64     # bucket for batched writes while no device call is needed (random actions, no update)


class _DeviceRows:
    """Read-only view used by the checkpoint chunk writer: frames[positions] -> host uint8 array."""

    def __init__(self, run):
        self.run = run

    def __getitem__(self, key):
        return np.asarray(jax.device_get(self.run.dframes[key]))


class FusedRun(Run):
    def __init__(self, cfg, run_root, git_commit="unknown"):
        super().__init__(cfg, run_root, git_commit)
        self.impl = "fused"
        self.replay = ReplayBuffer(cfg.replay_capacity, cfg.stack_size, cfg.screen_size, store_frames=False)
        self.dframes = jnp.zeros((cfg.replay_capacity, cfg.screen_size, cfg.screen_size), jnp.uint8)
        self._offs = jnp.arange(-(cfg.stack_size - 1), 2)
        self._zero_frame = np.zeros((cfg.screen_size, cfg.screen_size), np.uint8)
        self._dev = jax.jit(self._device_step, donate_argnums=(1,),
                            static_argnames=("do_update", "want_q", "diag", "heavy"))
        self._dev_q = jax.jit(self._device_q, donate_argnums=(1,))
        self._dev_w = jax.jit(self._device_w, donate_argnums=(0,))

    # ------------------------------------------------------------ device step
    def _device_step(self, state, dframes, wrows, wframes, idx, act, rew, term, alpha, stack, sync,
                     do_update, want_q, diag, heavy):
        dframes = dframes.at[wrows].set(wframes, mode="drop")      # masked rows carry index == capacity
        metrics = {}
        if do_update:
            k = self.cfg.stack_size
            rows = (idx[:, None] + self._offs[None, :]) % self.cfg.replay_capacity
            f = dframes[rows]                                          # [B, k+1, H, W]
            s = jnp.moveaxis(f[:, :k], 1, -1)
            s2 = jnp.moveaxis(f[:, 1:], 1, -1)
            state, metrics = self.learner._train_step(state, (s, act, rew, s2, term), alpha, diag=diag, heavy=heavy)
        state = {"online": state["online"], "opt": state["opt"],
                 "target": jax.tree_util.tree_map(lambda o, t: jnp.where(sync, o, t), state["online"], state["target"])}
        a, chg = jnp.int32(-1), jnp.bool_(False)
        if want_q:
            a, chg = self._greedy(state["online"], stack)
        return state, dframes, a, chg, metrics

    def _greedy(self, online, stack):
        """Greedy training action from the behavior scores (upper-tail amendment §6, §8) and, for upper-tail runs,
        whether it differs from the mean argmax of the same forward pass. "mean": exactly argmax _q_values."""
        if self.cfg.behavior == "mean":
            return jnp.argmax(self.learner._behavior_scores(online, stack[None])[0]).astype(jnp.int32), jnp.bool_(False)
        a_s, a_m = self.learner._behavior_actions(online, stack[None])
        return a_s[0], a_s[0] != a_m[0]

    def _device_q(self, online, dframes, wrows, wframes, stack):
        dframes = dframes.at[wrows].set(wframes, mode="drop")
        a, chg = self._greedy(online, stack)
        return dframes, a, chg

    @staticmethod
    def _device_w(dframes, wrows, wframes):
        return dframes.at[wrows].set(wframes, mode="drop")

    def _writes(self, size=None):
        cap = self.cfg.replay_capacity
        pw = self.replay.pending_writes
        if size is None:
            size = SMALL_WRITES if len(pw) <= SMALL_WRITES else BIG_WRITES
        assert len(pw) <= size, len(pw)
        rows = np.full(size, cap, np.int32)
        frames = np.zeros((size, self.cfg.screen_size, self.cfg.screen_size), np.uint8)
        for j, (row, fr) in enumerate(pw):
            rows[j] = row
            frames[j] = self._zero_frame if fr is None else fr
        self.replay.pending_writes = []
        return rows, frames

    def flush_writes(self):
        while self.replay.pending_writes:
            keep = self.replay.pending_writes[BIG_WRITES:]
            self.replay.pending_writes = self.replay.pending_writes[:BIG_WRITES]
            rows, frames = self._writes(BIG_WRITES)
            self.dframes = self._dev_w(self.dframes, rows, frames)
            self.replay.pending_writes = keep

    # ------------------------------------------------------------ agent
    def train_and_act(self, select=True):
        cfg, c = self.cfg, self.c
        b = cfg.batch_size
        do_update = sync = False
        idx = np.zeros(b, np.int32)
        act = np.zeros(b, np.int32)
        rew = np.zeros(b, np.float32)
        term = np.zeros(b, np.bool_)
        alpha = np.float32(1.0)
        diag = heavy = False
        if self.replay.add_count > cfg.min_replay_history:
            if c["training_steps"] % cfg.update_period == 0:
                do_update = True
                idx = self.replay.sample_indices(self.replay_rng, b).astype(np.int32)
                act, rew, term = self.replay.action[idx], self.replay.reward[idx], self.replay.terminal[idx]
                alpha = np.float32(self.norm.alpha())
                n = c["updates"] + 1
                diag = n % cfg.diag_every_updates == 0
                heavy = n % cfg.diag_heavy_every_updates == 0
            sync = c["training_steps"] % cfg.target_update_period == 0
        ts_at_check = c["training_steps"]
        c["training_steps"] += 1
        want_q = False
        rand_action = None
        if select:
            eps = epsilon_at(c["training_steps"], cfg)
            if self.act_rng.random() <= eps:
                rand_action = int(self.act_rng.integers(0, self.env.num_actions))
            else:
                want_q = True
        a, m, chg = None, None, None
        if do_update or sync:
            if len(self.replay.pending_writes) > SMALL_WRITES:
                self.flush_writes()
            rows, frames = self._writes(SMALL_WRITES)
            self.state, self.dframes, a, chg, m = self._dev(
                self.state, self.dframes, rows, frames, idx, act, rew, term, alpha, self.stack, np.bool_(sync),
                do_update=do_update, want_q=want_q, diag=diag, heavy=heavy)
        elif want_q:
            if len(self.replay.pending_writes) > SMALL_WRITES:
                self.flush_writes()
            rows, frames = self._writes(SMALL_WRITES)
            self.dframes, a, chg = self._dev_q(self.state["online"], self.dframes, rows, frames, self.stack)
        elif len(self.replay.pending_writes) > BIG_WRITES - SMALL_WRITES:
            self.flush_writes()                       # no device work needed this step: batch the frame uploads
        if do_update:
            c["updates"] += 1
            c["sampled_transitions"] += b
            if c["first_update_training_step"] is None:
                c["first_update_training_step"] = ts_at_check
                c["first_update_env_step"] = c["env_steps"]
            if diag:
                rec = dict(to_py(jax.device_get(m)))
                rec.update(updates=c["updates"], env_steps=c["env_steps"], training_steps=ts_at_check,
                           denominator=self.norm.denominator())
                self.log("train_diag.jsonl", rec)
        if sync:
            c["target_copies"] += 1
            if c["first_target_copy_training_step"] is None:
                c["first_target_copy_training_step"] = ts_at_check
        if select:
            if want_q:
                c["greedy_actions"] += 1
                if self.cfg.behavior == "upper_tail":
                    a_h, chg_h = jax.device_get((a, chg))         # one device-to-host read (audit UT-I-8)
                    self.action = int(a_h)
                    c["greedy_changed_by_bonus"] += int(bool(chg_h))
                else:
                    self.action = int(a)
            else:
                self.action = rand_action
                c["random_actions"] += 1

    # ------------------------------------------------------------ frame hooks
    def gather_host(self, idx):
        self.flush_writes()
        cap, k = self.cfg.replay_capacity, self.cfg.stack_size
        rows = (idx[:, None] + np.arange(-(k - 1), 2)[None, :]) % cap
        f = np.asarray(jax.device_get(self.dframes[rows]))
        return (np.moveaxis(f[:, :k], 1, -1), self.replay.action[idx], self.replay.reward[idx],
                np.moveaxis(f[:, 1:], 1, -1), self.replay.terminal[idx])

    def frames_for_chunk(self):
        self.flush_writes()
        return _DeviceRows(self)

    def frames_buffer_for_restore(self):
        return np.zeros((self.cfg.replay_capacity, self.cfg.screen_size, self.cfg.screen_size), np.uint8)

    def frames_restored(self, buf):
        # Free the initial zero buffer first: holding both (2 x 7 GB per run) during restore exhausted a 48 GB GPU
        # when three packed runs restored at once (continuation validation, 2026-11-28).
        self.dframes.delete()
        self.dframes = None
        self.dframes = jax.device_put(buf)
        self.replay.pending_writes = []
