"""The batched network policy used by `states` and `rollouts` (project.md §6.7 item 3).

A policy object has
- `set_task(t)`: the task id of the current game (mta-spec §1 order);
- `dispatch(obs) -> handle`: start the forward pass on uint8 obs (B, 84, 84, 4); JAX dispatch is asynchronous, so
  the caller can step emulators while the GPU works;
- `fetch(handle) -> (actions (B,) int32, values (B,) float64)`: greedy action of the acting head and the base
  head's mean at that action (see `readers.HeadReader.policy_values`);
- `outputs(obs) -> {head: float64 array}`: every head's raw output, for the predictions at the saved states.

`JaxPolicy` wraps a network `apply(params, obs, task) -> dict`; `FnPolicy` wraps a NumPy function (tests).
"""
from __future__ import annotations

import numpy as np


class JaxPolicy:
    """Jitted greedy policy of a network. One compilation per batch size (callers use a few fixed sizes)."""

    def __init__(self, apply, params, reader, task: int = 0):
        import jax
        import jax.numpy as jnp

        self.reader = reader
        self.params = jax.device_put(params)
        self._pv = jax.jit(lambda p, o, t: reader.policy_values(apply(p, o, t), jnp))
        self._out = jax.jit(apply)
        self._tasks = {}
        self.task = int(task)
        self._jnp = jnp

    def set_task(self, t: int) -> None:
        self.task = int(t)
        self._tasks = {}

    def _task_vec(self, b: int):
        v = self._tasks.get(b)
        if v is None:
            v = self._tasks[b] = self._jnp.full((b,), self.task, self._jnp.int32)
        return v

    def dispatch(self, obs: np.ndarray):
        return self._pv(self.params, obs, self._task_vec(obs.shape[0]))

    def fetch(self, handle):
        a, v = handle
        return np.asarray(a, dtype=np.int32), np.asarray(v, dtype=np.float64)

    def outputs(self, obs: np.ndarray) -> dict:
        out = self._out(self.params, obs, self._task_vec(obs.shape[0]))
        return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


class FnPolicy:
    """Policy from a NumPy function `outputs_fn(obs, task) -> {head: array}` and a HeadReader (no JAX)."""

    def __init__(self, outputs_fn, reader, task: int = 0):
        self.fn = outputs_fn
        self.reader = reader
        self.task = int(task)

    def set_task(self, t: int) -> None:
        self.task = int(t)

    def dispatch(self, obs: np.ndarray):
        a, v = self.reader.policy_values(self.fn(obs, self.task), np)
        return np.asarray(a, np.int32), np.asarray(v, np.float64)

    def fetch(self, handle):
        return handle

    def outputs(self, obs: np.ndarray) -> dict:
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.fn(obs, self.task).items()}
