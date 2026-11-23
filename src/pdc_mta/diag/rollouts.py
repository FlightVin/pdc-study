"""K rollouts from every saved state with the network's greedy policy (project.md §6.7 items 3 and 5).

What one rollout is (see `targets.py` for the bookkeeping): restore a saved state into an ALE instance, then act
greedily with the acting head (the first action is the greedy one at the saved stack), sticky actions 0.25, until
the first d = 1 (life loss or game over; mta-spec §1) or `horizon` agent steps. The result is the full-return GT
sample and, for k = 1..L, the level-k GT sample.

How it runs:
- Emulators live in `n_workers` processes (one per CPU core). Each worker owns S slots in each of two groups; a slot
  is one ALE instance (`AtariEnv`) with its own seed, so every rollout draws its sticky actions from its own stream
  (`cloneState` excludes the RNG; `AtariEnv.restore` primes the previous action). A slot runs its worker's jobs one
  after another; jobs (state i, rollout k) are dealt to workers round-robin.
- Frame stacks, actions, values and alive flags sit in shared memory. The main process runs the network: per agent
  step one jitted forward per group over that group's live slots (padded to a power-of-two fraction of the group
  size, to bound recompilations). While the GPU computes one group, the workers step the other.
- Episode time limit: rollouts do not apply the 27,000-step limit (mta-spec §1 treats it as a truncation with
  d = 0, so the network's target is the return of the continuing game).
  # SPEC-QUESTION: the spec does not say how a rollout treats the 27,000-step limit; chosen: ignore it (above).
"""
from __future__ import annotations

import dataclasses
import gc
import multiprocessing as mp
import os
import time
from collections import deque
from multiprocessing import shared_memory

import numpy as np

from .ale_env import N_ACTIONS, STICKY, task_id
from .targets import GAMMA, Accumulator

OBS_SHAPE = (84, 84, 4)


@dataclasses.dataclass(frozen=True)
class RolloutConfig:
    K: int = 100                 # rollouts per state
    horizon: int = 500           # agent steps
    n_levels: int = 8            # L: level-k GT for k = 1..L
    gamma: float = GAMMA
    sticky: float = STICKY
    # SPEC-QUESTION: "greedy policy" read literally as epsilon = 0 (`--eps-rollout`); the first action is always greedy
    eps: float = 0.0
    seed: int = 0


def _seed(*parts) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0] & 0x7FFFFFFF)


def _arrays(bufs, N):
    out = []
    for g in range(2):
        b = bufs[g]
        out.append(dict(
            obs=np.ndarray((N,) + OBS_SHAPE, np.uint8, buffer=b["obs"].buf),
            act=np.ndarray((N,), np.int32, buffer=b["act"].buf),
            val=np.ndarray((N,), np.float64, buffer=b["val"].buf),
            alive=np.ndarray((N,), np.uint8, buffer=b["alive"].buf),
        ))
    return out


_SIZES = dict(obs=(OBS_SHAPE, np.uint8), act=((), np.int32), val=((), np.float64), alive=((), np.uint8))


# ----------------------------------------------------------------------------------------------------------------------
# Worker process
# ----------------------------------------------------------------------------------------------------------------------
def _worker_main(conn, w: int, S: int, N: int, names) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import cv2

    cv2.setNumThreads(1)
    from .ale_env import AtariEnv, make_ale

    bufs = []
    for g in range(2):
        d = {}
        for k in _SIZES:
            # The parent owns and unlinks the segments. Spawned workers share the parent's resource tracker, whose
            # registry is a set, so attaching here registers nothing new and needs no unregister.
            d[k] = shared_memory.SharedMemory(name=names[g][k])
        bufs.append(d)
    arr = _arrays(bufs, N)
    lo = w * S
    envs = accs = slot_job = slot_forced = queue = results = states = None
    prev_a = switches = None  # per job: last action taken and the number of action changes (H6 follow check)
    cfg = gbar = None
    rngs = None

    def start(g, s):
        i = lo + s
        if queue:
            item = queue.popleft()  # (job, state index) or (job, state index, forced first action)
            job, si = item[0], item[1]
            slot_forced[g][s] = item[2] if len(item) > 2 else None
            st = states[si]
            envs[g][s].restore(st[0], st[1], st[2], st[3], st[4])
            accs[g][s] = Accumulator(gbar, cfg.horizon, cfg.n_levels, cfg.gamma)
            slot_job[g][s] = job
            if cfg.eps > 0:
                rngs[g][s] = np.random.default_rng([cfg.seed, job, 11])
            arr[g]["alive"][i] = 1
        else:
            slot_job[g][s] = None
            arr[g]["alive"][i] = 0

    try:
        while True:
            msg = conn.recv()
            kind = msg[0]
            if kind == "step":
                g = msg[1]
                a_arr, v_arr = arr[g]["act"], arr[g]["val"]
                for s in range(S):
                    job = slot_job[g][s]
                    if job is None:
                        continue
                    i = lo + s
                    acc = accs[g][s]
                    acc.value(v_arr[i])
                    a = int(a_arr[i])
                    if acc.t == 0:
                        if slot_forced[g][s] is not None:   # action-value rollouts: the first action is given
                            a = int(slot_forced[g][s])
                        a0 = a
                        results.setdefault(job, [None])[0] = a0
                        switches[job] = 0
                    elif cfg.eps > 0 and rngs[g][s].random() < cfg.eps:
                        a = int(rngs[g][s].integers(N_ACTIONS))
                    if acc.t > 0 and a != prev_a[job]:
                        switches[job] += 1
                    prev_a[job] = a
                    res = envs[g][s].step(a)
                    if acc.step(res.reward, res.life_loss, res.game_over):
                        results[job] = (results[job][0], acc.ret, acc.levels.copy(), acc.t, acc.end_code, switches[job])
                        start(g, s)
                conn.send(("ok",))
            elif kind == "game":
                _, game, states, jobs, cfg, gbar, t_id = msg
                envs = [[AtariEnv(game, ale=make_ale(game, _seed(cfg.seed, t_id, w, g, s), cfg.sticky),
                                  sticky=cfg.sticky, max_episode_steps=None, stack_out=arr[g]["obs"][lo + s])
                         for s in range(S)] for g in range(2)]
                accs = [[None] * S for _ in range(2)]
                slot_job = [[None] * S for _ in range(2)]
                slot_forced = [[None] * S for _ in range(2)]
                rngs = [[None] * S for _ in range(2)]
                queue = deque(jobs)
                results = {}
                prev_a, switches = {}, {}
                for s in range(S):          # interleave the groups so both stay equally full (overlap)
                    for g in range(2):
                        start(g, s)
                conn.send(("ready",))
            elif kind == "results":
                conn.send(("results", results))
                envs = accs = None
            elif kind == "close":
                break
            else:
                raise ValueError(kind)
    finally:
        envs = accs = arr = None      # drop every view of the shared buffers before closing them
        gc.collect()
        for d in bufs:
            for shm in d.values():
                try:
                    shm.close()
                except BufferError:
                    pass
        conn.close()


# ----------------------------------------------------------------------------------------------------------------------
# Main side
# ----------------------------------------------------------------------------------------------------------------------
class EmulatorPool:
    """Worker processes and shared memory for `n_workers` x `slots_per_worker` slots in each of two groups."""

    def __init__(self, n_workers: int, slots_per_worker: int):
        self.P = int(n_workers)
        self.S = int(slots_per_worker)
        self.N = self.P * self.S
        self._shm = []
        names = []
        bufs = []
        for g in range(2):
            d, nm = {}, {}
            for k, (shape, dt) in _SIZES.items():
                nbytes = int(np.prod((self.N,) + shape)) * np.dtype(dt).itemsize
                shm = shared_memory.SharedMemory(create=True, size=max(nbytes, 1))
                self._shm.append(shm)
                d[k] = shm
                nm[k] = shm.name
            bufs.append(d)
            names.append(nm)
        self.arr = _arrays(bufs, self.N)
        for g in range(2):
            self.arr[g]["alive"][:] = 0
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for w in range(self.P):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker_main, args=(child, w, self.S, self.N, names), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)

    def _all(self, msg, expect):
        for c in self.conns:
            c.send(msg)
        out = []
        for c in self.conns:
            r = c.recv()
            assert r[0] == expect, r
            out.append(r)
        return out

    def load_game(self, game, states, jobs_per_worker, cfg, gbar, t_id):
        for c, jobs in zip(self.conns, jobs_per_worker):
            c.send(("game", game, states, jobs, cfg, gbar, t_id))
        for c in self.conns:
            r = c.recv()
            assert r[0] == "ready", r

    def step(self, g):
        self._all(("step", g), "ok")

    def collect(self) -> dict:
        res = {}
        for r in self._all(("results",), "results"):
            res.update(r[1])
        return res

    def close(self):
        for c, p in zip(self.conns, self.procs):
            try:
                c.send(("close",))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        self.arr = None
        gc.collect()
        for shm in self._shm:
            try:
                shm.close()
            except BufferError:   # a caller still holds a view; the segment is unlinked anyway
                pass
            shm.unlink()
        self._shm = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _bucket(n: int, N: int) -> int:
    b = N
    while b // 2 >= n and b // 2 >= max(N // 8, 1):
        b //= 2
    return b


def run_rollouts(pool: EmulatorPool, game: str, states: dict, policy, gbar: float, cfg: RolloutConfig,
                 first_actions=None) -> dict:
    """K rollouts from each saved state of one game. Returns arrays over (state, rollout):

    With `first_actions` (a sequence of A actions; action-value mode, owner H6 2026-11-22) each state gets K
    rollouts per listed action: the first action is that action (sticky actions still apply), then the greedy
    policy. The rollout axis is then (A * K), ordered action-major: column a * K + k is rollout k of action a.

    returns (n, K) full-return GT samples (normalised units); levels (n, K, L) level-k GT samples; length (n, K) agent
    steps taken; end (n, K) 0 horizon / 1 life loss / 2 game over; a0 (n, K) first action; plus timing:
    agent_steps, seconds, fetch_seconds (main waiting for the GPU), step_seconds (main waiting for the workers).
    """
    t_id = task_id(game)
    policy.set_task(t_id)
    n = len(states["state"])
    K, L = cfg.K, cfg.n_levels
    if first_actions is not None:
        first_actions = [int(x) for x in first_actions]
        K = len(first_actions) * cfg.K
    payload = [(states["state"][i], states["obs"][i], int(states["lives"][i]), int(states["prev_action"][i]),
                int(states["step"][i])) for i in range(n)]
    if first_actions is None:
        jobs = [(j, j // K) for j in range(n * K)]
    else:  # j = i * K + a_idx * cfg.K + k
        jobs = [(j, j // K, first_actions[(j % K) // cfg.K]) for j in range(n * K)]
    t0 = time.perf_counter()
    pool.load_game(game, payload, [jobs[w::pool.P] for w in range(pool.P)], cfg, float(gbar), t_id)
    t_load = time.perf_counter() - t0

    arr, N = pool.arr, pool.N

    def dispatch(g):
        idx = np.flatnonzero(arr[g]["alive"])
        if idx.size == 0:
            return None
        if idx.size == N:
            return idx, policy.dispatch(arr[g]["obs"])
        x = np.zeros((_bucket(idx.size, N),) + OBS_SHAPE, np.uint8)
        x[: idx.size] = arr[g]["obs"][idx]
        return idx, policy.dispatch(x)

    steps = 0
    t_fetch = t_step = 0.0
    t1 = time.perf_counter()
    h = [dispatch(0), dispatch(1)]
    while h[0] is not None or h[1] is not None:
        for g in (0, 1):
            if h[g] is None:
                continue
            idx, handle = h[g]
            ta = time.perf_counter()
            a, v = policy.fetch(handle)
            tb = time.perf_counter()
            arr[g]["act"][idx] = a[: idx.size]
            arr[g]["val"][idx] = v[: idx.size]
            pool.step(g)
            tc = time.perf_counter()
            t_fetch += tb - ta
            t_step += tc - tb
            steps += idx.size
            h[g] = dispatch(g)
    seconds = time.perf_counter() - t1
    res = pool.collect()
    assert len(res) == n * K, (len(res), n * K)
    out = dict(returns=np.zeros((n, K)), levels=np.zeros((n, K, L)), length=np.zeros((n, K), np.int32),
               end=np.zeros((n, K), np.int8), a0=np.zeros((n, K), np.int32), switches=np.zeros((n, K), np.int32))
    for j, (a0, G, lv, T, code, sw) in res.items():
        i, k = divmod(j, K)
        out["a0"][i, k] = a0
        out["returns"][i, k] = G
        out["levels"][i, k] = lv
        out["length"][i, k] = T
        out["end"][i, k] = code
        out["switches"][i, k] = sw
    out.update(agent_steps=int(steps), seconds=float(seconds), fetch_seconds=float(t_fetch),
               step_seconds=float(t_step), load_seconds=float(t_load))
    return out
