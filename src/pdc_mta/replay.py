"""Replay of Phase 2 (mta-spec §3; project.md §6.1, §6.3): per-game ring buffers on the GPU, frames stored once.

Layout (one run; train.py vmaps every function over K packed runs). Time index tau = 0, 1, 2, ... counts joint steps
since the replay started; it maps to ring slot tau % N. All G games advance together (one transition per game per
joint step), so one counter `count` (= transitions written per game) serves every game.

    frames (G, N, 84, 84) uint8   newest frame of s_tau (single frames; stacks are rebuilt at sample time)
    act    (G, N) int32           a_tau
    rew    (G, N) float32         raw r_tau
    done   (G, N) bool            d_tau (life loss or game over)
    tig    (G, N) int32           t_in_game of s_tau (0 at a game start)
    count  () int32

Stack of s_sigma: frames sigma-3 .. sigma (oldest first, newest last on the channel axis); frame sigma-j is replaced by
zeros when j > tig[sigma] (zero padding at the game start, mta-spec §1).

Validity of a start tau for an n-step window (n = 3 for training samples, n = L for probe windows): the slot is
written and not overwritten, its stack frames are still in the buffer, and for every j = 1..n either a d = 1 occurred
at tau .. tau+j-1 (the rest of the window is masked) or s_{tau+j} is written and belongs to the same game
(tig[tau+j] == tig[tau] + j). Truncations (and resumes, which restart the games) break the game without d = 1, so the
last n transitions before them are never sampled; nothing else is excluded.

Return normalisation (mta-spec §3) is applied at sample time: r~ = r * 8 / max(Gbar_game, 1e-3), with Gbar passed in
by the caller (train.py keeps it on the host).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

H = W = 84
STACK = 4


class ReplayState(NamedTuple):
    frames: jnp.ndarray
    act: jnp.ndarray
    rew: jnp.ndarray
    done: jnp.ndarray
    tig: jnp.ndarray
    count: jnp.ndarray


def init(n_games: int, capacity: int) -> ReplayState:
    G, N = n_games, capacity
    return ReplayState(frames=jnp.zeros((G, N, H, W), jnp.uint8), act=jnp.zeros((G, N), jnp.int32),
                       rew=jnp.zeros((G, N), jnp.float32), done=jnp.zeros((G, N), bool),
                       tig=jnp.zeros((G, N), jnp.int32), count=jnp.zeros((), jnp.int32))


def nbytes(n_games: int, capacity: int) -> int:
    return n_games * capacity * (H * W + 4 + 4 + 1 + 4)


def store(rs: ReplayState, frame, tig, act, rew, done) -> ReplayState:
    """Write one transition per game at slot count % N. frame (G, 84, 84) is the newest frame of s_t."""
    N = rs.frames.shape[1]
    s = rs.count % N
    upd = jax.lax.dynamic_update_slice_in_dim
    return ReplayState(
        frames=upd(rs.frames, frame[:, None].astype(jnp.uint8), s, axis=1),
        act=upd(rs.act, act[:, None].astype(jnp.int32), s, axis=1),
        rew=upd(rs.rew, rew[:, None].astype(jnp.float32), s, axis=1),
        done=upd(rs.done, done[:, None].astype(bool), s, axis=1),
        tig=upd(rs.tig, tig[:, None].astype(jnp.int32), s, axis=1),
        count=rs.count + 1)


def valid(rs: ReplayState, g, tau, n: int):
    """Validity of window starts (see module docstring). g, tau int arrays of equal shape -> bool array."""
    N = rs.tig.shape[1]
    count = rs.count
    lo = jnp.maximum(count - N, 0)
    tig0 = rs.tig[g, tau % N]
    ok = (tau >= lo) & (tau < count) & (tau - jnp.minimum(tig0, STACK - 1) >= lo)
    masked = jnp.zeros_like(ok)
    for j in range(1, n + 1):
        masked = masked | rs.done[g, (tau + j - 1) % N]
        s = tau + j
        avail = (s < count) & (rs.tig[g, s % N] == tig0 + j)
        ok = ok & (masked | avail)
    return ok


def valid_np(tig: np.ndarray, done: np.ndarray, count: int, g, tau, n: int) -> np.ndarray:
    """NumPy copy of `valid` for host-side use (probe windows) and tests. tig, done (G, N)."""
    N = tig.shape[1]
    g, tau = np.asarray(g), np.asarray(tau, np.int64)
    lo = max(count - N, 0)
    tig0 = tig[g, tau % N]
    ok = (tau >= lo) & (tau < count) & (tau - np.minimum(tig0, STACK - 1) >= lo)
    masked = np.zeros_like(ok)
    for j in range(1, n + 1):
        masked = masked | done[g, (tau + j - 1) % N]
        s = tau + j
        avail = (s < count) & (tig[g, s % N] == tig0 + j)
        ok = ok & (masked | avail)
    return ok


def stratified_games(key, n_games: int, per_game: int, extra: int):
    """Game of each batch row: per_game rows per game (in task order), then `extra` games without replacement."""
    base = jnp.repeat(jnp.arange(n_games, dtype=jnp.int32), per_game)
    if extra == 0:
        return base
    perm = jax.random.permutation(key, n_games)[:extra].astype(jnp.int32)
    return jnp.concatenate([base, perm])


def sample_starts(rs: ReplayState, key, g, n: int, candidates: int):
    """Uniform valid start per row: draw `candidates` uniform written slots, keep the first valid one.

    Returns (tau (B,), n_invalid (): rows with no valid candidate, which keep their first candidate; the probability
    is below 1e-15 per row once the buffer holds >= 1,600 transitions per game).
    """
    N = rs.tig.shape[1]
    lo = jnp.maximum(rs.count - N, 0)
    span = jnp.maximum(rs.count - lo, 1)
    B = g.shape[0]
    cand = lo + jax.random.randint(key, (B, candidates), 0, span)
    ok = valid(rs, jnp.broadcast_to(g[:, None], cand.shape), cand, n)
    first = jnp.argmax(ok, axis=1)
    tau = jnp.take_along_axis(cand, first[:, None], axis=1)[:, 0]
    return tau, jnp.sum(~jnp.any(ok, axis=1))


def _stacks(fr, tg, newest):
    """Stacks with the newest frame at column `newest` of fr (B, F, 84, 84); zero frames older than tig."""
    f = fr[:, newest - STACK + 1:newest + 1]                           # (B, 4, 84, 84) oldest -> newest
    t = tg[:, newest]
    back = jnp.arange(STACK - 1, -1, -1)                              # frame c is (3 - c) steps back
    keep = back[None, :] <= t[:, None]
    f = jnp.where(keep[:, :, None, None], f, jnp.zeros((), f.dtype))
    return jnp.transpose(f, (0, 2, 3, 1))                             # (B, 84, 84, 4)


def stack_at(rs: ReplayState, g, sigma):
    """Rebuilt stacks of states s_sigma (B,) of games g (B,) -> (B, 84, 84, 4) uint8."""
    N = rs.frames.shape[1]
    slots = (sigma[:, None] + jnp.arange(-(STACK - 1), 1)) % N
    fr = rs.frames[g[:, None], slots]
    tg = rs.tig[g[:, None], slots]
    return _stacks(fr, tg, STACK - 1)


def window_rewards(rs: ReplayState, g, tau, n: int, gbar, reward_scale: float, gbar_floor: float):
    """(rew (B, n) normalised and zeroed after the first d, done (B, n) cumulative, raw (B, n))."""
    N = rs.rew.shape[1]
    sl = (tau[:, None] + jnp.arange(n)) % N
    raw = rs.rew[g[:, None], sl]
    d = rs.done[g[:, None], sl].astype(jnp.float32)
    dcum = jax.lax.cummax(d, axis=1)
    alive = jnp.concatenate([jnp.ones_like(dcum[:, :1]), 1.0 - dcum[:, :-1]], axis=1)
    scale = reward_scale / jnp.maximum(gbar[g], gbar_floor)
    return raw * scale[:, None] * alive, dcum, raw


def gather_batch(rs: ReplayState, g, tau, gbar, cfg) -> dict:
    """The batch contract of the learning core for starts tau of games g.

    obs0/obs1/obs3 uint8 (B, 84, 84, 4) at s_tau, s_tau+1, s_tau+3; act0 int32; task int32 (= g);
    rew (B, 3) float32 r~_tau..r~_tau+2 (zero after the first d); done (B, 3) float32 (cumulative: 1 from the first
    d on). Masked observations (after a d) hold whatever the ring slot holds.
    """
    N = rs.frames.shape[1]
    n = cfg.n_step
    offs = jnp.arange(-(STACK - 1), n + 1)                              # tau-3 .. tau+n
    slots = (tau[:, None] + offs) % N
    fr = rs.frames[g[:, None], slots]                                   # (B, n+4, 84, 84)
    tg = rs.tig[g[:, None], slots]
    obs0 = _stacks(fr, tg, STACK - 1)
    obs1 = _stacks(fr, tg, STACK)
    obsn = _stacks(fr, tg, STACK - 1 + n)
    rew, done, _ = window_rewards(rs, g, tau, n, gbar, cfg.reward_scale, cfg.gbar_floor)
    return dict(obs0=obs0, act0=rs.act[g, tau % N], task=g.astype(jnp.int32), rew=rew, done=done, obs1=obs1,
                obs3=obsn)


def sample(rs: ReplayState, key, gbar, cfg):
    """Stratified batch (mta-spec §3, R-P9). Returns (batch, info) with info = {"tau", "n_invalid"}."""
    kg, kt = jax.random.split(key)
    g = stratified_games(kg, cfg.n_games, cfg.per_game, cfg.extra_per_batch)
    tau, n_bad = sample_starts(rs, kt, g, cfg.n_step, cfg.sample_candidates)
    return gather_batch(rs, g, tau, gbar, cfg), dict(tau=tau, n_invalid=n_bad)


# ----------------------------------------------------------------------------------------------- probe windows
def draw_probe_windows(tig: np.ndarray, done: np.ndarray, count: int, n_windows: int, L: int, seed: int):
    """Fixed probe windows of L + 1 states per game (project.md §6.8), drawn once, uniform without replacement.

    tig, done: host copies (G, N). Returns (tau (G, P) int64 time indices, mask (G, P) bool); P = n_windows; a game
    with fewer valid starts fills its rows with all of them and masks the rest.
    """
    G, N = tig.shape
    rng = np.random.default_rng(seed)
    lo = max(count - N, 0)
    taus = np.zeros((G, n_windows), np.int64)
    mask = np.zeros((G, n_windows), bool)
    cand = np.arange(lo, count, dtype=np.int64)
    for g in range(G):
        ok = valid_np(tig, done, count, np.full(cand.shape, g), cand, L)
        v = cand[ok]
        k = min(n_windows, v.size)
        pick = np.sort(rng.choice(v, size=k, replace=False)) if k else v[:0]
        taus[g, :k] = pick
        mask[g, :k] = True
    return taus, mask


def probe_still_valid(count: int, capacity: int, taus: np.ndarray, L: int) -> np.ndarray:
    """Windows whose slots have not been overwritten since they were drawn (relevant only after the ring wraps)."""
    lo = max(count - capacity, 0)
    return taus - (STACK - 1) >= lo


def gather_window(rs: ReplayState, g, tau, L: int, gbar, cfg) -> dict:
    """Probe-window contents for starts tau (B,) of games g (B,).

    obs (B, L+1, 84, 84, 4) stacks of s_tau..s_tau+L; act (B, L) stored a_tau..a_tau+L-1; rew (B, L) normalised
    r~ (zero after the first d); done (B, L) cumulative d.
    """
    N = rs.frames.shape[1]
    offs = jnp.arange(-(STACK - 1), L + 1)
    slots = (tau[:, None] + offs) % N
    fr = rs.frames[g[:, None], slots]
    tg = rs.tig[g[:, None], slots]
    obs = jnp.stack([_stacks(fr, tg, STACK - 1 + k) for k in range(L + 1)], axis=1)
    act = rs.act[g[:, None], (tau[:, None] + jnp.arange(L)) % N]
    rew, done, _ = window_rewards(rs, g, tau, L, gbar, cfg.reward_scale, cfg.gbar_floor)
    return dict(obs=obs, act=act, rew=rew, done=done)


# ----------------------------------------------------------------------------------------------- host copies
def host_arrays(rs: ReplayState) -> dict:
    """Host copies of the small arrays (everything but frames)."""
    return dict(act=np.asarray(rs.act), rew=np.asarray(rs.rew), done=np.asarray(rs.done), tig=np.asarray(rs.tig),
                count=int(rs.count))
