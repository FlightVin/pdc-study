"""Atari environments of Phase 2 (mta-spec §1; project.md §6.1, R-P3).

One envpool pool per (run, game), stepped asynchronously: `send` to every pool, then `recv` from every pool, so the
pools step in parallel threads and (in the overlapped step mode of train.py) while the GPU runs the update.

Per game, every joint step yields exactly one transition:
- frame stack of 4, built here, zero-padded at the start of each game, NOT reset on a life loss;
- d = 1 on a life loss (`info["lives"]` decreases; the game continues) and on game over (then reset);
- truncation at `max_episode_steps` agent steps: d = 0, then reset;
- rewards raw (no clipping).
envpool resets a finished env on the NEXT step call (that call ignores its action and returns the reset frame with
`elapsed_step == 0`). `recv` performs that reset step at once for every finished game, so the state returned for the
next joint step is the first state of the new game, and a reset never costs the game an agent step.

`t_in_game` (tig) of a state is the number of agent steps since the reset of its game (0 for the reset state). The
replay uses it to rebuild stacks: frame j steps back belongs to the same game iff j <= tig.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np

H = W = 84
STACK = 4


def train_seed(run_seed: int, task: int, start_step: int = 0) -> int:
    """envpool seed of the training pool of (run, game); a resume at start_step gets fresh, deterministic games."""
    return int((1000 * run_seed + task + 1_000_003 * start_step) % (2 ** 31 - 1))


def eval_seed(run_seed: int, task: int, eval_index: int) -> int:
    """envpool seed of an evaluation pool; env i of the pool uses seed + i (envpool), i < 10 per task."""
    return int((1_000_000_000 + 100_000 * eval_index + 1000 * run_seed + 10 * task) % (2 ** 31 - 1))


EVAL_CONDITION_INDEX = {None: 0, "sticky_on": 0, "sticky_off": 1}


def eval_seed_dms(run_seed: int, game: str, eval_index: int, condition=None) -> int:
    """Study 3 (project.md §13; owner amendment A2): envpool seed of the evaluation pool of (run seed, game,
    evaluation index, condition).

    Episode i (0..9) of the pool runs in env i, which envpool seeds with this seed + i (verified in
    tests/pmt/test_dms_core.py). So the episode seed is eval_seed_dms(run_seed, game, eval_index, condition) + episode,
    a fixed function of (run seed, game, eval index, condition, episode). Condition index c: sticky_on 0, sticky_off 1.
    The game enters through its index in the fixed 26-game list config.GAMES (not through its task id, which is 0 for
    every single-game run). Distinct for run seeds < 2000, 26 games, eval index < 100, 2 conditions, episode < 50.
    """
    from .config import GAMES

    g = GAMES.index(game)
    c = EVAL_CONDITION_INDEX[condition]
    return int((1_200_000_000 + 1_000_003 * int(run_seed) + 10_007 * g + 100 * int(eval_index) + 50 * c)
               % (2 ** 31 - 1))


EVAL_SEED_RULE_DMS = ("episode seed = (1200000000 + 1000003 * run_seed + 10007 * GAMES.index(game) + 100 * eval_index"
                      " + 50 * c) % (2**31 - 1) + episode, with c = 0 for sticky_on and 1 for sticky_off; the envpool "
                      "pool seed is the value for episode 0 and env i gets pool seed + i")


def make_pool(game: str, seed: int, num_envs: int, max_episode_steps: int, cfg=None, num_threads: int = 1):
    """One envpool pool of `num_envs` copies of `game` with the settings of mta-spec §1."""
    import envpool

    c = cfg
    return envpool.make(
        f"{game}-v5", env_type="gymnasium", num_envs=num_envs, batch_size=num_envs, num_threads=num_threads,
        seed=int(seed), frame_skip=getattr(c, "frame_skip", 4), gray_scale=True, img_height=H, img_width=W,
        stack_num=1, noop_max=getattr(c, "noop_max", 1),
        repeat_action_probability=getattr(c, "sticky", 0.25), full_action_space=True, use_fire_reset=False,
        episodic_life=False, reward_clip=False, max_episode_steps=int(max_episode_steps))


def push_frame(stack: np.ndarray, frame: np.ndarray) -> None:
    """In place: drop the oldest frame (index 0), append `frame` as the newest (index 3). stack (..., 84, 84, 4)."""
    stack[..., :-1] = stack[..., 1:].copy()
    stack[..., -1] = frame


def reset_stack(stack: np.ndarray, frame: np.ndarray) -> None:
    """In place: zero padding before the game start, `frame` as the newest frame."""
    stack[...] = 0
    stack[..., -1] = frame


@dataclasses.dataclass
class StepOut:
    """Result of one joint step for R runs x G games. Arrays are (R, G) unless stated."""

    reward: np.ndarray       # float32 raw reward r_t
    done: np.ndarray         # bool d_t: life loss or game over
    game_over: np.ndarray    # bool
    truncated: np.ndarray    # bool: time limit reached without game over (d = 0)
    life_loss: np.ndarray    # bool
    frame: np.ndarray        # uint8 (R, G, 84, 84): newest frame of the NEXT state s_{t+1}
    tig: np.ndarray          # int32: t_in_game of s_{t+1} (0 after a reset)
    stack: np.ndarray        # uint8 (R, G, 84, 84, 4): stack of s_{t+1} (a copy)
    ended: list              # [(run, task, game return, game length, "over" | "trunc")]
    env_seconds: float = 0.0


class TrainEnvs:
    """R runs x G games, one envpool pool per (run, game) with one env each."""

    def __init__(self, cfg, seeds, start_step: int = 0, max_episode_steps: int | None = None):
        self.cfg = cfg
        self.games = tuple(cfg.games)
        self.R, self.G = len(seeds), len(self.games)
        mes = int(max_episode_steps if max_episode_steps is not None else cfg.max_episode_steps)
        self.pools = [[make_pool(g, train_seed(s, i, start_step), 1, mes, cfg, cfg.env_threads)
                       for i, g in enumerate(self.games)] for s in seeds]
        n = self.pools[0][0].action_space.n
        assert all(p.action_space.n == 18 for row in self.pools for p in row), "full 18-action set expected"
        self.n_actions = int(n)
        shape = (self.R, self.G)
        self.stack = np.zeros(shape + (H, W, STACK), np.uint8)
        self.tig = np.zeros(shape, np.int32)
        self.lives = np.zeros(shape, np.int64)
        self.ep_return = np.zeros(shape, np.float64)
        self.ep_len = np.zeros(shape, np.int64)
        self._zero_act = np.zeros(1, np.int32)
        self._env_id = np.zeros(1, np.int32)

    def _all(self):
        for r in range(self.R):
            for g in range(self.G):
                yield r, g, self.pools[r][g]

    def reset(self):
        """Start a game in every pool. Returns (frame (R, G, 84, 84), tig (R, G), stack (R, G, 84, 84, 4))."""
        for _, _, p in self._all():
            p.async_reset()
        frames = np.zeros((self.R, self.G, H, W), np.uint8)
        for r, g, p in self._all():
            o, _, _, _, info = p.recv()
            frames[r, g] = o[0, 0]
            self.lives[r, g] = int(info["lives"][0])
            assert int(info["elapsed_step"][0]) == 0
        self.tig[:] = 0
        self.ep_return[:] = 0.0
        self.ep_len[:] = 0
        reset_stack(self.stack, frames)
        return frames, self.tig.copy(), self.stack.copy()

    def send(self, actions: np.ndarray) -> None:
        """actions (R, G) int: one action per (run, game). Non-blocking."""
        a = np.asarray(actions, np.int32)
        for r, g, p in self._all():
            p.send(a[r, g:g + 1], self._env_id)

    def recv(self) -> StepOut:
        """Collect the joint step started by `send` (blocks until every pool has stepped)."""
        t0 = time.perf_counter()
        R, G = self.R, self.G
        rew = np.zeros((R, G), np.float32)
        game_over = np.zeros((R, G), bool)
        trunc = np.zeros((R, G), bool)
        life_loss = np.zeros((R, G), bool)
        frames = np.zeros((R, G, H, W), np.uint8)
        ended = []
        finished = []
        for r, g, p in self._all():
            o, rr, te, tr, info = p.recv()
            rew[r, g] = rr[0]
            lives = int(info["lives"][0])
            go = bool(te[0]) or ("terminated" in info and bool(info["terminated"][0]))  # audit 3 row 12
            game_over[r, g] = go
            trunc[r, g] = bool(tr[0]) and not go
            life_loss[r, g] = (lives < self.lives[r, g]) and not go
            self.lives[r, g] = lives
            frames[r, g] = o[0, 0]
            self.ep_return[r, g] += float(rr[0])
            self.ep_len[r, g] += 1
            assert int(info["elapsed_step"][0]) == self.tig[r, g] + 1, "envpool step count out of sync"
            if go or trunc[r, g]:
                ended.append((r, g, float(self.ep_return[r, g]), int(self.ep_len[r, g]), "over" if go else "trunc"))
                finished.append((r, g))
        # Reset step for every finished game: envpool ignores the action and returns the reset frame.
        for r, g in finished:
            self.pools[r][g].send(self._zero_act, self._env_id)
        for r, g in finished:
            o, _, _, _, info = self.pools[r][g].recv()
            assert int(info["elapsed_step"][0]) == 0, "expected an envpool auto-reset"
            frames[r, g] = o[0, 0]
            self.lives[r, g] = int(info["lives"][0])
        done = game_over | life_loss
        push_frame(self.stack, frames)
        self.tig += 1
        for r, g in finished:  # basic indexing: views, so the resets act in place
            reset_stack(self.stack[r, g], frames[r, g])
            self.tig[r, g] = 0
            self.ep_return[r, g] = 0.0
            self.ep_len[r, g] = 0
        return StepOut(reward=rew, done=done, game_over=game_over, truncated=trunc, life_loss=life_loss,
                       frame=frames, tig=self.tig.copy(), stack=self.stack.copy(), ended=ended,
                       env_seconds=time.perf_counter() - t0)

    def step(self, actions: np.ndarray) -> StepOut:
        self.send(actions)
        return self.recv()

    def close(self):
        for _, _, p in self._all():
            try:
                p.close()
            except Exception:  # noqa: BLE001  (envpool pools without close())
                pass
        self.pools = []


@dataclasses.dataclass
class EvalResult:
    """Per (run, task, game i) results of one evaluation; arrays (R, G, n)."""

    score: np.ndarray        # raw game score
    length: np.ndarray       # agent steps
    truncated: np.ndarray    # bool: ended by the step cap
    traj: list               # per (r, g, i): dict(q (T,), r (T,), d (T,)) when record=True, else []
    seconds: float


def pool_eval_seed(cfg, run_seed: int, task: int, eval_index: int, condition=None) -> int:
    """Pool seed of an evaluation pool: study-2 `eval_seed` by default; `eval_seed_dms` under the study-3 schedule."""
    if getattr(cfg, "eval_schedule", "every") == "dms":
        return eval_seed_dms(run_seed, tuple(cfg.games)[task], eval_index, condition)
    assert condition in (None, "sticky_on"), "evaluation conditions other than sticky_on need the dms seed rule"
    return eval_seed(run_seed, task, eval_index)


class _ConditionCfg:
    """cfg seen by the evaluation pools of a condition: every attribute of cfg, except `sticky` (owner amendment A2)."""

    def __init__(self, cfg, condition):
        from .config import condition_sticky

        self._cfg = cfg
        self.sticky = condition_sticky(cfg, condition)

    def __getattr__(self, name):
        return getattr(self._cfg, name)


def run_eval(cfg, seeds, eval_index: int, policy, record: bool = True, n_games: int | None = None,
             max_steps: int | None = None, condition=None) -> EvalResult:
    """Play `n_games` (10) games per task and run, one game per env, with `policy`.

    policy(stack (R, G*n, 84, 84, 4) uint8, task (G*n,) int32) -> (actions (R, G*n) int, q_taken (R, G*n) float):
    epsilon-greedy with eps = 0.001 is the policy's job. q_taken is the acting value Q(s_t, a_t) used for the value
    bias. Each env stops counting after its first game (game over, or truncation at `max_steps` agent steps).
    condition (owner amendment A2): None (study 2) or a config.EVAL_CONDITIONS name; it sets the pools' sticky-action
    probability and enters the pool seed. Everything else is identical across conditions.
    """
    n = int(n_games or cfg.eval_games)
    ms = int(max_steps or cfg.eval_max_steps)
    games = tuple(cfg.games)
    R, G = len(seeds), len(games)
    t_start = time.perf_counter()
    pool_cfg = _ConditionCfg(cfg, condition) if condition is not None else cfg
    pools = [[make_pool(gm, pool_eval_seed(cfg, s, i, eval_index, condition), n, ms, pool_cfg, num_threads=min(n, 2))
              for i, gm in enumerate(games)] for s in seeds]
    env_ids = np.arange(n, dtype=np.int32)
    stack = np.zeros((R, G, n, H, W, STACK), np.uint8)
    lives = np.zeros((R, G, n), np.int64)
    active = np.ones((R, G, n), bool)
    score = np.zeros((R, G, n), np.float64)
    length = np.zeros((R, G, n), np.int64)
    truncated = np.zeros((R, G, n), bool)
    qs, rs, ds = [], [], []  # per step (R, G, n)
    for row in pools:
        for p in row:
            p.async_reset()
    for r in range(R):
        for g in range(G):
            o, _, _, _, info = pools[r][g].recv()
            idx = np.asarray(info["env_id"])
            st = stack[r, g, idx]  # fancy indexing copies: update, then write back
            reset_stack(st, o[:, 0])
            stack[r, g, idx] = st
            lives[r, g, idx] = info["lives"]
    task = np.repeat(np.arange(G, dtype=np.int32), n)
    while active.any():
        a, q = policy(stack.reshape(R, G * n, H, W, STACK), task)
        a = np.asarray(a, np.int32).reshape(R, G, n)
        q = np.asarray(q, np.float32).reshape(R, G, n)
        for r in range(R):
            for g in range(G):
                pools[r][g].send(a[r, g], env_ids)
        rew = np.zeros((R, G, n), np.float32)
        dflag = np.zeros((R, G, n), bool)
        for r in range(R):
            for g in range(G):
                o, rr, te, tr, info = pools[r][g].recv()
                idx = np.asarray(info["env_id"])
                lv = np.asarray(info["lives"])
                te, tr, rr = np.asarray(te), np.asarray(tr), np.asarray(rr, np.float32)
                act = active[r, g, idx]
                rew[r, g, idx] = np.where(act, rr, 0.0)
                ll = (lv < lives[r, g, idx]) & ~te
                dflag[r, g, idx] = act & (te | ll)
                score[r, g, idx] += np.where(act, rr, 0.0)
                length[r, g, idx] += act
                truncated[r, g, idx] |= act & tr & ~te
                lives[r, g, idx] = lv
                fin = act & (te | tr)
                active[r, g, idx] = act & ~fin
                st = stack[r, g, idx]
                push_frame(st, o[:, 0])
                stack[r, g, idx] = st
        if record:
            qs.append(q)
            rs.append(rew)
            ds.append(dflag)
    for row in pools:
        for p in row:
            try:
                p.close()
            except Exception:  # noqa: BLE001
                pass
    traj = []
    if record:
        Q, Rw, D = np.stack(qs, -1), np.stack(rs, -1), np.stack(ds, -1)  # (R, G, n, T)
        for r in range(R):
            for g in range(G):
                for i in range(n):
                    T = int(length[r, g, i])
                    traj.append(dict(run=r, task=g, game=i, q=Q[r, g, i, :T], r=Rw[r, g, i, :T], d=D[r, g, i, :T],
                                     truncated=bool(truncated[r, g, i])))
    return EvalResult(score=score, length=length, truncated=truncated, traj=traj,
                      seconds=time.perf_counter() - t_start)
