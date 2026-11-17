"""Atari via envpool. One pool per arm, holding one env per seed: env seed of seed s is ENV_SEED0 + s in every
pool, so arms with the same seed see the same environment stream (paired). Seeds in one job must be consecutive.
Settings follow Machado et al. 2018 / Dopamine (spec §4): sticky 0.25, no life-loss terminal, no fire reset,
minimal action set, 84x84 gray, max-pool, frame skip 4, 27,000-step truncation (envpool reports it as
truncated, not terminated; tests/test_envs.py). Frame stacking is done here (zero-padded at episode start).
"""
import numpy as np

MAX_EP_STEPS = 27000
ENV_SEED0 = 1
EVAL_SEED0 = 100001


def make_pool(game, seed0, n, sticky=0.25, max_steps=MAX_EP_STEPS):
    import envpool
    return envpool.make(
        f"{game}-v5", env_type="gymnasium", num_envs=n, batch_size=n, num_threads=n, seed=int(seed0),
        stack_num=1, frame_skip=4, gray_scale=True, img_height=84, img_width=84,
        noop_max=1, episodic_life=False, zero_discount_on_life_loss=False, reward_clip=False,
        repeat_action_probability=float(sticky), use_fire_reset=False, full_action_space=False,
        use_inter_area_resize=True, max_episode_steps=int(max_steps))


class Envs:
    """Learners are ordered seed-major: learner i = (arm i % n_arms, seed index i // n_arms)."""

    def __init__(self, game, n_arms, seeds, sticky=0.25, stack=4, eval_mode=False, max_steps=MAX_EP_STEPS):
        assert list(seeds) == list(range(seeds[0], seeds[0] + len(seeds))), "seeds must be consecutive"
        self.S, self.na = len(seeds), n_arms
        s0 = (EVAL_SEED0 if eval_mode else ENV_SEED0) + seeds[0]
        self.pools = [make_pool(game, s0, self.S, sticky, max_steps) for _ in range(n_arms)]
        self.n = n_arms * self.S
        self.stack = stack
        self.n_actions = self.pools[0].action_space.n
        self.obs = np.zeros((self.n, 84, 84, stack), np.uint8)
        self.ep_ret = np.zeros(self.n)
        self.ep_len = np.zeros(self.n, np.int64)
        self.ids = np.arange(self.S, dtype=np.int32)
        for p in self.pools:
            p.async_reset()
        for a, p in enumerate(self.pools):
            o, _, _, _, info = p.recv()
            for j, e in enumerate(info["env_id"]):
                self._start(self._li(a, e), o[j, 0])

    def _li(self, arm, env):
        return int(env) * self.na + arm

    def _start(self, i, frame):
        self.obs[i] = 0
        self.obs[i, :, :, -1] = frame
        self.ep_ret[i] = 0.0
        self.ep_len[i] = 0

    def step(self, actions):
        """One agent step for every learner. Returns frames after the step, raw rewards, terminated, truncated, and
        finished episodes [(learner, return, length, truncated)]. Finished envs are reset at once (partial send)."""
        acts = np.asarray(actions, np.int32).reshape(self.S, self.na)
        for a, p in enumerate(self.pools):
            p.send(np.ascontiguousarray(acts[:, a]), self.ids)
        frames = np.empty((self.n, 84, 84), np.uint8)
        rew = np.zeros(self.n, np.float32)
        term = np.zeros(self.n, bool)
        trunc = np.zeros(self.n, bool)
        for a, p in enumerate(self.pools):
            o, r, te, tr, info = p.recv()
            li = info["env_id"].astype(np.int64) * self.na + a
            frames[li] = o[:, 0]
            rew[li], term[li], trunc[li] = r, te, tr
        self.ep_ret += rew
        self.ep_len += 1
        done = term | trunc
        finished = [(int(i), float(self.ep_ret[i]), int(self.ep_len[i]), bool(trunc[i] and not term[i]))
                    for i in np.nonzero(done)[0]]
        self.obs[..., :-1] = self.obs[..., 1:]
        self.obs[..., -1] = frames
        if done.any():
            ids = np.nonzero(done)[0]
            by_pool = {}
            for i in ids:
                by_pool.setdefault(int(i) % self.na, []).append(int(i) // self.na)
            for a, envs in by_pool.items():
                self.pools[a].send(np.zeros(len(envs), np.int32), np.array(envs, np.int32))
            for a, envs in by_pool.items():
                o, r, te, tr, info = self.pools[a].recv()
                assert np.all(r == 0) and not te.any(), "reset step returned a reward or a terminal"
                for j, e in enumerate(info["env_id"]):
                    self._start(self._li(a, e), o[j, 0])
        return frames, rew, term, trunc, finished
