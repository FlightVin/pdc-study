"""Atari via envpool, one pool (one env) per learner so that every learner gets its own stream and arms with the same
seed get the same environment seed (paired). Settings follow Machado et al. 2018 / Dopamine (spec §4):
sticky 0.25, no life-loss terminal, no fire reset, minimal action set, 84x84 gray, max-pool, frame skip 4.
Frame stacking is done by the caller (zero-padded at episode start), so envpool's stack is 1.
"""
import numpy as np

MAX_EP_STEPS = 27000


def make_pool(game, seed, sticky=0.25, max_steps=MAX_EP_STEPS):
    import envpool
    return envpool.make(
        f"{game}-v5", env_type="gymnasium", num_envs=1, batch_size=1, num_threads=1, seed=int(seed),
        stack_num=1, frame_skip=4, gray_scale=True, img_height=84, img_width=84,
        noop_max=1, episodic_life=False, zero_discount_on_life_loss=False, reward_clip=False,
        repeat_action_probability=float(sticky), use_fire_reset=False, full_action_space=False,
        use_inter_area_resize=True, max_episode_steps=int(max_steps))


class Envs:
    """n independent single-env pools stepped in parallel through envpool's async API."""

    def __init__(self, game, seeds, sticky=0.25, stack=4, max_steps=MAX_EP_STEPS):
        self.pools = [make_pool(game, s, sticky, max_steps) for s in seeds]
        self.n = len(self.pools)
        self.stack = stack
        self.n_actions = self.pools[0].action_space.n
        self.obs = np.zeros((self.n, 84, 84, stack), np.uint8)
        self.last = np.zeros((self.n, 84, 84), np.uint8)
        self.ep_ret = np.zeros(self.n)
        self.ep_len = np.zeros(self.n, np.int64)
        for p in self.pools:
            p.async_reset()
        for i, p in enumerate(self.pools):
            o, _, _, _, _ = p.recv()
            self._start(i, o[0, 0])

    def _start(self, i, frame):
        self.obs[i] = 0
        self.obs[i, :, :, -1] = frame
        self.last[i] = frame
        self.ep_ret[i] = 0.0
        self.ep_len[i] = 0

    def step(self, actions):
        """Returns (frames [n,84,84] after the step, raw rewards, terminated, truncated, finished-episode list).
        A finished env is reset at once (envpool auto-resets on the next send; we take that send here with a
        dummy action, so every loop iteration is exactly one agent step for every learner)."""
        for i, p in enumerate(self.pools):
            p.send(np.array([actions[i]], np.int32))
        frames = np.empty((self.n, 84, 84), np.uint8)
        rew = np.zeros(self.n, np.float32)
        term = np.zeros(self.n, bool)
        trunc = np.zeros(self.n, bool)
        for i, p in enumerate(self.pools):
            o, r, te, tr, info = p.recv()
            frames[i] = o[0, 0]
            rew[i], term[i], trunc[i] = r[0], te[0], tr[0]
        self.ep_ret += rew
        self.ep_len += 1
        done = term | trunc
        finished = [(i, float(self.ep_ret[i]), int(self.ep_len[i]), bool(trunc[i] and not term[i]))
                    for i in np.nonzero(done)[0]]
        # roll stacks for live envs
        self.obs[:, :, :, :-1] = self.obs[:, :, :, 1:]
        self.obs[:, :, :, -1] = frames
        self.last = frames
        if done.any():
            ids = np.nonzero(done)[0]
            for i in ids:
                self.pools[i].send(np.zeros(1, np.int32))
            for i in ids:
                o, r, te, tr, _ = self.pools[i].recv()
                assert r[0] == 0 and not te[0], "reset step returned a reward or a terminal"
                self._start(i, o[0, 0])
        return frames, rew, term, trunc, finished
