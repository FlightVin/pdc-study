"""Task facts and example frames for the report's task section (run on a compute node, CPU only).

Usage: python analysis/task_frames.py <out_dir> [steps]
For each game it uses pdc_initial.envs (the training environment: sticky 0.25, frame skip 4, 84x84 gray, max-pool,
stack 4, minimal action set) under a uniform random policy, and writes:
  <game>.npz : stack = the 84x84x4 network input at agent step SHOW_T, rgb = the 210x160 colour screen of an
               envpool twin (same seed, same actions, gray_scale off) at the same step
  facts.json : action count and names, lives at the start, distinct raw rewards and their counts, episodes,
               episode lengths, and whether the twin's screen matched the training frame (checked on gray)
"""
import json
import os
import sys

import numpy as np

from pdc_initial.envs import ENV_SEED0, MAX_EP_STEPS, Envs, make_pool

GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
SHOW_T = 100


def action_names(game, n):
    try:
        import gymnasium as gym
        import ale_py  # noqa: F401
        gym.register_envs(ale_py)
        env = gym.make(f"ALE/{game}-v5")
        names = env.unwrapped.get_action_meanings()
        env.close()
        return names if len(names) == n else None
    except Exception as e:      # names are optional; the count comes from the training environment
        return f"unavailable: {type(e).__name__}"


def main():
    out = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    os.makedirs(out, exist_ok=True)
    facts = {}
    for g in GAMES:
        env = Envs(g, 1, [0], sticky=0.25, stack=4)
        import envpool
        twin = envpool.make(f"{g}-v5", env_type="gymnasium", num_envs=1, batch_size=1, num_threads=1,
                            seed=ENV_SEED0, stack_num=1, frame_skip=4, gray_scale=False, img_height=210,
                            img_width=160, noop_max=1, episodic_life=False, zero_discount_on_life_loss=False,
                            reward_clip=False, repeat_action_probability=0.25, use_fire_reset=False,
                            full_action_space=False, max_episode_steps=MAX_EP_STEPS)
        _, info = twin.reset()
        lives0 = int(info["lives"][0])
        rng = np.random.default_rng(0)
        rew, lens, rets, rgb, stack, ended_before = {}, [], [], None, None, False
        for t in range(1, steps + 1):
            a = int(rng.integers(env.n_actions))
            _, r, te, tr, fin = env.step([a])
            o, _, _, _, _ = twin.step(np.array([a], np.int32))
            rew[float(r[0])] = rew.get(float(r[0]), 0) + 1
            for _, ret, ln, _ in fin:
                rets.append(ret); lens.append(ln)
            if t == SHOW_T:
                stack = env.obs[0].copy()
                rgb = np.transpose(o[0], (1, 2, 0)).copy() if o[0].shape[0] == 3 else o[0].copy()
            if (te[0] or tr[0]) and t < SHOW_T:
                ended_before = True
            if te[0] or tr[0]:
                twin.reset()          # the twin restarts with the training env (its own reset stream)
        # twin check: the colour screen, converted to gray and block-averaged to 84x84, against the training frame
        gray = rgb[..., :3].astype(float) @ np.array([0.299, 0.587, 0.114]) if rgb.ndim == 3 else rgb.astype(float)
        ys, xs = np.linspace(0, 210, 85).astype(int), np.linspace(0, 160, 85).astype(int)
        small = np.array([[gray[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean() for j in range(84)] for i in range(84)])
        corr = float(np.corrcoef(small.ravel(), stack[..., -1].astype(float).ravel())[0, 1])
        np.savez_compressed(os.path.join(out, f"{g}.npz"), stack=stack, rgb=rgb)
        facts[g] = dict(n_actions=int(env.n_actions), action_names=action_names(g, int(env.n_actions)),
                        lives_at_start=lives0, steps=steps, show_t=SHOW_T,
                        rewards={str(k): v for k, v in sorted(rew.items())},
                        episodes=len(lens), ep_len_mean=float(np.mean(lens)) if lens else None,
                        ep_return_mean=float(np.mean(rets)) if rets else None,
                        ep_return_max=float(np.max(rets)) if rets else None,
                        stack_shape=list(stack.shape), rgb_shape=list(rgb.shape),
                        twin_gray_corr=corr, episode_ended_before_show=ended_before)
        print(g, json.dumps(facts[g]), flush=True)
    json.dump(facts, open(os.path.join(out, "facts.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
