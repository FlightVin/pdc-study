"""Equivalence check: `ale_env.AtariEnv` against envpool, sticky actions off (project.md §6.7 item 2).

Both environments start from reset and receive the same fixed sequence of random actions (full 18-action set).
envpool runs with the training settings of mta-spec §1 except `repeat_action_probability=0`; our wrapper runs with
`sticky=0`. Per agent step the check compares the newest 84x84 frame, the reward, the life count and the end flags.
When envpool ends an episode (terminated or truncated), its next `step` call resets the game and ignores the action;
our wrapper resets at the same point, and the reset frames are compared too.

Usage (cluster, through the dev wrapper):
    python -m pdc_mta.diag.equivalence Breakout Seaquest Pong MsPacman --steps 500 --seed 0
prints one JSON line per game.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .ale_env import MAX_EPISODE_STEPS, N_ACTIONS, AtariEnv


def make_envpool(game: str, seed: int = 0):
    """envpool with the mta-spec §1 training settings, sticky actions off."""
    import envpool  # imported here: only the equivalence check needs it

    return envpool.make(
        f"{game}-v5", env_type="gymnasium", num_envs=1, batch_size=1, seed=seed, frame_skip=4, gray_scale=True,
        img_height=84, img_width=84, stack_num=1, noop_max=1, repeat_action_probability=0.0,
        full_action_space=True, use_fire_reset=False, episodic_life=False, reward_clip=False,
        max_episode_steps=MAX_EPISODE_STEPS,
    )


def compare(game: str, steps: int = 500, seed: int = 0) -> dict:
    """Run both environments on `steps` random actions (numpy default_rng(seed)); return the comparison.

    Keys: steps (frames compared, including the first reset frame), max_abs_pixel_diff, frac_identical_frames,
    mean_of_step_max_diff, stacks_equal (our 4-frame stack equals one built from the envpool frames with plain
    slicing: zero-padded at each reset, oldest frame first), rewards_equal, lives_equal, ends_equal, episodes_ended.
    """
    ep = make_envpool(game, seed)
    ours = AtariEnv(game, seed=seed, sticky=0.0)
    rng = np.random.default_rng(seed)
    actions = rng.integers(0, N_ACTIONS, steps)

    o_ep, info = ep.reset()
    ours.reset()
    ref = np.zeros((84, 84, 4), np.uint8)
    ref[:, :, -1] = o_ep[0, 0]
    stacks_ok = bool((ref == ours.stack).all())
    diffs = [_diff(o_ep[0, 0], ours.frame())]
    rew_ok = lives_ok = ends_ok = True
    lives_ok &= int(info["lives"][0]) == ours.lives
    ended = 0
    prev_done = False
    for a in actions:
        o_ep, r_ep, term, trunc, info = ep.step(np.array([a], np.int32))
        if prev_done:                       # envpool: this call performed the reset
            ours.reset()
            r_ours, done_ours = 0.0, False
        else:
            res = ours.step(int(a))
            r_ours, done_ours = res.reward, res.game_over or res.truncated
        done_ep = bool(term[0] or trunc[0])
        if prev_done:
            ref[...] = 0
        else:
            ref[:, :, :-1] = ref[:, :, 1:]
        ref[:, :, -1] = o_ep[0, 0]
        stacks_ok &= bool((ref == ours.stack).all())
        diffs.append(_diff(o_ep[0, 0], ours.frame()))
        rew_ok &= float(r_ep[0]) == float(r_ours)
        lives_ok &= int(info["lives"][0]) == ours.lives
        ends_ok &= done_ep == done_ours
        ended += int(done_ep)
        prev_done = done_ep
    d = np.array(diffs)
    return dict(
        game=game, steps=int(d.size), max_abs_pixel_diff=int(d.max()), frac_identical_frames=float(np.mean(d == 0)),
        mean_of_step_max_diff=float(d.mean()), stacks_equal=stacks_ok, rewards_equal=bool(rew_ok),
        lives_equal=bool(lives_ok), ends_equal=bool(ends_ok), episodes_ended=int(ended),
    )


def _diff(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("games", nargs="+")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    for g in args.games:
        print(json.dumps(compare(g, args.steps, args.seed)), flush=True)


if __name__ == "__main__":
    main()
