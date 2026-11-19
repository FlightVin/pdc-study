"""Breakout ball speed in the training environment (answers an owner question on report §5.1; run on a compute node).

Usage: python analysis/breakout_ball.py <out_dir> [agent_steps]
The environment is the training one (pdc_initial.envs settings: sticky 0.25, frame skip 4, max-pool of the last 2 frames,
minimal action set, no life-loss terminal) but in colour at the full 210x160 screen, as in analysis/task_frames.py.
A scripted policy keeps the paddle under the ball, so the ball is hit many times (a random policy rarely hits it).
The ball is the only object between the lowest brick row and the paddle; its centroid is measured there.
Per agent step (4 emulator frames) it records the ball displacement (dx, dy) in screen pixels, the number of paddle
hits since the current ball was served, and the lives left. Output: ball.json (summary) and ball_steps.npz (raw).
"""
import collections
import json
import os
import sys

import numpy as np

from pdc_initial.envs import ENV_SEED0, MAX_EP_STEPS


def main():
    out = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    os.makedirs(out, exist_ok=True)
    import envpool
    env = envpool.make("Breakout-v5", env_type="gymnasium", num_envs=1, batch_size=1, num_threads=1,
                       seed=ENV_SEED0, stack_num=1, frame_skip=4, gray_scale=False, img_height=210, img_width=160,
                       noop_max=1, episodic_life=False, zero_discount_on_life_loss=False, reward_clip=False,
                       repeat_action_probability=0.25, use_fire_reset=False, full_action_space=False,
                       max_episode_steps=MAX_EP_STEPS)
    o, info = env.reset()
    scr = lambda o: np.transpose(o[0], (1, 2, 0))          # (210, 160, 3)
    s0 = scr(o)
    nb = s0.max(2) > 0
    cols = np.where(~nb[120])[0]                             # play area: black at mid-height on the reset screen
    c0, c1 = int(cols.min()), int(cols.max())
    rows = np.where(nb[:, c0:c1 + 1].any(1))[0]
    brick_bottom, paddle_top = int(rows[rows < 150].max()), int(rows[rows >= 150].min())
    r0, r1 = brick_bottom + 1, paddle_top - 1                # ball-only region
    layout = dict(play_cols=[c0, c1], brick_bottom_row=brick_bottom, paddle_top_row=paddle_top, ball_rows=[r0, r1])
    print("layout", layout, flush=True)

    def ball(s):
        m = s[r0:r1 + 1, c0:c1 + 1].max(2) > 0
        if not m.any():
            return None
        y, x = np.nonzero(m)
        return float(x.mean() + c0), float(y.mean() + r0)

    def paddle_x(s):
        m = s[paddle_top:paddle_top + 4, c0:c1 + 1].max(2) > 0
        return float(np.nonzero(m)[1].mean() + c0) if m.any() else None

    rec = []                                                 # (t, x, y, hits, lives, episode)
    prev, hits, last_dy, ep = None, 0, 0.0, 0
    lives = int(info["lives"][0])
    s = s0
    for t in range(steps):
        b, p = ball(s), paddle_x(s)
        if b is None:
            a = 1                                            # FIRE serves a new ball
        else:
            a = 0 if p is None or abs(b[0] - p) < 3 else (2 if b[0] > p else 3)   # 2 RIGHT, 3 LEFT
        o, r, te, tr, info = env.step(np.array([a], np.int32))
        s = scr(o)
        nl = int(info["lives"][0])
        nbk = ball(s)
        if nl < lives or te[0] or tr[0]:
            hits, last_dy = 0, 0.0                           # a new ball is served after a life loss
        if b is not None and nbk is not None:
            dy = nbk[1] - b[1]
            if last_dy > 0 and dy < 0 and b[1] > paddle_top - 30:
                hits += 1                                    # down -> up near the paddle: a paddle hit
            last_dy = dy if dy != 0 else last_dy
            rec.append((t, nbk[0] - b[0], dy, hits, nl, ep))
        lives = nl
        if te[0] or tr[0]:
            ep += 1
            o, info = env.reset()
            s, lives = scr(o), int(info["lives"][0])
    R = np.array(rec, float)
    np.savez_compressed(os.path.join(out, "ball_steps.npz"), rec=R)
    # straight-flight steps only: same vertical direction as the previous measured step (no bounce inside the step)
    keep = np.r_[False, np.sign(R[1:, 2]) == np.sign(R[:-1, 2])] & (R[:, 2] != 0)
    F = R[keep]
    ady, adx = np.round(np.abs(F[:, 2]), 1), np.round(np.abs(F[:, 1]), 1)
    by_hits = {}
    for lo, hi in ((0, 3), (4, 11), (12, 10 ** 9)):
        m = (F[:, 3] >= lo) & (F[:, 3] <= hi)
        by_hits[f"{lo}-{hi if hi < 10 ** 9 else 'max'}"] = dict(
            n=int(m.sum()), abs_dy=dict(collections.Counter(ady[m].tolist()).most_common(6)),
            median_abs_dy=float(np.median(ady[m])) if m.any() else None)
    summary = dict(steps=steps, episodes_finished=ep, measured_steps=int(len(R)), straight_steps=int(len(F)),
                   layout=layout, max_hits_one_ball=int(R[:, 3].max()) if len(R) else 0,
                   abs_dy_counts=dict(collections.Counter(ady.tolist()).most_common(10)),
                   abs_dx_counts=dict(collections.Counter(adx.tolist()).most_common(10)),
                   abs_dy_by_hits=by_hits,
                   to_84x84=dict(dy_scale=84 / 210, dx_scale=84 / 160))
    json.dump(summary, open(os.path.join(out, "ball.json"), "w"), indent=1)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
