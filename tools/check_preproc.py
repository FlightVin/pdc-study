"""PROJECT §6: compare envpool frames with Dopamine-style preprocessing (ALE + max-pool of the last 2 frames +
cv2 INTER_AREA resize to 84x84) on one fixed action sequence, no sticky actions. Prints the largest pixel difference."""
import glob, json, os, sys
import numpy as np
import cv2
import envpool
from ale_py import ALEInterface

game, steps = sys.argv[1], int(sys.argv[2])
rom = [p for p in glob.glob(os.path.join(os.path.dirname(envpool.__file__), "**", "*.bin"), recursive=True)
       if os.path.basename(p).lower() == f"{game.lower()}.bin"][0]
ale = ALEInterface()
ale.setFloat("repeat_action_probability", 0.0)
ale.setInt("frame_skip", 1)
ale.setInt("random_seed", 0)
ale.loadROM(rom)
actions = ale.getMinimalActionSet()
e = envpool.make(f"{game}-v5", env_type="gymnasium", num_envs=1, batch_size=1, seed=0, stack_num=1, frame_skip=4,
                 noop_max=1, episodic_life=False, reward_clip=False, repeat_action_probability=0.0,
                 use_fire_reset=False, full_action_space=False, use_inter_area_resize=True, gray_scale=True)
o_env = e.reset()[0][0, 0]
rng = np.random.default_rng(0)
seq = rng.integers(0, len(actions), steps)

def dopamine_obs(buf):
    return cv2.resize(np.maximum(buf[0], buf[1]), (84, 84), interpolation=cv2.INTER_AREA)

ale.reset_game()
buf = [np.zeros((210, 160), np.uint8), ale.getScreenGrayscale().copy()]
res = {}
for lag in (0, 1):                       # envpool takes one no-op frame at reset (noop_max=1); try both alignments
    ale.reset_game()
    for _ in range(lag):
        ale.act(actions[0])
    e2 = envpool.make(f"{game}-v5", env_type="gymnasium", num_envs=1, batch_size=1, seed=0, stack_num=1, frame_skip=4,
                      noop_max=1, episodic_life=False, reward_clip=False, repeat_action_probability=0.0,
                      use_fire_reset=False, full_action_space=False, use_inter_area_resize=True, gray_scale=True)
    e2.reset()
    diffs, rew_ok = [], True
    for a in seq:
        r_ale = 0
        frames = []
        for k in range(4):
            r_ale += ale.act(actions[a])
            if k >= 2:
                frames.append(ale.getScreenGrayscale().copy())
        d = dopamine_obs(frames)
        o, r, te, tr, _ = e2.step(np.array([a], np.int32))
        diffs.append(int(np.abs(o[0, 0].astype(int) - d.astype(int)).max()))
        rew_ok &= float(r[0]) == float(r_ale)
        if te[0] or ale.game_over():
            break
    res[f"lag{lag}"] = dict(steps=len(diffs), max_abs_pixel_diff=max(diffs), mean_of_step_max=float(np.mean(diffs)),
                            frac_steps_identical=float(np.mean(np.array(diffs) == 0)), rewards_equal=bool(rew_ok))
print(json.dumps(dict(game=game, rom=os.path.basename(rom), **res)))
