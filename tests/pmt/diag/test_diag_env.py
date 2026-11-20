"""Environment tests for the diagnostic (brief pmt-diag; project.md §6.7 items 1–3; mta-spec §1)."""
import hashlib
import json
import os

import numpy as np
import pytest

from pdc_mta.diag.ale_env import GAMES, AtariEnv, rom_id, rom_path
from pdc_mta.diag.equivalence import compare

RIGHT = 3  # index of RIGHT in the 18-action set (NOOP, FIRE, UP, RIGHT, ...)


def _md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def test_all_26_roms_exist_and_equal_envpool_roms():
    import envpool

    ep_dir = os.path.join(os.path.dirname(envpool.__file__), "atari", "roms")
    for g in GAMES:
        p = rom_path(g)
        assert os.path.exists(p), g
        assert _md5(p) == _md5(os.path.join(ep_dir, rom_id(g) + ".bin")), g


# Tolerance: exact. Both sides run the same ROM bytes, the same frame logic and cv2 INTER_AREA; the first run of this
# check gave max pixel difference 0 and 100 % identical frames on all four games (500 and 3,000 steps), so any
# difference means the wrapper's preprocessing changed.
@pytest.mark.parametrize("game", ["Breakout", "Seaquest", "Pong", "MsPacman"])
def test_equivalence_with_envpool_sticky_off(game):
    r = compare(game, steps=500, seed=0)
    print(json.dumps(r))
    assert r["steps"] == 501
    assert r["rewards_equal"] and r["lives_equal"] and r["ends_equal"]
    assert r["stacks_equal"]
    assert r["max_abs_pixel_diff"] == 0
    assert r["frac_identical_frames"] == 1.0


def test_fast_stack_shift_equals_plain_slicing():
    rng = np.random.default_rng(3)
    fast = AtariEnv("Pong", seed=0, sticky=0.0)
    assert fast._u32 is not None                       # the fast path is the one in use
    fast.reset()
    plain = np.zeros((84, 84, 4), np.uint8)
    plain[:, :, -1] = fast.frame()
    for a in rng.integers(0, 18, 50):
        fast.step(int(a))
        plain[:, :, :-1] = plain[:, :, 1:]
        plain[:, :, -1] = fast._small
        assert (fast.stack == plain).all()
    # a non-contiguous stack buffer falls back to slicing
    holder = np.zeros((84, 84, 5), np.uint8)
    slow = AtariEnv("Pong", seed=0, sticky=0.0, stack_out=holder[:, :, :4])
    assert slow._u32 is None


def _advance(env, n, rng):
    for a in rng.integers(0, 18, n):
        res = env.step(int(a))
        assert not res.game_over


def test_clone_restore_reproducible_sticky_off():
    rng = np.random.default_rng(1)
    env = AtariEnv("Breakout", seed=0, sticky=0.0)
    env.reset()
    _advance(env, 60, rng)
    state, stack, lives, prev = env.clone(), env.stack.copy(), env.lives, env.prev_action
    acts = rng.integers(0, 18, 300)
    ref = []
    for a in acts:
        res = env.step(int(a))
        ref.append((res, env.stack.copy()))
        if res.game_over:
            break
    other = AtariEnv("Breakout", seed=12345, sticky=0.0)
    other.reset()
    other.restore(state, stack, lives, prev)
    assert (other.stack == stack).all()
    for (res, st), a in zip(ref, acts):
        assert other.step(int(a)) == res
        assert (other.stack == st).all()


def _run_from(env, state, stack, lives, prev, acts):
    env.restore(state, stack, lives, prev)
    frames = []
    for a in acts:
        res = env.step(int(a))
        frames.append(env.stack[:, :, -1].copy())
        if res.game_over:
            break
    return np.stack(frames)


def test_sticky_streams_independent_after_restore():
    rng = np.random.default_rng(2)
    src = AtariEnv("Breakout", seed=0, sticky=0.25)
    src.reset()
    _advance(src, 40, rng)
    snap = (src.clone(), src.stack.copy(), src.lives, src.prev_action)
    acts = rng.integers(0, 18, 300)
    e1, e1b, e2 = (AtariEnv("Breakout", seed=s, sticky=0.25) for s in (1, 1, 2))
    f1 = _run_from(e1, *snap, acts)
    f1b = _run_from(e1b, *snap, acts)
    f2 = _run_from(e2, *snap, acts)
    # same seed -> same stream: the sticky RNG is the only randomness
    assert f1.shape == f1b.shape and (f1 == f1b).all()
    # different seeds -> different streams
    assert f1.shape != f2.shape or not (f1 == f2).all()
    # restoring again into the same instance continues its stream (the RNG is not part of the saved state)
    f1_again = _run_from(e1, *snap, acts)
    assert f1.shape != f1_again.shape or not (f1 == f1_again).all()


def test_restore_primes_the_previous_action():
    """After a restore, the first frame repeats the saved previous action with probability 0.25 (sticky)."""
    src = AtariEnv("Breakout", seed=0, sticky=0.0)
    src.reset()
    for _ in range(3):
        src.step(0)
    state, stack, lives = src.clone(), src.stack.copy(), src.lives

    def ram_after_one_frame(env, action_idx):
        env.ale.act(env.action_set[action_idx])
        return env.ale.getRAM().copy()

    det = AtariEnv("Breakout", seed=0, sticky=0.0)
    det.restore(state, stack, lives, 0)
    ram_noop = ram_after_one_frame(det, 0)
    det.restore(state, stack, lives, 0)
    ram_right = ram_after_one_frame(det, RIGHT)
    assert not (ram_noop == ram_right).all()   # one RIGHT frame is visible in RAM

    env = AtariEnv("Breakout", seed=7, sticky=0.25)
    counts = {}
    n = 400
    for prev in (RIGHT, 0):
        c = 0
        for _ in range(n):
            env.restore(state, stack, lives, prev)
            r = ram_after_one_frame(env, 0)          # agent chooses NOOP
            c += int((r == ram_right).all())
            assert (r == ram_right).all() or (r == ram_noop).all()
        counts[prev] = c
    print(json.dumps({"n": n, "right_frames_with_prev_RIGHT": counts[RIGHT], "with_prev_NOOP": counts[0]}))
    assert counts[0] == 0
    # Binomial(400, 0.25): mean 100, sd 8.7; the bounds are 4.6 sd away
    assert 60 <= counts[RIGHT] <= 140
