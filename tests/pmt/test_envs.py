"""Tests of src/pdc_mta/envs.py (mta-spec §1): shapes, 18 actions, frame stacks, life loss, game over, truncation,
raw rewards, determinism, evaluation games. Runs envpool on the CPU; no JAX."""
import numpy as np
import pytest

from pdc_mta import config as C
from pdc_mta import envs as E


def one_game_cfg(game, **kw):
    return C.Config(games=(game,), n_tasks=1, batch_size=9, per_game=9, **kw)


def test_all_games_shapes_and_actions():
    cfg = C.Config()
    env = E.TrainEnvs(cfg, seeds=[0])
    assert env.n_actions == 18
    for p in env.pools[0]:
        assert p.action_space.n == 18
    frame, tig, stack = env.reset()
    assert frame.shape == (1, 26, 84, 84) and frame.dtype == np.uint8
    assert stack.shape == (1, 26, 84, 84, 4) and stack.dtype == np.uint8
    assert (tig == 0).all()
    rng = np.random.default_rng(0)
    for _ in range(5):
        out = env.step(rng.integers(0, 18, size=(1, 26)))
        assert out.reward.shape == (1, 26) and out.reward.dtype == np.float32
        assert out.done.shape == out.truncated.shape == out.game_over.shape == (1, 26)
        assert out.stack.shape == (1, 26, 84, 84, 4)
    env.close()


def test_stack_zero_padding_and_shift():
    cfg = one_game_cfg("Pong")
    env = E.TrainEnvs(cfg, seeds=[1])
    f0, tig, s0 = env.reset()
    assert (s0[..., :3] == 0).all() and np.array_equal(s0[..., 3], f0)
    frames = [f0]
    stacks = [s0]
    for t in range(6):
        out = env.step(np.zeros((1, 1), np.int32))
        frames.append(out.frame)
        stacks.append(out.stack)
        assert out.tig[0, 0] == t + 1
    for t, s in enumerate(stacks):
        for c in range(4):
            back = 3 - c
            want = frames[t - back] if t - back >= 0 else np.zeros_like(f0)
            assert np.array_equal(s[..., c], want), (t, c)
    env.close()


def test_life_loss_is_terminal_but_game_continues_and_stack_not_reset():
    cfg = one_game_cfg("Breakout")
    env = E.TrainEnvs(cfg, seeds=[3])
    _, _, stack = env.reset()
    lives0 = int(env.lives[0, 0])
    assert lives0 == 5
    rng = np.random.default_rng(0)
    seen = False
    for t in range(3000):
        prev_stack, prev_tig = stack.copy(), int(env.tig[0, 0])
        out = env.step(rng.integers(0, 18, size=(1, 1)))
        stack = out.stack
        if out.life_loss[0, 0]:
            assert out.done[0, 0] and not out.game_over[0, 0] and not out.truncated[0, 0]
            assert out.tig[0, 0] == prev_tig + 1                       # same game
            assert np.array_equal(stack[..., :3], prev_stack[..., 1:])  # stack shifted, not reset
            assert int(env.lives[0, 0]) < lives0
            seen = True
            break
        assert not out.done[0, 0]
    assert seen, "no life loss in 3000 random Breakout steps"
    env.close()


def test_game_over_resets_and_records_raw_return():
    cfg = one_game_cfg("Breakout")
    env = E.TrainEnvs(cfg, seeds=[4])
    env.reset()
    rng = np.random.default_rng(1)
    total, length, n_life = 0.0, 0, 0
    for t in range(20000):
        out = env.step(rng.integers(0, 18, size=(1, 1)))
        total += float(out.reward[0, 0])
        length += 1
        n_life += int(out.life_loss[0, 0])
        if out.game_over[0, 0]:
            assert out.done[0, 0] and not out.truncated[0, 0]
            assert out.tig[0, 0] == 0
            assert (out.stack[..., :3] == 0).all() and np.array_equal(out.stack[..., 3], out.frame)
            assert len(out.ended) == 1
            r, g, ret, ln, how = out.ended[0]
            assert (r, g, how) == (0, 0, "over")
            assert ret == pytest.approx(total) and ln == length
            assert n_life == 4  # 5 lives: 4 life losses, then the game over
            assert int(env.lives[0, 0]) == 5
            break
    else:
        pytest.fail("no game over in 20000 random Breakout steps")
    env.close()


def test_truncation_is_not_terminal_and_resets():
    cfg = one_game_cfg("Pong", max_episode_steps=50)
    env = E.TrainEnvs(cfg, seeds=[5])
    env.reset()
    for t in range(1, 121):
        out = env.step(np.zeros((1, 1), np.int32))
        if t % 50 == 0:
            assert out.truncated[0, 0] and not out.done[0, 0] and not out.game_over[0, 0]
            assert out.tig[0, 0] == 0 and (out.stack[..., :3] == 0).all()
            assert out.ended and out.ended[0][3] == 50 and out.ended[0][4] == "trunc"
        else:
            assert not out.truncated[0, 0]
            assert out.tig[0, 0] == t % 50
    env.close()


def test_raw_rewards_not_clipped():
    cfg = one_game_cfg("Alien")
    env = E.TrainEnvs(cfg, seeds=[6])
    env.reset()
    rng = np.random.default_rng(2)
    rs = []
    for _ in range(600):
        rs.append(float(env.step(rng.integers(0, 18, size=(1, 1))).reward[0, 0]))
    assert max(rs) > 1.0, "Alien pays >= 10 per pellet; rewards must not be clipped"
    env.close()


def test_determinism_given_seed():
    cfg = C.Config(games=("Breakout", "Pong", "Alien"), n_tasks=3, batch_size=27, per_game=9)
    acts = np.random.default_rng(3).integers(0, 18, size=(200, 1, 3))
    runs = []
    for _ in range(2):
        env = E.TrainEnvs(cfg, seeds=[7])
        env.reset()
        fr = [env.step(a).frame for a in acts]
        runs.append(np.stack(fr))
        env.close()
    assert np.array_equal(runs[0], runs[1])


def test_eval_games():
    cfg = C.Config(games=("Breakout", "Pong"), n_tasks=2, batch_size=18, per_game=9)
    rng = np.random.default_rng(4)
    calls = []

    def policy(stack, task):
        assert stack.shape == (1, 2 * 3, 84, 84, 4)
        assert list(task) == [0, 0, 0, 1, 1, 1]
        calls.append(stack.copy())
        return rng.integers(0, 18, size=(1, 6)), np.zeros((1, 6), np.float32)

    res = E.run_eval(cfg, [0], eval_index=0, policy=policy, n_games=3, max_steps=80)
    assert res.score.shape == (1, 2, 3) and res.length.shape == (1, 2, 3)
    assert (res.length <= 80).all() and (res.length >= 1).all()
    assert res.truncated[0, 1].all()  # Pong cannot end in 80 agent steps
    assert len(res.traj) == 6
    for tr in res.traj:
        assert tr["q"].shape == tr["r"].shape == tr["d"].shape == (res.length[0, tr["task"], tr["game"]],)
        assert tr["r"].sum() == pytest.approx(res.score[0, tr["task"], tr["game"]])
    # the first stack of every eval game is zero-padded
    assert (calls[0][..., :3] == 0).all()
