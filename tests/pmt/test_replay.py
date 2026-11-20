"""Tests of src/pdc_mta/replay.py (mta-spec §3; project.md §6.8): exact stack rebuild against the environment,
validity and n-step masking across d, stratified batches, return normalisation, probe windows."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

from pdc_mta import config as C
from pdc_mta import envs as E
from pdc_mta import logging_utils as LU
from pdc_mta import replay as RP

store = jax.jit(RP.store)


# ------------------------------------------------------------------------------------------- reference (loops)
def ref_valid(tig, done, count, g, tau, n):
    """Loop reference of the validity rule (replay.py docstring)."""
    N = tig.shape[1]
    lo = max(count - N, 0)
    if not (lo <= tau < count):
        return False
    t0 = tig[g, tau % N]
    if tau - min(t0, 3) < lo:
        return False
    for j in range(1, n + 1):
        if any(done[g, (tau + i) % N] for i in range(j)):
            return True
        s = tau + j
        if s >= count or tig[g, s % N] != t0 + j:
            return False
    return True


def synthetic(G, N, T, seed, p_done=0.05, p_trunc=0.02):
    """Store T synthetic transitions per game; frames carry (game, time) codes so stacks can be checked exactly.
    Returns the replay state and the host history (frame codes, tig, done, rew, act) by time."""
    rng = np.random.default_rng(seed)
    rs = RP.init(G, N)
    tig = np.zeros(G, np.int32)
    hist = dict(tig=[], done=[], rew=[], act=[], frame=[])
    for t in range(T):
        frame = np.zeros((G, 84, 84), np.uint8)
        frame[:, 0, 0] = t % 256
        frame[:, 0, 1] = t // 256
        frame[:, 0, 2] = np.arange(G)
        frame[:, 1, :] = rng.integers(0, 256, size=(G, 84))
        done = rng.random(G) < p_done
        trunc = (~done) & (rng.random(G) < p_trunc)
        rew = rng.normal(size=G).astype(np.float32)
        act = rng.integers(0, 18, size=G).astype(np.int32)
        rs = store(rs, jnp.asarray(frame), jnp.asarray(tig), jnp.asarray(act), jnp.asarray(rew), jnp.asarray(done))
        for k, v in (("tig", tig.copy()), ("done", done), ("rew", rew), ("act", act), ("frame", frame)):
            hist[k].append(v)
        # next state's t_in_game: a game over (approximated by done with prob 1/2) or a truncation restarts the game
        game_over = done & (rng.random(G) < 0.5)
        tig = np.where(game_over | trunc, 0, tig + 1).astype(np.int32)
    return rs, {k: np.stack(v) for k, v in hist.items()}


def ref_stack(hist, g, sigma):
    out = np.zeros((84, 84, 4), np.uint8)
    t0 = hist["tig"][sigma, g]
    for c in range(4):
        back = 3 - c
        if back <= t0:
            out[..., c] = hist["frame"][sigma - back, g]
    return out


# ------------------------------------------------------------------------------------------- tests
def test_store_and_stack_rebuild_equals_env_stack_exactly():
    """Real envpool games (life losses, game overs, truncations) stored with ring wrap; every rebuildable stack
    equals the stack the environment produced at that step."""
    games = ("Breakout", "Pong", "Alien", "Freeway")
    cfg = C.Config(games=games, n_tasks=4, batch_size=36, per_game=9, max_episode_steps=70)
    env = E.TrainEnvs(cfg, seeds=[11])
    frame, tig, stack = env.reset()
    N, T = 150, 400
    rs = RP.init(len(games), N)
    stacks = []
    rng = np.random.default_rng(0)
    n_ll = n_tr = 0
    game_id = np.zeros((T + 1, len(games)), np.int64)   # game counter of the state at each time
    dflag = np.zeros((T, len(games)), bool)
    for t in range(T):
        stacks.append(stack[0].copy())
        a = rng.integers(0, 18, size=(1, len(games)))
        out = env.step(a)
        n_ll += int(out.life_loss.sum())
        n_tr += int(out.truncated.sum())
        dflag[t] = out.done[0]
        game_id[t + 1] = game_id[t] + (out.game_over[0] | out.truncated[0])
        rs = store(rs, jnp.asarray(frame[0]), jnp.asarray(tig[0]), jnp.asarray(a[0]), jnp.asarray(out.reward[0]),
                   jnp.asarray(out.done[0]))
        frame, tig, stack = out.frame, out.tig, out.stack
    env.close()
    assert n_ll > 0 and n_tr > 0
    assert int(rs.count) == T
    lo = T - N
    tig_h = np.asarray(rs.tig)
    checked = 0
    for g in range(len(games)):
        taus = np.array([t for t in range(lo, T) if t - min(tig_h[g, t % N], 3) >= lo])
        got = np.asarray(RP.stack_at(rs, jnp.full(taus.shape, g, jnp.int32), jnp.asarray(taus, jnp.int32)))
        want = np.stack([stacks[t][g] for t in taus])
        assert np.array_equal(got, want)
        checked += taus.size
    assert checked > 0.9 * len(games) * N
    # validity from the env's ground truth (game boundaries = game over or truncation; d flags): a start is valid iff
    # its stack frames are held and, walking j = 1..n, a d = 1 at t..t+j-1 comes before state t+j is missing or
    # belongs to another game. So no sample (n = 3) or probe window (n = 8) crosses a truncation or a reset.
    tig_env = np.zeros((T, len(games)), np.int64)
    for t in range(1, T):
        tig_env[t] = np.where(game_id[t] != game_id[t - 1], 0, tig_env[t - 1] + 1)
    assert np.array_equal(tig_env.T[:, lo:], np.stack([tig_h[g, np.arange(lo, T) % N] for g in range(len(games))]))
    n_cross = 0
    for n in (3, 8):
        for g in range(len(games)):
            taus = np.arange(lo, T)
            ok = np.asarray(RP.valid(rs, jnp.full(taus.shape, g, jnp.int32), jnp.asarray(taus, jnp.int32), n))
            for t, v in zip(taus, ok):
                want = t - min(tig_env[t, g], 3) >= lo
                for j in range(1, n + 1):
                    if not want or dflag[t:t + j, g].any():
                        break
                    if t + j >= T or game_id[t + j, g] != game_id[t, g]:
                        want = False
                        n_cross += int(t + j < T)
                assert bool(v) == want, (n, g, t)
    assert n_tr > 0 and n_cross > 0


def test_valid_matches_loop_reference_and_numpy_copy():
    G, N, T = 3, 64, 150
    rs, hist = synthetic(G, N, T, seed=1)
    tig, done, count = np.asarray(rs.tig), np.asarray(rs.done), int(rs.count)
    for n in (3, 8):
        gg, tt = np.meshgrid(np.arange(G), np.arange(T - N - 5, T + 3), indexing="ij")
        got = np.asarray(RP.valid(rs, jnp.asarray(gg), jnp.asarray(tt), n))
        got_np = RP.valid_np(tig, done, count, gg, tt, n)
        want = np.vectorize(lambda g, t: ref_valid(tig, done, count, g, t, n))(gg, tt)
        assert np.array_equal(got, want) and np.array_equal(got_np, want)
        assert want.sum() > 0 and (~want).sum() > 0


def test_nstep_masking_across_d_and_window_contents():
    G, N, T = 2, 32, 30
    cfg = C.Config(games=("Pong", "Breakout"), n_tasks=2, batch_size=18, per_game=9)
    rs, hist = synthetic(G, N, T, seed=2, p_done=0.25, p_trunc=0.0)
    gbar = jnp.asarray([2.0, 0.5], jnp.float32)
    taus = np.arange(3, T - 3)
    for g in range(G):
        gg = jnp.full(taus.shape, g, jnp.int32)
        b = RP.gather_batch(rs, gg, jnp.asarray(taus, jnp.int32), gbar, cfg)
        scale = 8.0 / max(float(gbar[g]), cfg.gbar_floor)
        for i, t in enumerate(taus):
            d = hist["done"][t:t + 3, g].astype(float)
            dc = np.maximum.accumulate(d)
            alive = np.concatenate([[1.0], 1.0 - dc[:-1]])
            np.testing.assert_allclose(np.asarray(b["done"][i]), dc)
            np.testing.assert_allclose(np.asarray(b["rew"][i]), hist["rew"][t:t + 3, g] * scale * alive, rtol=1e-6)
            assert int(b["act0"][i]) == hist["act"][t, g] and int(b["task"][i]) == g
            assert np.array_equal(np.asarray(b["obs0"][i]), ref_stack(hist, g, t))
            if dc[0] == 0:  # s_{t+1} used
                assert np.array_equal(np.asarray(b["obs1"][i]), ref_stack(hist, g, t + 1))
            if dc[2] == 0:  # s_{t+3} used
                assert np.array_equal(np.asarray(b["obs3"][i]), ref_stack(hist, g, t + 3))


def test_window_crossing_truncation_or_resume_is_invalid_but_game_over_is_valid():
    G, N = 1, 16
    rs = RP.init(G, N)
    # times 0..4 game A (d=1 at 4: game over), 5..9 game B, truncated after 9; 10..12 game C
    tigs = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2]
    dones = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    for t, (tg, d) in enumerate(zip(tigs, dones)):
        rs = store(rs, jnp.zeros((1, 84, 84), jnp.uint8), jnp.asarray([tg]), jnp.asarray([0]), jnp.asarray([1.0]),
                   jnp.asarray([bool(d)]))
    ok = np.asarray(RP.valid(rs, jnp.zeros(13, jnp.int32), jnp.arange(13), 3))
    # game over at 4 masks the windows of 2, 3, 4; truncation after 9 invalidates 7, 8, 9; 10..12 lack s_{t+3}
    assert ok.tolist() == [True] * 5 + [True, True, False, False, False] + [False] * 3


def test_ring_wrap_excludes_overwritten_stacks():
    G, N = 1, 10
    rs = RP.init(G, N)
    for t in range(25):
        rs = store(rs, jnp.zeros((1, 84, 84), jnp.uint8), jnp.asarray([t]), jnp.asarray([0]), jnp.asarray([0.0]),
                   jnp.asarray([False]))
    ok = np.asarray(RP.valid(rs, jnp.zeros(30, jnp.int32), jnp.arange(30), 3))
    # held: times 15..24; stack frames back to tau-3 must be held -> tau >= 18; s_{tau+3} written -> tau <= 21
    assert np.nonzero(ok)[0].tolist() == [18, 19, 20, 21]


def test_stratified_batch_composition_and_uniform_valid_sampling():
    cfg = C.Config()
    G, N = cfg.n_games, 200
    rs, hist = synthetic(G, N, 260, seed=3, p_done=0.1, p_trunc=0.01)
    tig, done, count = np.asarray(rs.tig), np.asarray(rs.done), int(rs.count)
    gbar = jnp.ones((G,), jnp.float32)
    sample = jax.jit(lambda k: RP.sample(rs, k, gbar, cfg))
    extra_counts = np.zeros(G)
    tau_counts = np.zeros((G, count))
    n_bad = 0
    n_batches = 400
    for i in range(n_batches):
        b, info = sample(jax.random.PRNGKey(i))
        task = np.asarray(b["task"])
        tau = np.asarray(info["tau"])
        assert task.shape == (256,)
        assert (task[:234] == np.repeat(np.arange(G), 9)).all()
        ex = task[234:]
        assert len(set(ex.tolist())) == 22
        extra_counts[ex] += 1
        assert all(ref_valid(tig, done, count, g, t, 3) for g, t in zip(task, tau))
        np.add.at(tau_counts, (task, tau), 1)
        n_bad += int(info["n_invalid"])
    assert n_bad == 0
    # each game is an extra with probability 22/26
    np.testing.assert_allclose(extra_counts / n_batches, 22 / 26, atol=0.06)
    # uniform over valid starts: every valid start is hit, no invalid start is hit, counts within a loose band
    for g in range(G):
        v = np.array([ref_valid(tig, done, count, g, t, 3) for t in range(count)])
        assert (tau_counts[g, ~v] == 0).all()
        c = tau_counts[g, v]
        assert c.min() > 0 and c.max() < 3.5 * c.mean()


def test_return_normalisation_gbar_and_scaled_rewards():
    gamma = 0.99
    # segment gbar: max_t |discounted return-to-go| of raw rewards, no bootstrap at the end
    r = [0.0, 1.0, 0.0, -3.0]
    G = [1.0 * gamma - 3.0 * gamma ** 3, 1.0 - 3.0 * gamma ** 2, -3.0 * gamma, -3.0]
    assert LU.segment_gbar(r, gamma) == pytest.approx(max(abs(x) for x in G))
    assert LU.segment_gbar([], gamma) == 0.0
    # running max over completed segments; gbar_init (1.0) before the first one: the Trainer's own bookkeeping
    from pdc_mta import train as TR

    cfg = C.Config(games=("Pong",), n_tasks=1, batch_size=9, per_game=9)
    tr = TR.Trainer.__new__(TR.Trainer)
    tr.cfg = cfg
    tr.gbar_max = np.zeros((1, 1))
    tr.gbar_seen = np.zeros((1, 1), bool)
    tr.rmax_seen = np.zeros((1, 1))
    tr.seg = [[[]]]
    effs = []
    for seg in ([0.0, 0.0], [0.0, 2.0], [0.5]):
        effs.append(float(tr.gbar_eff()[0, 0]))
        tr.seg[0][0] = list(seg)
        tr._segment_end(0, 0)
        assert tr.seg[0][0] == []
    effs.append(float(tr.gbar_eff()[0, 0]))
    assert effs == [1.0, 0.0, 2.0, 2.0]
    # before a game's first completed segment Gbar follows the largest |r| seen (audit 3 row 49): r~ <= 8 for any r
    tr2 = TR.Trainer.__new__(TR.Trainer)
    tr2.cfg = cfg
    tr2.gbar_max = np.zeros((1, 1)); tr2.gbar_seen = np.zeros((1, 1), bool); tr2.rmax_seen = np.zeros((1, 1))
    assert float(tr2.gbar_eff()[0, 0]) == 1.0
    tr2.rmax_seen[0, 0] = 100.0
    assert float(tr2.gbar_eff()[0, 0]) == 100.0
    # r~ = r * 8 / max(Gbar, gbar_floor) at sample time, with the current Gbar (floor 1.0: DECISIONS 2026-11-20)
    rs = RP.init(1, 8)
    for t in range(6):
        rs = store(rs, jnp.zeros((1, 84, 84), jnp.uint8), jnp.asarray([t]), jnp.asarray([0]),
                   jnp.asarray([float(t + 1)]), jnp.asarray([False]))
    for gb in (2.0, 0.0, 1e-5, 16.0):
        b = RP.gather_batch(rs, jnp.zeros(1, jnp.int32), jnp.asarray([1]), jnp.asarray([gb], jnp.float32), cfg)
        np.testing.assert_allclose(np.asarray(b["rew"][0]), np.array([2.0, 3.0, 4.0]) * 8.0 / max(gb, cfg.gbar_floor),
                                   rtol=1e-6)


def test_probe_windows():
    G, N, T, L = 3, 200, 180, 8
    cfg = C.Config(games=("Pong", "Breakout", "Alien"), n_tasks=3, batch_size=27, per_game=9)
    rs, hist = synthetic(G, N, T, seed=4, p_done=0.05, p_trunc=0.03)
    tig, done, count = np.asarray(rs.tig), np.asarray(rs.done), int(rs.count)
    taus, mask = RP.draw_probe_windows(tig, done, count, n_windows=50, L=L, seed=0)
    assert taus.shape == mask.shape == (G, 50)
    for g in range(G):
        t = taus[g, mask[g]]
        assert len(set(t.tolist())) == t.size
        assert all(ref_valid(tig, done, count, g, x, L) for x in t)
    # drawn once: the same seed gives the same windows
    t2, m2 = RP.draw_probe_windows(tig, done, count, n_windows=50, L=L, seed=0)
    assert np.array_equal(taus, t2) and np.array_equal(mask, m2)
    # a game with fewer valid starts than requested keeps all of them
    tb, mb = RP.draw_probe_windows(tig, done, count, n_windows=10_000, L=L, seed=0)
    for g in range(G):
        nv = sum(ref_valid(tig, done, count, g, x, L) for x in range(count))
        assert mb[g].sum() == nv
    # window contents: stacks equal the rebuilt stacks; rewards/dones as the n-step rule
    gbar = jnp.asarray([1.0, 4.0, 0.25], jnp.float32)
    g = 1
    tt = taus[g, mask[g]][:10]
    w = RP.gather_window(rs, jnp.full(tt.shape, g, jnp.int32), jnp.asarray(tt, jnp.int32), L, gbar, cfg)
    assert w["obs"].shape == (10, L + 1, 84, 84, 4)
    for i, t in enumerate(tt):
        dc = np.maximum.accumulate(hist["done"][t:t + L, g].astype(float))
        np.testing.assert_allclose(np.asarray(w["done"][i]), dc)
        alive = np.concatenate([[1.0], 1.0 - dc[:-1]])
        np.testing.assert_allclose(np.asarray(w["rew"][i]), hist["rew"][t:t + L, g] * 2.0 * alive, rtol=1e-6)
        assert np.array_equal(np.asarray(w["act"][i]), hist["act"][t:t + L, g])
        for k in range(L + 1):
            if k == 0 or dc[k - 1] == 0:
                assert np.array_equal(np.asarray(w["obs"][i, k]), ref_stack(hist, g, t + k))
    # windows overwritten by the ring are flagged
    assert RP.probe_still_valid(count + N, N, taus, L)[mask].sum() == 0
