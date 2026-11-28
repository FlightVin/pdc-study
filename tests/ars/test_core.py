"""Normalizer, replay, schedule and network tests (validation Pass 2)."""
import numpy as np
import pytest

from atari_rescale.config import Config, EVAL_POINTS, production_configs
from atari_rescale.normalizer import RewardNormalizer
from atari_rescale.replay import ReplayBuffer


def suffix_max(rs, g=0.99):
    best, acc = 0.0, 0.0
    for r in reversed(rs):
        acc = r + g * acc
        best = max(best, abs(acc))
    return best


def test_scope_matrix():
    """Scope amendment §1: 8 games x {c51, hlgauss, pdc} x {plain, layernorm} x seeds 1-2 = 96 runs, 50M steps;
    16 plain runs are continuations; no seed 3 anywhere (amendment §2, §9 checks 1-2)."""
    from atari_rescale.config import GAMES, METHODS, SEEDS, ARCHS, FINAL_EVAL_POINTS, is_continuation
    cfgs = production_configs()
    # upper-tail amendment: 160 = 96 controls + 64 upper-tail (c51, pdc)
    assert len(cfgs) == 160 and len({c.run_id for c in cfgs}) == 160
    assert len({(c.game, c.method, c.arch, c.seed, c.behavior) for c in cfgs}) == 160
    ut = [c for c in cfgs if c.behavior == "upper_tail"]
    assert len(ut) == 64 and {c.method for c in ut} == {"c51", "pdc"}
    assert all((c.ut_beta, c.ut_rho, c.pdc_behavior_level) == (1.0, 0.5, 4) for c in ut)
    assert all("-ut-" in c.run_id for c in ut) and not any("-ut-" in c.run_id for c in cfgs if c.behavior == "mean")
    assert all("behavior" not in c.to_dict() for c in cfgs if c.behavior == "mean")
    cfgs = [c for c in cfgs if c.behavior == "mean"]
    assert set(GAMES) == {"Breakout", "Qbert", "Seaquest", "Asterix", "Pong", "SpaceInvaders", "MsPacman", "Frostbite"}
    assert METHODS == ("c51", "hlgauss", "pdc") and SEEDS == (1, 2) and ARCHS == ("plain", "layernorm")
    assert all(c.seed in (1, 2) for c in cfgs)
    assert sum(c.arch == "layernorm" for c in cfgs) == 48
    for c in cfgs:          # plain run ids keep the legacy scheme; layernorm ids carry "-ln"; arch only hashed for LN
        assert ("-ln-" in c.run_id) == (c.arch == "layernorm")
        assert ("arch" in c.to_dict()) == (c.arch == "layernorm")
    assert all(c.total_env_steps == 50_000_000 for c in cfgs)
    assert sum(is_continuation(c) for c in cfgs) == 16
    assert EVAL_POINTS[:19] == [0, 250_000, 500_000] + [i * 10 ** 6 for i in range(1, 9)] + [
        8_000_000 + 250_000 * k for k in range(1, 9)]
    assert EVAL_POINTS[19:54] == [i * 10 ** 6 for i in range(11, 46)]
    assert EVAL_POINTS[54:] == [45_000_000 + 250_000 * k for k in range(1, 21)]
    assert FINAL_EVAL_POINTS == {10_000_000: "final", 50_000_000: "final50m"}
    for c in cfgs:          # PDC keys appear only in PDC configurations; all other shared settings are identical
        d = c.to_dict()
        assert ("pdc_levels" in d) == (c.method == "pdc")
        if c.method == "pdc":
            assert d["pdc_levels"] == 8 and d["pdc_aux_weight"] == 1.0


def test_normalizer_hand_computed():
    n = RewardNormalizer()
    assert n.denominator() == 1.0 and n.alpha() == 8.0
    n.observe(0.0, False, "", 1)
    n.observe(3.0, False, "", 2)                       # fallback: max(1, |3|)
    assert n.denominator() == 3.0
    n.observe(0.0, False, "", 3)
    n.observe(2.0, True, "life_loss", 4)               # segment [0,3,0,2]
    g = suffix_max([0.0, 3.0, 0.0, 2.0])
    assert np.isclose(n.denominator(), max(1.0, g)) and np.isclose(g, 3.0 + 0.99 ** 2 * 2.0)
    n.observe(1.0, True, "game_over", 5)               # smaller segment: running max unchanged
    assert np.isclose(n.denominator(), g)
    n.observe(10.0, False, "", 6)                      # pending reward does not change M
    assert np.isclose(n.denominator(), g)
    n.observe(10.0, True, "truncation", 7)             # zero tail at truncation
    assert np.isclose(n.denominator(), 10 + 0.99 * 10)
    assert [e["cause"] for e in n.events][:2] == ["fallback_reward", "segment_end:life_loss:first"]


def test_normalizer_first_segment_can_decrease():
    n = RewardNormalizer()
    n.observe(5.0, False, "", 1)                       # fallback D = 5
    assert n.denominator() == 5.0
    n.observe(-2.6, True, "life_loss", 2)              # G1 = -2.6, G0 = 5 - 2.574 = 2.426 -> M = 2.6
    assert n.denominator() == pytest.approx(2.6)
    assert n.events[-1]["cause"] == "segment_end:life_loss:first" and n.events[-1]["new_d"] < n.events[-1]["old_d"]
    n.observe(9.0, False, "", 3)                       # after the first segment the fallback no longer applies
    assert n.denominator() == pytest.approx(2.6)
    n.observe(0.0, True, "game_over", 4)               # segment [9, 0]: max |G| = 9
    assert n.denominator() == pytest.approx(9.0)


def test_normalizer_state_roundtrip():
    n = RewardNormalizer()
    for i, r in enumerate([1.0, 0.0, 7.0]):
        n.observe(r, False, "", i)
    m = RewardNormalizer()
    m.load_state_dict(n.state_dict())
    n.observe(2.0, True, "game_over", 9)
    m.observe(2.0, True, "game_over", 9)
    assert n.denominator() == m.denominator()


def fill(rb, episodes):
    """episodes: list of (length, terminal_at_end)."""
    f = 1
    for length, term in episodes:
        for t in range(length):
            last = t == length - 1
            rb.add(np.full((84, 84), f % 255, np.uint8), t % 3, float(f), terminal=last and term,
                   episode_end=last)
            f += 1


def test_replay_padding_and_validity():
    rb = ReplayBuffer(capacity=64, stack_size=4)
    fill(rb, [(5, True), (4, False), (3, True)])
    assert rb.add_count == 5 + 4 + 3 + 3 * 3
    idx = np.arange(rb.add_count)
    v = rb.valid_mask(idx)
    # rows: 0-2 pad, 3-7 ep1 (7 terminal), 8-10 pad, 11-14 ep2 (14 truncated), 15-17 pad, 18-20 ep3
    assert not v[:3].any() and not v[8:11].any() and not v[15:18].any()
    assert v[3:8].all()                       # 7 is terminal: valid (masked next state)
    assert v[11:14].all() and not v[14]       # truncated last transition invalid
    assert v[18] and v[19] and not v[20]      # 20: cursor-1 (no next state yet)
    s, a, r, s2, t = rb.gather(np.array([3, 7, 11]))
    assert s.shape == (3, 84, 84, 4)
    assert (s[0, ..., :3] == 0).all() and (s[0, ..., 3] == 1).all()        # padded start
    assert (s2[0, ..., 3] == 2).all() and t[1] and not t[0]
    assert (s[2, ..., :3] == 0).all()                                        # after truncation: padding


def test_replay_wraparound_invalid_range_and_sampling():
    rb = ReplayBuffer(capacity=32, stack_size=4)
    fill(rb, [(50, False), (20, True)])
    assert rb.is_full()
    c = rb.cursor
    v = rb.valid_mask(np.arange(32))
    for j in range(-1, 4):
        assert not v[(c + j) % 32]
    rng = np.random.default_rng(1)
    idx = rb.sample_indices(rng, 4000)
    assert rb.valid_mask(idx).all()
    counts = np.bincount(idx, minlength=32)[v]
    assert counts.min() > 0.6 * counts.mean()   # roughly uniform over valid indices
    s, a, r, s2, t = rb.gather(idx[:8])
    for k in range(8):                            # stack frames are consecutive rows
        i = idx[k]
        assert (s[k, 0, 0, 3] == rb.frames[i, 0, 0]) and (s2[k, 0, 0, 3] == rb.frames[(i + 1) % 32, 0, 0])


def test_epsilon_schedule_endpoints():
    from atari_rescale.train import epsilon_at
    cfg = Config(game="Breakout", method="c51", seed=1)
    assert epsilon_at(0, cfg) == 1.0 and epsilon_at(20_000, cfg) == 1.0
    assert np.isclose(epsilon_at(20_000 + 125_000, cfg), 0.01 + 0.99 * 0.5)
    assert np.isclose(epsilon_at(270_000, cfg), 0.01) and epsilon_at(10 ** 7, cfg) == 0.01


def test_inplace_stack_shift_equals_roll():
    rng = np.random.default_rng(0)
    st = rng.integers(0, 255, (84, 84, 4), dtype=np.uint8)
    obs = rng.integers(0, 255, (84, 84), dtype=np.uint8)
    ref = np.roll(st, -1, axis=-1)
    ref[..., -1] = obs
    got = st.copy()
    got[..., :-1] = got[..., 1:]
    got[..., -1] = obs
    np.testing.assert_array_equal(ref, got)
