"""Return and level-k GT bookkeeping (brief pmt-diag; project.md §6.7 items 3 and 5; mta-spec §1, §3)."""
import numpy as np
import pytest

from pdc_mta.diag.targets import END_GAME, END_HORIZON, END_LIFE, Accumulator, reference_targets

g = 0.99


def _run_acc(rewards, lives, overs, values, gbar, horizon, L):
    acc = Accumulator(gbar, horizon, L)
    t = 0
    while True:
        acc.value(values[t])
        if acc.step(rewards[t], lives[t], overs[t]):
            return acc
        t += 1


def test_hand_made_sequence_with_life_loss_inside_window():
    # G_bar = 16 -> c = 8 / 16 = 0.5. A life is lost in step 3 (0-based); its reward 4 still counts.
    rewards = [2.0, 0.0, 6.0, 4.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    lives = [False, False, False, True, False, False, False, False, False, False]
    overs = [False] * 10
    values = [9.0, 1.0, -2.0, 3.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0]   # v_t at s_t; v_0 unused
    L = 8
    acc = _run_acc(rewards, lives, overs, values, gbar=16.0, horizon=500, L=L)
    # hand computation
    G = 0.5 * (2 + 0 + g ** 2 * 6 + g ** 3 * 4)
    expect = [
        0.5 * 2 + g * 1.0,                              # k = 1: r0 + gamma v1
        0.5 * (2 + 0) + g ** 2 * (-2.0),                # k = 2
        0.5 * (2 + 0 + g ** 2 * 6) + g ** 3 * 3.0,      # k = 3
    ] + [G] * 5                                         # k = 4..8: cut at the life loss, rewards only
    assert acc.t == 4 and acc.end_code == END_LIFE
    assert acc.ret == pytest.approx(G, abs=1e-12)
    np.testing.assert_allclose(acc.levels, expect, atol=1e-12)
    G_ref, lv_ref, T_ref = reference_targets(rewards, np.array(lives) | np.array(overs), values, 16.0, 500, L)
    assert T_ref == 4 and G_ref == pytest.approx(G, abs=1e-12)
    np.testing.assert_allclose(lv_ref, expect, atol=1e-12)


def test_game_over_on_the_kth_step_cuts_level_k():
    rewards = [1.0, 1.0, 1.0]
    lives = [False, False, False]
    overs = [False, False, True]
    values = [0.0, 5.0, 7.0, 99.0]
    acc = _run_acc(rewards, lives, overs, values, gbar=8.0, horizon=500, L=4)   # c = 1
    G = 1 + g + g ** 2
    assert acc.end_code == END_GAME and acc.t == 3
    np.testing.assert_allclose(acc.levels, [1 + g * 5.0, 1 + g + g ** 2 * 7.0, G, G], atol=1e-12)


def test_horizon_truncates_without_bootstrap():
    H = 12
    rewards = np.arange(1.0, H + 5)
    values = np.linspace(-1, 1, H + 5)
    acc = _run_acc(rewards, [False] * (H + 5), [False] * (H + 5), values, gbar=8.0, horizon=H, L=3)
    assert acc.end_code == END_HORIZON and acc.t == H
    assert acc.ret == pytest.approx(sum(g ** t * rewards[t] for t in range(H)), abs=1e-12)
    np.testing.assert_allclose(
        acc.levels, [sum(g ** t * rewards[t] for t in range(k)) + g ** k * values[k] for k in (1, 2, 3)], atol=1e-12)


def test_small_gbar_is_floored():
    acc = _run_acc([1.0], [False], [True], [0.0], gbar=0.0, horizon=10, L=1)
    assert acc.ret == pytest.approx(8.0 / 1e-3)


@pytest.mark.parametrize("seed", range(20))
def test_accumulator_matches_reference_on_random_sequences(seed):
    rng = np.random.default_rng(seed)
    n = 60
    rewards = rng.integers(-3, 10, n).astype(float)
    lives = rng.random(n) < 0.05
    overs = rng.random(n) < 0.02
    values = rng.normal(0, 3, n)
    H = int(rng.integers(9, 50))
    L = 8
    acc = _run_acc(rewards, lives, overs, values, gbar=float(rng.uniform(0.5, 50)), horizon=H, L=L)
    G, lv, T = reference_targets(rewards, lives | overs, values, acc_gbar(acc), H, L)
    assert acc.t == T
    assert acc.ret == pytest.approx(G, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(acc.levels, lv, rtol=1e-12, atol=1e-12)


def acc_gbar(acc):
    return 8.0 / acc.c
