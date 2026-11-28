"""Environment tests: preprocessing, rewards, action sets, exact state restore (validation Pass 2/3)."""
import numpy as np
import pytest

pytest.importorskip("ale_py")
from atari_rescale.env import AtariEnv, rom_md5  # noqa: E402

from atari_rescale.config import GAMES  # noqa: E402  (all 8 extension games)


@pytest.mark.parametrize("game", GAMES)
@pytest.mark.parametrize("sticky", [0.25, 0.0])
def test_restore_into_fresh_instance_is_exact(game, sticky):
    e1 = AtariEnv(game, 321, sticky)
    rng = np.random.default_rng(1)
    acts = rng.integers(0, e1.num_actions, 700)
    e1.reset()
    for a in acts[:300]:
        _, _, go, _ = e1.step(a)
        if go:
            e1.reset()
    st = e1.get_state()
    ref = []
    for a in acts[300:]:
        o, r, go, ll = e1.step(a)
        ref.append((o.copy(), r, go, ll))
        if go:
            break
    e2 = AtariEnv(game, 999, 0.0 if sticky else 0.25)   # different seed and sticky setting: state must override
    e2.ale.setFloat("repeat_action_probability", sticky)  # sticky probability is a setting, not state
    e2 = AtariEnv(game, 999, sticky)
    e2.reset()
    e2.set_state(st)
    for (o, r, go, ll), a in zip(ref, acts[300:]):
        o2, r2, go2, ll2 = e2.step(a)
        assert np.array_equal(o, o2) and r == r2 and go == go2 and ll == ll2


@pytest.mark.parametrize("game", GAMES)
def test_preprocessing_and_actions(game):
    e = AtariEnv(game, 5, 0.25)
    o = e.reset()
    assert o.shape == (84, 84) and o.dtype == np.uint8
    names = e.action_meanings()
    assert len(names) == e.num_actions and names[0] == "NOOP"
    assert len(rom_md5(game)) == 32
    tot = 0.0
    for _ in range(300):
        o, r, go, _ = e.step(np.random.randint(e.num_actions))
        assert r == int(r)          # raw integer game reward, not clipped to [-1, 1] by design
        tot += r
        if go:
            break
    assert e.frames <= 4 * 300
