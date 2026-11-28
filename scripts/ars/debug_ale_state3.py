"""Diagnostic: which emulator history leaks past ALE restoreState (not a production script)."""
import numpy as np
from atari_rescale.env import AtariEnv
rng = np.random.default_rng(0)
acts = rng.integers(0, 6, 400)
def mk(game, sticky=0.0):
    e = AtariEnv(game, 123, sticky); e.reset(); return e
for game in ("Qbert", "Breakout"):
    e1 = mk(game); [e1.step(a) for a in acts[:200]]
    st = e1.ale.cloneState(include_rng=True); ram0 = e1.ale.getRAM().copy()
    ref = [(e1.step(a)[0].copy(), e1.ale.getRAM().copy()) for a in acts[200:203]]
    for label, pre in (("fresh", 0), ("fresh+same200", 200), ("fresh+other50", -50)):
        e2 = mk(game)
        if pre > 0: [e2.step(a) for a in acts[:pre]]
        if pre < 0: [e2.step(a) for a in rng.integers(0, 6, -pre)]
        e2.ale.restoreState(st); e2._buf[...] = e1._buf  # buf irrelevant for next obs
        same_ram = np.array_equal(e2.ale.getRAM(), ram0)
        got = [(e2.step(a)[0].copy(), e2.ale.getRAM().copy()) for a in acts[200:203]]
        print(game, label, "ram_after_restore_equal", same_ram, "step obs equal", [np.array_equal(x[0], y[0]) for x, y in zip(ref, got)],
              "ram equal", [np.array_equal(x[1], y[1]) for x, y in zip(ref, got)])
