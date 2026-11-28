"""Diagnostic: is ALE cloneState/restoreState exact for sticky-action play? (not a production script)"""
import numpy as np
from atari_rescale.env import AtariEnv, _rom_path
import ale_py
print("ale_py", ale_py.__version__)
def roll(env, acts):
    out = []
    for a in acts:
        o, r, go, ll = env.step(a)
        out.append((o.copy(), r, go, env.ale.getFrameNumber(), env.ale.getEpisodeFrameNumber()))
    return out
rng = np.random.default_rng(0)
acts = rng.integers(0, 6, 400)
e1 = AtariEnv("Qbert", 123, 0.25); e1.reset(); roll(e1, acts[:200])
st = e1.get_state()
ref = roll(e1, acts[200:])
for label, fresh in (("same-instance", False), ("fresh-instance", True)):
    e2 = AtariEnv("Qbert", 123, 0.25) if fresh else e1
    if fresh: e2.reset()
    e2.set_state(st)
    got = roll(e2, acts[200:])
    bad = [i for i, (x, y) in enumerate(zip(ref, got)) if not (np.array_equal(x[0], y[0]) and x[1] == y[1])]
    print(label, "first mismatch", bad[:5], "n", len(bad), "frame# ref/got", ref[0][3:], got[0][3:])
    if bad:
        i = bad[0]; print("  pixels differing", int((ref[i][0] != got[i][0]).sum()))
# sticky off control
e1 = AtariEnv("Qbert", 123, 0.0); e1.reset(); roll(e1, acts[:200]); st = e1.get_state(); ref = roll(e1, acts[200:])
e2 = AtariEnv("Qbert", 123, 0.0); e2.reset(); e2.set_state(st); got = roll(e2, acts[200:])
print("sticky0 fresh mismatches", sum(not np.array_equal(x[0], y[0]) for x, y in zip(ref, got)))
print([m for m in dir(e1.ale) if "tate" in m or "eed" in m])
