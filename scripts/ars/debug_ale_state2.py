"""Diagnostic: ALEState serialization paths into a fresh ALE instance (not a production script)."""
import pickle
import numpy as np
from atari_rescale.env import AtariEnv
def roll(env, acts):
    return [(lambda o: (o[0].copy(), o[1]))(env.step(a)) for a in acts]
rng = np.random.default_rng(0)
acts = rng.integers(0, 6, 400)
for sticky in (0.25, 0.0):
    e1 = AtariEnv("Qbert", 123, sticky); e1.reset(); roll(e1, acts[:200])
    st = e1.ale.cloneState(include_rng=True); buf = e1._buf.copy(); lives = e1.lives
    blob = pickle.dumps(st)
    ser = st.serialize() if hasattr(st, "serialize") else None
    ref = roll(e1, acts[200:])
    for label in ("pickle", "pickle-noreset"):
        e2 = AtariEnv("Qbert", 123, sticky)
        if label == "pickle": e2.reset()
        e2.ale.restoreState(pickle.loads(blob)); e2._buf[...] = buf; e2.lives = lives
        got = roll(e2, acts[200:])
        print(sticky, label, "mismatches", sum(not (np.array_equal(x[0], y[0]) and x[1] == y[1]) for x, y in zip(ref, got)))
    print("serialize available:", ser is not None, type(ser))
