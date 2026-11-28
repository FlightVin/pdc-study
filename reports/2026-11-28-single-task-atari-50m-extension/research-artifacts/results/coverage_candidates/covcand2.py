import numpy as np
from atari_rescale.env import AtariEnv
from atari_rescale.config import GAMES
C = {"E_12x12_q32": (7, 32), "F_7x7_q8": (12, 8), "G_7x7_q16": (12, 16)}
N = 20000
for g in GAMES:
    e = AtariEnv(g, 11, 0.25); e.reset(); rng = np.random.default_rng(3)
    sets = {k: set() for k in C}; half = {}
    for t in range(N):
        o, r, go, _ = e.step(int(rng.integers(e.num_actions)))
        for k, (b, q) in C.items():
            n = 84 // b
            m = o.reshape(n, b, n, b).astype(np.int32).sum((1, 3)) // (b * b * q)
            sets[k].add(m.astype(np.uint8).tobytes())
        if t == N // 2 - 1:
            half = {k: len(v) for k, v in sets.items()}
        if go:
            e.reset()
    print(g, {k: (half[k], len(v), round(len(v) / N, 3)) for k, v in sets.items()}, flush=True)
