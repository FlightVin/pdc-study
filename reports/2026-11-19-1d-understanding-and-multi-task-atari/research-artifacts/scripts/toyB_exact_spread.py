"""Exact policy-made spread of PDC levels on task B (the deceptive line) of the 1-D sketch, section 8.6.

Arithmetic only (no learning). Reproduces the table in
reports/2026-11-17-pdc-atari/next_1d_task_pdc_sketch.md section 8.6.

Task B: states 0..N-1 on a line; actions 0 = left, 1 = right; each move is fixed (one state).
States 0 and N-1 end the episode. Entering state 0 gives r_near = 0.1; entering state N-1 gives r_far = 1.
All other rewards are 0. Fixed policy pi = "right with probability p" at every state.

Level k at (s, a): the first action a is fixed, the next k actions are drawn from pi, then gamma^k * Q0(s_k, a_k),
where Q0 is the exact value of pi (draft Definition 2.1 / Lemma 2.1). Paths that end earlier stop there.
gap = (mean of the best half of the level's probability mass) - (mean of the level).

Usage: python -I toyB_exact_spread.py
"""
import numpy as np


def solve(N, gamma, p, r_near=0.1, r_far=1.0):
    def step(s, a):
        s2 = s + (1 if a == 1 else -1)
        r = r_near if s2 == 0 else (r_far if s2 == N - 1 else 0.0)
        return s2, r, (s2 == 0 or s2 == N - 1)

    pi = np.array([1.0 - p, p])
    V = np.zeros(N)
    for _ in range(200000):
        Vn = V.copy()
        for s in range(1, N - 1):
            q = []
            for a in (0, 1):
                s2, r, d = step(s, a)
                q.append(r + (0.0 if d else gamma * V[s2]))
            Vn[s] = pi @ np.array(q)
        if np.max(np.abs(Vn - V)) < 1e-13:
            V = Vn
            break
        V = Vn

    def Q(s, a):
        s2, r, d = step(s, a)
        return r + (0.0 if d else gamma * V[s2])

    def level(s, a, k):
        out = []

        def rec(s, a, j, prob, acc):
            if j == k:
                out.append((prob, acc + gamma ** j * Q(s, a)))
                return
            s2, r, d = step(s, a)
            acc2 = acc + gamma ** j * r
            if d:
                out.append((prob, acc2))
                return
            for a2 in (0, 1):
                if pi[a2] > 0:
                    rec(s2, a2, j + 1, prob * pi[a2], acc2)

        rec(s, a, 0, 1.0, 0.0)
        return out

    return V, level


def gap(law, share=0.5):
    law = sorted(law, key=lambda x: -x[1])
    mean = sum(p * v for p, v in law)
    rem, top = share, 0.0
    for p, v in law:
        t = min(p, rem)
        top += t * v
        rem -= t
        if rem <= 1e-15:
            break
    return top / share - mean


if __name__ == "__main__":
    for N in (10, 20):
        gamma = 0.99
        print(f"N = {N}, gamma = {gamma}: median gap over all (state, action) pairs")
        print("p      k=1    k=2    k=4    k=8")
        for p in (0.5, 0.7, 0.9, 0.99):
            V, level = solve(N, gamma, p)
            row = []
            for k in (1, 2, 4, 8):
                gaps = [gap(level(s, a, k)) for s in range(1, N - 1) for a in (0, 1)]
                row.append(f"{np.median(gaps):.3f}")
            print(f"{p:<6} " + "  ".join(row))
