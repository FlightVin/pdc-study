"""Host-RAM replay for many learners. Frames stored once (uint8 84x84); stacks are built on the GPU at sample time
(learner.build_stacks), zero-padded before the episode start (Dopamine convention). Spec §4.

Entry i of learner l holds: the frame observed at a step, the action taken, the clipped reward, the terminal flag,
`valid` (1 if a transition starts here) and `off` = entries since the episode's first frame (capped at stack-1).
At an episode end the final observation is written as an extra entry with valid = 0, so s' of the last
transition is the true final frame.
"""
import numpy as np


class Replay:
    def __init__(self, n_learners, capacity, rngs, stack=4):
        """rngs: one numpy Generator per learner (replay index draws)."""
        self.n, self.cap, self.stack = n_learners, capacity, stack
        self.frames = np.zeros((n_learners, capacity, 84, 84), np.uint8)
        self.act = np.zeros((n_learners, capacity), np.int32)
        self.rew = np.zeros((n_learners, capacity), np.float32)
        self.term = np.zeros((n_learners, capacity), np.float32)
        self.valid = np.zeros((n_learners, capacity), np.bool_)
        self.off = np.zeros((n_learners, capacity), np.int8)
        self.cur = np.zeros(n_learners, np.int64)      # next write position
        self.count = np.zeros(n_learners, np.int64)    # total entries written
        self.rngs = rngs

    def write_all(self, frames, actions, rewards, terminals, valid, off, which=None):
        """Vectorised write of one entry for each learner in `which` (default: all)."""
        L = np.arange(self.n) if which is None else np.asarray(which)
        if len(L) == 0:
            return
        c = self.cur[L]
        self.frames[L, c] = frames
        self.act[L, c] = actions
        self.rew[L, c] = rewards
        self.term[L, c] = terminals
        self.valid[L, c] = valid
        self.off[L, c] = np.minimum(off, self.stack - 1)
        self.cur[L] = (c + 1) % self.cap
        self.count[L] += 1

    def _ok(self, l, idx):
        """A start index is usable if it is a valid transition, its successor is written, and none of the
        frames idx-stack+1 .. idx+1 has been overwritten by newer data."""
        c, full = self.cur[l], self.count[l] >= self.cap
        ok = self.valid[l, idx]
        ok &= (idx + 1) % self.cap != c                       # successor exists
        if full:
            ok &= ((idx - c) % self.cap) >= self.stack - 1     # older stack frames not overwritten
        return ok

    def sample_idx(self, batch):
        out = np.empty((self.n, batch), np.int64)
        for l in range(self.n):
            hi = min(self.count[l], self.cap)
            need, got = batch, []
            while need > 0:
                cand = self.rngs[l].integers(0, hi, size=2 * need + 8)
                cand = cand[self._ok(l, cand)][:need]
                got.append(cand)
                need -= len(cand)
            out[l] = np.concatenate(got) if len(got) > 1 else got[0]
        return out

    def gather(self, idx):
        """idx [n, B] -> frames [n, B, stack+1, 84, 84] (entries idx-stack+1 .. idx+1), off, a, r, d [n, B]."""
        n, B = idx.shape
        ks = np.arange(-(self.stack - 1), 2)
        pos = (idx[..., None] + ks) % self.cap
        li = np.arange(n)[:, None]
        return dict(frames=self.frames[li[..., None], pos], off=self.off[li, idx].astype(np.int32),
                    a=self.act[li, idx], r=self.rew[li, idx], d=self.term[li, idx])
