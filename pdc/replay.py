"""Host-RAM replay for many learners. Frames stored once (uint8 84x84); stacks of 4 built at sample time,
zero-padded before the episode start (Dopamine convention). Spec §4.

Entry i of learner l holds: the frame observed at a step, the action taken, the clipped reward, the terminal flag,
`valid` (1 if a transition starts here) and `off` = entries since the episode's first frame (capped at 3).
At an episode end the final observation is written as an extra entry with valid = 0, so s' of the last
transition is the true final frame.
"""
import numpy as np

STACK = 4


class Replay:
    def __init__(self, n_learners, capacity, rng):
        """rng: one numpy Generator per learner."""
        self.n, self.cap = n_learners, capacity
        self.frames = np.zeros((n_learners, capacity, 84, 84), np.uint8)
        self.act = np.zeros((n_learners, capacity), np.int32)
        self.rew = np.zeros((n_learners, capacity), np.float32)
        self.term = np.zeros((n_learners, capacity), np.float32)
        self.valid = np.zeros((n_learners, capacity), np.bool_)
        self.off = np.zeros((n_learners, capacity), np.int8)
        self.cur = np.zeros(n_learners, np.int64)      # next write position
        self.count = np.zeros(n_learners, np.int64)    # total entries written
        self.rng = rng

    def write(self, l, frame, action, reward, terminal, valid, off):
        c = self.cur[l]
        self.frames[l, c] = frame
        self.act[l, c] = action
        self.rew[l, c] = reward
        self.term[l, c] = terminal
        self.valid[l, c] = valid
        self.off[l, c] = min(off, STACK - 1)
        self.cur[l] = (c + 1) % self.cap
        self.count[l] += 1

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
        self.off[L, c] = np.minimum(off, STACK - 1)
        self.cur[L] = (c + 1) % self.cap
        self.count[L] += 1

    def _ok(self, l, idx):
        """A start index is usable if it is a valid transition, its successor is written, and none of the
        frames idx-3 .. idx+1 has been overwritten by newer data."""
        c, full = self.cur[l], self.count[l] >= self.cap
        ok = self.valid[l, idx]
        ok &= (idx + 1) % self.cap != c                       # successor exists
        if full:
            d = (idx - c) % self.cap                          # age rank: 0 = oldest entry
            ok &= d >= STACK - 1                              # older stack frames not overwritten
        return ok

    def sample_idx(self, batch):
        out = np.empty((self.n, batch), np.int64)
        for l in range(self.n):
            hi = min(self.count[l], self.cap)
            need, got = batch, []
            while need > 0:
                cand = self.rng[l].integers(0, hi, size=2 * need + 8)
                cand = cand[self._ok(l, cand)][:need]
                got.append(cand)
                need -= len(cand)
            out[l] = np.concatenate(got)
        return out

    def gather(self, idx):
        """idx [n, B] -> dict s, s2 [n, B, 84, 84, 4] uint8, a, r, d [n, B]."""
        n, B = idx.shape
        ks = np.arange(-(STACK - 1), 2)                       # idx-3 .. idx+1
        pos = (idx[..., None] + ks) % self.cap                # [n, B, 5]
        li = np.arange(n)[:, None, None]
        fr = self.frames[li, pos]                             # [n, B, 5, 84, 84]
        off_s = self.off[np.arange(n)[:, None], idx]          # [n, B]
        off_s2 = np.minimum(off_s + 1, STACK - 1)
        # frame k of the state (k = 0 oldest .. 3 newest) is real iff off >= 3 - k
        m_s = (off_s[..., None] >= (STACK - 1 - np.arange(STACK)))       # [n, B, 4]
        m_s2 = (off_s2[..., None] >= (STACK - 1 - np.arange(STACK)))
        s = fr[:, :, :STACK] * m_s[..., None, None]
        s2 = fr[:, :, 1:] * m_s2[..., None, None]
        a = self.act[np.arange(n)[:, None], idx]
        r = self.rew[np.arange(n)[:, None], idx]
        d = self.term[np.arange(n)[:, None], idx]
        return dict(s=np.moveaxis(s, 2, -1), s2=np.moveaxis(s2, 2, -1), a=a, r=r, d=d)
