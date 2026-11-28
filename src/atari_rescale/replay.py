"""Uniform replay with Dopamine circular-buffer semantics (behavioral reference: circular_replay_buffer.py at 485ea99).

Rows hold single frames. Row i = (frame on which action i was taken, action i, raw reward i, terminal i,
episode_end i, padding i). Before the first transition of every episode, stack_size - 1 zero "padding" rows are
written (they count toward add_count and capacity, as in Dopamine). Padding rows are never sampled (the reference
JAX C51 buffer gives them priority 0).

Index i is valid (update_horizon 1, stack 4) iff:
  - it has been written, and when the buffer is not full: stack_size-1 <= i < cursor-1;
  - it is not in the cursor's invalid range {c-1, c, ..., c+stack_size-1} (mod capacity);
  - no terminal in rows i-3..i-1 (the stack does not cross a terminal);
  - not (episode_end[i] and not terminal[i])  (a truncated last transition has no valid next state);
  - not padding[i].
Sampling: i.i.d. uniform over valid indices by vectorized rejection (project.md §6 "Uniform"; Dopamine's JAX C51
uses stratified sampling over equal priorities, see source_audit.md §4).
State = rows i-3..i; next state = rows i-2..i+1 (undefined, masked, when terminal).
"""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity=1_000_000, stack_size=4, screen=84, frames=None, store_frames=True):
        self.capacity, self.k = int(capacity), int(stack_size)
        self.store_frames = store_frames
        self.pending_writes = []        # (row, frame or None) when frames live elsewhere (device replay)
        if store_frames:
            self.frames = frames if frames is not None else np.zeros((self.capacity, screen, screen), np.uint8)
        else:
            self.frames = None
        self.action = np.zeros(self.capacity, np.int32)
        self.reward = np.zeros(self.capacity, np.float32)
        self.terminal = np.zeros(self.capacity, np.bool_)
        self.episode_end = np.zeros(self.capacity, np.bool_)
        self.padding = np.zeros(self.capacity, np.bool_)
        self.add_count = 0
        self.next_is_episode_start = True

    @property
    def cursor(self) -> int:
        return self.add_count % self.capacity

    def is_full(self) -> bool:
        return self.add_count >= self.capacity

    def _write(self, frame, action, reward, terminal, episode_end, padding):
        c = self.cursor
        if not self.store_frames:
            self.pending_writes.append((c, frame))
        elif frame is None:
            self.frames[c].fill(0)
        else:
            self.frames[c] = frame
        self.action[c], self.reward[c] = action, reward
        self.terminal[c], self.episode_end[c], self.padding[c] = terminal, episode_end, padding
        self.add_count += 1
        return c

    def add(self, frame, action, reward, terminal, episode_end=False):
        """Returns the list of rows written (padding rows first)."""
        rows = []
        if self.next_is_episode_start:
            for _ in range(self.k - 1):
                rows.append(self._write(None, 0, 0.0, False, False, True))
            self.next_is_episode_start = False
        ended = bool(episode_end or terminal)
        rows.append(self._write(frame, action, reward, bool(terminal), ended, False))
        if ended:
            self.next_is_episode_start = True
        return rows

    def valid_mask(self, idx: np.ndarray) -> np.ndarray:
        cap, k, c = self.capacity, self.k, self.cursor
        ok = np.ones(idx.shape, np.bool_)
        if not self.is_full():
            ok &= (idx >= k - 1) & (idx < c - 1)
        d = (idx - (c - 1)) % cap                      # invalid range: c-1 .. c+k-1
        ok &= ~(d <= k)
        for j in range(1, k):                          # terminal in rows i-3..i-1
            ok &= ~self.terminal[(idx - j) % cap]
        ok &= ~(self.episode_end[idx] & ~self.terminal[idx])
        ok &= ~self.padding[idx]
        return ok

    def sample_indices(self, rng: np.random.Generator, batch: int) -> np.ndarray:
        hi = self.capacity if self.is_full() else self.cursor
        out = np.empty(0, np.int64)
        for _ in range(1000):
            cand = rng.integers(0, hi, size=4 * batch)
            out = np.concatenate([out, cand[self.valid_mask(cand)]])
            if out.size >= batch:
                return out[:batch]
        raise RuntimeError("replay: could not sample enough valid indices")

    def gather(self, idx: np.ndarray):
        cap, k = self.capacity, self.k
        offs = np.arange(-(k - 1), 2)                  # rows i-3 .. i+1
        rows = (idx[:, None] + offs[None, :]) % cap
        f = self.frames[rows]                          # [B, k+1, H, W]
        state = np.moveaxis(f[:, :k], 1, -1)           # [B, H, W, k]
        next_state = np.moveaxis(f[:, 1:], 1, -1)
        return state, self.action[idx], self.reward[idx], next_state, self.terminal[idx]

    # -- checkpoint support (frames are saved separately in append-only chunks) --
    def meta_state(self) -> dict:
        return {"action": self.action, "reward": self.reward, "terminal": self.terminal,
                "episode_end": self.episode_end, "padding": self.padding, "add_count": self.add_count,
                "next_is_episode_start": self.next_is_episode_start, "capacity": self.capacity}

    def load_meta_state(self, d: dict):
        assert int(d["capacity"]) == self.capacity
        for key in ("action", "reward", "terminal", "episode_end", "padding"):
            getattr(self, key)[...] = d[key]
        self.add_count = int(d["add_count"])
        self.next_is_episode_start = bool(d["next_is_episode_start"])
