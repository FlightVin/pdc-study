"""Streaming reward statistics (project.md §11 "Continuous counters"). Deterministic reservoir for quantiles."""
import hashlib

import numpy as np


class RewardStats:
    """Accumulates raw reward statistics. Quantile reservoir uses its own RNG (never the training RNG)."""

    def __init__(self, seed: int, reservoir: int = 4096):
        self.rng = np.random.default_rng(seed)
        self.k = reservoir
        self.res = np.zeros(reservoir, np.float64)
        self.reset_counts()

    def reset_counts(self):
        self.n = 0
        self.nz = self.pos = self.neg = 0
        self.s = self.ss = 0.0
        self.mn, self.mx = np.inf, -np.inf
        self.clip_altered = 0
        self.nz_s = self.nz_ss = 0.0
        self.nres = 0           # number of nonzero magnitudes offered to the reservoir

    def add(self, r: float):
        self.n += 1
        if r != 0.0:
            self.nz += 1
            self.pos += r > 0
            self.neg += r < 0
            self.nz_s += r
            self.nz_ss += r * r
            if abs(r) > 1.0:
                self.clip_altered += 1
            m = abs(r)
            if self.nres < self.k:
                self.res[self.nres] = m
            else:
                j = self.rng.integers(0, self.nres + 1)
                if j < self.k:
                    self.res[j] = m
            self.nres += 1
            self.s += r
            self.ss += r * r
            if r < self.mn:
                self.mn = r
            if r > self.mx:
                self.mx = r
        else:
            if 0.0 < self.mn:
                self.mn = 0.0
            if 0.0 > self.mx:
                self.mx = 0.0

    def summary(self) -> dict:
        n = max(self.n, 1)
        mean = self.s / n
        var = max(self.ss / n - mean * mean, 0.0)
        out = {"count": self.n, "nonzero_frac": self.nz / n if self.n else None,
               "pos_frac": self.pos / n if self.n else None, "neg_frac": self.neg / n if self.n else None,
               "mean": mean if self.n else None, "std": var ** 0.5 if self.n else None,
               "min": None if self.n == 0 else float(self.mn), "max": None if self.n == 0 else float(self.mx),
               "clip_altered_frac": self.clip_altered / n if self.n else None,
               "nonzero_count": self.nz}
        if self.nz:
            nm = self.nz_s / self.nz
            out["nonzero_mean"] = nm
            out["nonzero_std"] = max(self.nz_ss / self.nz - nm * nm, 0.0) ** 0.5
            sample = self.res[:min(self.nres, self.k)]
            out["nonzero_abs_quantiles"] = dict(zip(["q50", "q90", "q99", "max_in_sample"],
                                                    [float(np.quantile(sample, q)) for q in (0.5, 0.9, 0.99, 1.0)]))
        else:
            out["nonzero_mean"] = out["nonzero_std"] = out["nonzero_abs_quantiles"] = None
        return out

    def state_dict(self):
        return {k: getattr(self, k) for k in ("n", "nz", "pos", "neg", "s", "ss", "mn", "mx", "clip_altered",
                                               "nz_s", "nz_ss", "nres", "k")} | {
            "res": self.res.copy(), "rng": self.rng.bit_generator.state}

    def load_state_dict(self, d):
        for k in ("n", "nz", "pos", "neg", "s", "ss", "mn", "mx", "clip_altered", "nz_s", "nz_ss", "nres", "k"):
            setattr(self, k, d[k])
        self.res = np.asarray(d["res"]).copy()
        self.rng.bit_generator.state = d["rng"]


# ------------------------------------------------- discovery measures (upper-tail amendment §11; review P3.3)
# Quantization width revised from 32 to 8 (32 levels) before any comparative result existed (decision D-X20): with
# width 32 the key was near-degenerate on random play (SpaceInvaders 2, Breakout 8, Pong 24 distinct keys / 20K steps).
COVERAGE_GRID, COVERAGE_BLOCK, COVERAGE_LEVEL_WIDTH = 7, 12, 8
COVERAGE_KEY_BYTES = COVERAGE_GRID * COVERAGE_GRID          # 49
_COVERAGE_DIV = COVERAGE_BLOCK * COVERAGE_BLOCK * COVERAGE_LEVEL_WIDTH   # floor(mean/8) = floor(sum/1152)


def coverage_key(obs):
    """Pre-registered coverage-proxy key (review P3.3, revised by D-X20 before any comparative result): the 84x84
    uint8 training observation average-pooled into a 7x7 grid of 12x12 blocks; each block mean quantized as
    floor(mean / 8) (values 0..31); the key is the exact 49-byte string. Integer arithmetic: floor(mean/8) ==
    floor(block_sum / 1152) exactly."""
    g, b = COVERAGE_GRID, COVERAGE_BLOCK
    sums = obs.reshape(g, b, g, b).sum(axis=(1, 3), dtype=np.int32)
    return (sums // _COVERAGE_DIV).astype(np.uint8).tobytes()


COVERAGE_HASH = "blake2b-64"
COVERAGE_LABEL = (f"coverage proxy: {COVERAGE_GRID}x{COVERAGE_GRID} grid of {COVERAGE_BLOCK}x{COVERAGE_BLOCK} blocks, "
                  f"floor(mean/{COVERAGE_LEVEL_WIDTH}), {COVERAGE_HASH} hash")


def coverage_hash(key):
    """64-bit identifier of a 49-byte coverage key: hashlib.blake2b(key, digest_size=8), read as a little-endian
    uint64 (audit UT-I-3, decision D-X20). Collision probability for n keys is about n^2 / 2^65 (2.7e-6 at 10M)."""
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")


class CoverageProxy:
    """COVERAGE PROXY (not a measure of useful exploration) over all training observations returned by env.step.
    Never touches learning, RNG or actions.

    State: `cumulative` = sorted unique uint64 hashes of all keys seen before the current window; `window` = Python set
    of ALL hashes seen in the current window (audit UT-F F1), whether or not they were seen before. At each bookkeeping
    point take_window() reports
      distinct_cells_in_window = |window|                      (history-independent),
      new_cells_window         = |window - cumulative|         (history-dependent; + carry from an old checkpoint),
      distinct_cells           = |cumulative U window|         (cumulative),
    then merges the window into `cumulative` (np.union1d) and starts the next window. Memory: 8 bytes per cumulative
    key plus the window set (at most 250K hashes)."""

    def __init__(self, started_env_step=0):
        self.cumulative = np.zeros(0, np.uint64)
        self.window = set()
        self.started_env_step = int(started_env_step)
        self.window_start_env_step = int(started_env_step)
        self.carry_new = 0          # new keys counted by an old-format checkpoint in the current window

    def add(self, obs):
        self.window.add(coverage_hash(coverage_key(obs)))

    def _window_array(self):
        return np.sort(np.fromiter(self.window, np.uint64, count=len(self.window)))

    def take_window(self, env_steps, window_len):
        """Record for the window ending at env_steps; merges the window and starts the next one. The window is complete
        when it covers all of (env_steps - window_len, env_steps] with hashes (not after a fresh-history restore)."""
        w = self._window_array()
        # Both arrays are sorted and unique: find the window hashes absent from `cumulative` by binary search and insert
        # them in place (O(m log n + n)); same result as setdiff1d/union1d, without re-sorting n keys every window.
        c = self.cumulative
        if c.size:
            pos = np.searchsorted(c, w)
            present = c[np.minimum(pos, c.size - 1)] == w
            fresh, fpos = w[~present], pos[~present]
        else:
            fresh, fpos = w, np.zeros(w.size, np.int64)
        new = int(fresh.size) + self.carry_new
        self.cumulative = np.insert(c, fpos, fresh) if fresh.size else c
        rec = {"distinct_cells": int(self.cumulative.size), "new_cells_window": new,
               "distinct_cells_in_window": int(w.size), "window_start_env_step": self.window_start_env_step,
               "window_complete": self.carry_new == 0 and self.window_start_env_step == int(env_steps) - window_len}
        self.window = set()
        self.carry_new = 0
        self.window_start_env_step = int(env_steps)
        return rec

    def state_dict(self):
        return {"format": COVERAGE_HASH, "cumulative": self.cumulative.copy(), "window": self._window_array(),
                "started_env_step": self.started_env_step, "window_start_env_step": self.window_start_env_step,
                "carry_new": self.carry_new}

    def load_state_dict(self, d, restored_env_step=None):
        if d.get("format") == COVERAGE_HASH:
            self.cumulative = np.asarray(d["cumulative"], np.uint64)
            self.window = set(np.asarray(d["window"], np.uint64).tolist())
            self.started_env_step = int(d["started_env_step"])
            self.window_start_env_step = int(d["window_start_env_step"])
            self.carry_new = int(d["carry_new"])
            return
        # Older format ([n, 49] uint8 keys, a new-key window counter): hash the keys. The window's set of hashes is
        # unknown, so the current window is marked incomplete; its new-key count carries over.
        arr = np.asarray(d["keys"], np.uint8).reshape(-1, COVERAGE_KEY_BYTES)
        self.cumulative = np.unique(np.array([coverage_hash(r.tobytes()) for r in arr], np.uint64))
        self.window = set()
        self.started_env_step = int(d["started_env_step"])
        self.window_start_env_step = int(restored_env_step if restored_env_step is not None else self.started_env_step)
        self.carry_new = int(d["new_window"])

    def all_hashes(self):
        """Sorted unique hashes seen so far (cumulative U window); for tests and analysis."""
        return np.union1d(self.cumulative, self._window_array())


class FirstRewardEvents:
    """First env step at which each distinct raw per-step reward value (key str(float)) was observed."""

    def __init__(self, started_env_step=0):
        self.first = {}
        self.started_env_step = int(started_env_step)

    def add(self, r, env_step):
        k = str(float(r))
        if k not in self.first:
            self.first[k] = int(env_step)

    def state_dict(self):
        return {"first": dict(self.first), "started_env_step": self.started_env_step}

    def load_state_dict(self, d):
        self.first = dict(d["first"])
        self.started_env_step = int(d["started_env_step"])
