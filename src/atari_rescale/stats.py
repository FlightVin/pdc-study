"""Streaming reward statistics (project.md §11 "Continuous counters"). Deterministic reservoir for quantiles."""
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


class CoverageProxy:
    """COVERAGE PROXY (not a measure of useful exploration): the set of distinct coverage keys over all training
    observations returned by env.step, and the number of new keys in the current bookkeeping window. Never touches
    learning, RNG or actions."""

    def __init__(self, started_env_step=0):
        self.keys = set()
        self.new_window = 0
        self.started_env_step = int(started_env_step)

    def add(self, obs):
        k = coverage_key(obs)
        if k not in self.keys:
            self.keys.add(k)
            self.new_window += 1

    def take_window(self):
        """(distinct keys so far, new keys in this window); starts the next window."""
        out = (len(self.keys), self.new_window)
        self.new_window = 0
        return out

    def state_dict(self):
        arr = np.frombuffer(b"".join(sorted(self.keys)), np.uint8).reshape(-1, COVERAGE_KEY_BYTES)
        return {"keys": arr.copy(), "new_window": self.new_window, "started_env_step": self.started_env_step}

    def load_state_dict(self, d):
        arr = np.asarray(d["keys"], np.uint8).reshape(-1, COVERAGE_KEY_BYTES)
        self.keys = {row.tobytes() for row in arr}
        self.new_window = int(d["new_window"])
        self.started_env_step = int(d["started_env_step"])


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
