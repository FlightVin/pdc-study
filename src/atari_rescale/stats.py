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
