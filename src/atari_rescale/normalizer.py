"""Dynamic reward normalization: an independent re-implementation of Study 2's verified contract.

Contract (source_audit.md §7, verified against Study 2 reports and code):
- A normalization segment ends at life loss, game over, or time-limit truncation. (Segmentation is separate from the
  TD terminal; the TD mask is set only by game over.)
- At segment end: G_T = 0, G_i = r_i + gamma * G_{i+1}; value = max_i |G_i| over ALL suffixes (zero tail at
  truncation).
- First completed segment: M := value (replaces the fallback, so D may fall). Later: M := max(M, value).
- Before the first completed segment: D = max(floor, largest |r| seen so far), r = raw per-agent-step reward
  (the frame-skip sum).
- D = max(floor, M); alpha = numerator / D; r_scaled = alpha * r_raw, applied when sampling.
- Updates only from training experience; evaluation and probes never call this object.
A training-budget cutoff does not end a segment (call nothing at the cutoff). Pending rewards are checkpointed.
"""
import numpy as np


class RewardNormalizer:
    def __init__(self, numerator=8.0, gamma=0.99, floor=1.0):
        self.numerator, self.gamma, self.floor = float(numerator), float(gamma), float(floor)
        self.pending = []          # raw rewards of the open segment (python floats, float64)
        self.seen_segment = False
        self.m = 0.0               # historical max |suffix return| (valid once seen_segment)
        self.rmax = 0.0            # largest |raw reward| seen (fallback)
        self.segments = 0
        self.events = []           # scale-change events: dict(env_step, cause, old_d, new_d)

    def denominator(self) -> float:
        base = self.m if self.seen_segment else self.rmax
        return max(self.floor, base)

    def alpha(self) -> float:
        return self.numerator / self.denominator()

    def observe(self, r: float, segment_end: bool, cause: str, env_step: int):
        """Record one raw per-step reward; close the segment if it ended at this step."""
        old = self.denominator()
        r = float(r)
        self.pending.append(r)
        self.rmax = max(self.rmax, abs(r))
        cause_used = "fallback_reward"
        if segment_end:
            g, best = 0.0, 0.0
            for x in reversed(self.pending):
                g = x + self.gamma * g
                best = max(best, abs(g))
            self.m = max(self.m, best) if self.seen_segment else best
            first = not self.seen_segment
            self.seen_segment = True
            self.segments += 1
            self.pending = []
            cause_used = f"segment_end:{cause}" + (":first" if first else "")
        new = self.denominator()
        if new != old:
            self.events.append({"env_step": int(env_step), "cause": cause_used, "old_d": old, "new_d": new,
                                "segments": self.segments})
        return new

    def state_dict(self) -> dict:
        return {"pending": np.asarray(self.pending, np.float64), "seen_segment": self.seen_segment, "m": self.m,
                "rmax": self.rmax, "segments": self.segments, "events": list(self.events),
                "numerator": self.numerator, "gamma": self.gamma, "floor": self.floor}

    def load_state_dict(self, d: dict):
        assert (d["numerator"], d["gamma"], d["floor"]) == (self.numerator, self.gamma, self.floor)
        self.pending = [float(x) for x in np.asarray(d["pending"])]
        self.seen_segment, self.m, self.rmax = bool(d["seen_segment"]), float(d["m"]), float(d["rmax"])
        self.segments, self.events = int(d["segments"]), list(d["events"])
