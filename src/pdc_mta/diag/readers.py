"""HeadReader: network outputs -> per-head means and per-head `pdc_wdist.Dist` (project.md §6.7 item 4).

The diagnostic does not depend on the anchors' code. It needs, per head, the kind of output and its support:

| kind          | network output per action          | law read by `dist`                               | mean          |
|---------------|------------------------------------|--------------------------------------------------|---------------|
| "categorical" | logits on atoms z (C51, PDC C51)   | `pdc_wdist.categorical(z, softmax(logits))`      | sum p z       |
| "histogram"   | logits on HL-Gauss bin centres c   | `pdc_wdist.histogram(c, softmax(logits))`        | sum p c       |
| "quantile"    | M quantile values (QR, PDC QR)     | `pdc_wdist.quantiles(theta)` (sorted first)      | mean theta    |
| "scalar"      | one value (MSE base)               | `pdc_wdist.point(q)`                             | q             |

Network outputs follow `pdc_mta.net.Network.apply`: a dict {head name: (B, 18, size)}, or (B, 18) for scalar heads.
`means` runs inside jit (jax.numpy) or on NumPy arrays; `dist` runs on the host in float64.
`adapter.reader_for_anchor` builds the reader for a real anchor; `standin.anchor_heads` builds the stand-in layouts.
"""
from __future__ import annotations

import dataclasses
from typing import Sequence

import numpy as np

import pdc_wdist

KINDS = ("categorical", "histogram", "quantile", "scalar")


@dataclasses.dataclass(frozen=True)
class HeadDesc:
    """One head. `support` holds the atoms (categorical) or bin centres (histogram); `level` is the PDC level k
    (0 for a head that is not a level). `size` is the output width per action (1 for scalar heads)."""

    name: str
    kind: str
    size: int = 1
    support: tuple | None = None
    level: int = 0

    def __post_init__(self):
        assert self.kind in KINDS, self.kind
        if self.kind in ("categorical", "histogram"):
            assert self.support is not None and len(self.support) == self.size, (self.name, self.size)
        if self.kind == "scalar":
            assert self.size == 1


class HeadReader:
    """Reads the heads of one network.

    Args:
        heads: every head the diagnostic measures.
        acting: name of the head whose greedy action drives the rollouts (the only head; PDC: the base).
        base: name of the head whose mean bootstraps the level-k ground truth (PDC: the base). For a network without
            level heads it is the acting head (the value is recorded but not used).
    """

    def __init__(self, heads: Sequence[HeadDesc], acting: str, base: str | None = None):
        self.heads = tuple(heads)
        self.by_name = {h.name: h for h in self.heads}
        assert len(self.by_name) == len(self.heads), "duplicate head names"
        assert acting in self.by_name, acting
        self.acting = acting
        self.base = base if base is not None else acting
        assert self.base in self.by_name, self.base
        self.levels = {h.name: h.level for h in self.heads if h.level > 0}
        self.n_levels = max(self.levels.values(), default=0)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(h.name for h in self.heads)

    def judge(self, name: str) -> str:
        """"mean" for HL-Gauss heads (sketch §7.6: judged on the mean only), else "dist"."""
        return "mean" if self.by_name[name].kind == "histogram" else "dist"

    # ------------------------------------------------------------------------------------------------------------
    def head_mean(self, name: str, out, xp=np):
        """Per-action mean (B, 18) of one head. `xp` is numpy or jax.numpy."""
        h = self.by_name[name]
        y = out[name]
        if h.kind in ("categorical", "histogram"):
            z = xp.asarray(np.asarray(h.support), dtype=y.dtype)
            m = y - xp.max(y, axis=-1, keepdims=True)
            p = xp.exp(m)
            p = p / xp.sum(p, axis=-1, keepdims=True)
            return xp.sum(p * z, axis=-1)
        if h.kind == "quantile":
            return xp.mean(y, axis=-1)
        return y if y.ndim == 2 else y[..., 0]

    def policy_values(self, out, xp=np):
        """Greedy action of the acting head and the base head's mean at that action.

        Returns (action (B,) int32, value (B,)). Used inside the jitted policy (xp = jax.numpy).
        """
        q_act = self.head_mean(self.acting, out, xp)
        a = xp.argmax(q_act, axis=-1)
        q_base = q_act if self.base == self.acting else self.head_mean(self.base, out, xp)
        v = xp.take_along_axis(q_base, a[:, None], axis=-1)[:, 0]
        return a.astype(xp.int32), v

    def dist(self, name: str, row) -> pdc_wdist.Dist:
        """The law of head `name` for one state and one action. `row`: (size,) outputs (scalar: a number)."""
        h = self.by_name[name]
        r = np.asarray(row, dtype=np.float64).reshape(-1)
        if h.kind in ("categorical", "histogram"):
            p = np.exp(r - r.max())
            p /= p.sum()
            z = np.asarray(h.support, dtype=np.float64)
            fn = pdc_wdist.categorical if h.kind == "categorical" else pdc_wdist.histogram
            return fn(z, p, renorm=True)
        if h.kind == "quantile":
            return pdc_wdist.quantiles(r)
        assert r.size == 1
        return pdc_wdist.point(r[0])

    def row(self, name: str, out_np: dict, b: int, action: int) -> np.ndarray:
        """The (size,) output row of head `name` for batch element b and action `action` (host arrays)."""
        y = np.asarray(out_np[name])
        return y[b, action].reshape(-1)
