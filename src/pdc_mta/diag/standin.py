"""Stand-in random networks with the head layouts of the six anchors (for tests and `--measure-rate`).

The architecture follows mta-spec §2 so that the measured rate reflects the real forward cost: Impala encoder
(128, 256, 256) -> concat with a 26 x 32 unit-norm task embedding -> LayerNorm -> [Dense 512 -> LayerNorm -> ReLU]
x 2 -> one dueling head per output. `tiny=True` shrinks the widths for fast unit tests. The weights are random; this
module is NOT the trained network: `adapter.load_run` loads that one.

Head layouts (centre settings of mta-spec §4: m = 101 atoms/bins, M = 200 quantiles, L = 8 levels):
1 HL-Gauss "hl" (histogram); 2 C51 "c51"; 3 QR "qr"; 4 C51 + preconditioner "c51p";
5 PDC "base" (histogram) + "level1".."levelL" (categorical); 6 PDC "base" (scalar) + "level1".."levelL" (quantile).
"""
from __future__ import annotations

from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from .readers import HeadDesc, HeadReader

VMIN, VMAX = -10.0, 10.0


def atoms(m: int) -> tuple:
    """C51 atoms z = linspace(-10, 10, m) (mta-spec §4)."""
    return tuple(np.linspace(VMIN, VMAX, m).tolist())


def hl_centres(m: int) -> tuple:
    """HL-Gauss bin centres of edges linspace(-10, 10, m + 1) (mta-spec §4)."""
    e = np.linspace(VMIN, VMAX, m + 1)
    return tuple((0.5 * (e[:-1] + e[1:])).tolist())


def anchor_heads(anchor: int, m: int = 101, M: int = 200, L: int = 8) -> HeadReader:
    """The HeadReader of anchor 1..6 with the stand-in head names (module docstring)."""
    if anchor == 1:
        return HeadReader([HeadDesc("hl", "histogram", m, hl_centres(m))], acting="hl")
    if anchor == 2:
        return HeadReader([HeadDesc("c51", "categorical", m, atoms(m))], acting="c51")
    if anchor == 3:
        return HeadReader([HeadDesc("qr", "quantile", M)], acting="qr")
    if anchor == 4:
        return HeadReader([HeadDesc("c51p", "categorical", m, atoms(m))], acting="c51p")
    if anchor == 5:
        heads = [HeadDesc("base", "histogram", m, hl_centres(m))]
        heads += [HeadDesc(f"level{k}", "categorical", m, atoms(m), level=k) for k in range(1, L + 1)]
        return HeadReader(heads, acting="base", base="base")
    if anchor == 6:
        heads = [HeadDesc("base", "scalar", 1)]
        heads += [HeadDesc(f"level{k}", "quantile", M, level=k) for k in range(1, L + 1)]
        return HeadReader(heads, acting="base", base="base")
    raise ValueError(f"anchor must be 1..6, got {anchor}")


class _Res(nn.Module):
    ch: int

    @nn.compact
    def __call__(self, x):
        y = nn.Conv(self.ch, (3, 3), padding="SAME")(nn.relu(x))
        y = nn.Conv(self.ch, (3, 3), padding="SAME")(nn.relu(y))
        return x + y


class _StandIn(nn.Module):
    channels: Sequence[int]
    width: int
    sizes: Sequence[tuple]          # (name, size, scalar?)
    n_tasks: int = 26
    embed_dim: int = 32
    n_actions: int = 18

    @nn.compact
    def __call__(self, obs, task):
        x = obs.astype(jnp.float32) / 255.0
        for ch in self.channels:
            x = nn.Conv(ch, (3, 3), padding="SAME")(x)
            x = nn.max_pool(x, (3, 3), strides=(2, 2), padding="SAME")
            x = _Res(ch)(x)
            x = _Res(ch)(x)
        x = nn.relu(x).reshape((x.shape[0], -1))
        e = nn.Embed(self.n_tasks, self.embed_dim)(task)
        e = e / jnp.maximum(jnp.linalg.norm(e, axis=-1, keepdims=True), 1e-12)
        h = nn.LayerNorm()(jnp.concatenate([x, e], axis=-1))
        for _ in range(2):
            h = nn.relu(nn.LayerNorm()(nn.Dense(self.width)(h)))
        out = {}
        for name, size, scalar in self.sizes:
            v = nn.Dense(size, name=f"{name}_v")(h)
            a = nn.Dense(self.n_actions * size, name=f"{name}_a")(h).reshape((h.shape[0], self.n_actions, size))
            y = v[:, None, :] + a - jnp.mean(a, axis=1, keepdims=True)
            out[name] = y[..., 0] if scalar else y
        return out


def make_standin(anchor: int, seed: int = 0, tiny: bool = False, m: int = 101, M: int = 200, L: int = 8,
                 out_scale: float = 1.0):
    """A random-init network for anchor 1..6. Returns (apply(params, obs, task) -> dict, params, reader).

    `out_scale` multiplies the head outputs (a small value gives near-uniform categorical heads)."""
    reader = anchor_heads(anchor, m, M, L)
    sizes = tuple((h.name, h.size, h.kind == "scalar") for h in reader.heads)
    net = _StandIn(channels=(8, 16, 16) if tiny else (128, 256, 256), width=32 if tiny else 512, sizes=sizes)
    params = jax.jit(net.init)(jax.random.PRNGKey(seed), jnp.zeros((1, 84, 84, 4), jnp.uint8),
                               jnp.zeros((1,), jnp.int32))

    def apply(p, obs, task):
        out = net.apply(p, obs, task)
        return {k: v * out_scale for k, v in out.items()}

    return apply, params, reader
