"""The Phase 2 network (mta-spec §2): one shared network per run.

Impala encoder (128, 256, 256) -> concat with a learned 26 x 32 task embedding (L2-normalised to unit norm) ->
LayerNorm -> [Dense 512 -> LayerNorm -> ReLU] x depth (1 by default: sketch, BRC Fig. 14; audit 3 row 36) -> one
dueling output per head.

The parameters are a plain dict {"trunk": ..., "heads": ...}. The trunk (encoder, embedding, torso) is shared by
every head; the split lets callers compute per-head gradients w.r.t. the shared parameters.
"""
from __future__ import annotations

import dataclasses
from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

OBS_SHAPE = (84, 84, 4)


@dataclasses.dataclass(frozen=True)
class HeadSpec:
    """One output head.

    kind: "scalar" (one value per action), "categorical" (logits on `size` atoms or bins), "quantile" (`size` values).
    support: for categorical heads, "atoms" (C51 z = linspace(-10, 10, m)) or "bins" (HL-Gauss bin centres).
    """

    name: str
    kind: str
    size: int = 1
    support: str | None = None

    def __post_init__(self):
        assert self.kind in ("scalar", "categorical", "quantile"), self.kind
        if self.kind == "categorical":
            assert self.support in ("atoms", "bins"), self.support
        if self.kind == "scalar":
            assert self.size == 1, self.size


class ResidualBlock(nn.Module):
    """ReLU -> conv3x3 -> ReLU -> conv3x3, plus the skip connection (mta-spec §2)."""

    channels: int
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x):
        y = nn.relu(x)
        y = nn.Conv(self.channels, (3, 3), padding="SAME", dtype=self.dtype, param_dtype=self.dtype)(y)
        y = nn.relu(y)
        y = nn.Conv(self.channels, (3, 3), padding="SAME", dtype=self.dtype, param_dtype=self.dtype)(y)
        return x + y


class ImpalaEncoder(nn.Module):
    """Per stack: conv3x3 -> maxpool 3x3 stride 2 -> 2 residual blocks; final ReLU; flatten (mta-spec §2)."""

    channels: Sequence[int] = (128, 256, 256)
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, obs):
        x = obs.astype(self.dtype) / 255.0
        for ch in self.channels:
            x = nn.Conv(ch, (3, 3), padding="SAME", dtype=self.dtype, param_dtype=self.dtype)(x)
            x = nn.max_pool(x, (3, 3), strides=(2, 2), padding="SAME")
            x = ResidualBlock(ch, dtype=self.dtype)(x)
            x = ResidualBlock(ch, dtype=self.dtype)(x)
        x = nn.relu(x)
        return x.reshape((x.shape[0], -1))


class Trunk(nn.Module):
    """Encoder + unit-norm task embedding + LayerNorm torso (mta-spec §2). Output (B, width)."""

    channels: Sequence[int] = (128, 256, 256)
    n_tasks: int = 26
    embed_dim: int = 32
    width: int = 512
    depth: int = 1
    dtype: jnp.dtype = jnp.float32

    def setup(self):
        dt = dict(dtype=self.dtype, param_dtype=self.dtype)
        self.encoder = ImpalaEncoder(self.channels, dtype=self.dtype)
        self.task_embed = nn.Embed(self.n_tasks, self.embed_dim, **dt)
        self.ln_in = nn.LayerNorm(**dt)
        self.dense = [nn.Dense(self.width, **dt) for _ in range(self.depth)]
        self.ln = [nn.LayerNorm(**dt) for _ in range(self.depth)]

    def __call__(self, obs, task):
        x = jnp.concatenate([self.encoder(obs), self.embedding(task)], axis=-1)
        x = self.ln_in(x)
        for dense, ln in zip(self.dense, self.ln):
            x = nn.relu(ln(dense(x)))
        return x

    def embedding(self, task):
        """Task embedding rows, each L2-normalised to unit norm. task (B,) int -> (B, embed_dim)."""
        e = self.task_embed(task)
        norm = jnp.sqrt(jnp.sum(e * e, axis=-1, keepdims=True))
        return e / jnp.maximum(norm, 1e-12)


class DuelingHead(nn.Module):
    """Dueling output out(a) = V + A(a) - mean_a A(a), per atom/quantile (mta-spec §2). Output (B, A, size)."""

    size: int
    n_actions: int = 18
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, h):
        v = nn.Dense(self.size, dtype=self.dtype, param_dtype=self.dtype, name="value")(h)
        a = nn.Dense(self.n_actions * self.size, dtype=self.dtype, param_dtype=self.dtype, name="advantage")(h)
        a = a.reshape((h.shape[0], self.n_actions, self.size))
        self.sow("intermediates", "v_stream", v)
        return v[:, None, :] + a - jnp.mean(a, axis=1, keepdims=True)


class HeadSet(nn.Module):
    """One dueling head per HeadSpec, each with its own parameters on the shared torso output."""

    specs: Sequence[HeadSpec]
    n_actions: int = 18
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, h):
        out = {}
        for s in self.specs:
            y = DuelingHead(s.size, self.n_actions, dtype=self.dtype, name=s.name)(h)
            out[s.name] = y[..., 0] if s.kind == "scalar" else y
        return out


class Network:
    """Trunk + heads with a plain-dict parameter tree {"trunk", "heads"}.

    apply(params, obs, task) -> {head name: (B, 18, size)} ((B, 18) for scalar heads).
    obs: uint8 (B, 84, 84, 4); task: int (B,).
    """

    def __init__(self, head_specs: Sequence[HeadSpec], channels=(128, 256, 256), n_tasks: int = 26,
                 embed_dim: int = 32, width: int = 512, depth: int = 1, n_actions: int = 18, dtype=jnp.float32):
        self.head_specs = tuple(head_specs)
        self.n_actions = n_actions
        self.width = width
        self.dtype = jnp.dtype(dtype)
        self.trunk = Trunk(tuple(channels), n_tasks, embed_dim, width, depth, dtype=self.dtype)
        self.headset = HeadSet(self.head_specs, n_actions, dtype=self.dtype)

    def init(self, rng) -> dict:
        k1, k2 = jax.random.split(rng)
        obs = jnp.zeros((1,) + OBS_SHAPE, jnp.uint8)
        task = jnp.zeros((1,), jnp.int32)
        trunk = jax.jit(self.trunk.init)(k1, obs, task)["params"]
        heads = jax.jit(self.headset.init)(k2, jnp.zeros((1, self.width), self.dtype))["params"]
        return {"trunk": trunk, "heads": heads}

    def features(self, params, obs, task):
        """Shared torso output h (B, width)."""
        return self.trunk.apply({"params": params["trunk"]}, obs, task)

    def heads(self, params, h):
        """All heads on the torso output h."""
        return self.headset.apply({"params": params["heads"]}, h)

    def apply(self, params, obs, task):
        return self.heads(params, self.features(params, obs, task))

    def embedding_table(self, params, n_tasks: int = 26):
        """The (n_tasks, embed_dim) unit-norm embedding rows."""
        return self.trunk.apply({"params": params["trunk"]}, jnp.arange(n_tasks), method=Trunk.embedding)

    def head_values(self, params, h):
        """{head name: V (B, size)}, the value stream of each dueling head (for the dueling identity test)."""
        _, state = self.headset.apply({"params": params["heads"]}, h, mutable=["intermediates"])
        return {k: v["v_stream"][0] for k, v in state["intermediates"].items()}


def param_count(tree) -> int:
    return int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(tree)))
