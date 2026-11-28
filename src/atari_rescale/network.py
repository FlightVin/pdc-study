"""Dopamine classification network (behavioral reference: dopamine/jax/networks.py:270-301 at 485ea99) and the PDC
network (extension §4.2).

Conv 32@8x8/4, Conv 64@4x4/2, Conv 64@3x3/1 (SAME padding, ReLU), flatten (H, W, C order), Dense 512 ReLU,
Dense A*num_atoms. Kernels: variance_scaling(1/sqrt(3), fan_in, uniform); biases zero. Input uint8 / 255.
Batched NHWC application is identical to Dopamine's per-example vmap.

PDCNetwork: the same trunk (same module names conv1, conv2, conv3, fc) and 1 + num_levels separate linear heads on the
512 features. Head 0 is the HL-Gauss base and keeps the standalone name "out"; heads 1..L are the C51 levels, named
"level1".."levelL". Flax derives each submodule's initialization RNG from its name, so the trunk and "out" receive the
same initial values as a standalone network initialized with the same key (verified in tests/ars/test_pdc.py), and
each level head gets its own independent stream. Every head uses the standalone initializers.
Output layout: logits [batch, action, head, category], head 0 = base, head k = level k. Softmax is taken over the
category axis only (per head and action) by the learner. The heads are evaluated as one fused matmul over the
concatenated head kernels; the parameters of each head stay separate.

arch "layernorm" (scope amendment §5): the same trunk with exactly four LayerNorm modules, conv -> LN -> ReLU (ln1,
ln2, ln3: normalized over the channel axis only, per observation and spatial location) and dense 512 -> LN -> ReLU
(ln_fc). LN(x) = gain * (x - mean) / sqrt(var + 1e-5) + bias with population variance over the normalized axis; gain
[C] init 1, bias [C] init 0 (2 * (32 + 64 + 64 + 512) = 1,344 parameters). No other normalization. The modules carry
their own names, so conv/dense/head initial tensors equal the plain network's for the same key (name-based RNG).
arch "plain" is the validated network, unchanged.
"""
import flax.linen as nn
import jax.numpy as jnp


def _init():
    return nn.initializers.variance_scaling(scale=1.0 / jnp.sqrt(3.0), mode="fan_in", distribution="uniform")


ARCHS = ("plain", "layernorm")
LN_EPS = 1e-5
LN_NAMES = {"conv1": "ln1", "conv2": "ln2", "conv3": "ln3", "fc": "ln_fc"}


class LayerNorm(nn.Module):
    """LayerNorm over the last axis only: gain * (x - mean) / sqrt(var + 1e-5) + bias, population variance."""

    @nn.compact
    def __call__(self, x):
        c = x.shape[-1]
        gain = self.param("gain", nn.initializers.ones_init(), (c,), jnp.float32)
        bias = self.param("bias", nn.initializers.zeros_init(), (c,), jnp.float32)
        mu = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.mean(jnp.square(x - mu), axis=-1, keepdims=True)
        return gain * (x - mu) / jnp.sqrt(var + LN_EPS) + bias


def _trunk(x, init, arch="plain"):
    """Shared Dopamine trunk; must be called inside a compact method (submodules attach to the caller).
    Returns the 512 post-ReLU features and the per-layer post-ReLU activations; for "layernorm" also
    feats["ln"][layer] = (pre-LN, post-LN pre-ReLU) activations."""
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}")
    x = x.astype(jnp.float32) / 255.0
    if arch == "plain":
        h1 = nn.relu(nn.Conv(32, (8, 8), (4, 4), padding="SAME", kernel_init=init, name="conv1")(x))
        h2 = nn.relu(nn.Conv(64, (4, 4), (2, 2), padding="SAME", kernel_init=init, name="conv2")(h1))
        h3 = nn.relu(nn.Conv(64, (3, 3), (1, 1), padding="SAME", kernel_init=init, name="conv3")(h2))
        flat = h3.reshape((h3.shape[0], -1))
        feat = nn.relu(nn.Dense(512, kernel_init=init, name="fc")(flat))
        return feat, {"conv1": h1, "conv2": h2, "conv3": h3, "fc": feat}
    ln = {}

    def block(layer, h):
        z = LayerNorm(name=LN_NAMES[layer])(h)
        ln[layer] = (h, z)
        return nn.relu(z)

    h1 = block("conv1", nn.Conv(32, (8, 8), (4, 4), padding="SAME", kernel_init=init, name="conv1")(x))
    h2 = block("conv2", nn.Conv(64, (4, 4), (2, 2), padding="SAME", kernel_init=init, name="conv2")(h1))
    h3 = block("conv3", nn.Conv(64, (3, 3), (1, 1), padding="SAME", kernel_init=init, name="conv3")(h2))
    flat = h3.reshape((h3.shape[0], -1))
    feat = block("fc", nn.Dense(512, kernel_init=init, name="fc")(flat))
    return feat, {"conv1": h1, "conv2": h2, "conv3": h3, "fc": feat, "ln": ln}


class ClassificationNetwork(nn.Module):
    num_actions: int
    num_atoms: int = 51
    arch: str = "plain"

    @nn.compact
    def __call__(self, x, return_features: bool = False):
        init = _init()
        feat, feats = _trunk(x, init, self.arch)
        logits = nn.Dense(self.num_actions * self.num_atoms, kernel_init=init, name="out")(feat)
        logits = logits.reshape((-1, self.num_actions, self.num_atoms))
        if return_features:
            return logits, feats
        return logits


class _HeadParams(nn.Module):
    """Parameters of one linear head, created exactly as nn.Dense creates them (names "kernel" then "bias", same
    shapes, dtype float32 and initializers), so a head named "out" equals the standalone Dense "out" at init."""
    features: int
    kernel_init: object

    @nn.compact
    def __call__(self, in_features):
        kernel = self.param("kernel", self.kernel_init, (in_features, self.features), jnp.float32)
        bias = self.param("bias", nn.initializers.zeros_init(), (self.features,), jnp.float32)
        return kernel, bias


def pdc_head_names(num_levels):
    return ("out",) + tuple(f"level{k}" for k in range(1, num_levels + 1))


class PDCNetwork(nn.Module):
    num_actions: int
    num_atoms: int = 51
    num_levels: int = 8
    arch: str = "plain"

    @nn.compact
    def __call__(self, x, return_features: bool = False):
        init = _init()
        feat, feats = _trunk(x, init, self.arch)          # all heads read the same post-(LN-)ReLU features
        a, n, h = self.num_actions, self.num_atoms, 1 + self.num_levels
        kb = [_HeadParams(a * n, init, name=name)(feat.shape[-1]) for name in pdc_head_names(self.num_levels)]
        kernel = jnp.concatenate([k for k, _ in kb], axis=1)          # [512, H*A*N], head-major columns
        bias = jnp.concatenate([b for _, b in kb], axis=0)            # [H*A*N]
        logits = feat @ kernel + bias                                 # [B, H*A*N]
        logits = logits.reshape((-1, h, a, n)).transpose(0, 2, 1, 3)  # [B, A, H, N]
        if return_features:
            return logits, feats
        return logits
