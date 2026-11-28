"""Dopamine classification network (behavioral reference: dopamine/jax/networks.py:270-301 at 485ea99).

Conv 32@8x8/4, Conv 64@4x4/2, Conv 64@3x3/1 (SAME padding, ReLU), flatten (H, W, C order), Dense 512 ReLU,
Dense A*num_atoms. Kernels: variance_scaling(1/sqrt(3), fan_in, uniform); biases zero. Input uint8 / 255.
Batched NHWC application is identical to Dopamine's per-example vmap.
"""
import flax.linen as nn
import jax.numpy as jnp


class ClassificationNetwork(nn.Module):
    num_actions: int
    num_atoms: int = 51

    @nn.compact
    def __call__(self, x, return_features: bool = False):
        init = nn.initializers.variance_scaling(scale=1.0 / jnp.sqrt(3.0), mode="fan_in", distribution="uniform")
        x = x.astype(jnp.float32) / 255.0
        h1 = nn.relu(nn.Conv(32, (8, 8), (4, 4), padding="SAME", kernel_init=init, name="conv1")(x))
        h2 = nn.relu(nn.Conv(64, (4, 4), (2, 2), padding="SAME", kernel_init=init, name="conv2")(h1))
        h3 = nn.relu(nn.Conv(64, (3, 3), (1, 1), padding="SAME", kernel_init=init, name="conv3")(h2))
        flat = h3.reshape((h3.shape[0], -1))
        feat = nn.relu(nn.Dense(512, kernel_init=init, name="fc")(flat))
        logits = nn.Dense(self.num_actions * self.num_atoms, kernel_init=init, name="out")(feat)
        logits = logits.reshape((-1, self.num_actions, self.num_atoms))
        if return_features:
            return logits, {"conv1": h1, "conv2": h2, "conv3": h3, "fc": feat}
        return logits
