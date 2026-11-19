"""Nature-CNN trunk with head supersets. Spec §1.

Two families keep the number of compiled kernels small (speed comes from packing, not from changing the algorithm):
  family "C": q0 [A], cat0 [A,51], levels [L,A,51]                 (mse, twohot, hlgauss, c51, pdc-*-c51-*)
  family "Q": q0 [A], cat0 [A,51], qr0 [A,200], levels [L,A,200]   (qr, pdc-*-qr-*)
Each learner uses only the heads its arm defines; the unused heads get zero loss and therefore zero gradient.
Conv padding is SAME (Flax default; as Dopamine JAX, which the paper used).
"""
import jax
import flax.linen as nn
import jax.numpy as jnp

from pdc_initial.losses import NATOMS, NQUANT

INIT = nn.initializers.xavier_uniform()   # Dopamine JAX NatureDQNNetwork


class PatchConv(nn.Module):
    """A SAME-padded convolution computed as patch extraction + matrix multiply. Numerically the same function and
    the same parameter (kernel (kh, kw, C, F), xavier-uniform as nn.Conv, bias zeros), but under vmap over learners
    it becomes a batched GEMM instead of a grouped convolution, which is much faster on GPU."""
    features: int
    kernel: tuple
    stride: tuple

    @nn.compact
    def __call__(self, x):
        kh, kw = self.kernel
        C = x.shape[-1]
        k = self.param("kernel", INIT, (kh, kw, C, self.features))
        b = self.param("bias", nn.initializers.zeros, (self.features,))
        p = jax.lax.conv_general_dilated_patches(x, (kh, kw), self.stride, "SAME",
                                                 dimension_numbers=("NHWC", "OIHW", "NHWC"))   # [..., C*kh*kw]
        w = jnp.transpose(k, (2, 0, 1, 3)).reshape(C * kh * kw, self.features)                # (C, kh, kw) order
        return p @ w + b


class Trunk(nn.Module):
    conv: str = "patch"                        # "patch" (fast under vmap) or "lax" (nn.Conv); same function

    @nn.compact
    def __call__(self, x):                    # x: [B, 84, 84, stack] uint8
        x = x.astype(jnp.float32) / 255.0
        Conv = (lambda f, k, s, name: PatchConv(f, k, s, name=name)) if self.conv == "patch" else \
               (lambda f, k, s, name: nn.Conv(f, k, s, kernel_init=INIT, name=name))
        x = nn.relu(Conv(32, (8, 8), (4, 4), "Conv_0")(x))
        x = nn.relu(Conv(64, (4, 4), (2, 2), "Conv_1")(x))
        x = nn.relu(Conv(64, (3, 3), (1, 1), "Conv_2")(x))
        x = x.reshape((x.shape[0], -1))
        return nn.relu(nn.Dense(512, kernel_init=INIT, name="Dense_0")(x))   # phi(s), the penultimate features


class QNet(nn.Module):
    n_actions: int
    family: str                  # "C" or "Q"
    n_levels: int = 4
    conv: str = "patch"

    @nn.compact
    def __call__(self, x, level_sg=0.0):
        phi = Trunk(self.conv, name="trunk")(x)
        A, B, L = self.n_actions, phi.shape[0], self.n_levels
        # level_sg = 1 stops the level heads' gradients at the trunk (control arm -sg); dynamic per learner
        phi_lev = jnp.where(level_sg > 0.5, jax.lax.stop_gradient(phi), phi)
        out = dict(phi=phi)
        out["q0"] = nn.Dense(A, kernel_init=INIT, name="q0")(phi)
        out["cat0"] = nn.Dense(A * NATOMS, kernel_init=INIT, name="cat0")(phi).reshape(B, A, NATOMS)
        if self.family == "Q":
            out["qr0"] = nn.Dense(A * NQUANT, kernel_init=INIT, name="qr0")(phi).reshape(B, A, NQUANT)
            W = NQUANT
        else:
            W = NATOMS
        out["lev"] = nn.Dense(L * A * W, kernel_init=INIT, name="levels")(phi_lev).reshape(B, L, A, W)
        return out
