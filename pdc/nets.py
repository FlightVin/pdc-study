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

from pdc.losses import NATOMS, NQUANT

INIT = nn.initializers.xavier_uniform()   # Dopamine JAX NatureDQNNetwork


class Trunk(nn.Module):
    @nn.compact
    def __call__(self, x):                    # x: [B, 84, 84, stack] uint8
        x = x.astype(jnp.float32) / 255.0
        x = nn.relu(nn.Conv(32, (8, 8), (4, 4), kernel_init=INIT)(x))
        x = nn.relu(nn.Conv(64, (4, 4), (2, 2), kernel_init=INIT)(x))
        x = nn.relu(nn.Conv(64, (3, 3), (1, 1), kernel_init=INIT)(x))
        x = x.reshape((x.shape[0], -1))
        return nn.relu(nn.Dense(512, kernel_init=INIT)(x))   # phi(s), the penultimate features


class QNet(nn.Module):
    n_actions: int
    family: str                  # "C" or "Q"
    n_levels: int = 4

    @nn.compact
    def __call__(self, x, level_sg=0.0):
        phi = Trunk(name="trunk")(x)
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
