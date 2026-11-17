"""Nature-CNN trunk with configurable heads. Spec §1."""
import flax.linen as nn
import jax.numpy as jnp

from pdc.losses import NATOMS, NQUANT

INIT = nn.initializers.xavier_uniform()   # Dopamine JAX NatureDQNNetwork


class Trunk(nn.Module):
    @nn.compact
    def __call__(self, x):                    # x: [B, 84, 84, 4] uint8
        x = x.astype(jnp.float32) / 255.0
        x = nn.relu(nn.Conv(32, (8, 8), (4, 4), kernel_init=INIT)(x))
        x = nn.relu(nn.Conv(64, (4, 4), (2, 2), kernel_init=INIT)(x))
        x = nn.relu(nn.Conv(64, (3, 3), (1, 1), kernel_init=INIT)(x))
        x = x.reshape((x.shape[0], -1))
        return nn.relu(nn.Dense(512, kernel_init=INIT)(x))   # phi(s), the penultimate features


def head_width(kind):
    return {"scalar": 1, "cat": NATOMS, "qr": NQUANT}[kind]


class QNet(nn.Module):
    """Returns dict(phi [B,512], base [B,A,W0], lev [B,L,A,W] or None)."""
    n_actions: int
    base_kind: str               # scalar | cat | qr
    level_kind: str = "none"     # none | cat | qr
    n_levels: int = 4

    @nn.compact
    def __call__(self, x, level_sg=0.0):
        phi = Trunk(name="trunk")(x)
        import jax
        # level_sg = 1 stops the level heads' gradients at the trunk (spec §4.3(c) control); dynamic per learner
        phi_lev = jnp.where(level_sg > 0.5, jax.lax.stop_gradient(phi), phi)
        A, B = self.n_actions, phi.shape[0]
        w0 = head_width(self.base_kind)
        base = nn.Dense(A * w0, kernel_init=INIT, name="base")(phi).reshape(B, A, w0)
        lev = None
        if self.level_kind != "none":
            w = head_width(self.level_kind)
            lev = nn.Dense(self.n_levels * A * w, kernel_init=INIT, name="levels")(phi_lev)
            lev = lev.reshape(B, self.n_levels, A, w)
        return dict(phi=phi, base=base, lev=lev)
