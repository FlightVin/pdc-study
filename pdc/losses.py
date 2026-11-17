"""Target encodings and losses. Spec: slurm-agentic-engineering/context/pdc-spec.md §1-§3.

All functions act on one sample; vmap them over the batch.
"""
import jax
import jax.numpy as jnp

VMIN, VMAX, NATOMS = -10.0, 10.0, 51
ATOMS = jnp.linspace(VMIN, VMAX, NATOMS, dtype=jnp.float32)          # C51 / two-hot / cat levels
HL_EDGES = jnp.linspace(VMIN, VMAX, NATOMS + 1, dtype=jnp.float32)    # HL-Gauss bin edges (paper App. A)
HL_CENTRES = (HL_EDGES[:-1] + HL_EDGES[1:]) / 2
HL_SIGMA = 0.75 * (VMAX - VMIN) / NATOMS                              # sigma / bin width = 0.75 (Tab. B.3)
NQUANT = 200                                                          # QR-DQN-1
TAUS = (jnp.arange(NQUANT, dtype=jnp.float32) + 0.5) / NQUANT
KAPPA = 1.0


def hl_gauss(y):
    """Paper App. A: probability of each bin under N(y, sigma^2), renormalised to [VMIN, VMAX].
    No clip inside the training range: there |y| <= 1 + 0.99 * 9.804 = 10.71 and the formula is finite (paper code).
    A guard clip at +-11 only prevents 0/0 (erf saturation) for inputs no training target can reach."""
    y = jnp.clip(y, VMIN - 1.0, VMAX + 1.0)
    cdf = jax.scipy.special.erf((HL_EDGES - y) / (jnp.sqrt(2.0) * HL_SIGMA))
    return (cdf[1:] - cdf[:-1]) / (cdf[-1] - cdf[0])


def project(x, p):
    """C51 projection of the law sum_j p_j delta_{x_j} onto ATOMS. x, p: [K]. Clips x to [VMIN, VMAX].
    m_i = sum_j p_j max(0, 1 - |clip(x_j) - z_i| / dz)  (note 13, C51 equations). Dense form: no scatter on GPU."""
    dz = (VMAX - VMIN) / (NATOMS - 1)
    x = jnp.clip(x, VMIN, VMAX)
    w = jnp.maximum(0.0, 1.0 - jnp.abs(x[:, None] - ATOMS[None, :]) / dz)      # [K, NATOMS]
    return p @ w


def twohot(y):
    """Two-hot encoding of a scalar on ATOMS (= projection of a point mass)."""
    return project(jnp.reshape(y, (1,)), jnp.ones((1,), jnp.float32))


def c51_target(r, disc, p_next):
    """Projected distributional backup: law of r + disc * Z, Z ~ p_next on ATOMS. disc = gamma * (1 - done)."""
    return project(r + disc * ATOMS, p_next)


def cross_entropy(target_probs, logits):
    return -jnp.sum(target_probs * jax.nn.log_softmax(logits))


def quantile_huber(theta, targets):
    """QR-DQN loss: theta [M] predicted quantiles, targets [J] samples.
    Sum over predicted quantiles, mean over target samples (acx.py::qloss; Dabney et al. 2018). Huber kappa = 1."""
    u = targets[None, :] - theta[:, None]                                  # [M, J]
    au = jnp.abs(u)
    hub = jnp.where(au <= KAPPA, 0.5 * u * u, KAPPA * (au - 0.5 * KAPPA))
    w = jnp.abs(TAUS[:, None] - (u < 0).astype(jnp.float32))
    return jnp.sum(jnp.mean(w * hub, axis=1))
