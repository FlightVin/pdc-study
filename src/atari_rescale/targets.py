"""Target construction for C51 and HL-Gauss (project.md §9; source_audit.md §6).

C51 projection follows Dopamine's project_distribution (rainbow_agent.py:442-482 at 485ea99): clip the shifted atoms
to the support, then distribute each atom's mass with a triangular kernel of width delta_z. This preserves mass for
interior, exact-atom and out-of-support locations.

HL-Gauss follows the paper's Fig. A.1 transform: bin probabilities are the Gaussian CDF differences over 52 edges,
normalized by the mass inside [v_min, v_max]; no scalar clamp. Fig. A.1 computes erf differences, which underflow to
0/0 when the target lies far outside the interval. Here the same quantity is computed in log space:
  log P(a < X < b) with X ~ N(y, sigma) uses log_ndtr on the side away from y (upper tails for bins above y,
  lower tails for bins below), then a softmax over bins performs the normalization by the interval mass.
This equals Fig. A.1 wherever Fig. A.1 is finite and gives its limit (mass on the nearest edge bin) elsewhere.
tests/ars/test_targets.py compares it with an mpmath reference.
"""
import jax
import jax.numpy as jnp
from jax.scipy.special import log_ndtr


def c51_support(num_atoms=51, v_min=-10.0, v_max=10.0):
    return jnp.linspace(v_min, v_max, num_atoms)


def c51_project(shifted, probs, support):
    """shifted: [B, N] pre-projection locations; probs: [B, N]; support: [N]. Returns [B, N]."""
    v_min, v_max = support[0], support[-1]
    delta = (v_max - v_min) / (support.shape[0] - 1)
    clipped = jnp.clip(shifted, v_min, v_max)                        # [B, N]
    w = jnp.clip(1.0 - jnp.abs(clipped[:, None, :] - support[None, :, None]) / delta, 0.0, 1.0)  # [B, Nout, Nin]
    return jnp.sum(w * probs[:, None, :], axis=-1)


def hl_edges(num_bins=51, v_min=-10.0, v_max=10.0):
    return jnp.linspace(v_min, v_max, num_bins + 1)


def hl_centers(num_bins=51, v_min=-10.0, v_max=10.0):
    e = hl_edges(num_bins, v_min, v_max)
    return (e[:-1] + e[1:]) / 2.0


def _log_diff_exp(la, lb):
    """log(exp(la) - exp(lb)) for la >= lb (elementwise)."""
    return la + jnp.log1p(-jnp.exp(lb - la))


def hl_gauss_log_probs(y, sigma, num_bins=51, v_min=-10.0, v_max=10.0):
    """y: [B] scalar targets. Returns log probabilities [B, num_bins] (finite-interval normalized)."""
    e = hl_edges(num_bins, v_min, v_max)
    z = (e[None, :] - y[:, None]) / sigma                             # [B, M+1] standardized edges
    lo, hi = z[:, :-1], z[:, 1:]                                      # bin i spans (lo_i, hi_i)
    # Lower-tail form for bins whose upper edge is below y's mean side, upper-tail form otherwise.
    log_lower = _log_diff_exp(log_ndtr(hi), log_ndtr(lo))             # log(Phi(hi) - Phi(lo))
    log_upper = _log_diff_exp(log_ndtr(-lo), log_ndtr(-hi))           # log(Q(lo) - Q(hi))
    use_upper = (lo + hi) > 0.0                                       # bin centre above y
    log_mass = jnp.where(use_upper, log_upper, log_lower)
    return jax.nn.log_softmax(log_mass, axis=-1)


def hl_gauss_probs(y, sigma, num_bins=51, v_min=-10.0, v_max=10.0):
    return jnp.exp(hl_gauss_log_probs(y, sigma, num_bins, v_min, v_max))


# ------------------------------------------------------------------ upper-tail statistic (upper-tail amendment §5)
def upper_tail_weights(probs, rho):
    """Probability-mass weights of the upper rho-tail. probs [..., N] on ASCENDING atoms (never logits).
    w_j = min(p_j, max(0, rho - sum_{l>j} p_l)); the tail mass strictly above atom j is an exclusive reverse
    cumulative sum. A fractional amount of the boundary atom is included. No clipping of p, no fallback."""
    incl = jnp.flip(jnp.cumsum(jnp.flip(probs, axis=-1), axis=-1), axis=-1)       # sum_{l>=j} p_l
    above = jnp.concatenate([incl[..., 1:], jnp.zeros_like(incl[..., :1])], axis=-1)   # sum_{l>j} p_l
    return jnp.minimum(probs, jnp.maximum(0.0, rho - above))


def upper_tail_mean(probs, atoms, rho):
    """Upper rho-tail mean U = sum_j w_j z_j / rho, the mean mu = sum_j p_j z_j and the weight mass sum_j w_j
    (= rho up to rounding; returned for mass checks). probs [..., N], atoms [N] ascending. Returns (U, mu, wsum)."""
    w = upper_tail_weights(probs, rho)
    return jnp.sum(w * atoms, axis=-1) / rho, jnp.sum(probs * atoms, axis=-1), jnp.sum(w, axis=-1)
