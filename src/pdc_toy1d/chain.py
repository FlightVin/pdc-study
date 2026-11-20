"""The chain environments of study 2, Phase 1 (project.md §5.2 "Environment", §11 R1-R2; 1-D sketch §2).

States 0, 1, ..., N-1 (N = 20). One action: move right. The move from state s goes to s + 1; the move from state
N-1 ends the episode. Discount gamma = 0.9. The delayed coin: the actual move c -> c + 1 (c = 10) pays +R or -R
with probability 1/2 each (R = 1). All other rewards are 0. From state s <= c the coin is the (c + 1 - s)-th reward.

Variants (project.md §5.2 table):

======  ==========================================================================================================
``D``   no coin; every reward is 0.
``C``   the delayed coin.
``S``   C, and each move fails with probability 0.25: the agent stays in place and the reward is 0 (R1). The coin is
        paid only on an actual move c -> c + 1. A slip at state N-1 does not end the episode.
``G``   C, and Gaussian noise N(0, 0.5^2) is added to the reward of every transition, the coin move and slips
        included (R2).
``T``   C, and 0.5 x Student-t noise with 2 degrees of freedom is added to the reward of every transition (R2).
======  ==========================================================================================================

Every parameter can be overridden (:func:`make_variant`); the defaults are the values above. Two extra parameters
default to the spec: ``coin_p`` (probability of +R, default 1/2) and ``move_reward`` (a fixed reward on every actual
move, default 0). They exist only to test the solvers on laws with a non-zero mean.

Terminal convention: a transition that ends the episode returns ``next_state = N`` (a pseudo-state) and
``done = True``.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import List, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------------------------------------------------
# Constants (project.md §5.2; R1-R2)
# ---------------------------------------------------------------------------------------------------------------------

N_STATES = 20        # N
COIN_STATE = 10      # c: the coin is paid on the move c -> c + 1
COIN_SIZE = 1.0      # R
COIN_P = 0.5         # probability of +R
GAMMA = 0.9
SLIP = 0.25          # variant S: probability that a move fails
GAUSS_SD = 0.5       # variant G: sd of the Gaussian reward noise
T_SCALE = 0.5        # variant T: scale of the Student-t reward noise
T_DF = 2.0           # variant T: degrees of freedom
VARIANTS = ("D", "C", "S", "G", "T")

NOISE_KINDS = ("none", "gauss", "t")


@dataclass(frozen=True)
class ChainParams:
    """All parameters of one chain variant. Build it with :func:`make_variant`."""

    name: str
    n_states: int = N_STATES
    coin_state: int = COIN_STATE
    coin: bool = True
    coin_size: float = COIN_SIZE
    coin_p: float = COIN_P
    move_reward: float = 0.0
    gamma: float = GAMMA
    slip: float = 0.0
    noise: str = "none"          # "none" | "gauss" | "t"
    noise_scale: float = 0.0     # sd for "gauss"; scale for "t"
    t_df: float = T_DF

    def __post_init__(self):
        if self.n_states < 1:
            raise ValueError(f"n_states must be >= 1; got {self.n_states}")
        if not 0 <= self.coin_state < self.n_states:
            raise ValueError(f"coin_state must be in [0, {self.n_states - 1}]; got {self.coin_state}")
        if not 0.0 <= self.coin_p <= 1.0:
            raise ValueError(f"coin_p must be in [0, 1]; got {self.coin_p}")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1]; got {self.gamma}")
        if not 0.0 <= self.slip < 1.0:
            raise ValueError(f"slip must be in [0, 1); got {self.slip}")
        if self.noise not in NOISE_KINDS:
            raise ValueError(f"noise must be one of {NOISE_KINDS}; got {self.noise!r}")
        if self.noise != "none" and not self.noise_scale > 0.0:
            raise ValueError(f"noise {self.noise!r} needs noise_scale > 0; got {self.noise_scale}")
        if self.noise == "t" and not self.t_df > 1.0:
            raise ValueError(f"t_df must be > 1 so that the noise has a mean; got {self.t_df}")


_VARIANT_DEFAULTS = {
    "D": dict(coin=False),
    "C": dict(),
    "S": dict(slip=SLIP),
    "G": dict(noise="gauss", noise_scale=GAUSS_SD),
    "T": dict(noise="t", noise_scale=T_SCALE, t_df=T_DF),
}

VariantLike = Union[str, ChainParams]


def make_variant(variant: VariantLike, **overrides) -> ChainParams:
    """Return the parameters of ``variant`` ('D', 'C', 'S', 'G', 'T' or a :class:`ChainParams`), with overrides.

    Example: ``make_variant('S', slip=0.1)``.
    """
    if isinstance(variant, ChainParams):
        return dataclasses.replace(variant, **overrides) if overrides else variant
    name = str(variant).upper()
    if name not in _VARIANT_DEFAULTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    kwargs = {**_VARIANT_DEFAULTS[name], **overrides}
    return ChainParams(name=name, **kwargs)


# ---------------------------------------------------------------------------------------------------------------------
# Transition structure (used by the exact solver in gt.py)
# ---------------------------------------------------------------------------------------------------------------------

def outcomes(variant: VariantLike, s: int) -> List[Tuple[float, float, int, bool]]:
    """The outcomes of the transition from state ``s`` without the reward noise.

    Returns a list of ``(probability, reward, next_state, done)``. The reward noise of G and T is independent of
    the outcome and is added to every transition (R2).
    """
    p = make_variant(variant)
    if not 0 <= s < p.n_states:
        raise ValueError(f"state {s} outside [0, {p.n_states - 1}]")
    out = []
    if p.slip > 0.0:
        out.append((p.slip, 0.0, s, False))                    # R1: a slip pays 0 and never ends the episode
    q = 1.0 - p.slip
    nxt = s + 1
    done = s == p.n_states - 1
    if p.coin and s == p.coin_state:
        out.append((q * p.coin_p, p.move_reward + p.coin_size, nxt, done))
        out.append((q * (1.0 - p.coin_p), p.move_reward - p.coin_size, nxt, done))
    else:
        out.append((q, p.move_reward, nxt, done))
    return [o for o in out if o[0] > 0.0]


# ---------------------------------------------------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------------------------------------------------

def sample_noise(variant: VariantLike, shape, rng: np.random.Generator) -> np.ndarray:
    """Reward noise for ``shape`` transitions (zeros for D, C, S)."""
    p = make_variant(variant)
    if p.noise == "gauss":
        return rng.normal(0.0, p.noise_scale, size=shape)
    if p.noise == "t":
        return p.noise_scale * rng.standard_t(p.t_df, size=shape)
    return np.zeros(shape, dtype=np.float64)


def step(variant: VariantLike, states, rng: np.random.Generator):
    """One transition from each state in ``states`` (vectorised).

    Returns ``(reward, next_state, done)``: float64, int64 and bool arrays of the shape of ``states``.
    A transition that ends the episode has ``next_state = N`` and ``done = True``.
    """
    p = make_variant(variant)
    s = np.asarray(states, dtype=np.int64)
    if s.size and (s.min() < 0 or s.max() >= p.n_states):
        raise ValueError(f"states must be in [0, {p.n_states - 1}]")
    shape = s.shape
    if p.slip > 0.0:
        moved = rng.random(shape) >= p.slip
    else:
        moved = np.ones(shape, dtype=bool)
    reward = np.where(moved, p.move_reward, 0.0).astype(np.float64)
    if p.coin:
        heads = rng.random(shape) < p.coin_p
        on_coin = moved & (s == p.coin_state)
        reward = reward + np.where(on_coin, np.where(heads, p.coin_size, -p.coin_size), 0.0)
    if p.noise != "none":
        reward = reward + sample_noise(p, shape, rng)
    next_state = s + moved.astype(np.int64)
    done = moved & (s == p.n_states - 1)
    return reward, next_state, done


# ---------------------------------------------------------------------------------------------------------------------
# Exact values
# ---------------------------------------------------------------------------------------------------------------------

def mean_rewards(variant: VariantLike) -> np.ndarray:
    """Expected reward of the transition from each state. The noise has mean 0 (Gaussian; Student-t with df > 1)."""
    p = make_variant(variant)
    r = np.zeros(p.n_states, dtype=np.float64)
    for s in range(p.n_states):
        r[s] = sum(prob * rew for prob, rew, _, _ in outcomes(p, s))
    return r


def transition_matrix(variant: VariantLike) -> np.ndarray:
    """Sub-stochastic N x N matrix P[s, s'] (the move from N-1 leaves the matrix: termination)."""
    p = make_variant(variant)
    P = np.zeros((p.n_states, p.n_states), dtype=np.float64)
    for s in range(p.n_states):
        for prob, _, nxt, done in outcomes(p, s):
            if not done:
                P[s, nxt] += prob
    return P


def true_values(variant: VariantLike) -> np.ndarray:
    """V(s) = E[return from s], by the linear solve (I - gamma P) V = r (exact for every variant, S included)."""
    p = make_variant(variant)
    P = transition_matrix(p)
    r = mean_rewards(p)
    return np.linalg.solve(np.eye(p.n_states) - p.gamma * P, r)
