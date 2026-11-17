"""OGPO-style flow actor for discrete actions (Step 3, Design A). Spec: context/pdc-spec.md §5.

Latent x in R^A; x_0 ~ N(0, I); K Euler steps of a velocity net v(f, x, t); action = argmax x_K.
SDE sampling: mu_i = clip(x_i + v dt, -1, 1) (OGPO clips intermediate actions to [-1, 1]); x_{i+1} = mu_i + sigma eps_i
for every step, including the last. OGPO keeps the last step deterministic; with argmax decoding and an unbounded or
deterministic last step the flow collapses to a deterministic policy within ~2,000 updates, after which every chain
at a state picks one action, all advantages are 0 and learning stops (gate run 11182680, 2026-11-17 01:00). The
bounded mean plus noise on the last step keeps a stochastic-policy floor set by sigma (decision log 01:10).
Chain log-probability = sum_{i<K} log N(x_{i+1}; mu_i, sigma^2 I), divided by K*A on both sides of every ratio
(OGPO normalises by steps and action dims; it divides old and new by different constants, we do not).
The log N(x_0; 0, I) term is identical under any two actors and cancels in every ratio, so it is omitted.
Bound loss (decision log 02:35): with the hard clip, a coordinate whose pre-clip mean x + v dt lies outside [-1, 1]
has mu fixed at the bound, so its log-probability does not depend on the actor and its PPO gradient is exactly 0.
Gate v2 (11182986) froze this way (ratio deviation 0.0). bound_coef * mean(relu(|x + v dt| - 1)^2) pulls the
pre-clip mean back inside, where the PPO gradient is alive (the rl_games "bounds loss" pattern). The clip and the
log-probability are unchanged. `sat` = fraction of pre-clip means outside [-1, 1].
"""
import jax
import jax.numpy as jnp
import flax.linen as nn

K_STEPS = 10


def t_embed(t, dim=32):
    freqs = jnp.exp(-jnp.arange(dim // 2) * jnp.log(1e4) / (dim // 2 - 1))
    return jnp.concatenate([jnp.sin(t * freqs), jnp.cos(t * freqs)], -1)


class Velocity(nn.Module):
    n_actions: int
    hidden: int = 256

    @nn.compact
    def __call__(self, f, x, t):                     # f [..., 512], x [..., A], t scalar
        te = jnp.broadcast_to(t_embed(jnp.asarray(t, jnp.float32)), x.shape[:-1] + (32,))
        h = jnp.concatenate([f, x, te], -1)
        h = nn.relu(nn.Dense(self.hidden)(h))
        h = nn.relu(nn.Dense(self.hidden)(h))
        return nn.Dense(self.n_actions, kernel_init=nn.initializers.zeros)(h)   # starts as the identity flow


def sample_chain(vnet, vp, f, key, sigma, K=K_STEPS):
    """f [N, 512] -> xs [N, K+1, A] (the whole chain) and actions [N]. sigma = 0 gives the ODE sampler."""
    N, A = f.shape[0], vnet.n_actions
    k0, k1 = jax.random.split(key)
    x = jax.random.normal(k0, (N, A))
    eps = jax.random.normal(k1, (K, N, A))
    dt = 1.0 / K
    xs = [x]
    for i in range(K):
        mu = jnp.clip(x + vnet.apply(vp, f, x, i / K) * dt, -1.0, 1.0)
        x = mu + sigma * eps[i]
        xs.append(x)
    xs = jnp.stack(xs, 1)
    return xs, jnp.argmax(xs[:, -1], -1)


def chain_logprob(vnet, vp, f, xs, sigma, K=K_STEPS, return_pre=False):
    """Normalised log-probability of given chains xs [N, K+1, A] under actor vp. Requires sigma > 0.
    return_pre=True also returns the pre-clip means x_i + v dt, [N, K, A]."""
    A = xs.shape[-1]
    dt = 1.0 / K
    lp = 0.0
    pres = []
    for i in range(K):
        pre = xs[:, i] + vnet.apply(vp, f, xs[:, i], i / K) * dt
        mu = jnp.clip(pre, -1.0, 1.0)
        lp = lp + jnp.sum(-0.5 * ((xs[:, i + 1] - mu) / sigma) ** 2 - jnp.log(sigma) - 0.5 * jnp.log(2 * jnp.pi), -1)
        pres.append(pre)
    if return_pre:
        return lp / (K * A), jnp.stack(pres, 1)
    return lp / (K * A)


def ppo_loss(vnet, vp, vp_ref, f, xs, adv, sigma, clip, bound_coef=0.0):
    """Clipped surrogate on the ratio of chain log-probabilities, current over reference (the chains' sampler),
    plus bound_coef * mean(relu(|pre-clip mean| - 1)^2) of the current actor along the same chains."""
    lp, pre = chain_logprob(vnet, vp, f, xs, sigma, return_pre=True)
    lp_ref = jax.lax.stop_gradient(chain_logprob(vnet, vp_ref, f, xs, sigma))
    ratio = jnp.exp(lp - lp_ref)
    obj = jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv)
    bound = jnp.mean(jax.nn.relu(jnp.abs(pre) - 1.0) ** 2)
    return -obj.mean() + bound_coef * bound, dict(ratio_dev=jnp.abs(ratio - 1).mean(),
                                                  clipfrac=(jnp.abs(ratio - 1) > clip).mean(),
                                                  sat=(jnp.abs(pre) > 1.0).mean(), bound=bound)
