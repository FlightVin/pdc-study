"""OGPO-style flow actor for discrete actions (Step 3, Design A). Spec: context/pdc-spec.md §5.

Latent x in R^A; x_0 ~ N(0, I); K Euler steps of a velocity net v(f, x, t); action = argmax x_K.
SDE sampling: x_{i+1} = x_i + v dt + sigma * eps_i for i < K-1; the last step is deterministic (as OGPO).
Chain log-probability = sum_{i<K-1} log N(x_{i+1}; x_i + v_i dt, sigma^2 I), divided by (K-1)*A on both sides of
every ratio (OGPO normalises by steps and action dims; it divides old and new by different constants, we do not).
The log N(x_0; 0, I) term is identical under any two actors and cancels in every ratio, so it is omitted.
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
        mu = x + vnet.apply(vp, f, x, i / K) * dt
        x = mu + sigma * eps[i] if i < K - 1 else mu
        xs.append(x)
    xs = jnp.stack(xs, 1)
    return xs, jnp.argmax(xs[:, -1], -1)


def chain_logprob(vnet, vp, f, xs, sigma, K=K_STEPS):
    """Normalised log-probability of given chains xs [N, K+1, A] under actor vp. Requires sigma > 0."""
    A = xs.shape[-1]
    dt = 1.0 / K
    lp = 0.0
    for i in range(K - 1):
        mu = xs[:, i] + vnet.apply(vp, f, xs[:, i], i / K) * dt
        lp = lp + jnp.sum(-0.5 * ((xs[:, i + 1] - mu) / sigma) ** 2 - jnp.log(sigma) - 0.5 * jnp.log(2 * jnp.pi), -1)
    return lp / ((K - 1) * A)


def ppo_loss(vnet, vp, vp_ref, f, xs, adv, sigma, clip):
    """Clipped surrogate on the ratio of chain log-probabilities, current over reference (the chains' sampler)."""
    lp = chain_logprob(vnet, vp, f, xs, sigma)
    lp_ref = jax.lax.stop_gradient(chain_logprob(vnet, vp_ref, f, xs, sigma))
    ratio = jnp.exp(lp - lp_ref)
    obj = jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv)
    return -obj.mean(), dict(ratio_dev=jnp.abs(ratio - 1).mean(), clipfrac=(jnp.abs(ratio - 1) > clip).mean())
