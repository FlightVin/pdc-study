"""Step 3 flow actor tests: chain log-probability, PPO ratio, samplers, FlowPacked update."""
import numpy as np
import jax
import jax.numpy as jnp

from pdc_initial.flow import Velocity, sample_chain, chain_logprob, ppo_loss, K_STEPS


def _setup(A=4, N=5, seed=0):
    vnet = Velocity(A)
    vp = vnet.init(jax.random.PRNGKey(seed), jnp.zeros((1, 512)), jnp.zeros((1, A)), 0.0)
    vp = jax.tree_util.tree_map(lambda x: x + 0.05 * jax.random.normal(jax.random.PRNGKey(seed + 1), x.shape), vp)
    f = jax.random.normal(jax.random.PRNGKey(seed + 2), (N, 512))
    return vnet, vp, f


def test_logprob_matches_bruteforce():
    jax.config.update("jax_default_matmul_precision", "highest")
    vnet, vp, f = _setup()
    sig = 0.3
    xs, acts = sample_chain(vnet, vp, f, jax.random.PRNGKey(5), sig)
    assert xs.shape == (5, K_STEPS + 1, 4)
    np.testing.assert_array_equal(np.asarray(acts), np.asarray(jnp.argmax(xs[:, -1], -1)))
    lp = np.asarray(chain_logprob(vnet, vp, f, xs, sig))
    xs_np = np.asarray(xs)
    ref = np.zeros(5)
    for i in range(K_STEPS):
        mu = np.clip(xs_np[:, i] + np.asarray(vnet.apply(vp, f, xs[:, i], i / K_STEPS)) / K_STEPS, -1, 1)
        ref += (-0.5 * ((xs_np[:, i + 1] - mu) / sig) ** 2 - np.log(sig) - 0.5 * np.log(2 * np.pi)).sum(-1)
    np.testing.assert_allclose(lp, ref / (K_STEPS * 4), rtol=1e-5, atol=1e-5)
    jax.config.update("jax_default_matmul_precision", "default")


def test_policy_stays_stochastic_under_saturated_drift():
    """With the mean pushed to a corner of [-1, 1]^A, sigma = 1 still leaves a non-greedy action probability."""
    import flax
    vnet, vp, f = _setup(N=2000)
    big = jax.tree_util.tree_map(lambda x: x, vp)
    big = flax.core.unfreeze(big) if hasattr(flax.core, "unfreeze") else big
    last = sorted(big["params"].keys())[-1]
    big["params"][last]["bias"] = jnp.array([1e3, -1e3, -1e3, -1e3])
    big["params"][last]["kernel"] = jnp.zeros_like(big["params"][last]["kernel"])
    _, a = sample_chain(vnet, big, f, jax.random.PRNGKey(0), 1.0)
    frac = float((np.asarray(a) != 0).mean())
    assert 0.05 < frac < 0.5, frac
    _, a0 = sample_chain(vnet, big, f, jax.random.PRNGKey(0), 0.0)
    assert np.all(np.asarray(a0) == 0)


def test_ode_is_deterministic_given_x0_and_ratio_one():
    vnet, vp, f = _setup()
    a = sample_chain(vnet, vp, f, jax.random.PRNGKey(1), 0.0)[0]
    b = sample_chain(vnet, vp, f, jax.random.PRNGKey(1), 0.0)[0]
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    xs, _ = sample_chain(vnet, vp, f, jax.random.PRNGKey(2), 0.3)
    adv = jnp.asarray(np.random.default_rng(0).normal(size=5).astype(np.float32))
    loss, m = ppo_loss(vnet, vp, vp, f, xs, adv, 0.3, 0.2)
    assert float(m["ratio_dev"]) < 1e-6                 # identical actors -> ratio exactly 1
    assert abs(float(loss) + float(adv.mean())) < 1e-5


def test_ppo_gradient_raises_logprob_of_positive_advantage():
    vnet, vp, f = _setup(N=64)
    xs, _ = sample_chain(vnet, vp, f, jax.random.PRNGKey(3), 0.3)
    adv = jnp.where(jnp.arange(64) < 32, 1.0, -1.0)
    g = jax.grad(lambda p: ppo_loss(vnet, p, vp, f, xs, adv, 0.3, 0.2)[0])(vp)
    vp2 = jax.tree_util.tree_map(lambda p, gg: p - 1e-2 * gg, vp, g)
    d = chain_logprob(vnet, vp2, f, xs, 0.3) - chain_logprob(vnet, vp, f, xs, 0.3)
    assert float(d[:32].mean()) > float(d[32:].mean())


def test_flowpacked_update_and_reads():
    from pdc_initial.learner import FlowPacked
    from tests.test_learner import _batch
    learners = [("mse", 0), ("pdc-hlg-qr-rand", 0), ("qr", 0)]
    ag = FlowPacked(learners, 4)
    for step in range(6):
        m = ag.update(_batch(3, seed=step), jax.random.PRNGKey(step))
        for mm in m:
            assert np.all(np.isfinite(np.asarray(mm["loss"])))
    obs = jnp.asarray(np.random.default_rng(0).integers(0, 255, (3, 84, 84, 4), dtype=np.uint8))
    for mode in ("sde", "ode", "bo8", "greedy"):
        a = np.asarray(ag.act(obs, jnp.zeros(3, jnp.int32), jax.random.PRNGKey(0), mode))
        assert a.shape == (3,) and a.min() >= 0 and a.max() < 4


def test_bound_loss_gives_gradient_where_clip_kills_it():
    """All pre-clip means outside [-1, 1]: PPO gradient is exactly 0; the bound loss restores a gradient (02:35)."""
    import flax
    vnet, vp, f = _setup(N=16)
    big = flax.core.unfreeze(vp) if hasattr(flax.core, "unfreeze") else vp
    last = sorted(big["params"].keys())[-1]
    big["params"][last]["bias"] = jnp.array([1e3, -1e3, -1e3, -1e3])
    xs, _ = sample_chain(vnet, big, f, jax.random.PRNGKey(0), 0.5)
    adv = jnp.asarray(np.random.default_rng(0).normal(size=16).astype(np.float32))
    g0 = jax.grad(lambda p: ppo_loss(vnet, p, big, f, xs, adv, 0.5, 0.2)[0])(big)
    assert max(float(jnp.abs(x).max()) for x in jax.tree_util.tree_leaves(g0)) == 0.0
    _, m = ppo_loss(vnet, big, big, f, xs, adv, 0.5, 0.2)
    assert float(m["sat"]) == 1.0
    g1 = jax.grad(lambda p: ppo_loss(vnet, p, big, f, xs, adv, 0.5, 0.2, 1.0)[0])(big)
    assert float(jnp.abs(g1["params"][last]["bias"]).max()) > 0.0
    _, m = ppo_loss(vnet, vp, vp, f, xs, adv, 0.5, 0.2, 1.0)
    assert float(m["bound"]) >= 0.0


def test_passenger_critic_identical_to_packed():
    """Design B: the critic path equals Step 2 (Packed) given the same batches and keys; the actor moves."""
    from pdc_initial.learner import Packed, FlowPacked
    from tests.test_learner import _batch
    jax.config.update("jax_default_matmul_precision", "highest")
    learners = [("mse", 0), ("pdc-hlg-qr-rand", 0), ("pdc-mse-c51-rand", 1)]
    ref, ag = Packed(learners, 4), FlowPacked(learners, 4, sigma=0.5, passenger=True, bound_coef=1.0)
    vp0 = jax.tree_util.tree_map(np.asarray, ag.st_C["vp"])
    for step in range(4):
        b, k = _batch(3, seed=step), jax.random.PRNGKey(step)
        m1 = ref.update(b, k)
        m2 = ag.update(b, k)
        for x, y in zip(m1, m2):
            np.testing.assert_array_equal(np.asarray(x["h"]), np.asarray(y["h"]))
            np.testing.assert_allclose(np.asarray(x["loss"]), np.asarray(y["loss"]), rtol=1e-5, atol=1e-6)
    for f in ref.fams:
        pa = jax.tree_util.tree_leaves(getattr(ref, f"st_{f['name']}")["params"])
        pb = jax.tree_util.tree_leaves(getattr(ag, f"st_{f['name']}")["params"])
        for x, y in zip(pa, pb):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-5, atol=1e-6)
    moved = max(float(np.abs(np.asarray(a) - b).max())
                for a, b in zip(jax.tree_util.tree_leaves(ag.st_C["vp"]), jax.tree_util.tree_leaves(vp0)))
    assert moved > 0.0
    obs = jnp.asarray(np.random.default_rng(0).integers(0, 255, (3, 84, 84, 4), dtype=np.uint8))
    hd = jnp.asarray([0, 2, 1], jnp.int32)
    np.testing.assert_array_equal(np.asarray(ref.act(obs, hd)), np.asarray(ag.act(obs, hd, jax.random.PRNGKey(0), "greedy")))
    jax.config.update("jax_default_matmul_precision", "default")
