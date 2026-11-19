"""Microbenchmark (dev tool): time of one packed update and one act call for n learners."""
import sys, time
import jax, jax.numpy as jnp, numpy as np
import functools
import pdc_initial.nets as N
import pdc_initial.learner as Lm
from pdc_initial.learner import Packed, REQUIRED_ARMS
conv, S = sys.argv[1], int(sys.argv[2])
Lm.QNet = functools.partial(N.QNet, conv=conv)
learners = [(a, s) for s in range(S) for a in REQUIRED_ARMS]
ag = Packed(learners, 4)
n = len(learners)
r = np.random.default_rng(0)
b = dict(frames=jnp.asarray(r.integers(0, 255, (n, 32, 5, 84, 84), dtype=np.uint8)), off=jnp.full((n, 32), 3, jnp.int32),
         a=jnp.asarray(r.integers(0, 4, (n, 32)).astype(np.int32)), r=jnp.zeros((n, 32)), d=jnp.zeros((n, 32)))
obs = jnp.asarray(r.integers(0, 255, (n, 84, 84, 4), dtype=np.uint8)); hz = jnp.zeros(n, jnp.int32)
for i in range(3):
    ag.update(b, jax.random.PRNGKey(i)); jax.block_until_ready(ag.state()); ag.act(obs, hz).block_until_ready()
t = time.time()
for i in range(30):
    ag.update(b, jax.random.PRNGKey(i))
jax.block_until_ready(ag.state()); tu = (time.time() - t) / 30
t = time.time()
for i in range(100):
    ag.act(obs, hz).block_until_ready()
ta = (time.time() - t) / 100
print(f"conv={conv} learners={n} update_ms={tu*1e3:.1f} act_ms={ta*1e3:.2f}", flush=True)
