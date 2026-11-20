"""Time one jitted update (loss + grad + AdamW + Polyak, batch 256) per anchor on the current GPU (cost forecast)."""
import sys, time, json
import numpy as np, jax, jax.numpy as jnp
from pdc_mta import anchors as A
anchors = [int(a) for a in (sys.argv[1].split(",") if len(sys.argv) > 1 else "1,2,3,4,5,6".split(","))]
fgn = (sys.argv[2] == "1") if len(sys.argv) > 2 else True
B = 256
rng = np.random.default_rng(0)
batch = dict(obs0=jnp.asarray(rng.integers(0, 255, (B, 84, 84, 4), dtype=np.uint8)),
             obs1=jnp.asarray(rng.integers(0, 255, (B, 84, 84, 4), dtype=np.uint8)),
             obs3=jnp.asarray(rng.integers(0, 255, (B, 84, 84, 4), dtype=np.uint8)),
             act0=jnp.asarray(rng.integers(0, 18, B, dtype=np.int32)), task=jnp.asarray(rng.integers(0, 26, B, dtype=np.int32)),
             rew=jnp.asarray(rng.normal(size=(B, 3)).astype(np.float32)), done=jnp.zeros((B, 3), jnp.float32))
print("device", jax.devices()[0].device_kind, flush=True)
for a in anchors:
    an = A.make(A.AnchorConfig(anchor=a, feat_grad_norms=fgn))
    p = an.init(jax.random.PRNGKey(0)); t = jax.tree_util.tree_map(lambda x: x, p)
    opt = A.make_optimizer(1e-4); os_ = opt.init(p)
    up = jax.jit(A.make_update(an, opt), donate_argnums=(0, 1, 2))
    key = jax.random.PRNGKey(1)
    t0 = time.time(); p, t, os_, m = up(p, t, os_, batch, key); jax.block_until_ready(p); tc = time.time() - t0
    for _ in range(3):
        p, t, os_, m = up(p, t, os_, batch, key)
    jax.block_until_ready(p); t0 = time.time()
    for i in range(20):
        p, t, os_, m = up(p, t, os_, batch, jax.random.fold_in(key, i))
    jax.block_until_ready(p); dt = (time.time() - t0) / 20
    print(json.dumps(dict(anchor=a, ms_per_update=round(1000 * dt, 1), compile_s=round(tc, 1), feat_grad_norms=fgn,
                          hours_per_100k=round(200000 * dt / 3600, 2))), flush=True)
