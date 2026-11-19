import numpy as np
import jax
import jax.numpy as jnp
from pdc_initial.nets import QNet


def test_patchconv_equals_lax_conv():
    """The patch+matmul trunk computes the same function as nn.Conv with the same parameters."""
    jax.config.update("jax_default_matmul_precision", "highest")
    x = jnp.asarray(np.random.default_rng(0).integers(0, 255, (3, 84, 84, 4), dtype=np.uint8))
    a, b = QNet(4, "C", conv="patch"), QNet(4, "C", conv="lax")
    pa = a.init(jax.random.PRNGKey(0), x)
    pb = b.init(jax.random.PRNGKey(0), x)
    for la, lb in zip(jax.tree_util.tree_leaves(pa), jax.tree_util.tree_leaves(pb)):
        assert la.shape == lb.shape
        np.testing.assert_array_equal(np.asarray(la), np.asarray(lb))     # same init
    oa, ob = a.apply(pa, x), b.apply(pa, x)
    np.testing.assert_allclose(np.asarray(oa["phi"]), np.asarray(ob["phi"]), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.asarray(oa["q0"]), np.asarray(ob["q0"]), rtol=1e-4, atol=1e-5)
    jax.config.update("jax_default_matmul_precision", "default")
