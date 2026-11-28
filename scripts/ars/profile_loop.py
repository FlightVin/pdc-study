"""cProfile of the training loop at steady state (labelled test). Usage: python scripts/ars/profile_loop.py <impl>"""
import cProfile, pstats, sys, tempfile, io
import jax
from atari_rescale.config import Config
from atari_rescale.train import Run
from atari_rescale.fastpath import FusedRun
impl = sys.argv[1]
cfg = Config(game="Breakout", method="c51", seed=1, ckpt_every_env_steps=10 ** 9, ckpt_every_seconds=10 ** 9)
run = (FusedRun if impl == "fused" else Run)(cfg, tempfile.mkdtemp())
run.run(max_env_steps=280_000)
pr = cProfile.Profile(); pr.enable()
run.run(max_env_steps=290_000); jax.block_until_ready(run.state["online"])
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(25); print(s.getvalue()[:6000])
