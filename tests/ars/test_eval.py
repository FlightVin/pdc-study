"""Evaluation and probe worker tests (validation Pass 3). Labelled smoke test; not production results."""
import hashlib
import json
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("ale_py")

from atari_rescale.config import Config, EVAL_POINTS  # noqa: E402
from atari_rescale.evaluate import Worker, eval_seeds  # noqa: E402
from atari_rescale.train import Run  # noqa: E402

OV = dict(replay_capacity=6_000, min_replay_history=800, target_update_period=400, epsilon_decay_period=1_000,
          ckpt_every_env_steps=10 ** 9, probe_every_env_steps=1_000, diag_every_updates=50,
          diag_heavy_every_updates=200, eval_episodes=3)


def digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_seed_lists_frozen_and_disjoint():
    for g in ("Breakout", "Qbert", "Seaquest", "Asterix"):
        for m in (0.25, 0.0):
            inter, final = eval_seeds(g, m, "intermediate", 10), eval_seeds(g, m, "final", 100)
            assert inter == eval_seeds(g, m, "intermediate", 10)          # deterministic
            assert not set(inter) & set(final) and len(set(final)) == 100
    assert eval_seeds("Breakout", 0.25, "intermediate", 10) != eval_seeds("Breakout", 0.0, "intermediate", 10)


def test_eval_and_probe_do_not_touch_training_state(tmp_path):
    cfg = Config(game="Breakout", method="c51", seed=1, **OV)
    run = Run(cfg, str(tmp_path))
    run.run(max_env_steps=2_100)
    rdir = tmp_path / cfg.run_id
    probe = tmp_path / "probes" / "Breakout.npz"
    assert probe.exists()                                            # built at 1,000 steps by the c51 seed-1 run
    before = {p: digest(p) for p in [str(x) for x in (rdir / "models").glob("*")]}
    w = Worker(cfg, str(tmp_path), str(tmp_path / "probes"))
    work = w.pending()
    kinds = {(k, s, m) for k, s, m, _ in work}
    assert ("eval", 0, 0.25) in kinds and ("eval", 0, 0.0) in kinds   # step 0 is an evaluation point
    assert ("probe", 1000, None) in kinds and ("probe", 2000, None) in kinds
    assert not any(k == "eval" and s not in EVAL_POINTS for k, s, _ in kinds)
    for wk in work:
        w.do(*wk)
    assert {p: digest(p) for p in before} == before                  # models unchanged
    for mode in (0.25, 0.0):
        f = rdir / "eval" / f"eval-0000000000-sticky{mode:.2f}.jsonl"
        recs = [json.loads(l) for l in open(f)]
        assert len(recs) == 3 and all(r["sticky"] == mode and r["epsilon"] == 0.001 for r in recs)
        assert all(r["termination"] in ("game_over", "truncation") and r["length"] <= 27_000 for r in recs)
        assert [r["seed"] for r in recs] == eval_seeds("Breakout", mode, "intermediate", 3)
        assert os.path.exists(str(f) + ".DONE")
    p = json.load(open(rdir / "probe" / "probe-0000002000.json"))
    assert "fc_cov" in p and p["fc_cov"]["effective_rank"] is None or p["fc_cov"]["effective_rank"] > 0
    assert "c51_mass_above" in p and np.isfinite(p["alpha"])
    assert w.pending() == []
