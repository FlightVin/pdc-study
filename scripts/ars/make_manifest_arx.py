"""Write run_manifest.json for the 50M extension (160 runs: 96 controls + 64 upper-tail; run on a compute node).

Records, per run: identity (game, method, architecture, seed), continuation or fresh, job label, resolved
configuration and hash, parameter counts, remote paths, and for continuations the CONTINUATION.json lineage to the
exact 10M checkpoint. Per game: ROM MD5, action meanings, frozen evaluation seed lists (intermediate, final [10M],
final50m, aux50m). Also the seed-3 cancellation record (scope amendment §2; decision D-X5).

Usage: python scripts/ars/make_manifest_arx.py <out.json> <git_commit>
"""
import json
import os
import platform
import sys

import jax

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from atari_rescale.config import (EVAL_POINTS, FINAL_EVAL_POINTS, ORIGINAL_GAMES, production_configs,  # noqa: E402
                                  is_continuation, seed_key)
from atari_rescale.env import AtariEnv, rom_md5  # noqa: E402
from atari_rescale.evaluate import eval_seeds  # noqa: E402
from atari_rescale.learner import Learner  # noqa: E402
from atari_rescale.train import versions  # noqa: E402
from make_recipes_arx import jobs, cfg_of  # noqa: E402

ROOT = "/data/user_data/vineethb/pdc-study/arx/runs"


def main(out, commit):
    label = {}
    for pool, lab, runs in jobs():
        for r in runs:
            label[cfg_of(r).run_id] = (lab, pool)
    games, runs = {}, []
    for c in production_configs():
        if c.game not in games:
            e = AtariEnv(c.game, 0, 0.25)
            games[c.game] = {"rom_md5": rom_md5(c.game), "num_actions": e.num_actions,
                             "action_meanings": e.action_meanings(),
                             "eval_seeds": {f"{m:.2f}": {k: eval_seeds(c.game, m, k, n) for k, n in
                                                         (("intermediate", 10), ("final", 100), ("final50m", 100),
                                                          ("aux50m", 10))}
                                            for m in c.eval_sticky_modes}}
        lr = Learner(c, games[c.game]["num_actions"])
        params = lr.init(jax.random.PRNGKey(seed_key("ars-init", c.game, c.seed) % (2 ** 31)))["online"]
        lab, pool = label[c.run_id]
        import hashlib, numpy as _np
        digest = hashlib.sha256(b"".join(_np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(params))).hexdigest()
        paired = None
        if c.behavior == "upper_tail":
            paired = c.run_id.replace("-ut-", "-")
        rec = {"run_id": c.run_id, "game": c.game, "method": c.method, "arch": c.arch, "seed": c.seed,
               "behavior": c.behavior, "init_param_sha256": digest, "paired_control": paired,
               "kind": "continuation" if is_continuation(c) else "fresh", "expid": lab, "pool": pool,
               "phase": 1 if c.game in ORIGINAL_GAMES else 2,
               "config_hash": c.config_hash(), "config": c.to_dict(), "param_counts": lr.param_counts(params),
               "remote_dir": f"{ROOT}/{c.run_id}", "probe_file": f"{ROOT}/probes/{c.game}.npz",
               "impl": "fused", "git_commit": commit, "status": "planned"}
        if is_continuation(c):
            with open(os.path.join(ROOT, c.run_id, "CONTINUATION.json")) as fh:
                rec["continuation"] = json.load(fh)
        runs.append(rec)
    assert len(runs) == 160 and len({r["run_id"] for r in runs}) == 160
    assert all(r["seed"] in (1, 2) for r in runs)
    total = sum(50_000_000 - (10_000_000 if r["kind"] == "continuation" else 0) for r in runs)
    man = {"study": "arx", "extends": {"study": "ars", "milestone_commit": "e072643",
                                       "root": "/data/user_data/vineethb/pdc-study/ars/runs (read-only)"},
           "project": "reports/2026-11-28-single-task-atari-50m-extension/research-artifacts/project.md",
           "frozen_git_commit": commit, "impl": "fused", "versions": versions(), "platform": platform.platform(),
           "gpu_kernels": "default (non-deterministic) in production; deterministic kernels in tests (decision D9)",
           "eval_points": EVAL_POINTS, "final_eval_points": {str(k): v for k, v in FINAL_EVAL_POINTS.items()},
           "games": games, "num_runs": len(runs),
           "remaining_training_agent_steps": total,
           "phases": {"1": "original four games (80 runs), then an audited interim report",
                      "2": "added four games (80 runs), launched after the interim report is pushed (D-X14)"},
           "cancelled_by_scope_amendment": {"seed": 3, "runs": [], "jobs": [], "gpu_hours": 0.0,
                                            "note": "no seed-3 work existed when the amendment arrived (D-X5)"},
           "runs": runs}
    with open(out, "w") as fh:
        json.dump(man, fh, indent=1)
    print("manifest written", out, len(runs), "runs; remaining agent steps", total)


if __name__ == "__main__":
    main(*sys.argv[1:3])
