"""Write run_manifest.json: the frozen production matrix (run on a compute node; study "ars").

Usage: python scripts/ars/make_manifest.py <out.json> <git_commit> <impl>
"""
import json
import platform
import sys

from atari_rescale.config import EVAL_POINTS, production_configs
from atari_rescale.env import AtariEnv, rom_md5
from atari_rescale.evaluate import eval_seeds
from atari_rescale.train import versions

ROOT = "/data/user_data/vineethb/pdc-study/ars/runs"


def main(out, commit, impl):
    runs = []
    games = {}
    for c in production_configs():
        if c.game not in games:
            e = AtariEnv(c.game, 0, 0.25)
            games[c.game] = {"rom_md5": rom_md5(c.game), "num_actions": e.num_actions,
                             "action_meanings": e.action_meanings(),
                             "eval_seeds": {f"{m:.2f}": {"intermediate": eval_seeds(c.game, m, "intermediate", 10),
                                                         "final": eval_seeds(c.game, m, "final", 100)}
                                            for m in c.eval_sticky_modes}}
        runs.append({"run_id": c.run_id, "game": c.game, "method": c.method, "seed": c.seed,
                     "expid": f"ars-pack-{c.game.lower()}-s{c.seed}", "config_hash": c.config_hash(),
                     "config": c.to_dict(), "remote_dir": f"{ROOT}/{c.run_id}",
                     "probe_file": f"{ROOT}/probes/{c.game}.npz", "impl": impl, "git_commit": commit})
    man = {"study": "ars", "project": "reports/2026-11-26-debugging-multi-and-single-task-atari/research-artifacts/project.md",
           "frozen_git_commit": commit, "impl": impl, "versions": versions(), "platform": platform.platform(),
           "xla_flags": "--xla_gpu_deterministic_ops=true", "eval_points": EVAL_POINTS, "games": games,
           "num_runs": len(runs), "total_agent_steps": sum(r["config"]["total_env_steps"] for r in runs), "runs": runs}
    assert man["num_runs"] == 16 and man["total_agent_steps"] == 160_000_000
    with open(out, "w") as fh:
        json.dump(man, fh, indent=1)
    print("manifest written", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
