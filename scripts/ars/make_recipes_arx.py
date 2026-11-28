"""Write the 32 production job recipes of the 50M extension (96 runs, 3 runs per GPU; decision D-X9).

Layout (every run appears exactly once; asserted against config.production_configs()):
- general (8 jobs, not preemptible): per original game g and seed s:
    plain c51 + plain hlgauss continuations of g/s, plus plain c51 on the paired new game.
- preempt (8 jobs): per new game g' and seed s: plain hlgauss g', plain pdc g', plain pdc on the paired original game.
- preempt (16 jobs): per game and seed: layernorm c51, hlgauss and pdc.
Pairs: Breakout-Pong, Qbert-SpaceInvaders, Seaquest-MsPacman, Asterix-Frostbite.

Usage: python3 scripts/ars/make_recipes_arx.py <exp_dir> [<copy_dir> ...]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from atari_rescale.config import Config, ORIGINAL_GAMES, NEW_GAMES, SEEDS, production_configs  # noqa: E402

PAIR = dict(zip(ORIGINAL_GAMES, NEW_GAMES))
PAIR_BACK = {v: k for k, v in PAIR.items()}
EXCLUDE = os.environ.get("ARS_EXCLUDE", "babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,"
                                        "babel-n9-28,babel-x5-32,babel-m5-32,babel-o9-28")
HEADER = {
    "general": "#EXP gpus=1 cpus=12 time=48:00:00 part=general gtype=L40S mem=96G exclude={exclude}",
    "preempt": "#EXP gpus=1 cpus=8 time=7-00:00:00 part=preempt mem=80G "
               "constraint=VRAM_48GB|VRAM_80GB|VRAM_96GB|VRAM_141GB exclude={exclude}",
}
TEMPLATE = """#!/usr/bin/env bash
{header}
# HYPOTHESIS: production runs {rids} (study "arx": ARS 50M extension + scope amendment; project.md §0). 50M total
# agent steps each, dynamically rescaled raw rewards, evaluated with sticky 0.25 and 0. Three independent learner
# processes and their evaluation workers share one GPU (decision D-X9). Continuations restore their verified
# checkpoint through the explicit 10M->50M migration (CONTINUATION.json).
phase train "{done}" "
    source scripts/ars/env.sh
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python scripts/ars/run_pack.py --run-root \\$ARX/runs --label {label} --runs {spec} \\
        --impl fused --git-commit \\$ARS_GIT_COMMIT || rc=\\$?
    echo \\"run_pack exit \\$rc\\"
    if [ \\$rc -eq 143 ]; then scontrol requeue \\$SLURM_JOB_ID || true; sleep 900; fi
    exit \\$rc
"
"""


def jobs():
    out = []
    for g in ORIGINAL_GAMES:
        for s in SEEDS:
            out.append(("general", f"arx-gen-{g.lower()}-s{s}",
                        [(g, "c51", "plain", s), (g, "hlgauss", "plain", s), (PAIR[g], "c51", "plain", s)]))
    for g in NEW_GAMES:
        for s in SEEDS:
            out.append(("preempt", f"arx-pre-{g.lower()}-s{s}",
                        [(g, "hlgauss", "plain", s), (g, "pdc", "plain", s), (PAIR_BACK[g], "pdc", "plain", s)]))
    for g in ORIGINAL_GAMES + NEW_GAMES:
        for s in SEEDS:
            out.append(("preempt", f"arx-ln-{g.lower()}-s{s}",
                        [(g, m, "layernorm", s) for m in ("c51", "hlgauss", "pdc")]))
    return out


def check(js):
    cells = [Config(game=g, method=m, seed=s, arch=a).run_id for _, _, runs in js for g, m, a, s in runs]
    want = sorted(c.run_id for c in production_configs())
    assert sorted(cells) == want and len(cells) == 96 == len(set(cells)), "layout does not cover the 96 cells once"
    assert sum(p == "general" for p, _, _ in js) == 8 and sum(p == "preempt" for p, _, _ in js) == 24


def main():
    js = jobs()
    check(js)
    for pool, label, runs in js:
        rids = [Config(game=g, method=m, seed=s, arch=a).run_id for g, m, a, s in runs]
        done = " -a ".join(f"-f /data/user_data/\\$USER/pdc-study/arx/runs/{r}/EVAL_DONE" for r in rids)
        txt = TEMPLATE.format(header=HEADER[pool].format(exclude=EXCLUDE), rids=", ".join(rids), label=label,
                              spec=",".join(f"{g}:{m}:{a}:{s}" for g, m, a, s in runs), done=f"test {done}")
        for d in sys.argv[1:]:
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"{label}.sh"), "w") as fh:
                fh.write(txt)
    print(f"wrote {len(js)} recipes covering 96 runs")


if __name__ == "__main__":
    main()
