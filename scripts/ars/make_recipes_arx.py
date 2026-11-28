"""Write the 32 production job recipes of the 50M extension (96 runs, 3 runs per GPU), in two phases.

Phase order (owner instruction 2026-11-28, decision D-X14): phase 1 = the original four games (48 runs), then an
audited interim report, then phase 2 = the four added games (48 runs). Per phase, per game g and seed s:
- general (non-preemptible, 48 h):  arx-p<N>-plain-<g>-s<s> = plain c51, hlgauss, pdc of g/s
  (phase 1: c51 and hlgauss are the 10M->50M continuations);
- preempt (any GPU with >= 48 GB): arx-p<N>-ln-<g>-s<s>    = layernorm c51, hlgauss, pdc of g/s.
Every run appears exactly once (asserted against config.production_configs()); seeds 1-2 only.
The earlier mixed-game layout (D-X9; recipes arx-gen-*, arx-pre-*, arx-ln-*) is superseded and never resubmitted.

Usage: python3 scripts/ars/make_recipes_arx.py <exp_dir> [<copy_dir> ...]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from atari_rescale.config import Config, ORIGINAL_GAMES, NEW_GAMES, SEEDS, production_configs  # noqa: E402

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
# agent steps each, dynamically rescaled raw rewards, evaluated with sticky 0.25 and 0. {n} independent learner
# processes and their evaluation workers share one GPU (decisions D-X9, D-X14, D-X18). Continuations restore their verified
# checkpoint through the explicit 10M->50M migration (CONTINUATION.json).
phase train "{done}" "
    source scripts/ars/env.sh
    export ARS_TRAIN_MEM_FRACTION={frac}
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    rc=0
    python scripts/ars/run_pack.py --run-root \\$ARX/runs --label {label} --runs {spec} \\
        --impl fused --git-commit \\$ARS_GIT_COMMIT || rc=\\$?
    echo \\"run_pack exit \\$rc\\"
    if [ \\$rc -eq 143 ]; then scontrol requeue \\$SLURM_JOB_ID || true; sleep 900; fi
    exit \\$rc
"
"""


def phase_of(game):
    return 1 if game in ORIGINAL_GAMES else 2


DENSE_TRAIN_FRACTION = "0.20"   # per-trainer GPU memory cap with 4 trainers per GPU (set from the D-X18 benchmark)
DENSE_P1 = False    # decision D-X18 (benchmark: 4 per GPU lowers throughput 14 %; not used): phase-1 general jobs carry 4 runs (adds layernorm pdc); preempt jobs carry 2


def jobs():
    out = []
    if DENSE_P1:
        for g in ORIGINAL_GAMES:
            for s in SEEDS:
                out.append(("general", f"arx-p1d-gen-{g.lower()}-s{s}",
                            [(g, m, "plain", s) for m in ("c51", "hlgauss", "pdc")] + [(g, "pdc", "layernorm", s)]))
        for g in ORIGINAL_GAMES:
            for s in SEEDS:
                out.append(("preempt", f"arx-p1d-ln2-{g.lower()}-s{s}",
                            [(g, m, "layernorm", s) for m in ("c51", "hlgauss")]))
    for phase, games in (((2, NEW_GAMES),) if DENSE_P1 else ((1, ORIGINAL_GAMES), (2, NEW_GAMES))):
        for g in games:
            for s in SEEDS:
                out.append(("general", f"arx-p{phase}-plain-{g.lower()}-s{s}",
                            [(g, m, "plain", s) for m in ("c51", "hlgauss", "pdc")]))
        for g in games:
            for s in SEEDS:
                out.append(("preempt", f"arx-p{phase}-ln-{g.lower()}-s{s}",
                            [(g, m, "layernorm", s) for m in ("c51", "hlgauss", "pdc")]))
        # Upper-tail amendment (D-X19): per game, seed and architecture, c51 + pdc upper-tail runs, 2 per GPU.
        for g in games:
            for s in SEEDS:
                for a, tag in (("plain", "plain"), ("layernorm", "ln")):
                    out.append(("preempt", f"arx-p{phase}-ut-{tag}-{g.lower()}-s{s}",
                                [(g, m, a, s, "upper_tail") for m in ("c51", "pdc")]))
    return out


def cfg_of(run):
    g, m, a, s = run[:4]
    return Config(game=g, method=m, seed=s, arch=a, behavior=run[4] if len(run) > 4 else "mean")


def spec_of(run):
    g, m, a, s = run[:4]
    return f"{g}:{m}:{a}:{s}" + (":ut" if len(run) > 4 else "")


def check(js):
    cells = [cfg_of(r).run_id for _, _, runs in js for r in runs]
    want = sorted(c.run_id for c in production_configs())
    assert sorted(cells) == want and len(cells) == 160 == len(set(cells)), "layout does not cover the 160 cells once"
    assert sum(p == "general" for p, _, _ in js) == 16 and sum(p == "preempt" for p, _, _ in js) == 48
    for _, label, runs in js:                    # a job never mixes phases
        assert {phase_of(r[0]) for r in runs} == {int(label[5])}
    assert len({lab for _, lab, _ in js}) == len(js)


def main():
    js = jobs()
    check(js)
    for pool, label, runs in js:
        rids = [cfg_of(r).run_id for r in runs]
        done = " -a ".join(f"-f /data/user_data/\\$USER/pdc-study/arx/runs/{r}/EVAL_DONE" for r in rids)
        n = len(runs)
        frac = {2: "0.25", 3: "0.25", 4: DENSE_TRAIN_FRACTION}[n]
        txt = TEMPLATE.format(header=HEADER[pool].format(exclude=EXCLUDE), rids=", ".join(rids), label=label,
                              n=n, frac=frac,
                              spec=",".join(spec_of(r) for r in runs), done=f"test {done}")
        for d in sys.argv[1:]:
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"{label}.sh"), "w") as fh:
                fh.write(txt)
    print(f"wrote {len(js)} recipes covering 160 runs")


if __name__ == "__main__":
    main()
