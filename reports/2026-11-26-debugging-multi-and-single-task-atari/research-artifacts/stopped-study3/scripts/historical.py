"""Historical recomputation (project.md §17.2): study-2 multi-task evaluation scores on the four study-3 games.

Usage (from research-artifacts/): python3 -I scripts/historical.py ../../../slurm-agentic-engineering/results results
Reads the harvested study-2 records <results>/pmt-final-*/s*-lr*/eval.jsonl (100k steps per game) and
pmt-h7-ext-*/s*-lr*/eval.jsonl (continued to 500k steps per game). Each record holds, per evaluation point,
score[game_index][episode] for 26 games x 10 episodes (sticky 0.25, eps 0.001; study-2 protocol).
Writes results/historical.csv (design, seed, step, game, mean score, HNS) and results/historical.md (per game: mean
over seeds and per-seed values; c51 - hl gaps per seed where both exist). Evaluation scores only; no training returns.
Lineage: pmt-h7-ext-c51-s<k> continues pmt-final-c51-lr1e-4-s<k> (its wandb_id), so the lr-1e-4 designs are the
matched baselines; C51 at lr 3e-4 (the study-2 main C51) is listed separately.
"""
import csv
import glob
import json
import os
import sys

GAMES26 = ["Alien", "Amidar", "Assault", "Asterix", "BankHeist", "BattleZone", "Boxing", "Breakout", "ChopperCommand",
           "CrazyClimber", "DemonAttack", "Freeway", "Frostbite", "Gopher", "Hero", "Jamesbond", "Kangaroo", "Krull",
           "KungFuMaster", "MsPacman", "Pong", "PrivateEye", "Qbert", "RoadRunner", "Seaquest", "UpNDown"]
FOUR = ["Breakout", "Qbert", "Seaquest", "Asterix"]
REF = {"Breakout": (1.7, 30.5), "Qbert": (163.9, 13455.0), "Seaquest": (68.4, 42054.7), "Asterix": (210.0, 8503.3)}
DESIGNS = [  # label, glob prefix, step to read
    ("HL-Gauss (lr 1e-4)", "pmt-final-hl-s", 100_000),
    ("C51 (lr 1e-4)", "pmt-final-c51-lr1e-4-s", 100_000),
    ("C51 (lr 3e-4, study-2 main)", "pmt-final-c51-s", 100_000),
    ("PDC HL-Gauss + C51 (lr 1e-4)", "pmt-final-pdc-hl-c51-s", 100_000),
    ("HL-Gauss (lr 1e-4)", "pmt-h7-ext-hl-s", 500_000),
    ("C51 (lr 1e-4)", "pmt-h7-ext-c51-s", 500_000),
    ("PDC HL-Gauss + C51 (lr 1e-4)", "pmt-h7-ext-pdc-hl-c51-s", 500_000),
]


def hns(g, s):
    r, h = REF[g]
    return (s - r) / (h - r)


def main(src, res_dir):
    rows = []
    for label, prefix, step in DESIGNS:
        for f in sorted(glob.glob(os.path.join(src, prefix + "[0-9]", "s*-lr*", "eval.jsonl"))):
            seed = int(f.split(os.sep)[-3].rsplit("-s", 1)[1])
            cfg = json.load(open(os.path.join(os.path.dirname(f), "config.json")))["cfg"]
            assert cfg["games"] == GAMES26 and cfg["sticky"] == 0.25, f
            rec = [json.loads(l) for l in open(f) if l.strip()]
            pt = [r for r in rec if r["step"] == step]
            if not pt:
                print(f"missing step {step}: {f}", file=sys.stderr)
                continue
            for g in FOUR:
                sc = pt[0]["score"][GAMES26.index(g)]
                assert len(sc) == 10, (f, g, len(sc))
                m = sum(sc) / len(sc)
                rows.append({"design": label, "source": prefix + str(seed), "seed": seed, "step": step, "game": g,
                             "mean_score": round(m, 2), "hns": round(hns(g, m), 4)})
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, "historical.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# Historical comparison: study-2 multi-task agents on the four study-3 games", "",
          "Evaluation score = mean of 10 episodes (sticky 0.25, eps 0.001). One multi-task network per seed was trained",
          "on 26 games; the step count is per game. Cells: mean over seeds [per-seed values].", ""]
    for step in (100_000, 500_000):
        labels = [d[0] for d in DESIGNS if d[2] == step]
        md += [f"## {step:,} steps per game", "", "| game | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        for g in FOUR:
            cells = []
            for lab in labels:
                v = [r for r in rows if r["design"] == lab and r["step"] == step and r["game"] == g]
                if v:
                    cells.append(f"{sum(r['mean_score'] for r in v) / len(v):.1f} [" +
                                 ", ".join(f"s{r['seed']} {r['mean_score']:.0f}" for r in v) + "]")
                else:
                    cells.append("—")
            md.append(f"| {g} | " + " | ".join(cells) + " |")
        md.append("")
        md += ["C51 (lr 1e-4) minus HL-Gauss (lr 1e-4), raw score, per seed present in both:", ""]
        for g in FOUR:
            hl = {r["seed"]: r["mean_score"] for r in rows if r["design"] == "HL-Gauss (lr 1e-4)" and r["step"] == step and r["game"] == g}
            c5 = {r["seed"]: r["mean_score"] for r in rows if r["design"] == "C51 (lr 1e-4)" and r["step"] == step and r["game"] == g}
            both = sorted(set(hl) & set(c5))
            md.append(f"- {g}: " + (", ".join(f"s{s} {c5[s] - hl[s]:+.1f}" for s in both) if both else "no common seed"))
        md.append("")
    open(os.path.join(res_dir, "historical.md"), "w").write("\n".join(md) + "\n")
    print(f"historical rows: {len(rows)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
