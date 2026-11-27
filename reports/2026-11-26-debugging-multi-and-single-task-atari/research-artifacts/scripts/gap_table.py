"""Compact gap trajectory for report.md: C51 minus HL-Gauss (and PDC minus HL-Gauss) per game, condition and step.

Usage (from research-artifacts/): python3 -I scripts/gap_table.py results
Reads results/scores.csv (from analyze.py). Writes results/gap_trajectory.md.
Cell = raw-score gap, mean over the seeds that have both runs at that step; seed count in brackets when > 1.
Group A columns: every 25k to 250k. Group B columns: same steps (matched, A4); B beyond 250k is not shown here.
"""
import csv
import os
import sys

GAMES = ["breakout", "qbert", "seaquest", "asterix"]
STEPS = list(range(25_000, 250_001, 25_000))


def main(res_dir):
    rows = list(csv.DictReader(open(os.path.join(res_dir, "scores.csv"))))
    val = {(r["group"], r["critic"], r["game"], r["seed"], int(r["step"]), r["condition"]): float(r["mean_score"])
           for r in rows}
    md = ["# Gap trajectory (matched steps ≤ 250k)", "",
          "Raw-score gap per evaluation point: mean of 10 episodes, X minus HL-Gauss, same game, seed, step and",
          "condition; averaged over seeds that have both runs ([n] = seeds when n > 1). '—' = not evaluated yet.", ""]
    for group in ("A", "B"):
        for critic in ("c51", "pdc"):
            if not any(r["group"] == group and r["critic"] == critic for r in rows):
                md += [f"### Group {group}, {critic.upper()} − HL-Gauss: no data yet", ""]
                continue
            md += [f"### Group {group}, {critic.upper()} − HL-Gauss", "",
                   "| game | sticky | " + " | ".join(f"{s // 1000}k" for s in STEPS) + " |",
                   "|---|---|" + "---:|" * len(STEPS)]
            for g in GAMES:
                for cond, lab in (("sticky_on", "0.25"), ("sticky_off", "0")):
                    cells = []
                    for s in STEPS:
                        d = [val[(group, critic, g, sd, s, cond)] - val[(group, "hl", g, sd, s, cond)]
                             for sd in ("1", "2")
                             if (group, critic, g, sd, s, cond) in val and (group, "hl", g, sd, s, cond) in val]
                        cells.append("—" if not d else f"{sum(d) / len(d):+,.1f}" + (f" [{len(d)}]" if len(d) > 1 else ""))
                    md.append(f"| {g.capitalize()} | {lab} | " + " | ".join(cells) + " |")
            md.append("")
    open(os.path.join(res_dir, "gap_trajectory.md"), "w").write("\n".join(md) + "\n")
    print("gap trajectory written")


if __name__ == "__main__":
    main(sys.argv[1])
