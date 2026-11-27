"""Refresh the generated parts of report.md from results/ (run after analyze.py, prior_compare.py, gap_table.py).

Usage (from research-artifacts/): python3 -I scripts/refresh_report.py ../report.md results "Fri 17:08 EST"
Replaces, in place:
- the gap-trajectory tables under "## Results" (from results/gap_trajectory.md);
- the two sign counts "C51 scored above HL-Gauss at N of M ..." (Group A seed 1, computed from results/scores.csv);
- the "Values side by side" table (from results/prior_comparison_compact.md);
- the "data as of" / "refreshed" timestamps in those generated parts.
Hand-written text (Answers, Diagnostics bullets, interpretation) is not touched; review it after each refresh.
"""
import csv
import os
import re
import sys


def sign_counts(res_dir, group="A", seed="1"):
    v = {}
    for r in csv.DictReader(open(os.path.join(res_dir, "scores.csv"))):
        if r["group"] == group and r["seed"] == seed:
            v[(r["critic"], r["game"], int(r["step"]), r["condition"])] = float(r["mean_score"])
    cnt = {"sticky_on": [0, 0], "sticky_off": [0, 0]}
    for (c, g, st, co), x in v.items():
        if c == "c51" and ("hl", g, st, co) in v:
            cnt[co][0] += 1
            cnt[co][1] += x > v[("hl", g, st, co)]
    return cnt


def main(report, res_dir, stamp):
    s = open(report).read()
    traj = open(os.path.join(res_dir, "gap_trajectory.md")).read()
    traj = traj[traj.index("### Group A"):].strip()
    i, j = s.index("### Group A, C51 − HL-Gauss"), s.index("- **Sticky 0.25 (primary).**")
    s = s[:i] + traj + "\n\n" + s[j:]
    cnt = sign_counts(res_dir)
    s, n1 = re.subn(r"C51 scored above HL-Gauss at \d+ of \d+ seed-1 points;",
                    f"C51 scored above HL-Gauss at {cnt['sticky_on'][1]} of {cnt['sticky_on'][0]} seed-1 points;", s)
    s, n2 = re.subn(r"C51 scored above HL-Gauss at \d+ of \d+ points\.",
                    f"C51 scored above HL-Gauss at {cnt['sticky_off'][1]} of {cnt['sticky_off'][0]} points.", s)
    assert n1 == 1 and n2 == 1, (n1, n2)
    s, n3 = re.subn(r"\*\*Draft, data as of [^(*]+ EST \(Group A seed 1 only;", f"**Draft, data as of {stamp} (Group A seed 1 only;", s)
    tbl = open(os.path.join(res_dir, "prior_comparison_compact.md")).read().strip()
    i, j = s.index("### Values side by side"), s.index("### What the values show so far")
    sec = s[i:j]
    a = sec.index("| source, horizon")
    head, n4 = re.subn(r"\(refreshed [^)]*\)", f"(refreshed {stamp})", sec[:a])
    s = s[:i] + head + tbl + "\n\n" + s[j:]
    open(report, "w").write(s)
    print(f"report refreshed: sticky_on {cnt['sticky_on'][1]}/{cnt['sticky_on'][0]}, "
          f"sticky_off {cnt['sticky_off'][1]}/{cnt['sticky_off'][0]}; stamps {n3}+{n4}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
