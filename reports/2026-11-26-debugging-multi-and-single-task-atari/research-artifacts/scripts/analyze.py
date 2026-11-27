"""Study 3 analysis: coverage, scores, critic gaps and learning curves from the pulled evaluation records.

Usage (from research-artifacts/):
    bash scripts/pull_results.sh
    /Users/vineethbhat/Desktop/Research/pdc-study/.venv-analysis/bin/python -I scripts/analyze.py data/live results ../figures

Inputs: runs.csv (the 48 planned runs) and <data>/<run>/<sha-recipe>/<run>/s<seed>-lr*/eval_episodes.jsonl.
If a run has several result trees (attempts), episodes are taken from all of them; a (point, condition) counts only
when it has exactly the 10 episodes 0..9 (amendment A2). Duplicates are an error.

Outputs (results/):
- eval_coverage.csv   run, group, critic, game, seed, eval_index, eval_step, condition, episodes (0..10)
- coverage.md         per family and per run: points complete per condition, against the A4 targets
- scores.csv          one row per complete (run, point, condition): mean raw score over 10 episodes, its HNS
- gaps.csv            per game, seed, step, condition: A c51-hl, B c51-hl, A gap - B gap (steps <= 250k only),
                      A PDC - A hl, B PDC - B hl; in raw score and in HNS
- gaps.md             the same at the emphasis points (100k, 250k; Group B extended at 500k, 1.25M, 10M)
Figures (<fig>/): curves_<condition>.svg (Group A and Group B to 250k), curves_b_extended_<condition>.svg.

HNS = (score - random) / (human - random) with the audited table (src/pdc_mta/atari_refs.py; Asterix human 8503.3).
Aggregates: the mean of the per-game HNS gaps over the 4 games, for each seed separately, and over the (game, seed)
pairs present. No IQM is used: with 4 games an IQM keeps 2 values.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

REF = {"breakout": (1.7, 30.5), "qbert": (163.9, 13455.0), "seaquest": (68.4, 42054.7), "asterix": (210.0, 8503.3)}
GAME_ORDER = ["breakout", "qbert", "seaquest", "asterix"]
GAME_NAME = {"breakout": "Breakout", "qbert": "Qbert", "seaquest": "Seaquest", "asterix": "Asterix"}
POINTS = (list(range(25_000, 500_001, 25_000)) + list(range(550_000, 1_250_001, 50_000))
          + list(range(1_500_000, 10_000_001, 250_000)))
N_POINTS = {"A": 10, "B": 70}
CONDS = ("sticky_on", "sticky_off")
CRITICS = ("hl", "c51", "pdc_hl_c51")
LABEL = {"hl": "HL-Gauss", "c51": "C51", "pdc_hl_c51": "PDC (HL-Gauss + 8 C51 levels)"}
COLOR = {("A", "hl"): "#eda100", ("A", "c51"): "#2a78d6", ("A", "pdc_hl_c51"): "#eb6834",
         ("B", "hl"): "#8a6d00", ("B", "c51"): "#123f73", ("B", "pdc_hl_c51"): "#8f3412"}
INK, MUTED, GRID = "#1f1f1e", "#6b6b68", "#e4e4e1"


def hns(game, s):
    r, h = REF[game]
    return (s - r) / (h - r)


def load(data_dir, runs):
    """episodes[(run, eval_index, condition)] -> {episode: score}"""
    eps = defaultdict(dict)
    for r in runs:
        for f in glob.glob(os.path.join(data_dir, r["run"], "*", r["run"], "s*-lr*", "eval_episodes.jsonl")):
            for line in open(f):
                if not line.strip():
                    continue
                e = json.loads(line)
                k = (r["run"], e["eval_index"], e["condition"])
                if e["episode"] in eps[k]:
                    sys.exit(f"duplicate episode {k} {e['episode']} in {f}")
                assert POINTS[e["eval_index"]] == e["eval_step"], (f, e["eval_index"], e["eval_step"])
                eps[k][e["episode"]] = e["score"]
    return eps


def main(data_dir, res_dir, fig_dir):
    runs = list(csv.DictReader(open("runs.csv")))
    assert len(runs) == 48
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    eps = load(data_dir, runs)

    # coverage
    cov_rows, score = [], {}
    for r in runs:
        g = r["group"]
        for ei in range(N_POINTS[g]):
            for c in CONDS:
                d = eps.get((r["run"], ei, c), {})
                n = len(d)
                complete = sorted(d) == list(range(10))
                cov_rows.append([r["run"], g, r["critic"], r["game"], r["seed"], ei, POINTS[ei], c, n])
                if complete:
                    m = sum(d.values()) / 10
                    score[(g, r["critic"], r["game"], int(r["seed"]), POINTS[ei], c)] = m
                elif n:
                    print(f"partial evaluation: {r['run']} point {ei} {c}: {n} episodes", file=sys.stderr)
    with open(os.path.join(res_dir, "eval_coverage.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "group", "critic", "game", "seed", "eval_index", "eval_step", "condition", "episodes"])
        w.writerows(cov_rows)

    with open(os.path.join(res_dir, "scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "critic", "game", "seed", "step", "condition", "mean_score", "hns"])
        for k in sorted(score, key=lambda k: (k[0], CRITICS.index(k[1]), GAME_ORDER.index(k[2]), k[3], k[4], k[5])):
            w.writerow(list(k) + [f"{score[k]:.2f}", f"{hns(k[2], score[k]):.4f}"])

    # coverage.md
    fam = defaultdict(lambda: [0, 0, 0, 0])  # runs, runs with any eval, on, off
    lines = ["# Evaluation coverage", "", f"Source: `{data_dir}` ({open(os.path.join(data_dir, 'PULLED')).read().strip() if os.path.exists(os.path.join(data_dir, 'PULLED')) else 'unknown time'}).",
             "A point counts per condition only with all 10 episodes. Targets (A4): Group A 10 points, Group B 70 points.", "",
             "| family | runs | runs with ≥1 point | sticky_on done / required | sticky_off done / required |", "|---|---:|---:|---:|---:|"]
    per_run = []
    for r in runs:
        g, crit = r["group"], r["critic"]
        key = (g, "PDC" if crit == "pdc_hl_c51" else "main")
        on = sum(1 for ei in range(N_POINTS[g]) if (g, crit, r["game"], int(r["seed"]), POINTS[ei], "sticky_on") in score)
        off = sum(1 for ei in range(N_POINTS[g]) if (g, crit, r["game"], int(r["seed"]), POINTS[ei], "sticky_off") in score)
        fam[key][0] += 1
        fam[key][1] += int(on + off > 0)
        fam[key][2] += on
        fam[key][3] += off
        per_run.append(f"| {r['run']} | {N_POINTS[g]} | {on} | {off} |")
    for key in [("A", "main"), ("A", "PDC"), ("B", "main"), ("B", "PDC")]:
        n, a, on, off = fam[key]
        req = n * N_POINTS[key[0]]
        lines.append(f"| {key[0]} {key[1]} | {n} | {a} | {on} / {req} | {off} / {req} |")
    tot_req = sum(fam[k][0] * N_POINTS[k[0]] for k in fam) * 2
    tot = sum(fam[k][2] + fam[k][3] for k in fam)
    lines += ["", f"Total: {tot} / {tot_req} evaluations (point × condition).", "",
              "| run | points required | sticky_on done | sticky_off done |", "|---|---:|---:|---:|"] + per_run
    open(os.path.join(res_dir, "coverage.md"), "w").write("\n".join(lines) + "\n")

    # gaps
    def sc(g, crit, game, seed, step, c):
        return score.get((g, crit, game, seed, step, c))

    gap_rows = []
    for game in GAME_ORDER:
        for seed in (1, 2):
            for step in POINTS:
                for c in CONDS:
                    row = {"game": game, "seed": seed, "step": step, "condition": c}
                    vals = {}
                    for g in ("A", "B"):
                        hl, c51, pdc = (sc(g, x, game, seed, step, c) for x in CRITICS)
                        if hl is not None and c51 is not None:
                            vals[f"{g}_c51_minus_hl"] = (c51 - hl, hns(game, c51) - hns(game, hl))
                        if hl is not None and pdc is not None:
                            vals[f"{g}_pdc_minus_hl"] = (pdc - hl, hns(game, pdc) - hns(game, hl))
                    if step <= 250_000 and "A_c51_minus_hl" in vals and "B_c51_minus_hl" in vals:
                        a, b = vals["A_c51_minus_hl"], vals["B_c51_minus_hl"]
                        vals["A_gap_minus_B_gap"] = (a[0] - b[0], a[1] - b[1])
                    if vals:
                        for k, (raw, h) in vals.items():
                            row[k + "_raw"] = f"{raw:.2f}"
                            row[k + "_hns"] = f"{h:.4f}"
                        gap_rows.append(row)
    cols = ["game", "seed", "step", "condition"] + [f"{k}_{u}" for k in ("A_c51_minus_hl", "B_c51_minus_hl",
            "A_gap_minus_B_gap", "A_pdc_minus_hl", "B_pdc_minus_hl") for u in ("raw", "hns")]
    with open(os.path.join(res_dir, "gaps.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(gap_rows)

    # gaps.md at emphasis points
    md = ["# Matched-step gaps", "",
          "Gap = mean score of 10 evaluation episodes, critic X minus HL-Gauss, same game, seed, step and condition.",
          "HNS gap = difference of human-normalized scores. A-vs-B only at steps ≤ 250k (A4). '—' = not available yet.", ""]
    for step, keys in [(100_000, ("A_c51_minus_hl", "B_c51_minus_hl", "A_gap_minus_B_gap", "A_pdc_minus_hl", "B_pdc_minus_hl")),
                       (250_000, ("A_c51_minus_hl", "B_c51_minus_hl", "A_gap_minus_B_gap", "A_pdc_minus_hl", "B_pdc_minus_hl")),
                       (500_000, ("B_c51_minus_hl", "B_pdc_minus_hl")), (1_250_000, ("B_c51_minus_hl", "B_pdc_minus_hl")),
                       (10_000_000, ("B_c51_minus_hl", "B_pdc_minus_hl"))]:
        for c in CONDS:
            ext = " (Group B extended training)" if step > 250_000 else ""
            md += [f"## {step:,} steps, {c}{ext}", "", "| game | seed | " + " | ".join(keys) + " |",
                   "|---|---:|" + "---:|" * len(keys)]
            agg = defaultdict(list)
            for game in GAME_ORDER:
                for seed in (1, 2):
                    row = next((r for r in gap_rows if r["game"] == game and r["seed"] == seed and r["step"] == step
                                and r["condition"] == c), {})
                    cells = []
                    for k in keys:
                        if k + "_raw" in row:
                            cells.append(f"{float(row[k + '_raw']):+.1f} ({float(row[k + '_hns']):+.3f})")
                            agg[(k, seed)].append(float(row[k + "_hns"]))
                            agg[(k, 0)].append(float(row[k + "_hns"]))
                        else:
                            cells.append("—")
                    md.append(f"| {GAME_NAME[game]} | {seed} | " + " | ".join(cells) + " |")
            for seed, name in ((1, "mean HNS gap, seed 1"), (2, "mean HNS gap, seed 2"), (0, "mean HNS gap, all pairs")):
                cells = []
                for k in keys:
                    v = agg.get((k, seed), [])
                    cells.append(f"{sum(v) / len(v):+.3f} (n={len(v)})" if v else "—")
                md.append(f"| {name} | | " + " | ".join(cells) + " |")
            md.append("")
    open(os.path.join(res_dir, "gaps.md"), "w").write("\n".join(md) + "\n")

    # figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    for c in CONDS:
        for name, groups, xmax in (("curves", ("A", "B"), 250_000), ("curves_b_extended", ("B",), 10_000_000)):
            fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
            for ax, game in zip(axes, GAME_ORDER):
                for g in groups:
                    for crit in CRITICS:
                        for seed, ls in ((1, "-"), (2, "--")):
                            pts = [(s, score[(g, crit, game, seed, s, c)]) for s in POINTS
                                   if s <= xmax and (g, crit, game, seed, s, c) in score]
                            if pts:
                                xs, ys = zip(*pts)
                                ax.plot([x / 1000 for x in xs], ys, ls, marker="o", ms=2.5, lw=1.3,
                                        color=COLOR[(g, crit)], label=f"{g} {LABEL[crit]}, seed {seed}")
                ax.set_title(GAME_NAME[game], color=INK)
                ax.set_xlabel("agent steps (thousands)")
                ax.grid(color=GRID, lw=0.6)
                ax.set_xlim(0, xmax / 1000)
            axes[0].set_ylabel("mean score, 10 episodes")
            h, l = [], []
            for ax in axes:
                for hh, ll in zip(*ax.get_legend_handles_labels()):
                    if ll not in l:
                        h.append(hh)
                        l.append(ll)
            if h:
                fig.legend(h, l, loc="lower center", ncol=min(len(l), 4), frameon=False, fontsize=8,
                           bbox_to_anchor=(0.5, -0.02 - 0.05 * ((len(l) - 1) // 4)))
            fig.suptitle(f"Evaluation score, {c} ({'sticky 0.25, primary' if c == 'sticky_on' else 'sticky 0, sensitivity'});"
                         f" solid = seed 1, dashed = seed 2", color=INK, fontsize=10)
            fig.tight_layout(rect=(0, 0.12 + 0.05 * ((len(l) - 1) // 4) if h else 0, 1, 1))
            fig.savefig(os.path.join(fig_dir, f"{name}_{c}.svg"), bbox_inches="tight")
            fig.savefig(os.path.join(fig_dir, f"{name}_{c}.png"), bbox_inches="tight", dpi=110)
            plt.close(fig)
    print(f"evaluations complete: {tot} / {tot_req}; scores {len(score)}; gap rows {len(gap_rows)}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
