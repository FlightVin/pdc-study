"""Behavior-policy comparisons of analysis_plan.md §2 items 5-7 for study "arx": upper-tail minus mean behavior, per
method (C51, PDC), game, architecture, seed and sticky mode, and the difference of the two behavior effects. Also
reports the behavior counters (share of greedy training actions changed by the upper-tail bonus) and a coverage proxy
at matched late windows (analysis_plan.md §3: plain arm uses only distinct_cells_in_window). Analysis only; standard
library only; never imports project code; read-only on run data.

Inputs: data.json written by analyze_arx.py (its `summary` rows give 50M means, curve areas and last-5M means for every
finished run) and the run directories (TRAIN_DONE counters, metrics/coverage.jsonl).

Usage (compute node): python -I behavior_effects.py --data DATA.json --runs RUNS --out DIR
Writes DIR/behavior_effects.csv, DIR/behavior_effects.md, DIR/behavior_counters.csv.
"""
import argparse, csv, json, os, statistics

GAMES = ("Breakout", "Qbert", "Seaquest", "Asterix")
LABEL = {"c51": "C51", "pdc": "PDC"}
STICKY = ("0.25", "0.00")
COV_LO, COV_HI = 40_000_000, 50_000_000          # matched late windows for the coverage proxy


def sign(v):
    return "+" if v > 0 else "-" if v < 0 else "0"


def consistent(vals):
    """vals: the four final differences (2 seeds x 2 sticky modes). Consistent when all share one nonzero sign."""
    s = {sign(v) for v in vals}
    return f"yes, {s.pop()}" if len(s) == 1 and "0" not in s else "no"


def coverage(run_dir):
    f = os.path.join(run_dir, "metrics", "coverage.jsonl")
    if not os.path.exists(f):
        return None, 0
    vals = []
    with open(f) as fh:
        for line in fh:
            if not line.endswith("\n"):
                continue
            x = json.loads(line)
            if COV_LO < x.get("env_steps", -1) <= COV_HI and x.get("distinct_cells_in_window") is not None:
                vals.append(x["distinct_cells_in_window"])
    return (statistics.fmean(vals) if vals else None), len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.data))["summary"]
    idx = {(s["game"], s["arch"], s["behavior"], s["method"], s["seed"], s["sticky"]): s for s in S}

    rows = []
    for arch in ("plain", "layernorm"):
        for game in GAMES:
            for m in ("c51", "pdc"):
                r = {"game": game, "arch": arch, "method": LABEL[m], "complete": True}
                for seed in (1, 2):
                    for st in STICKY:
                        u, b = idx.get((game, arch, "upper_tail", m, seed, st)), idx.get((game, arch, "mean", m, seed, st))
                        if u is None or b is None:
                            r["complete"] = False
                            continue
                        k = f"s{seed}_{st}"
                        r["ut_final_" + k], r["mean_final_" + k] = u["final50m_mean"], b["final50m_mean"]
                        r["d_final_" + k] = u["final50m_mean"] - b["final50m_mean"]
                        r["d_area_" + k] = u["area_0_50m"] - b["area_0_50m"]
                        r["d_late_" + k] = u["late_mean"] - b["late_mean"]
                if r["complete"]:
                    r["final_consistent"] = consistent([r[f"d_final_s{s}_{t}"] for s in (1, 2) for t in STICKY])
                    r["area_consistent"] = consistent([r[f"d_area_s{s}_{t}"] for s in (1, 2) for t in STICKY])
                    r["late_consistent"] = consistent([r[f"d_late_s{s}_{t}"] for s in (1, 2) for t in STICKY])
                rows.append(r)
            # item 7: (UT C51 - mean C51) - (UT PDC - mean PDC); raw-score units of this game
            c, p = rows[-2], rows[-1]
            r7 = {"game": game, "arch": arch, "method": "C51 effect − PDC effect", "complete": c["complete"] and p["complete"]}
            if r7["complete"]:
                for s in (1, 2):
                    for t in STICKY:
                        k = f"s{s}_{t}"
                        r7["d_final_" + k] = c["d_final_" + k] - p["d_final_" + k]
                        r7["d_area_" + k] = c["d_area_" + k] - p["d_area_" + k]
                r7["final_consistent"] = consistent([r7[f"d_final_s{s}_{t}"] for s in (1, 2) for t in STICKY])
                r7["area_consistent"] = consistent([r7[f"d_area_s{s}_{t}"] for s in (1, 2) for t in STICKY])
            rows.append(r7)

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("game", "arch", "method", "complete"), k))
    with open(os.path.join(a.out, "behavior_effects.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    def f1(v):
        return "—" if v is None else f"{v:+,.1f}"
    md = ["| arch | game | comparison | 50M diff, sticky 0.25 (s1 / s2) | sticky 0 (s1 / s2) | area 0–50M diff, sticky 0.25 (s1 / s2) | last-5M diff, sticky 0.25 (s1 / s2) | 50M consistent | area consistent |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r["complete"]:
            md.append(f"| {r['arch']} | {r['game']} | {r['method']} | incomplete | | | | | |")
            continue
        g = lambda p, s, t: f1(r.get(f"{p}_s{s}_{t}"))
        comp = r["method"] if "effect" in r["method"] else f"UT {r['method']} − mean {r['method']}"
        md.append(f"| {r['arch']} | {r['game']} | {comp} | {g('d_final',1,'0.25')} / {g('d_final',2,'0.25')} | "
                  f"{g('d_final',1,'0.00')} / {g('d_final',2,'0.00')} | {g('d_area',1,'0.25')} / {g('d_area',2,'0.25')} | "
                  f"{g('d_late',1,'0.25')} / {g('d_late',2,'0.25')} | {r['final_consistent']} | {r['area_consistent']} |")
    open(os.path.join(a.out, "behavior_effects.md"), "w").write("\n".join(md) + "\n")

    cnt = []
    for s in S:
        if s["sticky"] != "0.25" or s["method"] not in LABEL:
            continue
        d = os.path.join(a.runs, s["run_id"])
        td = json.load(open(os.path.join(d, "TRAIN_DONE")))["counters"]
        ch = td.get("greedy_changed_by_bonus")
        cov, ncov = coverage(d)
        cnt.append(dict(run_id=s["run_id"], game=s["game"], method=LABEL[s["method"]], arch=s["arch"], behavior=s["behavior"],
                        seed=s["seed"], greedy_actions=td["greedy_actions"], random_actions=td["random_actions"],
                        greedy_changed_by_bonus=ch, changed_share=(ch / td["greedy_actions"]) if ch is not None else None,
                        cov_cells_per_window_40_50m=cov, cov_windows=ncov))
    with open(os.path.join(a.out, "behavior_counters.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(cnt[0]))
        w.writeheader()
        w.writerows(cnt)
    print("rows", len(rows), "complete", sum(r["complete"] for r in rows), "counter rows", len(cnt))


if __name__ == "__main__":
    main()
