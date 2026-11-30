"""Human-normalized scores (HNS) and interquartile mean (IQM) from the final 50M evaluations (owner instruction
2026-11-30, recorded 12:56). Analysis only: reads finished evaluation files; standard library only; never imports
project code.

HNS = (mean raw return of the run's 100 final-50M episodes - random) / (human - random), unclipped.
IQM per condition (method x arch x behavior) and sticky mode: sort the individual run HNS values of one balanced
game x seed set, drop the lowest 25% and the highest 25% (n/4 each; n must be divisible by 4), and average the rest.
A condition is aggregated only when every (game, seed) cell of the requested game set has a finished 50M evaluation
with exactly 100 episodes; otherwise it is reported as incomplete with its count.

Usage (on a compute node):
  python -I hns_iqm.py --manifest run_manifest.json --ref atari_human_random_reference.json \
      --runs /data/user_data/vineethb/pdc-study/arx/runs --out DIR [--phase 1]
"""
import argparse, csv, json, os, statistics

STICKY = ("0.25", "0.00")
ORIGINAL4 = ("Breakout", "Qbert", "Seaquest", "Asterix")
N_FINAL = 100


def final_mean(run_dir, sticky):
    """Mean raw return of the final 50M evaluation, or None when it is not finished or not 100 episodes."""
    f = os.path.join(run_dir, "eval", f"eval-0050000000-sticky{sticky}.jsonl")
    if not os.path.exists(f + ".DONE"):
        return None, 0
    rows = [json.loads(l) for l in open(f) if l.strip()]
    if len(rows) != N_FINAL or any(r.get("kind") != "final50m" for r in rows):
        return None, len(rows)
    return statistics.fmean(r["return_raw"] for r in rows), len(rows)


def iqm(values):
    n = len(values)
    assert n > 0 and n % 4 == 0, n
    v = sorted(values)
    k = n // 4
    return statistics.fmean(v[k:n - k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", type=int, default=None, help="restrict to one phase of the manifest")
    a = ap.parse_args()
    ref = json.load(open(a.ref))["games"]
    runs = json.load(open(a.manifest))["runs"]
    if a.phase is not None:
        runs = [r for r in runs if r["phase"] == a.phase]
    os.makedirs(a.out, exist_ok=True)

    per_run = []
    for r in runs:
        g = ref[r["game"]]
        for st in STICKY:
            m, n = final_mean(os.path.join(a.runs, r["run_id"]), st)
            hns = None if m is None else (m - g["random"]) / (g["human"] - g["random"])
            per_run.append(dict(run_id=r["run_id"], game=r["game"], method=r["method"], arch=r["arch"],
                                behavior=r["behavior"], seed=r["seed"], sticky=st, n_episodes=n,
                                mean_raw=m, random=g["random"], human=g["human"], hns=hns))
    with open(os.path.join(a.out, "hns_per_run.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_run[0]))
        w.writeheader()
        w.writerows(per_run)

    # Seed means per game (reporting only; never used for the IQM).
    seed_rows = []
    keys = sorted({(x["method"], x["arch"], x["behavior"], x["game"], x["sticky"]) for x in per_run})
    for (m_, ar, be, ga, st) in keys:
        xs = [x for x in per_run if (x["method"], x["arch"], x["behavior"], x["game"], x["sticky"]) == (m_, ar, be, ga, st)]
        done = [x for x in xs if x["hns"] is not None]
        seed_rows.append(dict(method=m_, arch=ar, behavior=be, game=ga, sticky=st, n_seeds_done=len(done),
                              n_seeds_planned=len(xs),
                              hns_seed_mean=statistics.fmean(x["hns"] for x in done) if len(done) == len(xs) else None,
                              raw_seed_mean=statistics.fmean(x["mean_raw"] for x in done) if len(done) == len(xs) else None))
    with open(os.path.join(a.out, "hns_seed_mean.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0]))
        w.writeheader()
        w.writerows(seed_rows)

    # IQM over individual runs of a balanced game x seed set.
    game_sets = {"original4": ORIGINAL4, "all8": tuple(ref)}
    agg = []
    conds = sorted({(x["method"], x["arch"], x["behavior"]) for x in per_run})
    for set_name, games in game_sets.items():
        for (m_, ar, be) in conds:
            for st in STICKY:
                xs = [x for x in per_run if (x["method"], x["arch"], x["behavior"], x["sticky"]) == (m_, ar, be, st)
                      and x["game"] in games]
                planned = len({(x["game"], x["seed"]) for x in xs})
                need = len(games) * 2
                vals = [x["hns"] for x in xs if x["hns"] is not None]
                complete = planned == need and len(vals) == need
                agg.append(dict(game_set=set_name, n_games=len(games), n_seeds=2, method=m_, arch=ar, behavior=be,
                                sticky=st, runs_done=len(vals), runs_needed=need, complete=complete,
                                iqm_hns=iqm(vals) if complete else None,
                                mean_hns=statistics.fmean(vals) if complete else None,
                                median_hns=statistics.median(vals) if complete else None,
                                trimmed_each_side=need // 4))
    with open(os.path.join(a.out, "hns_iqm.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0]))
        w.writeheader()
        w.writerows(agg)
    print("per-run rows", len(per_run), "finished", sum(x["hns"] is not None for x in per_run),
          "complete aggregates", sum(x["complete"] for x in agg))


if __name__ == "__main__":
    main()
