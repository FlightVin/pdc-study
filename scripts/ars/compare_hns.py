"""Comparison of our final HNS/IQM with published single-task results and the earlier pdc-study runs (owner instruction
2026-11-30, checklist 0.19). Analysis only; standard library only; reads extracted comparator files and our CSVs.

Every comparator HNS is recomputed from its raw score with OUR reference table (DQN Zoo atari_data.py @ 359945d).
Aggregates use only the games given by --games (default: the original four), and only when a source has every game.
Two IQM conventions, never mixed in one comparison:
  run-level  : IQM (25% trim each side) over individual (game, run) HNS values; needs per-run values, n % 4 == 0.
  game-level : IQM over the per-game means (4 games -> drop the lowest and highest, average the middle 2). Used for
               sources that publish only per-game means; our runs are also reported this way for that comparison.

Usage (compute node): python -I compare_hns.py --ref REF.json --published P.json --multitask M.json
    --ours-eval hns_per_run.csv --ours-train train_last_iter.csv --out DIR [--games Breakout,Qbert,Seaquest,Asterix]
"""
import argparse, csv, json, os, statistics


def iqm(v):
    n = len(v)
    assert n > 0 and n % 4 == 0, n
    s = sorted(v)
    k = n // 4
    return statistics.fmean(s[k:n - k])


def main():
    ap = argparse.ArgumentParser()
    for k in ("ref", "published", "multitask", "ours_eval", "ours_train", "out"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    ap.add_argument("--games", default="Breakout,Qbert,Seaquest,Asterix")
    a = ap.parse_args()
    games = a.games.split(",")
    ref = json.load(open(a.ref))["games"]
    hns = lambda g, x: (x - ref[g]["random"]) / (ref[g]["human"] - ref[g]["random"])
    os.makedirs(a.out, exist_ok=True)

    # entries: (group, label, tier, metric, game, run, raw)
    E = []
    # ours: final 50M evaluation (100 episodes), per run, both sticky modes
    for r in csv.DictReader(open(a.ours_eval)):
        if r["hns"] in ("", "None") or r["game"] not in games:
            continue
        lab = f"ours {r['method']} {r['arch']} {r['behavior']}"
        E.append(("ours", lab, "ours", f"eval sticky {r['sticky']}, 100 ep, final 50M", r["game"], r["seed"], float(r["mean_raw"])))
    # ours: Dopamine-matched training return, last 1M frames
    for r in csv.DictReader(open(a.ours_train)):
        if r["train_done"] != "True" or r["game"] not in games:
            continue
        lab = f"ours {r['method']} {r['arch']} {r['behavior']}"
        E.append(("ours", lab, "ours", "training return, last 1M frames (eps 0.01, sticky 0.25)", r["game"], r["seed"],
                  float(r["mean_train_return_last_iter"])))
    # published
    P = json.load(open(a.published))["records"]
    for r in P:
        if r["game"] not in games:
            continue
        src, tab = r["source"], r.get("table", "")
        if src == "dopamine_jax_cnn":
            tier, metric = "matched", "training return, last 1M frames (eps 0.01, sticky 0.25), 200M frames"
            for i, v in enumerate(r["per_run_values"]):
                E.append(("published", f"Dopamine JAX {r['method']} (Nature CNN)", tier, metric, r["game"], f"row{i}", float(v)))
            continue
        if src in ("dopamine_jax_impala", "dopamine_legacy"):
            continue                                        # not architecture-matched / not at iteration 199
        if src == "machado2018":
            if r.get("frames") != "200M" or not tab.startswith(("Table 8", "Table 9")):
                continue                                    # Tables 3-4 repeat 3 games; the appendix tables are complete
            tier, metric = "partial", "training return, last 100 episodes (eps 0.01, sticky 0.25, frame skip 5, 18 actions, 18K-frame cap), 200M frames"
            label = f"Machado 2018 {r['method']} ({tab.split(' (')[0]})"
        else:
            tier, metric = "context", f"evaluation, {tab}"
            label = f"{src} {r['method']} [{tab}]"
        E.append(("published", label, tier, metric, r["game"], "mean", float(r["raw_score"])))
    # earlier pdc-study runs
    M = json.load(open(a.multitask))
    MAIN100K = {"s2-100k-hl", "s2-100k-c51-lr3e-4", "s2-100k-c51-lr1e-4", "s2-100k-pdc-hl-c51", "s2-100k-qr",
                "s2-100k-twohot", "s2-100k-c51-precond", "s2-100k-pdc-mse-qr"}
    for r in M["records_study2_multitask"]:
        if r["game"] not in games:
            continue
        c = r["condition"]
        if c in MAIN100K and r["seed"] in (1, 2, 3):
            budget = "100k steps = 0.4M frames per game (10.4M total, 26 games)"
        elif c == "s2-500k-sticky":
            budget = "500k steps = 2M frames per game (52M total, 26 games)"
        elif c == "s2-500k-nosticky":
            budget = "500k steps = 2M frames per game (52M total, 26 games), sticky 0"
        else:
            continue                                        # grid (selection seed 0) and extra seeds excluded
        lab = f"pdc-study multi-task {c} {r['design']} lr {r['lr']}"
        E.append(("pdc-study", lab, "earlier-study", f"eval, 10 ep, final; {budget}", r["game"], str(r["seed"]), float(r["raw_mean_return"])))
    for r in M["records_ars_singletask"]:
        if r["game"] not in games:
            continue
        lab = f"pdc-study single-task 10M (ars) {r['condition']}"
        E.append(("pdc-study", lab, "earlier-study", f"eval sticky {r['eval_sticky']}, 100 ep, final 10M (40M frames)", r["game"], str(r["seed"]), float(r["raw_mean_return"])))

    with open(os.path.join(a.out, "comparison_per_value.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "label", "tier", "metric", "game", "run", "raw", "hns"])
        for e in E:
            w.writerow(list(e) + [hns(e[4], e[6])])

    # per-game means and aggregates
    keys = sorted({(e[0], e[1], e[2], e[3]) for e in E})
    pg_rows, agg_rows = [], []
    for k in keys:
        xs = [e for e in E if e[:4] == k]
        per_game = {}
        for g in games:
            v = [hns(g, e[6]) for e in xs if e[4] == g]
            raw = [e[6] for e in xs if e[4] == g]
            if v:
                per_game[g] = (statistics.fmean(raw), statistics.fmean(v), len(v))
                pg_rows.append(list(k) + [g, len(v), statistics.fmean(raw), statistics.fmean(v)])
        complete = all(g in per_game for g in games)
        runs = [hns(e[4], e[6]) for e in xs]
        n_per_game = {per_game[g][2] for g in per_game}
        balanced = complete and len(n_per_game) == 1
        run_level = iqm(runs) if balanced and len(runs) % 4 == 0 and all(e[5] != "mean" for e in xs) else None
        game_level = iqm([per_game[g][1] for g in games]) if balanced and len(games) % 4 == 0 else None
        agg_rows.append(list(k) + [len(games), complete, balanced, sorted(n_per_game), len(runs), run_level, game_level])
    with open(os.path.join(a.out, "comparison_per_game.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "label", "tier", "metric", "game", "n_values", "raw_mean", "hns_mean"])
        w.writerows(pg_rows)
    with open(os.path.join(a.out, "comparison_iqm.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "label", "tier", "metric", "n_games", "complete", "balanced", "runs_per_game", "n_values",
                    "iqm_run_level", "iqm_game_level"])
        w.writerows(agg_rows)
    print("values", len(E), "conditions", len(keys), "complete", sum(r[5] for r in agg_rows))


if __name__ == "__main__":
    main()
