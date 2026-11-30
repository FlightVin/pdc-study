"""HNS and game-level IQM for the digitized "Stop Regressing" Figure C.1 values (iteration 199), beside ours.
Standard library only. Inputs: digitized_fig_c1.json, ../../hns/atari_human_random_reference.json,
../out-original4/comparison_per_game.csv. Output: hns_stop_regressing.csv. Run: python3 -I hns_stop_regressing.py"""
import csv, json, os, statistics
H = os.path.dirname(os.path.abspath(__file__))
ref = json.load(open(os.path.join(H, "../../hns/atari_human_random_reference.json")))["games"]
dig = json.load(open(os.path.join(H, "digitized_fig_c1.json")))["games"]
G = ["Breakout", "Qbert", "Seaquest", "Asterix"]
hns = lambda g, x: (x - ref[g]["random"]) / (ref[g]["human"] - ref[g]["random"])
def gl_iqm(v):            # 4 per-game means: drop lowest and highest, average the middle two
    s = sorted(v); return statistics.fmean(s[1:3])
rows = []
for m in ("C51", "HL-Gauss", "MSE (DQN(Adam))", "Two Hot"):
    vals = {g: dig[g]["methods"][m]["value_iter199"] for g in G}
    for g in G:
        rows.append(dict(source="Farebrother 2024 Fig. C.1 (digitized, iteration 199, 5-seed mean)", method=m, game=g,
                         raw=vals[g], hns=hns(g, vals[g])))
    rows.append(dict(source="Farebrother 2024 Fig. C.1 (digitized, iteration 199, 5-seed mean)", method=m, game="IQM(game-level, 4 games)",
                     raw=None, hns=gl_iqm([hns(g, vals[g]) for g in G])))
pg = list(csv.DictReader(open(os.path.join(H, "../out-original4/comparison_per_game.csv"))))
for lab, metric, name in (("ours c51 plain mean", "training", "ours C51 plain (training return, last 1M frames)"),
                          ("ours hlgauss plain mean", "training", "ours HL-Gauss plain (training return, last 1M frames)"),
                          ("ours pdc plain mean", "training", "ours PDC plain (training return, last 1M frames)"),
                          ("ours c51 plain mean", "eval sticky 0.25", "ours C51 plain (eval sticky 0.25)"),
                          ("ours hlgauss plain mean", "eval sticky 0.25", "ours HL-Gauss plain (eval sticky 0.25)"),
                          ("Dopamine JAX C51 (Nature CNN)", "training", "Dopamine released C51 baseline (not the paper)")):
    d = {r["game"]: r for r in pg if r["label"] == lab and r["metric"].startswith(metric)}
    for g in G:
        rows.append(dict(source=name, method=name, game=g, raw=float(d[g]["raw_mean"]), hns=float(d[g]["hns_mean"])))
    rows.append(dict(source=name, method=name, game="IQM(game-level, 4 games)", raw=None, hns=gl_iqm([float(d[g]["hns_mean"]) for g in G])))
with open(os.path.join(H, "hns_stop_regressing.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['source'][:55]:55s} {r['method'][:10]:10s} {r['game'][:26]:26s} {'' if r['raw'] is None else round(r['raw'],1):>10} {r['hns']:.3f}")
