"""Analysis of harvested online runs -> figures + numbers.json (every reported number comes from this file).

Usage: .venv-analysis/bin/python analysis/analyze.py <results_root> <out_dir> [--partial-ok]
results_root: the workspace results/ folder (results/<expid>/<process-tag>/curves.json, harvested by `ae harvest`).
Scores: training return over the last 10 % of agent steps ("score_last10"), and the evaluation read (eps = 0.001).
Human-normalised score (HNS) = (score - random) / (human - random), with random and human scores from Badia et al.
(2020), Agent57, Table H.1 (the same values as Mnih et al. 2015 for these games).
Aggregates (IQM, optimality gap) use rliable with 95 % stratified bootstrap intervals over seeds x games, and are
computed only over the games present; a one-game aggregate is labelled as such.
"""
import glob
import json
import os
import sys

import numpy as np

RANDOM = {"Breakout": 1.7, "Qbert": 163.9, "Seaquest": 68.4, "Asterix": 210.0, "Pong": -20.7}
HUMAN = {"Breakout": 30.5, "Qbert": 13455.0, "Seaquest": 42054.7, "Asterix": 7127.7, "Pong": 14.6}
STANDALONE = ["mse", "twohot", "hlgauss", "c51", "qr"]
PDC = [f"pdc-{b}-{l}-{a}" for b in ("mse", "hlg") for l in ("c51", "qr") for a in ("base", "rand")]
ARMS = STANDALONE + PDC
COL = {"mse": "#2a78d6", "twohot": "#eb6834", "hlgauss": "#1baf7a", "c51": "#eda100", "qr": "#e87ba4",
       "lev-c51": "#008300", "lev-qr": "#6250d6"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(root):
    runs = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "curves.json"))):
        r = json.load(open(f))
        m = r["meta"]
        for c in r["curves"]:
            row = dict(file=os.path.relpath(f, root), expid=f.split(os.sep)[-3], algo=m.get("algo", "dqn"),
                       game=m["game"], arm=c["arm"], seed=c["seed"], stack=m.get("stack", 4), sticky=m["sticky"],
                       status=r["status"], t=r["t"], T=m["agent_steps"], job=m.get("job", ""), sha=m.get("git", ""),
                       score_last10=c.get("score_last10"), n_last10=c.get("n_last10"), bin_mean=c.get("bin_mean"),
                       bin=None, n_episodes=c["n_episodes"])
            for mode, ev in (r.get("eval") or {}).items():
                for e in ev:
                    if e["arm"] == c["arm"] and e["seed"] == c["seed"]:
                        row[f"eval_{mode}"] = e["eval_mean"]
                        if e.get("f4"):
                            row[f"f4_{mode}"] = e["f4"]
            runs.append(row)
    return runs


def hns(game, x):
    return None if x is None else (x - RANDOM[game]) / (HUMAN[game] - RANDOM[game])


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [r for r in load(root) if r["game"] != "Pong"]
    std = [r for r in runs if r["stack"] == 4 and r["sticky"] == 0.25]
    nums = dict(runs=[{k: v for k, v in r.items() if k != "bin_mean"} for r in runs])
    for algo in ("dqn", "flow"):
        A = [r for r in std if r["algo"] == algo]
        games = sorted({r["game"] for r in A})
        if not A:
            continue
        # per game, per arm: mean score over seeds with a bootstrap interval over seeds
        tab = {}
        for g in games:
            for a in ARMS:
                xs = [r["score_last10"] for r in A if r["game"] == g and r["arm"] == a and r["score_last10"] is not None]
                ev = [r.get("eval_greedy" if algo == "dqn" else "eval_sde") for r in A if r["game"] == g and r["arm"] == a]
                ev = [x for x in ev if x is not None]
                tab[f"{g}/{a}"] = dict(n=len(xs), mean=float(np.mean(xs)) if xs else None, ci=boot_ci(xs),
                                       hns=hns(g, float(np.mean(xs))) if xs else None,
                                       eval_mean=float(np.mean(ev)) if ev else None, n_eval=len(ev),
                                       complete=sum(r["status"] == "complete" for r in A if r["game"] == g and r["arm"] == a))
        nums[f"{algo}_per_game"] = tab
        # learning curves per game (Fig 8): two panels per game
        fig, axes = plt.subplots(len(games), 3, figsize=(11, 2.6 * len(games)), squeeze=False)
        for gi, g in enumerate(games):
            for pi, (title, arms) in enumerate([("Paper arms + QR", STANDALONE),
                                                 ("PDC, base = MSE", [p for p in PDC if "-mse-" in p] + ["mse"]),
                                                 ("PDC, base = HL-Gauss", [p for p in PDC if "-hlg-" in p] + ["hlgauss"])]):
                ax = axes[gi, pi]; style(ax)
                for a in arms:
                    R = [r for r in A if r["game"] == g and r["arm"] == a and r["bin_mean"]]
                    if not R:
                        continue
                    L = min(len(r["bin_mean"]) for r in R)
                    M = np.array([[np.nan if v is None else v for v in r["bin_mean"][:L]] for r in R], float)
                    x = (np.arange(L) + 1) * 50000 * 4 / 1e6
                    if a in STANDALONE:
                        c, ls = COL[a], "-"
                    else:
                        c, ls = COL["lev-c51" if "-c51-" in a else "lev-qr"], ("-" if a.endswith("base") else "--")
                    lw = 1.2 if (a in STANDALONE and pi > 0) else 2.0
                    ax.plot(x, np.nanmean(M, 0), color=c, ls=ls, lw=lw, label=f"{a} (n={len(R)})")
                ax.set_title(f"{g}: {title}", fontsize=9, color=INK)
                ax.set_xlabel("frames (M)", fontsize=8, color=INK2)
                if pi == 0:
                    ax.set_ylabel("training return", fontsize=8, color=INK2)
                ax.legend(fontsize=6.5, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig8_curves_{algo}.png"), dpi=130)
        plt.close(fig)
        # aggregate over games present (Fig 1): IQM and optimality gap of HNS, rliable stratified bootstrap
        try:
            from rliable import library as rly, metrics
            seeds = sorted({r["seed"] for r in A})
            sc = {}
            for a in ARMS:
                M = np.full((len(seeds), len(games)), np.nan)
                for r in A:
                    if r["arm"] == a and r["score_last10"] is not None:
                        M[seeds.index(r["seed"]), games.index(r["game"])] = hns(r["game"], r["score_last10"])
                if not np.isnan(M).any():
                    sc[a] = M
            if sc:
                agg = lambda x: np.array([metrics.aggregate_iqm(x), metrics.aggregate_optimality_gap(x)])
                pt, ci = rly.get_interval_estimates(sc, agg, reps=2000)
                nums[f"{algo}_aggregate"] = dict(games=games, seeds=seeds, label=("one game only" if len(games) == 1
                                                 else f"{len(games)} games"),
                                                 **{a: dict(iqm=float(pt[a][0]), iqm_ci=ci[a][:, 0].tolist(),
                                                            og=float(pt[a][1]), og_ci=ci[a][:, 1].tolist()) for a in sc})
                fig, axes = plt.subplots(1, 2, figsize=(9, 0.32 * len(sc) + 1.2))
                order = sorted(sc, key=lambda a: pt[a][0])
                for k, (ax, nm) in enumerate(zip(axes, ("IQM of HNS", "Optimality gap"))):
                    style(ax)
                    for i, a in enumerate(order):
                        c = COL.get(a, COL["lev-c51" if "-c51-" in a else "lev-qr"])
                        ax.plot(ci[a][:, k], [i, i], color=c, lw=5, solid_capstyle="round", alpha=0.85)
                        ax.plot([pt[a][k]], [i], "o", color="white", ms=4, mec=INK, mew=0.8)
                    ax.set_yticks(range(len(order))); ax.set_yticklabels(order if k == 0 else [], fontsize=8)
                    ax.set_title(f"{nm} ({nums[f'{algo}_aggregate']['label']}, {len(seeds)} seeds)", fontsize=9)
                fig.tight_layout()
                fig.savefig(os.path.join(out, f"fig1_aggregate_{algo}.png"), dpi=130)
                plt.close(fig)
        except ImportError:
            pass
        # PDC factor effects (Fig 3): paired differences in HNS, same game and seed
        fac = {}
        for name, pairs in {
            "base loss (hlg - mse)": [(f"pdc-mse-{l}-{a}", f"pdc-hlg-{l}-{a}") for l in ("c51", "qr") for a in ("base", "rand")],
            "level loss (qr - c51)": [(f"pdc-{b}-c51-{a}", f"pdc-{b}-qr-{a}") for b in ("mse", "hlg") for a in ("base", "rand")],
            "acting head (rand - base)": [(f"pdc-{b}-{l}-base", f"pdc-{b}-{l}-rand") for b in ("mse", "hlg") for l in ("c51", "qr")],
            "levels on MSE base (pdc-mse-*-base - mse)": [("mse", "pdc-mse-c51-base"), ("mse", "pdc-mse-qr-base")],
            "levels on HL base (pdc-hlg-*-base - hlgauss)": [("hlgauss", "pdc-hlg-c51-base"), ("hlgauss", "pdc-hlg-qr-base")],
        }.items():
            d = []
            for lo, hi in pairs:
                for g in games:
                    for s in sorted({r["seed"] for r in A}):
                        x0 = [r["score_last10"] for r in A if (r["arm"], r["game"], r["seed"]) == (lo, g, s)]
                        x1 = [r["score_last10"] for r in A if (r["arm"], r["game"], r["seed"]) == (hi, g, s)]
                        if x0 and x1 and x0[0] is not None and x1[0] is not None:
                            d.append(hns(g, x1[0]) - hns(g, x0[0]))
            fac[name] = dict(n_pairs=len(d), mean=float(np.mean(d)) if d else None, ci=boot_ci(d))
        nums[f"{algo}_factors"] = fac
        fig, ax = plt.subplots(figsize=(7, 2.6)); style(ax)
        names = list(fac)
        for i, nm in enumerate(names):
            f = fac[nm]
            if f["mean"] is None:
                continue
            ax.plot(f["ci"], [i, i], color=INK2, lw=4, solid_capstyle="round")
            ax.plot([f["mean"]], [i], "o", color="white", ms=5, mec=INK, mew=0.9)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(names))); ax.set_yticklabels([f"{n} (n={fac[n]['n_pairs']})" for n in names], fontsize=8)
        ax.set_xlabel("paired difference in human-normalised score", fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"fig3_factors_{algo}.png"), dpi=130); plt.close(fig)
    with open(os.path.join(out, "numbers.json"), "w") as f:
        json.dump(nums, f, indent=1, default=float)
    print(f"runs={len(runs)} written to {out}")


if __name__ == "__main__":
    main()
