"""Analysis of harvested online runs -> figures + numbers.json (every reported number comes from this file).

Usage: .venv-analysis/bin/python analysis/analyze.py <results_root> <out_dir> [--partial-ok]
results_root: the workspace results/ folder (results/<expid>/<process-tag>/curves.json, harvested by `ae harvest`).
Scores: training return over the last 10 % of agent steps ("score_last10"), and the evaluation read (eps = 0.001).
Human-normalised score (HNS) = (score - random) / (human - random), with random and human scores from Badia et al.
(2020), Agent57, Table H.1 (the same values as Mnih et al. 2015 for these games).
Aggregates (IQM, optimality gap) use rliable with 95 % stratified bootstrap intervals over seeds x games, and are
computed only over the games present; a one-game aggregate is labelled as such.
Step 2 = algo "dqn"; Step 3 = algo "passenger" (Design B, primary since 2026-11-17 02:35); algo "flow" (Design A
gate runs) is listed in numbers.json["runs"] but never enters a table or figure.
Without --partial-ok, tables and figures use only runs with status "complete"; with it, partial runs enter and
every table row carries its complete count.
Also: F4 value accuracy from eval traces (fig_f4), probes F1-F3 from results/*/probes-*.json (fig_probes), and the
observability manipulation (fig_manip: stack 4 + sticky vs stack 1 + sticky vs stack 4 without sticky).
"""
import glob
import json
import os
import sys

import numpy as np

RANDOM = {"Breakout": 1.7, "Qbert": 163.9, "Seaquest": 68.4, "Asterix": 210.0, "Pong": -20.7}
HUMAN = {"Breakout": 30.5, "Qbert": 13455.0, "Seaquest": 42054.7, "Asterix": 8503.3, "Pong": 14.6}   # Asterix 8503.3 (was 7127.7 = Alien, fixed 2026-11-18)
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
    partial_ok = "--partial-ok" in sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [r for r in load(root) if r["game"] != "Pong"]
    use = [r for r in runs if r["algo"] in ("dqn", "passenger") and (partial_ok or r["status"] == "complete")]
    std = [r for r in use if r["stack"] == 4 and r["sticky"] == 0.25]
    nums = dict(partial_ok=partial_ok, runs=[{k: v for k, v in r.items() if k != "bin_mean"} for r in runs])
    for algo in ("dqn", "passenger"):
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
                reads = {}
                if algo == "passenger":                    # Step 3: the four reads, SDE-N1 primary
                    for mode in ("sde", "ode", "bo8", "greedy"):
                        v = [r.get(f"eval_{mode}") for r in A if r["game"] == g and r["arm"] == a]
                        v = [x for x in v if x is not None]
                        reads[mode] = dict(n=len(v), mean=float(np.mean(v)) if v else None)
                tab[f"{g}/{a}"] = dict(n=len(xs), mean=float(np.mean(xs)) if xs else None, ci=boot_ci(xs),
                                       hns=hns(g, float(np.mean(xs))) if xs else None,
                                       hns_ci=boot_ci([hns(g, x) for x in xs]),     # per game, over seeds
                                       eval_mean=float(np.mean(ev)) if ev else None, n_eval=len(ev), reads=reads,
                                       complete=sum(r["status"] == "complete" for r in A if r["game"] == g and r["arm"] == a))
        nums[f"{algo}_per_game"] = tab
        # learning curves per game (Fig 8): three panels per game, in the report's game order; one y scale per row
        cgames = [g for g in ("Breakout", "Qbert", "Seaquest", "Asterix") if g in games] + \
                 [g for g in games if g not in ("Breakout", "Qbert", "Seaquest", "Asterix")]
        fig, axes = plt.subplots(len(cgames), 3, figsize=(11, 2.6 * len(cgames)), squeeze=False)
        for gi, g in enumerate(cgames):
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
                ax.legend(fontsize=6.5, frameon=False, loc="upper left")
            lo = min(ax.get_ylim()[0] for ax in axes[gi]); hi = max(ax.get_ylim()[1] for ax in axes[gi])
            for ax in axes[gi]:
                ax.set_ylim(lo, hi)          # same y scale in every panel of a row (one game)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig8_curves_{algo}.png"), dpi=130)
        plt.close(fig)
        # aggregate over games present (Fig 1): IQM and optimality gap of HNS, rliable stratified bootstrap
        try:
            from rliable import library as rly, metrics
            seeds = sorted({r["seed"] for r in A})
            # only games where every arm has every seed enter the aggregate (a partial game would drop every arm)
            full = [g for g in games if all(any((r["game"], r["arm"], r["seed"]) == (g, a, s) and
                                                r["score_last10"] is not None for r in A)
                                            for a in ARMS for s in seeds)]
            sc = {}
            for a in ARMS:
                M = np.full((len(seeds), len(full)), np.nan)
                for r in A:
                    if r["arm"] == a and r["score_last10"] is not None and r["game"] in full:
                        M[seeds.index(r["seed"]), full.index(r["game"])] = hns(r["game"], r["score_last10"])
                if full and not np.isnan(M).any():
                    sc[a] = M
            if sc:
                games_all, games = games, full
                agg = lambda x: np.array([metrics.aggregate_iqm(x), metrics.aggregate_optimality_gap(x)])
                # rliable's StratifiedBootstrap draws its indices with the global np.random.choice
                # (rliable/library.py:117) and ignores random_state there, so seed the global state too.
                np.random.seed(0)
                pt, ci = rly.get_interval_estimates(sc, agg, reps=2000, random_state=np.random.RandomState(0))
                nums[f"{algo}_aggregate"] = dict(games=games, seeds=seeds, label=("one game only" if len(games) == 1
                                                 else f"{len(games)} games: " + ", ".join(games)),
                                                 **{a: dict(iqm=float(pt[a][0]), iqm_ci=ci[a][:, 0].tolist(),
                                                            og=float(pt[a][1]), og_ci=ci[a][:, 1].tolist()) for a in sc})
                fig, axes = plt.subplots(1, 2, figsize=(9, 0.32 * len(sc) + 1.2))
                order = sorted(sc, key=lambda a: pt[a][0])
                # one game: rliable's IQM over 3 seeds trims nothing (= the mean); A3 forbids calling it an aggregate
                names = (("IQM of HNS", "Optimality gap") if len(games) > 1 else
                         (f"{games[0]}: mean HNS over seeds", f"{games[0]}: mean of max(0, 1 - HNS)"))
                for k, (ax, nm) in enumerate(zip(axes, names)):
                    style(ax)
                    for i, a in enumerate(order):
                        c = COL.get(a, COL["lev-c51" if "-c51-" in a else "lev-qr"])
                        ax.plot(ci[a][:, k], [i, i], color=c, lw=5, solid_capstyle="round", alpha=0.85)
                        ax.plot([pt[a][k]], [i], "o", color="white", ms=4, mec=INK, mew=0.8)
                    ax.set_yticks(range(len(order))); ax.set_yticklabels(order if k == 0 else [], fontsize=8)
                    ax.set_title(nm, fontsize=9)
                step = "Step 2, training return" if algo == "dqn" else "Step 3 runs, training return (the critic acts; the actor is in fig_s3_reads)"
                fig.suptitle(f"{step}\n{nums[f'{algo}_aggregate']['label']}, {len(seeds)} seeds, 95 % bootstrap CI",
                             fontsize=9)
                fig.tight_layout()
                fig.savefig(os.path.join(out, f"fig1_aggregate_{algo}.png"), dpi=130)
                plt.close(fig)
                games = games_all
        except ImportError:
            pass
        # PDC factor effects (Fig 3): paired differences in HNS, same game and seed
        fac, pair_d = {}, {}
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
            for g in games:                                    # per game: HNS scales differ by orders of magnitude
                dg = [hns(g, x1[0]) - hns(g, x0[0]) for lo, hi in pairs for s in sorted({r["seed"] for r in A})
                      for x0 in [[r["score_last10"] for r in A if (r["arm"], r["game"], r["seed"]) == (lo, g, s)]]
                      for x1 in [[r["score_last10"] for r in A if (r["arm"], r["game"], r["seed"]) == (hi, g, s)]]
                      if x0 and x1 and x0[0] is not None and x1[0] is not None]
                fac[f"{name} | {g}"] = dict(n_pairs=len(dg), mean=float(np.mean(dg)) if dg else None, ci=boot_ci(dg),
                                            n_pos=int(sum(v > 0 for v in dg)))
                pair_d[f"{name} | {g}"] = [(hns(g, x1[0]) - hns(g, x0[0]), lo, hi) for lo, hi in pairs
                                           for s in sorted({r["seed"] for r in A})
                                           for x0 in [[r["score_last10"] for r in A if (r["arm"], r["game"], r["seed"]) == (lo, g, s)]]
                                           for x1 in [[r["score_last10"] for r in A if (r["arm"], r["game"], r["seed"]) == (hi, g, s)]]
                                           if x0 and x1 and x0[0] is not None and x1[0] is not None]
        nums[f"{algo}_factors"] = fac
        # Fig 3: one row per game (pooling across games would let the game with the largest HNS scale dominate).
        # Each row: one small dot per pair (same game and seed), the mean as an open circle, the 95 % bootstrap
        # interval over pairs as a bar. Every row has its own x scale, because HNS gaps differ by 10-100x by game.
        base = [n for n in fac if " | " not in n]
        LAB = {"base loss (hlg - mse)": "base loss: HL-Gauss base − MSE base",
               "level loss (qr - c51)": "level loss: QR levels − C51 levels",
               "acting head (rand - base)": "acting head: random head − base head",
               "levels on MSE base (pdc-mse-*-base - mse)": "adding levels to MSE: pdc-mse-*-base − mse",
               "levels on HL base (pdc-hlg-*-base - hlgauss)": "adding levels to HL-Gauss: pdc-hlg-*-base − hlgauss"}
        def tag(nm, lo, hi):     # colour each pair by the factor that the row pools over
            if nm.startswith(("level loss", "acting head")):
                return "pair on an MSE base (rows 2-3)" if "-mse-" in hi else "pair on an HL-Gauss base (rows 2-3)"
            return "pair with C51 levels (rows 1, 4, 5)" if "-c51-" in hi else "pair with QR levels (rows 1, 4, 5)"
        TAGC = {"pair on an MSE base (rows 2-3)": COL["mse"], "pair on an HL-Gauss base (rows 2-3)": "#eb6834",
                "pair with C51 levels (rows 1, 4, 5)": COL["lev-c51"], "pair with QR levels (rows 1, 4, 5)": COL["lev-qr"]}
        order = [g for g in ("Breakout", "Qbert", "Seaquest", "Asterix") if g in games] + \
                [g for g in games if g not in ("Breakout", "Qbert", "Seaquest", "Asterix")]
        fig, axes = plt.subplots(len(order), 1, figsize=(8.6, 2.15 * len(order) + 0.8), squeeze=False)
        for gi, g in enumerate(order):
            ax = axes[gi, 0]; style(ax)
            for i, nm in enumerate(base):
                f = fac[f"{nm} | {g}"]
                if f["mean"] is None:
                    continue
                y = len(base) - 1 - i
                ax.plot(f["ci"], [y, y], color="#b9b8b3", lw=6, solid_capstyle="round")
                for v, lo, hi in pair_d[f"{nm} | {g}"]:
                    ax.plot([v], [y], "o", color=TAGC[tag(nm, lo, hi)], ms=3.4, alpha=0.85)
                ax.plot([f["mean"]], [y], "o", color="white", ms=6.5, mec=INK, mew=1.0)
            ax.axvline(0, color=INK, lw=0.9)
            ax.set_yticks(range(len(base)))
            ax.set_yticklabels([f"{LAB.get(n, n)}  ({fac[n + ' | ' + g]['n_pos']}/{fac[n + ' | ' + g]['n_pairs']} > 0)"
                                for n in reversed(base)], fontsize=8)
            ax.set_ylim(-0.6, len(base) - 0.4)
            ax.set_title(g, fontsize=10, color=INK, loc="left", fontweight="bold")
            ax.set_xlabel("paired difference in HNS (right of 0: the first-named variant scores higher)", fontsize=8,
                          color=INK2)
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], ls="", marker="o", color=c, ms=5, label=k) for k, c in TAGC.items()]
        hs += [Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=7, label="mean over pairs"),
               Line2D([], [], color="#b9b8b3", lw=6, label="95 % bootstrap interval of the mean")]
        fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7.5, frameon=False, columnspacing=1.2)
        fig.tight_layout(h_pad=1.2, rect=(0, 0.045, 1, 1))
        fig.savefig(os.path.join(out, f"fig3_factors_{algo}.png"), dpi=150); plt.close(fig)
        if algo == "passenger" and games:
            fig_reads(plt, A, games, out, nums)
    fig_f4(plt, std, out, nums)
    fig_probes(plt, root, out, nums)
    fig_manip(plt, use, out, nums)
    with open(os.path.join(out, "numbers.json"), "w") as f:
        json.dump(nums, f, indent=1, default=float)
    print(f"runs={len(runs)} written to {out}")


def arm_color(a):
    if a in STANDALONE:
        return COL[a], "-"
    return COL["lev-c51" if "-c51-" in a else "lev-qr"], ("-" if a.endswith("base") else "--")


def _dots(plt, ax, rows, yname):
    """rows: list of (label, values per seed). Seed values as small dots, mean as an open circle."""
    for i, (lab, vals) in enumerate(rows):
        c, _ = arm_color(lab) if lab in ARMS else (INK2, "-")
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        if not vals:
            continue
        ax.plot(vals, [i] * len(vals), "o", color=c, ms=3.5, alpha=0.8)
        ax.plot([np.mean(vals)], [i], "o", color="white", ms=6, mec=INK, mew=0.9)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_title(yname, fontsize=8.5, color=INK)


def fig_reads(plt, A, games, out, nums):
    """Step 3: the four reads per arm (SDE-N1 primary), mean over seeds, one panel per game."""
    modes = ("sde", "ode", "bo8", "greedy")
    games = [g for g in ("Breakout", "Qbert", "Seaquest", "Asterix") if g in games] + \
            [g for g in games if g not in ("Breakout", "Qbert", "Seaquest", "Asterix")]
    names = {"sde": "actor, SDE-N1 (primary)", "ode": "actor, ODE (no noise)", "bo8": "actor, best-of-8",
             "greedy": "critic, greedy action"}
    nr = (len(games) + 1) // 2
    fig, axes = plt.subplots(nr, 2, figsize=(11, (0.3 * len(ARMS) + 1.6) * nr), squeeze=False)
    for ax in axes.ravel()[len(games):]:
        ax.set_visible(False)
    for gi, g in enumerate(games):
        ax = axes[gi // 2, gi % 2]; style(ax)
        for i, a in enumerate(ARMS):
            for k, (mode, mk) in enumerate(zip(modes, ("o", "s", "^", "x"))):
                v = [r.get(f"eval_{mode}") for r in A if r["game"] == g and r["arm"] == a]
                v = [x for x in v if x is not None]
                if v:
                    ax.plot([np.mean(v)], [i + (k - 1.5) * 0.15], mk, color=INK if mode == "sde" else INK2,
                            ms=5 if mode == "sde" else 4, mfc="none" if mode != "sde" else INK,
                            label=names[mode] if (i == 0 and gi == 0) else None)
        ax.set_yticks(range(len(ARMS))); ax.set_yticklabels(ARMS if gi % 2 == 0 else [], fontsize=8)
        ax.invert_yaxis()
        ns = len({r["seed"] for r in A if r["game"] == g})
        ax.set_title(f"{g} (mean of {ns} seed{'s' * (ns > 1)})", fontsize=10, loc="left", fontweight="bold")
        ax.set_xlabel("evaluation return (game score, 5 episodes per read)", fontsize=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(out, "fig_s3_reads.png"), dpi=150); plt.close(fig)


def fig_f4(plt, std, out, nums):
    """F4: value bias (head 0 minus realised discounted return) on eval traces, per arm and seed, per algo/game."""
    keys = sorted({(r["algo"], r["game"]) for r in std if r.get("f4_greedy") or r.get("f4_sde")})
    if not keys:
        return
    tab = {}
    # one row per game (report order), Step 2 left and Step 3 right, one x scale per row
    order = ("Breakout", "Qbert", "Seaquest", "Asterix")
    gs = [g for g in order if any(k[1] == g for k in keys)] + sorted({k[1] for k in keys} - set(order))
    al = [a for a in ("dqn", "passenger") if any(k[0] == a for k in keys)]
    fig, axes = plt.subplots(len(gs), len(al), figsize=(5.5 * len(al), (0.22 * len(ARMS) + 1.0) * len(gs)),
                             squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for ki, (algo, g) in enumerate(keys):
        mode = "greedy" if algo == "dqn" else "sde"
        rows = []
        for a in ARMS:
            v = [r[f"f4_{mode}"][0]["bias"] for r in std if (r["algo"], r["game"], r["arm"]) == (algo, g, a)
                 and r.get(f"f4_{mode}")]
            rows.append((a, v))
            tab[f"{algo}/{g}/{a}"] = dict(n=len(v), bias_mean=float(np.mean(v)) if v else None, bias=v)
        ax = axes[gs.index(g), al.index(algo)]; ax.set_visible(True); style(ax)
        _dots(plt, ax, rows, f"{g}, " + ("Step 2: critic acts (greedy read)" if algo == "dqn" else
                                         "Step 3: actor acts (SDE-N1 read)" if algo == "passenger" else algo))
        ax.axvline(0, color=INK, lw=0.8); ax.set_xlabel("value bias (predicted value − discounted return)", fontsize=8)
    for gi in range(len(gs)):
        vis = [ax for ax in axes[gi] if ax.get_visible()]
        lo = min(ax.get_xlim()[0] for ax in vis); hi = max(ax.get_xlim()[1] for ax in vis)
        for ax in vis:
            ax.set_xlim(lo, hi)
    nums["f4"] = tab
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_f4_bias.png"), dpi=130); plt.close(fig)


def fig_probes(plt, root, out, nums):
    """F1-F3 from results/*/probes-*.json (latest probe version per checkpoint wins: files sorted by expid)."""
    rows = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "probes-*.json"))):
        if os.path.basename(os.path.dirname(f)) == "pdc-p-breakout":     # v1: rejected (log 2026-11-17 05:51)
            continue
        for r in json.load(open(f)):
            rows[(r["game"], r["algo"], r["arm"], r["seed"], r["stack"], r["sticky"])] = r
    if not rows:
        return
    R = list(rows.values())
    cols = [("F1_return_r2", "F1 return R²"), ("F2_rew_next5_r2", "reward 5 ahead R²"),
            ("F2_life_next5_r2", "life loss 5 ahead R²"), ("F3_srank", "srank (F3)")]
    groups = sorted({(r["game"], r["algo"], r["stack"], r["sticky"]) for r in R})
    nums["probes"] = {}
    for (g, algo, k, st) in groups:
        S = [r for r in R if (r["game"], r["algo"], r["stack"], r["sticky"]) == (g, algo, k, st)]
        arms = [a for a in ARMS if any(r["arm"] == a for r in S)]
        fig, axes = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 0.3 * len(arms) + 1.4), squeeze=False)
        for ci, (key, nm) in enumerate(cols):
            ax = axes[0, ci]; style(ax)
            rows_ = [(a, [r[key] for r in S if r["arm"] == a]) for a in arms]
            _dots(plt, ax, rows_, nm)
            if ci:
                ax.set_yticklabels([])
        tag = f"{g}-{algo}-k{k}-st{st}"
        fig.suptitle(f"{g} ({algo}, stack {k}, sticky {st}): probes on the same {len(S) and 'probe'} states", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"fig_probes_{tag}.png"), dpi=130); plt.close(fig)
        nums["probes"][tag] = {a: {key: float(np.mean([r[key] for r in S if r["arm"] == a])) for key, _ in cols}
                               | dict(n=sum(r["arm"] == a for r in S)) for a in arms}


def fig_manip(plt, use, out, nums):
    """Observability manipulation (dqn): per arm, training return (last 10 %) and eval read under stack 4 + sticky
    0.25 (standard), stack 1 + sticky 0.25 and stack 4 + sticky 0, for the arms run in every condition present.
    Also the per-seed hlgauss - mse gap in each condition, for both scores."""
    D = [r for r in use if r["algo"] == "dqn"]
    conds = [(4, 0.25), (1, 0.25), (4, 0.0)]
    games = sorted({r["game"] for r in D if (r["stack"], r["sticky"]) != (4, 0.25)})
    nums["manipulation"] = {}
    for g in games:
        present = [c for c in conds if any((r["game"], r["stack"], r["sticky"]) == (g,) + c for r in D)]
        arms = [a for a in ARMS if all(any((r["game"], r["arm"], r["stack"], r["sticky"]) == (g, a) + c for r in D)
                                       for c in present)]
        fig, axs = plt.subplots(1, 2, figsize=(9, 0.32 * len(arms) + 1.6), sharey=True)
        tab = {}
        for ax, key, xl in zip(axs, ("score_last10", "eval_greedy"),
                               ("training return, last 10 % (mean over seeds)", "eval read (mean over seeds)")):
            style(ax)
            for ci, (c, mk) in enumerate(zip(present, ("o", "s", "^"))):
                for i, a in enumerate(arms):
                    rs = [r for r in D if (r["game"], r["arm"], r["stack"], r["sticky"]) == (g, a) + c]
                    v = [r.get(key) for r in rs if r.get(key) is not None]
                    if v:
                        ax.plot([np.mean(v)], [i + (ci - 1) * 0.18], mk, color=[INK, "#2a78d6", "#eb6834"][ci], ms=5,
                                label=f"stack {c[0]}, sticky {c[1]}" if i == 0 else None)
                        e = tab.setdefault(f"{a}/k{c[0]}-st{c[1]}", dict(n=len(v)))
                        e["eval_mean" if key == "eval_greedy" else "train_mean"] = float(np.mean(v))
            ax.set_xlabel(xl, fontsize=8)
        for c in present:
            ck = f"k{c[0]}-st{c[1]}"
            by = {(r["arm"], r["seed"]): r for r in D if (r["game"], r["stack"], r["sticky"]) == (g,) + c}
            seeds = sorted(s for (a, s) in by if a == "hlgauss" and ("mse", s) in by)
            for key, nm in (("score_last10", "train"), ("eval_greedy", "eval")):
                d = [by[("hlgauss", s)][key] - by[("mse", s)][key] for s in seeds]
                tab[f"gap_hlgauss_mse/{ck}/{nm}"] = dict(per_seed=[float(x) for x in d], mean=float(np.mean(d)),
                                                         n_pos=int(sum(x > 0 for x in d)), n=len(d))
        axs[0].set_yticks(range(len(arms))); axs[0].set_yticklabels(arms, fontsize=8)
        fig.suptitle(f"{g}: observability manipulation (Step 2 agents), 3 seeds", fontsize=9)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(out, f"fig_manip_{g}.png"), dpi=130)
        plt.close(fig)
        nums["manipulation"][g] = tab


if __name__ == "__main__":
    main()
