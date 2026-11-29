"""Figures and tables for study "arx" (ARS 50M extension) from run data on compute storage. Run on a compute node.

Usage: python scripts/ars/analyze_arx.py --manifest <run_manifest.json> --arx <arx/runs> --ars <ars/runs> --out <dir>

Selection: only runs that are finished (TRAIN_DONE and EVAL_DONE in the extension tree). Each run's game, method,
architecture, behavior, seed and kind come from run_manifest.json, never from config.json (deep review 4, D4-1).
Continuations take their 0-10M evaluations, episodes and diagnostics from the read-only milestone tree (opened
read-only; nothing is written there) and 10M-50M from the extension tree (analysis_plan.md §1).
Primary metric: mean-policy evaluation return (raw score), sticky 0.25 primary, sticky 0 secondary. No cross-game
pooling of raw scores. Every figure separates method x architecture x behavior and shows both seeds plus their mean.
Writes <out>/figures/*.png, <out>/tables/*.md and *.csv, and <out>/data.json (all plotted and tabulated numbers).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GAMES = ("Breakout", "Qbert", "Seaquest", "Asterix", "Pong", "SpaceInvaders", "MsPacman", "Frostbite")
METHODS = ("c51", "hlgauss", "pdc")
LABEL = {"c51": "C51", "hlgauss": "HL-Gauss", "pdc": "PDC"}
COLOR = {"c51": "#257de0", "hlgauss": "#f47230", "pdc": "#00b894"}     # categorical slots 1-3, fixed order
STYLE = {"c51": "-", "hlgauss": "--", "pdc": ":"}                       # secondary encoding (not colour alone)
MARK = {"c51": "o", "hlgauss": "s", "pdc": "^"}
MODES = ("0.25", "0.00")
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
H = 50_000_000
M10 = 10_000_000

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "figure.dpi": 130, "savefig.bbox": "tight"})


def caption(fig, text, **_):
    """Figure descriptions live in report.md captions; the text is kept on the figure object only."""
    fig._caption = text


def jl(p):
    out = []
    if not os.path.exists(p):
        return out
    with open(p) as fh:
        for line in fh:
            if line.endswith("\n"):
                out.append(json.loads(line))
    return out


def eval_points(d, prefix="eval"):
    """{mode: {step: [return_raw, ...]}} for finished evaluation files (.DONE present)."""
    ev = {}
    for f in glob.glob(os.path.join(d, "eval", f"{prefix}-*.jsonl")):
        if not os.path.exists(f + ".DONE"):
            continue
        b = os.path.basename(f)
        step, mode = int(b.split("-")[1]), b.split("sticky")[1][:4]
        ev.setdefault(mode, {})[step] = [r["return_raw"] for r in jl(f)]
    return ev


def diag_rows(path, keys, stride):
    """Every `stride`-th complete row of train_diag.jsonl, only the requested keys (memory-bounded)."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as fh:
        for i, line in enumerate(fh):
            if i % stride or not line.endswith("\n"):
                continue
            r = json.loads(line)
            rows.append({k: r.get(k) for k in keys})
    return rows


DIAG_KEYS = ("env_steps", "denominator", "loss", "loss_base", "loss_aux_sum", "c51_mass_above", "c51_mass_below",
             "hl_frac_above", "hl_frac_below", "action_gap_q",
             *[f"pdc/level{k}/loss" for k in range(1, 9)])


def load(args):
    man = json.load(open(args.manifest))["runs"]
    runs = {}
    for e in man:
        d = os.path.join(args.arx, e["run_id"])
        if not (os.path.exists(os.path.join(d, "TRAIN_DONE")) and os.path.exists(os.path.join(d, "EVAL_DONE"))):
            continue
        ev = eval_points(d)
        eps = jl(os.path.join(d, "metrics", "episodes.jsonl"))
        diag = diag_rows(os.path.join(d, "metrics", "train_diag.jsonl"), DIAG_KEYS, args.diag_stride)
        if e["kind"] == "continuation":
            ms = os.path.join(args.ars, e["run_id"])
            mev = eval_points(ms)
            for mode, pts in mev.items():
                for step, rets in pts.items():
                    if step <= M10:                                   # milestone owns 0-10M only
                        ev.setdefault(mode, {})[step] = rets
            eps = [r for r in jl(os.path.join(ms, "metrics", "episodes.jsonl")) if r["env_steps"] <= M10] + \
                  [r for r in eps if r["env_steps"] > M10]
            diag = [r for r in diag_rows(os.path.join(ms, "metrics", "train_diag.jsonl"), DIAG_KEYS,
                                         args.diag_stride) if r["env_steps"] <= M10] + \
                   [r for r in diag if r["env_steps"] > M10]
        probes = {}
        for p in glob.glob(os.path.join(d, "probe", "probe-*.json")):
            probes[int(os.path.basename(p)[6:16])] = json.load(open(p))
        aux = {k: eval_points(d, f"auxlevel{k}") for k in range(1, 9)} if e["method"] == "pdc" else {}
        runs[e["run_id"]] = {**{k: e[k] for k in ("run_id", "game", "method", "arch", "seed", "behavior", "kind",
                                                  "phase")},
                             "eval": ev, "episodes": eps, "diag": diag, "probes": probes, "aux": aux,
                             "train_done": json.load(open(os.path.join(d, "TRAIN_DONE")))["counters"]}
    return runs


def curve(run, mode):
    pts = sorted(run["eval"].get(mode, {}).items())
    return np.array([p for p, _ in pts], float), np.array([np.mean(r) for _, r in pts])


def area(x, y, lo, hi):
    """Trapezoidal area of y over [lo, hi], normalized by the span. Requires points at lo and hi."""
    m = (x >= lo) & (x <= hi)
    xs, ys = x[m], y[m]
    if len(xs) < 2 or xs[0] != lo or xs[-1] != hi:
        return None
    return float(np.sum((xs[1:] - xs[:-1]) * (ys[1:] + ys[:-1]) / 2) / (hi - lo))


def cells(runs):
    """Group finished runs by (game, arch, behavior) -> method -> seed -> run."""
    g = {}
    for r in runs.values():
        g.setdefault((r["game"], r["arch"], r["behavior"]), {}).setdefault(r["method"], {})[r["seed"]] = r
    return g


def summarize(runs):
    rows = []
    for r in sorted(runs.values(), key=lambda r: (GAMES.index(r["game"]), r["arch"], r["behavior"],
                                                   METHODS.index(r["method"]), r["seed"])):
        for mode in MODES:
            x, y = curve(r, mode)
            fin = r["eval"][mode].get(H, [])
            late = y[(x > 45_000_000) & (x <= H)]
            r10 = r["eval"][mode].get(M10, [])
            rows.append({"run_id": r["run_id"], "game": r["game"], "method": r["method"], "arch": r["arch"],
                         "behavior": r["behavior"], "seed": r["seed"], "kind": r["kind"], "sticky": mode,
                         "n_points": int(len(x)),
                         "final50m_mean": float(np.mean(fin)) if fin else None,
                         "final50m_se": float(np.std(fin, ddof=1) / np.sqrt(len(fin))) if len(fin) > 1 else None,
                         "final50m_n": len(fin),
                         "at10m_mean": float(np.mean(r10)) if r10 else None, "at10m_n": len(r10),
                         "area_0_50m": area(x, y, 0, H), "area_0_10m": area(x, y, 0, M10),
                         "area_10_50m": area(x, y, M10, H),
                         "late_mean": float(np.mean(late)) if len(late) else None,
                         "late_sd": float(np.std(late, ddof=1)) if len(late) > 1 else None,
                         "late_n": int(len(late))})
    return rows


PAIRS = (("c51", "hlgauss"), ("pdc", "hlgauss"), ("pdc", "c51"))     # analysis_plan.md §2 comparisons 1-3


def paired(summary):
    idx = {(s["game"], s["arch"], s["behavior"], s["method"], s["seed"], s["sticky"]): s for s in summary}
    out = []
    keys = sorted({(s["game"], s["arch"], s["behavior"]) for s in summary}, key=lambda k: (GAMES.index(k[0]), k[1:]))
    for game, arch, beh in keys:
        for a, b in PAIRS:
            row = {"game": game, "arch": arch, "behavior": beh, "comparison": f"{LABEL[a]} − {LABEL[b]}"}
            signs = []
            complete = True
            for mode in MODES:
                for seed in (1, 2):
                    sa, sb = idx.get((game, arch, beh, a, seed, mode)), idx.get((game, arch, beh, b, seed, mode))
                    if not sa or not sb:
                        complete = False
                        continue
                    df = sa["final50m_mean"] - sb["final50m_mean"]
                    da = (sa["area_0_50m"] - sb["area_0_50m"]) if sa["area_0_50m"] is not None and \
                        sb["area_0_50m"] is not None else None
                    row[f"final_s{seed}_{mode}"] = df
                    row[f"area_s{seed}_{mode}"] = da
                    signs.append(np.sign(df))
            if not complete:
                continue
            row["final_consistent"] = ("yes, " + ("+" if signs[0] > 0 else "−")) if len(set(signs)) == 1 and \
                signs[0] != 0 else "no"
            out.append(row)
    return out


# ------------------------------------------------------------------------------------------------ figures
def method_legend(ax, methods, loc=None):
    """One legend per figure, above the panels (never over data); later calls on the same figure are no-ops."""
    fig = ax.figure
    if getattr(fig, "_method_legend", False):
        return
    fig._method_legend = True
    hs = [plt.Line2D([], [], color=COLOR[m], ls=STYLE[m], lw=2, marker=MARK[m], ms=5) for m in METHODS]
    fig.legend(hs, [LABEL[m] for m in METHODS], loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=3,
               fontsize=9)


def fig_curves(runs, out, mode, arch="plain", beh="mean"):
    games = [g for g in GAMES if any(r["game"] == g and r["arch"] == arch and r["behavior"] == beh
                                     for r in runs.values())]
    fig, axes = plt.subplots(1, len(games), figsize=(3.4 * len(games), 3.0), squeeze=False)
    data = {}
    for ax, g in zip(axes[0], games):
        ms = [m for m in METHODS if any(r["game"] == g and r["method"] == m and r["arch"] == arch and
                                        r["behavior"] == beh for r in runs.values())]
        for m in ms:
            rs = sorted((r for r in runs.values() if r["game"] == g and r["method"] == m and r["arch"] == arch and
                         r["behavior"] == beh), key=lambda r: r["seed"])
            cs = [curve(r, mode) for r in rs]
            for r, (x, y) in zip(rs, cs):
                ax.plot(x / 1e6, y, color=COLOR[m], lw=0.8, alpha=0.45, ls=STYLE[m])
                data[r["run_id"]] = {"x": x.tolist(), "y": y.tolist()}
            common = sorted(set.intersection(*[set(x.tolist()) for x, _ in cs]))
            mean = [np.mean([y[list(x).index(p)] for x, y in cs]) for p in common]
            ax.plot(np.array(common) / 1e6, mean, color=COLOR[m], lw=2, ls=STYLE[m])
        ax.axvline(10, color=INK2, lw=0.8, ls=(0, (2, 2)))
        ax.set_title(g, color=INK, fontsize=10)
        ax.set_xlabel("training agent steps (M)")
        ax.set_xlim(0, 50)
        method_legend(ax, ms)
    axes[0][0].set_ylabel(f"evaluation return (raw), sticky {mode}")
    caption(fig, f"Mean-policy evaluation return, {arch} network, {beh} behavior (thin: seeds 1 and 2; thick: mean "
                 f"of seeds; dotted vertical: 10M milestone)", fontsize=9, color=INK2, y=1.09)
    name = f"curves_eval_{arch}_{beh}_sticky{mode.replace('.', '')}.png"
    fig.savefig(os.path.join(out, "figures", name))
    plt.close(fig)
    return name, data


def fig_final(summary, out, arch="plain", beh="mean"):
    rows = [s for s in summary if s["arch"] == arch and s["behavior"] == beh]
    games = [g for g in GAMES if any(s["game"] == g for s in rows)]
    fig, axes = plt.subplots(len(MODES), len(games), figsize=(3.0 * len(games), 5.2), squeeze=False)
    for i, mode in enumerate(MODES):
        for j, g in enumerate(games):
            ax = axes[i][j]
            ms = [m for m in METHODS if any(s["game"] == g and s["method"] == m for s in rows)]
            for k, m in enumerate(ms):
                pts = sorted((s for s in rows if s["game"] == g and s["method"] == m and s["sticky"] == mode),
                             key=lambda s: s["seed"])
                for s in pts:
                    xo = k + (-0.12 if s["seed"] == 1 else 0.12)
                    ax.errorbar(xo, s["final50m_mean"], yerr=1.96 * s["final50m_se"], color=COLOR[m],
                                marker=MARK[m], ms=6, lw=1.2, capsize=0, mfc=COLOR[m] if s["seed"] == 1 else "white")
                ax.hlines(np.mean([s["final50m_mean"] for s in pts]), k - 0.3, k + 0.3, color=INK, lw=1)
            ax.set_xticks(range(len(ms)), [LABEL[m] for m in ms])
            ax.set_xlim(-0.6, len(ms) - 0.4)
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(g, color=INK, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"return at 50M, sticky {mode}")
    caption(fig, "Final evaluation at 50M: 100 episodes per run and mode (marker: seed mean; filled = seed 1, open = "
                 "seed 2; bar: 95% interval over episodes; black line: mean of seeds)", fontsize=9, color=INK2,
                 y=1.06)
    name = f"final50m_{arch}_{beh}.png"
    fig.savefig(os.path.join(out, "figures", name))
    plt.close(fig)
    return name


def fig_paired(pairs, out, arch="plain", beh="mean"):
    rows = [p for p in pairs if p["arch"] == arch and p["behavior"] == beh]
    games = [g for g in GAMES if any(p["game"] == g for p in rows)]
    comps = [f"{LABEL[a]} − {LABEL[b]}" for a, b in PAIRS]
    fig, axes = plt.subplots(1, len(comps), figsize=(4.2 * len(comps), 3.2), squeeze=False, sharey=False)
    for ax, c in zip(axes[0], comps):
        for j, g in enumerate(games):
            p = next((p for p in rows if p["game"] == g and p["comparison"] == c), None)
            if not p:
                continue
            for mode, off, mk in (("0.25", -0.15, "o"), ("0.00", 0.15, "D")):
                for seed in (1, 2):
                    v = p[f"final_s{seed}_{mode}"]
                    scale = SCALE[(g, mode)]
                    ax.plot(j + off + (0.05 if seed == 2 else -0.05), v / scale, marker=mk, ms=6, ls="none",
                            color=INK if seed == 1 else INK2, mfc=INK if seed == 1 else "white")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(games)), games)
        ax.set_title(c, color=INK, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("difference at 50M / mean of all\nmethods' 50M score in that game")
    hs = [plt.Line2D([], [], color=INK, marker="o", ls="none", ms=6),
          plt.Line2D([], [], color=INK2, marker="o", ls="none", mfc="white", ms=6),
          plt.Line2D([], [], color=INK, marker="D", ls="none", ms=6),
          plt.Line2D([], [], color=INK2, marker="D", ls="none", mfc="white", ms=6)]
    fig.legend(hs, ["seed 1, sticky 0.25", "seed 2, sticky 0.25", "seed 1, sticky 0", "seed 2, sticky 0"],
               loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=4, fontsize=9)
    caption(fig, "Seed-matched differences of the final 50M score, scaled per game (no pooling across games)",
                 fontsize=9, color=INK2, y=1.09)
    name = f"paired_final_{arch}_{beh}.png"
    fig.savefig(os.path.join(out, "figures", name))
    plt.close(fig)
    return name


def binned(xs, ys, width=1_000_000, hi=H):
    edges = np.arange(0, hi + width, width)
    idx = np.digitize(xs, edges[1:-1], right=True)
    out_x, out_y = [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            out_x.append((edges[b] + edges[b + 1]) / 2)
            out_y.append(float(np.mean(ys[m])))
    return np.array(out_x), np.array(out_y)


def fig_train(runs, out, arch="plain", beh="mean"):
    games = [g for g in GAMES if any(r["game"] == g and r["arch"] == arch and r["behavior"] == beh
                                     for r in runs.values())]
    fig, axes = plt.subplots(1, len(games), figsize=(3.4 * len(games), 3.0), squeeze=False)
    for ax, g in zip(axes[0], games):
        ms = []
        for r in sorted(runs.values(), key=lambda r: (METHODS.index(r["method"]), r["seed"])):
            if r["game"] != g or r["arch"] != arch or r["behavior"] != beh:
                continue
            ms.append(r["method"])
            x = np.array([e["env_steps"] for e in r["episodes"]], float)
            y = np.array([e["return_raw"] for e in r["episodes"]], float)
            bx, by = binned(x, y)
            ax.plot(bx / 1e6, by, color=COLOR[r["method"]], ls=STYLE[r["method"]], lw=1.2,
                    alpha=1.0 if r["seed"] == 1 else 0.55)
        ax.set_title(g, color=INK, fontsize=10)
        ax.set_xlabel("training agent steps (M)")
        ax.set_xlim(0, 50)
        method_legend(ax, list(dict.fromkeys(ms)))
    axes[0][0].set_ylabel("training episode return (raw),\nmean per 1M steps")
    caption(fig, "Behavior-policy (training) returns, ε-greedy; not the evaluation metric (seed 1 solid tone, seed 2 "
                 "lighter)", fontsize=9, color=INK2, y=1.09)
    name = f"train_returns_{arch}_{beh}.png"
    fig.savefig(os.path.join(out, "figures", name))
    plt.close(fig)
    return name


def fig_diag(runs, out, arch="plain", beh="mean"):
    games = [g for g in GAMES if any(r["game"] == g and r["arch"] == arch and r["behavior"] == beh
                                     for r in runs.values())]
    rowspec = (("denominator", "reward scale denominator D"),
               ("outside", "target mass outside the support\n(C51: above+below; HL-Gauss/PDC base: fraction)"),
               ("loss", "training loss (PDC: base head only)"))
    fig, axes = plt.subplots(len(rowspec), len(games), figsize=(3.4 * len(games), 7.6), squeeze=False)
    for j, g in enumerate(games):
        ms = []
        for r in sorted(runs.values(), key=lambda r: (METHODS.index(r["method"]), r["seed"])):
            if r["game"] != g or r["arch"] != arch or r["behavior"] != beh:
                continue
            ms.append(r["method"])
            dg = r["diag"]
            x = np.array([d["env_steps"] for d in dg], float)
            for i, (key, _) in enumerate(rowspec):
                if key == "outside":
                    if r["method"] == "c51":
                        v = [(d["c51_mass_above"] or 0) + (d["c51_mass_below"] or 0)
                             if d["c51_mass_above"] is not None else np.nan for d in dg]
                    else:
                        v = [(d["hl_frac_above"] or 0) + (d["hl_frac_below"] or 0)
                             if d["hl_frac_above"] is not None else np.nan for d in dg]
                elif key == "loss":
                    v = [(d["loss_base"] if r["method"] == "pdc" else d["loss"]) for d in dg]
                    v = [np.nan if a is None else a for a in v]
                else:
                    v = [np.nan if d[key] is None else d[key] for d in dg]
                v = np.array(v, float)
                ok = np.isfinite(v)
                if ok.sum() == 0:
                    continue
                bx, by = binned(x[ok], v[ok])
                axes[i][j].plot(bx / 1e6, by, color=COLOR[r["method"]], ls=STYLE[r["method"]], lw=1.2,
                                alpha=1.0 if r["seed"] == 1 else 0.55)
        for i, (key, lab) in enumerate(rowspec):
            ax = axes[i][j]
            ax.set_xlim(0, 50)
            if key == "denominator":
                ax.set_yscale("log")
            if i == 0:
                ax.set_title(g, color=INK, fontsize=10)
                method_legend(ax, list(dict.fromkeys(ms)))
            if j == 0:
                ax.set_ylabel(lab)
            if i == len(rowspec) - 1:
                ax.set_xlabel("training agent steps (M)")
    caption(fig, "Training diagnostics, mean per 1M steps (seed 1 solid tone, seed 2 lighter)", fontsize=9,
                 color=INK2, y=1.05)
    name = f"diagnostics_{arch}_{beh}.png"
    fig.savefig(os.path.join(out, "figures", name))
    plt.close(fig)
    return name


def fig_pdc(runs, out, arch="plain", beh="mean"):
    rs = sorted((r for r in runs.values() if r["method"] == "pdc" and r["arch"] == arch and r["behavior"] == beh),
                key=lambda r: (GAMES.index(r["game"]), r["seed"]))
    if not rs:
        return None, {}
    games = list(dict.fromkeys(r["game"] for r in rs))
    fig, axes = plt.subplots(2, len(games), figsize=(3.4 * len(games), 5.8), squeeze=False)
    data = {}
    for j, g in enumerate(games):
        for r in (r for r in rs if r["game"] == g):
            tone = INK if r["seed"] == 1 else INK2
            # top: 50M evaluation return when acting greedily on each head (10 episodes per head and mode)
            heads, vals = [0], [np.mean(r["eval"]["0.25"][H])]
            for k in range(1, 9):
                pts = r["aux"][k].get("0.25", {})
                if H in pts:
                    heads.append(k)
                    vals.append(float(np.mean(pts[H])))
            axes[0][j].plot(heads, vals, color=tone, marker="o", ms=5, lw=1.2,
                            mfc=tone if r["seed"] == 1 else "white")
            # bottom: probe greedy agreement of each level with the base head, at the last probe
            p = r["probes"][max(r["probes"])]
            agree = [p.get(f"pdc/level{k}/greedy_agreement") for k in range(1, 9)]
            axes[1][j].plot(range(1, 9), [np.nan if a is None else a for a in agree], color=tone, marker="s", ms=5,
                            lw=1.2, mfc=tone if r["seed"] == 1 else "white")
            data[r["run_id"]] = {"heads": heads, "eval_0.25": vals, "greedy_agreement": agree,
                                 "probe_step": max(r["probes"])}
        axes[0][j].set_title(g, color=INK, fontsize=10)
        axes[0][j].set_xticks(range(0, 9), ["base"] + [str(k) for k in range(1, 9)])
        axes[1][j].set_xticks(range(1, 9))
        axes[1][j].set_ylim(0, 1.05)
        axes[1][j].set_xlabel("PDC level head")
    axes[0][0].set_ylabel("return at 50M, sticky 0.25\n(base: 100 episodes; heads 1-8: 10)")
    axes[1][0].set_ylabel("greedy action agreement\nwith the base head (probe)")
    hs = [plt.Line2D([], [], color=INK, marker="o", ms=5), plt.Line2D([], [], color=INK2, marker="o", ms=5,
                                                                     mfc="white")]
    fig.legend(hs, ["seed 1", "seed 2"], loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=9)
    caption(fig, "PDC heads at 50M (diagnostic only: acting on a level head is not the PDC policy)", fontsize=9,
                 color=INK2, y=1.05)
    name = f"pdc_heads_{arch}_{beh}.png"
    fig.savefig(os.path.join(out, "figures", name))
    plt.close(fig)
    return name, data


# ------------------------------------------------------------------------------------------------ tables
def fmt(v, nd=1):
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def write_tables(summary, pairs, runs, out):
    tdir = os.path.join(out, "tables")
    with open(os.path.join(tdir, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    lines = ["| game | method | seed | 10M (n) | 50M ± SE (n=100) | area 0–50M | area 0–10M | area 10–50M | "
             "last 5M mean ± sd (n=20) |", "|---|---|---|---|---|---|---|---|---|"]
    for mode in MODES:
        sub = [s for s in summary if s["sticky"] == mode]
        block = [f"\n**Sticky {mode}**\n", *lines]
        for s in sub:
            block.append(f"| {s['game']} | {LABEL[s['method']]} | {s['seed']} | {fmt(s['at10m_mean'])} "
                         f"({s['at10m_n']}) | {fmt(s['final50m_mean'])} ± {fmt(s['final50m_se'])} | "
                         f"{fmt(s['area_0_50m'])} | {fmt(s['area_0_10m'])} | {fmt(s['area_10_50m'])} | "
                         f"{fmt(s['late_mean'])} ± {fmt(s['late_sd'])} |")
        open(os.path.join(tdir, f"summary_sticky{mode.replace('.', '')}.md"), "w").write("\n".join(block) + "\n")
    head = ("| game | comparison | 50M s1 (0.25) | 50M s2 (0.25) | 50M s1 (0) | 50M s2 (0) | area s1 (0.25) | "
            "area s2 (0.25) | same sign, both seeds and modes |")
    pl = [head, "|---|---|---|---|---|---|---|---|---|"]
    for p in pairs:
        pl.append(f"| {p['game']} | {p['comparison']} | {fmt(p['final_s1_0.25'])} | {fmt(p['final_s2_0.25'])} | "
                  f"{fmt(p['final_s1_0.00'])} | {fmt(p['final_s2_0.00'])} | {fmt(p['area_s1_0.25'])} | "
                  f"{fmt(p['area_s2_0.25'])} | {p['final_consistent']} |")
    open(os.path.join(tdir, "paired.md"), "w").write("\n".join(pl) + "\n")
    with open(os.path.join(tdir, "paired.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for p in pairs for k in p}))
        w.writeheader()
        w.writerows(pairs)
    cl = ["| run | kind | env steps | updates | target copies | sampled transitions | restarts |",
          "|---|---|---|---|---|---|---|"]
    for r in sorted(runs.values(), key=lambda r: (GAMES.index(r["game"]), METHODS.index(r["method"]), r["seed"])):
        c = r["train_done"]
        cl.append(f"| {r['run_id']} | {r['kind']} | {c['env_steps']:,} | {c['updates']:,} | {c['target_copies']:,} | "
                  f"{c['sampled_transitions']:,} | {c.get('restarts')} |")
    open(os.path.join(tdir, "counters.md"), "w").write("\n".join(cl) + "\n")


def main():
    global SUMMARY, SCALE
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--arx", required=True)
    ap.add_argument("--ars", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--diag-stride", type=int, default=5)
    args = ap.parse_args()
    for sub in ("figures", "tables"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    runs = load(args)
    print("finished runs:", len(runs))
    SUMMARY = summarize(runs)
    SCALE = {}
    for s in SUMMARY:
        SCALE.setdefault((s["game"], s["sticky"]), []).append(s["final50m_mean"])
    SCALE = {k: float(np.mean(v)) for k, v in SCALE.items()}
    pairs = paired(SUMMARY)
    figs, curves, pdc = [], {}, {}
    for arch, beh in sorted({(r["arch"], r["behavior"]) for r in runs.values()}):
        for mode in MODES:
            n, d = fig_curves(runs, args.out, mode, arch, beh)
            figs.append(n)
            curves.update(d)
        figs += [fig_final(SUMMARY, args.out, arch, beh), fig_paired(pairs, args.out, arch, beh),
                 fig_train(runs, args.out, arch, beh), fig_diag(runs, args.out, arch, beh)]
        n, d = fig_pdc(runs, args.out, arch, beh)
        pdc.update(d)
        if n:
            figs.append(n)
    write_tables(SUMMARY, pairs, runs, args.out)
    json.dump({"runs": sorted(runs), "summary": SUMMARY, "paired": pairs, "scale": {f"{k[0]}|{k[1]}": v
              for k, v in SCALE.items()}, "curves": curves, "pdc_heads": pdc, "figures": figs},
              open(os.path.join(args.out, "data.json"), "w"), indent=1)
    print("figures:", figs)


if __name__ == "__main__":
    main()
