"""Part B analysis: Kaplan-Meier medians with bootstrap intervals, the spread-check table, coin-path shares, figures
and a markdown summary (project.md §5.3; brief p1d-explore "Measurements").

Usage::

    python -m pdc_toy1d.explore.analyze_partB --in OUT --report REPORT_DIR [--boot 2000]

Reads the compact files written by :mod:`run_partB` (``m1_*.npz``, ``m2_*.npz``, ``m3_*.npz``; any subset). Writes
``partB_summary.md``, ``partB_tables.json`` and PNG figures to ``REPORT_DIR``.

Statistics:
- Kaplan-Meier (KM) median of a censored time: the smallest time t with S(t) <= 0.5; "> E" (infinite) when S never
  reaches 0.5. Censored runs stay in the risk set until their censoring time; no run is dropped.
- Bootstrap interval: resample the seeds of one configuration with replacement (``--boot`` times), recompute the KM
  median, and report the 2.5 % and 97.5 % quantiles (lower and higher order statistics, so "> E" survives).
- Means (final return, coin share) get the same seed bootstrap (percentile interval).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

# project.md §4.5 (= sketch §8.6), for the reproduction check
TABLE_45 = {
    10: {0.5: (0.089, 0.089, 0.132, 0.181), 0.7: (0.018, 0.033, 0.038, 0.051),
         0.9: (0.002, 0.005, 0.009, 0.009), 0.99: (0.000, 0.000, 0.001, 0.001)},
    20: {0.5: (0.033, 0.033, 0.049, 0.070), 0.7: (0.013, 0.024, 0.028, 0.041),
         0.9: (0.002, 0.004, 0.009, 0.014), 0.99: (0.000, 0.000, 0.001, 0.001)},
}
ARM_ORDER = ("exploiter", "egreedy", "count", "learned", "oracle", "oracle_model", "actions")
# reference categorical palette (dataviz skill, light mode), fixed order: one hue per arm kind
ARM_COLOR = dict(zip(ARM_ORDER, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#008300")))
N_COLOR = ("#2a78d6", "#eb6834", "#1baf7a")          # three series at most in one panel (all-pairs safe)
RAMP = ("#9ec5f4", "#5b9be6", "#2a78d6", "#174b8c")   # single-hue ramp (blue) for ordered values (p or k)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# --------------------------------------------------------------------------------------------------------------------
# Kaplan-Meier
# --------------------------------------------------------------------------------------------------------------------

def km_median_batch(times, events):
    """KM medians of each row of ``times`` / ``events`` [B, n]; ``inf`` when S never drops to 0.5.

    Entries are processed one at a time in time order with events before censorings at equal times; the product
    of (1 - 1/at_risk) over a tie group equals the KM factor (1 - d/n), so the first entry with S <= 0.5 gives the
    median.
    """
    times = np.atleast_2d(np.asarray(times, dtype=np.float64))
    events = np.atleast_2d(np.asarray(events, dtype=bool))
    B, n = times.shape
    order = np.argsort(times + 0.5 * (~events), axis=1, kind="stable")
    t_s = np.take_along_axis(times, order, 1)
    e_s = np.take_along_axis(events, order, 1)
    at_risk = n - np.arange(n)
    S = np.cumprod(1.0 - e_s / at_risk, axis=1)
    hit = S <= 0.5 + 1e-12
    idx = np.argmax(hit, axis=1)
    return np.where(hit.any(axis=1), t_s[np.arange(B), idx], np.inf)


def km_median(times, events) -> float:
    return float(km_median_batch(np.asarray(times)[None], np.asarray(events)[None])[0])


def km_curve(times, events):
    """Distinct event times and S(t) after each (for plotting)."""
    times = np.asarray(times, dtype=np.float64)
    events = np.asarray(events, dtype=bool)
    ts = np.unique(times[events])
    S, s = [], 1.0
    for t in ts:
        n = np.sum(times >= t)
        d = np.sum((times == t) & events)
        s *= 1.0 - d / n
        S.append(s)
    return ts, np.array(S)


def boot_km(times, events, n_boot, rng):
    times, events = np.asarray(times), np.asarray(events)
    n = times.size
    idx = rng.integers(0, n, size=(n_boot, n))
    med = km_median_batch(times[idx], events[idx])
    return float(np.quantile(med, 0.025, method="lower")), float(np.quantile(med, 0.975, method="higher"))


def boot_mean(x, n_boot, rng):
    x = np.asarray(x, dtype=np.float64)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    m = x[idx].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def fmt_t(x, cap=None) -> str:
    if not np.isfinite(x):
        return f">{cap}" if cap is not None else "inf"
    return f"{x:.0f}"


def fmt_ci(lo, hi, cap=None) -> str:
    return f"[{fmt_t(lo, cap)}, {fmt_t(hi, cap)}]"


def _meta(z) -> dict:
    return json.loads(str(z["meta"]))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9, "legend.frameon": False,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


# --------------------------------------------------------------------------------------------------------------------
# Measurement 1
# --------------------------------------------------------------------------------------------------------------------

def analyze_m1(files, rep, figs):
    md = ["## Measurement 1 — spread check (task B, fixed pi = right with probability p)", ""]
    tables = {}
    plt = _plt() if files else None
    for f in sorted(files):
        z = np.load(f)
        meta = _meta(z)
        N = meta["N"]
        ps, ks = list(z["p"]), list(z["k"])
        dz = 1.0 / 100
        md += [f"### N = {N}", "",
               f"Settings: {meta['episodes']} episodes per run, exploring starts, {len(z['seeds'])} seeds, "
               f"level init `{meta['level_init']}`, wall {meta['wall_s']:.0f} s.", "",
               "Median exact gap over all non-terminal (s, a) pairs (package solver; reference: project.md §4.5):", "",
               "| p | " + " | ".join(f"k = {k}" for k in ks) + " | matches §4.5 |", "|---" * (len(ks) + 2) + "|"]
        ok_all = True
        for i, p in enumerate(ps):
            row = [f"{x:.3f}" for x in z["table"][i]]
            ref = TABLE_45.get(N, {}).get(round(float(p), 4))
            ok = None if ref is None else all(a == f"{b:.3f}" for a, b in zip(row, ref))
            ok_all &= ok is not False
            md.append(f"| {p} | " + " | ".join(row) + f" | {'-' if ok is None else ('yes' if ok else 'NO')} |")
        md += ["", "Learned levels against the exact law, medians over seeds and (s, a) pairs; "
               "'big' = pairs whose exact gap exceeds one atom spacing (0.01):", "",
               "| p | k | W1(learned, exact) | W1(projected, exact) | exact gap | learned gap | "
               "\\|learned - exact gap\\| (big) | \\|learned - exact gap\\| (small) | share big |",
               "|---|---|---|---|---|---|---|---|---|"]
        rows = []
        for i, p in enumerate(ps):
            for j, k in enumerate(ks):
                eg = z["exact_gap"][i, :, :, j]                         # [n_s, 2]
                lg = z["learned_gap"][i, :, :, :, j]                    # [seeds, n_s, 2]
                err = np.abs(lg - eg[None])
                big = np.broadcast_to(eg[None] > dz, err.shape)
                r = dict(p=float(p), k=int(k), w1=float(np.median(z["learned_w1"][i, :, :, :, j])),
                         w1_proj=float(np.median(z["proj_w1"][i, :, :, j])), exact_gap=float(np.median(eg)),
                         learned_gap=float(np.median(lg)),
                         err_big=float(np.median(err[big])) if big.any() else float("nan"),
                         err_small=float(np.median(err[~big])) if (~big).any() else float("nan"),
                         share_big=float(big.mean()))
                rows.append(r)
                md.append(f"| {p} | {k} | {r['w1']:.4f} | {r['w1_proj']:.4f} | {r['exact_gap']:.4f} | "
                          f"{r['learned_gap']:.4f} | {r['err_big']:.4f} | {r['err_small']:.4f} | {r['share_big']:.2f} |")
        ck = z["ckpt_w1_median"]                                        # [P, seeds, C, K]
        md += ["", "Stability: median over seeds of the per-run median W1(learned, exact) at each checkpoint "
               f"(episodes {list(z['ckpt_episodes'])}), last three checkpoints:", ""]
        for i, p in enumerate(ps):
            md.append(f"- p = {p}: " + "; ".join(
                f"k={k}: " + ", ".join(f"{x:.4f}" for x in np.median(ck[i, :, -3:, j], axis=0))
                for j, k in enumerate(ks)))
        md.append("")
        tables[f"m1_N{N}"] = dict(table=z["table"].tolist(), matches_45=bool(ok_all), rows=rows)
        # figure: learned vs exact gap, one panel per k
        fig, axs = plt.subplots(1, len(ks), figsize=(3.0 * len(ks), 3.0), sharex=True, sharey=True)
        for j, k in enumerate(ks):
            ax = axs[j]
            for i, p in enumerate(ps):
                eg = np.broadcast_to(z["exact_gap"][i, :, :, j][None], z["learned_gap"][i, :, :, :, j].shape)
                ax.scatter(eg.ravel(), z["learned_gap"][i, :, :, :, j].ravel(), s=8, color=RAMP[i % len(RAMP)],
                           alpha=0.6, linewidths=0, label=f"p = {p}")
            lim = max(0.02, float(np.nanmax(z["exact_gap"])) * 1.1)
            ax.plot([0, lim], [0, lim], color=INK2, lw=1)
            ax.axvline(dz, color=INK2, lw=0.8, ls=":")
            ax.axhline(dz, color=INK2, lw=0.8, ls=":")
            ax.set_title(f"k = {k}", color=INK)
            ax.set_xlabel("exact gap")
        axs[0].set_ylabel("learned gap")
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=len(ps), fontsize=8, markerscale=1.5)
        fig.suptitle(f"Measurement 1, N = {N}: learned vs exact gap (dotted: one atom spacing)", color=INK)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        path = os.path.join(rep, f"m1_gap_N{N}.png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        figs.append(path)
    return md, tables


# --------------------------------------------------------------------------------------------------------------------
# Measurement 2
# --------------------------------------------------------------------------------------------------------------------

_M2 = re.compile(r"m2_(?P<arm>[a-z_]+)_N(?P<N>\d+)_T(?P<T>[0-9p]+)(?P<suf>_[a-z0-9]+)?\.npz$")


def _cfg_label(arm, p):
    if arm in ("learned", "oracle", "oracle_model", "actions"):
        return f"{arm} k={int(p)}"
    if arm == "count":
        return f"count b={p:g}"
    return arm


def analyze_m2(files, rep, figs, n_boot, rng):
    recs = []
    for f in sorted(files):
        m = _M2.search(os.path.basename(f))
        if not m:
            continue
        z = np.load(f)
        meta = _meta(z)
        E = meta["episodes"]
        for i, p in enumerate(z["params"]):
            d = dict(arm=meta["arm"], N=meta["N"], T=meta["T"], param=float(p), label=_cfg_label(meta["arm"], p),
                     suffix=m.group("suf") or "", E=E, n=len(z["seeds"]), wall_s=meta["wall_s"],
                     wall_per_cfg_s=meta["wall_s"] / len(z["params"]), steps_total=meta["steps_total"])
            dt, de = z["disc_time"][i], z["disc_event"][i]
            ct, ce = z["commit_time"][i], z["commit_event"][i]
            tt, te = z["t2c_time"][i], z["t2c_event"][i]
            d.update(disc_share=float(de.mean()), disc_med=km_median(dt, de), disc_ci=boot_km(dt, de, n_boot, rng),
                     commit_share=float(ce[de].mean()) if de.any() else float("nan"),
                     commit_med=km_median(ct[de], ce[de]) if de.any() else float("inf"),
                     commit_ci=boot_km(ct[de], ce[de], n_boot, rng) if de.any() else (float("inf"),) * 2,
                     t2c_med=km_median(tt, te), t2c_ci=boot_km(tt, te, n_boot, rng),
                     final_success=float(z["final_eval_goal"][i].mean() / 20),
                     final_return=float(z["final_eval_return"][i].mean()),
                     final_return_ci=boot_mean(z["final_eval_return"][i], n_boot, rng),
                     gap_first=float(np.nanmean(z["gap_mean"][i][:20])) if np.isfinite(z["gap_mean"][i]).any() else float("nan"),
                     gap_last=float(np.nanmean(z["gap_mean"][i][-20:])) if np.isfinite(z["gap_mean"][i]).any() else float("nan"),
                     disagree=float(np.mean(z["disagree_mean"][i])),
                     gap_traj=z["gap_mean"][i], success_traj=z["eval_goal_mean"][i])
            recs.append(d)
    if not recs:
        return [], {}
    md = ["## Measurement 2 — control on task B", "",
          "Times are in episodes. KM median [95 % bootstrap interval over seeds]; '>E' = censored (S never reaches "
          "0.5). Commitment counts from discovery, over the runs that discovered; 'to commit' counts from the start "
          "over all runs. Gap: the explorer's mean gap at visited states, first and last 200 episodes.", ""]
    Ns = sorted({r["N"] for r in recs})
    Ts = sorted({r["T"] for r in recs})
    order = {a: i for i, a in enumerate(ARM_ORDER)}
    for N in Ns:
        for T in Ts:
            sel = sorted([r for r in recs if r["N"] == N and r["T"] == T],
                         key=lambda r: (order.get(r["arm"], 99), r["param"], r["suffix"]))
            if not sel:
                continue
            E = sel[0]["E"]
            md += [f"### N = {N}, T = {T} ({sel[0]['n']} seeds, {E} episodes)", "",
                   "| arm | discovered | discovery median | committed (of discovered) | commitment median | "
                   "to commit median | final success | final return [CI] | gap first / last | disagree |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            for r in sel:
                md.append(
                    f"| {r['label']}{r['suffix']} | {r['disc_share']:.2f} | {fmt_t(r['disc_med'], E)} "
                    f"{fmt_ci(*r['disc_ci'], E)} | {r['commit_share']:.2f} | {fmt_t(r['commit_med'], E)} "
                    f"{fmt_ci(*r['commit_ci'], E)} | {fmt_t(r['t2c_med'], E)} {fmt_ci(*r['t2c_ci'], E)} | "
                    f"{r['final_success']:.2f} | {r['final_return']:.3f} [{r['final_return_ci'][0]:.3f}, "
                    f"{r['final_return_ci'][1]:.3f}] | {r['gap_first']:.4f} / {r['gap_last']:.4f} | "
                    f"{r['disagree']:.3f} |")
            md.append("")
    # cost
    md += ["### Measured cost", "", "Wall-clock seconds per batch file (one arm kind x its parameters x seeds at one "
           "(N, T)); per configuration = batch / number of parameters.", "",
           "| arm | N | T | seeds | batch wall s | per config s | env steps |", "|---|---|---|---|---|---|---|"]
    seen = {}
    for r in sorted(recs, key=lambda r: (order.get(r["arm"], 99), r["N"], r["T"])):
        key = (r["arm"], r["N"], r["T"], r["suffix"])
        if key in seen:
            continue
        seen[key] = r["wall_s"]
        md.append(f"| {r['arm']}{r['suffix']} | {r['N']} | {r['T']} | {r['n']} | {r['wall_s']:.1f} | "
                  f"{r['wall_per_cfg_s']:.1f} | {r['steps_total']} |")
    md.append(f"\nTotal wall time over {len(seen)} batch files: {sum(seen.values()):.0f} s.\n")
    _fig_m2(recs, rep, figs, Ns, Ts, order)
    tables = {"m2": [{k: v for k, v in r.items() if not k.endswith("_traj")} for r in recs]}
    return md, tables


def _fig_m2(recs, rep, figs, Ns, Ts, order):
    plt = _plt()
    labels = []
    for r in sorted(recs, key=lambda r: (order.get(r["arm"], 99), r["param"], r["suffix"])):
        lab = r["label"] + r["suffix"]
        if lab not in labels:
            labels.append(lab)
    x = np.arange(len(labels))
    for metric, title in (("disc", "discovery time"), ("commit", "commitment time (from discovery)")):
        fig, axs = plt.subplots(len(Ts), 1, figsize=(max(7, 0.55 * len(labels)), 2.4 * len(Ts)), sharex=True,
                                squeeze=False)
        for ti, T in enumerate(Ts):
            ax = axs[ti, 0]
            for ni, N in enumerate(Ns[:3]):
                for r in recs:
                    if r["N"] != N or r["T"] != T:
                        continue
                    xi = labels.index(r["label"] + r["suffix"]) + (ni - 1) * 0.22
                    med, (lo, hi) = r[f"{metric}_med"], r[f"{metric}_ci"]
                    cap = r["E"]
                    y = med if np.isfinite(med) else cap
                    ax.plot([xi, xi], [lo if np.isfinite(lo) else cap, hi if np.isfinite(hi) else cap],
                            color=N_COLOR[ni], lw=1.2)
                    ax.plot(xi, y, "o", ms=5, color=N_COLOR[ni], mfc=N_COLOR[ni] if np.isfinite(med) else "white")
            ax.set_yscale("log")
            ax.set_ylabel(f"T = {T}")
            if ti == 0:
                from matplotlib.lines import Line2D
                handles = [Line2D([], [], marker="o", ls="-", lw=1.2, ms=5, color=N_COLOR[i], label=f"N = {N_}")
                           for i, N_ in enumerate(Ns[:3])]
                ax.legend(handles=handles, loc="upper left", ncol=3, fontsize=7)
        axs[-1, 0].set_xticks(x)
        axs[-1, 0].set_xticklabels(labels, rotation=60, ha="right")
        fig.suptitle(f"Measurement 2: KM median {title}, episodes (open marker = censored, drawn at the cap)",
                     color=INK)
        fig.tight_layout()
        path = os.path.join(rep, f"m2_{metric}.png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        figs.append(path)
    # explorer gap over training, largest N, one panel per (explorer kind, T)
    kinds = [a for a in ("learned", "oracle", "oracle_model", "actions") if any(r["arm"] == a for r in recs)]
    if kinds:
        N = max(Ns)
        fig, axs = plt.subplots(len(kinds), len(Ts), figsize=(3.2 * len(Ts), 2.4 * len(kinds)), squeeze=False,
                                sharex=True)
        for ai, a in enumerate(kinds):
            for ti, T in enumerate(Ts):
                ax = axs[ai, ti]
                sel = sorted([r for r in recs if r["arm"] == a and r["N"] == N and r["T"] == T and not r["suffix"]],
                             key=lambda r: r["param"])
                for j, r in enumerate(sel):
                    xs = (np.arange(r["gap_traj"].size) + 1) * 10
                    ax.plot(xs, r["gap_traj"], color=RAMP[j % len(RAMP)], lw=1.5, label=f"k = {int(r['param'])}")
                ax.axhline(0.01, color=INK2, lw=0.8, ls=":")
                ax.set_title(f"{a}, T = {T}", color=INK, fontsize=8)
                if ti == 0:
                    ax.set_ylabel("mean gap")
                if ai == len(kinds) - 1:
                    ax.set_xlabel("episode")
                if ai == 0 and ti == len(Ts) - 1 and sel:
                    ax.legend(fontsize=7)
        fig.suptitle(f"Measurement 2, N = {N}: explorer gap at visited states (dotted: one atom spacing)", color=INK)
        fig.tight_layout()
        path = os.path.join(rep, f"m2_gap_N{N}.png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        figs.append(path)


# --------------------------------------------------------------------------------------------------------------------
# Measurement 3
# --------------------------------------------------------------------------------------------------------------------

def analyze_m3(files, rep, figs, n_boot, rng):
    recs = []
    for f in sorted(files):
        z = np.load(f)
        meta = _meta(z)
        gap = meta["safe_return"] - meta["coin_path_mean_return"]
        for i, p in enumerate(z["params"]):
            share = z["coin_share_post"][i]
            lost_real = meta["safe_return"] - z["train_return_post"][i]
            lost_last = meta["safe_return"] - z["train_return_last"][i]
            recs.append(dict(variant=meta["variant"], arm=meta["arm"], param=float(p),
                             label=_cfg_label(meta["arm"], p), n=len(z["seeds"]), T=meta["T"],
                             warmup=meta["warmup"], episodes=meta["episodes"],
                             coin_all=float(share.mean()), coin_all_ci=boot_mean(share, n_boot, rng),
                             coin_last=float(z["coin_share_last"][i].mean()),
                             coin_last_ci=boot_mean(z["coin_share_last"][i], n_boot, rng),
                             coin_warmup=float(np.nanmean(z["coin_share_warmup"][i])) if meta["warmup"] else float("nan"),
                             eval_coin_last10=float(z["eval_coin_last10"][i].mean()),
                             lost_real=float(lost_real.mean()), lost_real_ci=boot_mean(lost_real, n_boot, rng),
                             lost_exp=float((share * gap).mean()),
                             lost_last=float(lost_last.mean()), lost_last_ci=boot_mean(lost_last, n_boot, rng),
                             lost_last_exp=float((z["coin_share_last"][i] * gap).mean()), wall_s=meta["wall_s"],
                             last_episodes=meta["last_episodes"]))
    if not recs:
        return [], {}
    order = {a: i for i, a in enumerate(ARM_ORDER)}
    md = ["## Measurement 3 — choice or luck (task B2)", "",
          "A shared warm-up (uniform fork action for every arm; the critic learns as usual) comes first; every "
          "statistic below uses the episodes AFTER the warm-up. Coin share = share of those training episodes whose "
          "fork action is the coin path (the collecting rule). Return lost = always-safe discounted return (0.99^2) "
          "minus the mean discounted training return (realised, with its seed bootstrap interval); 'exp.' = coin "
          "share x (safe - coin-path mean). Eval coin = the exploiter's coin share over the last 10 evaluations. "
          "`oracle` is the data-consistent oracle; `oracle_model` knows the true model.", ""]
    for v in sorted({r["variant"] for r in recs}):
        sel = sorted([r for r in recs if r["variant"] == v], key=lambda r: (order.get(r["arm"], 99), r["param"]))
        L = sel[0]["last_episodes"]
        md += [f"### B2{v} (T = {sel[0]['T']}, {sel[0]['n']} seeds, warm-up {sel[0]['warmup']} episodes, then "
               f"{sel[0]['episodes']} episodes)", "",
               f"| arm | coin share, warm-up | coin share, post [CI] | coin share, last {L} [CI] | eval coin | "
               f"return lost, post [CI] | exp. | return lost, last {L} [CI] | exp. |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in sel:
            md.append(f"| {r['label']} | {r['coin_warmup']:.3f} | {r['coin_all']:.3f} [{r['coin_all_ci'][0]:.3f}, "
                      f"{r['coin_all_ci'][1]:.3f}] | {r['coin_last']:.3f} [{r['coin_last_ci'][0]:.3f}, "
                      f"{r['coin_last_ci'][1]:.3f}] | {r['eval_coin_last10']:.3f} | {r['lost_real']:.4f} "
                      f"[{r['lost_real_ci'][0]:.4f}, {r['lost_real_ci'][1]:.4f}] | {r['lost_exp']:.4f} | "
                      f"{r['lost_last']:.4f} [{r['lost_last_ci'][0]:.4f}, {r['lost_last_ci'][1]:.4f}] | "
                      f"{r['lost_last_exp']:.4f} |")
        md.append("")
    plt = _plt()
    vs = sorted({r["variant"] for r in recs})
    fig, axs = plt.subplots(1, len(vs), figsize=(4.2 * len(vs), 3.0), squeeze=False, sharey=True)
    for vi, v in enumerate(vs):
        ax = axs[0, vi]
        sel = sorted([r for r in recs if r["variant"] == v], key=lambda r: (order.get(r["arm"], 99), r["param"]))
        for i, r in enumerate(sel):
            lo, hi = r["coin_all_ci"]
            ax.bar(i, r["coin_all"], width=0.7, color=ARM_COLOR.get(r["arm"], INK2), edgecolor="white", linewidth=2)
            ax.plot([i, i], [lo, hi], color=INK, lw=1)
        ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
        ax.set_xticks(range(len(sel)))
        ax.set_xticklabels([r["label"] for r in sel], rotation=60, ha="right")
        ax.set_title(f"B2{v}", color=INK)
        ax.set_ylim(0, 1)
    axs[0, 0].set_ylabel("coin-path share after warm-up")
    fig.tight_layout()
    path = os.path.join(rep, "m3_coin.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    figs.append(path)
    return md, {"m3": recs}


# --------------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Part B analysis")
    ap.add_argument("--in", dest="inp", required=True, help="directory with the compact files")
    ap.add_argument("--report", required=True, help="output directory for the summary and figures")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.report, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    figs: list[str] = []
    md = ["# Part B — does the explorer do anything? (project.md §5.3)", "",
          f"Generated by `pdc_toy1d.explore.analyze_partB` from `{os.path.basename(os.path.normpath(a.inp))}/`.", ""]
    tables = {}
    for fn, pat in ((analyze_m1, "m1_*.npz"), (analyze_m2, "m2_*.npz"), (analyze_m3, "m3_*.npz")):
        files = sorted(glob.glob(os.path.join(a.inp, pat)))
        if not files:
            continue
        if fn is analyze_m1:
            part, tab = fn(files, a.report, figs)
        else:
            part, tab = fn(files, a.report, figs, a.boot, rng)
        md += part
        tables.update(tab)
    md += ["## Figures", ""] + [f"- `{os.path.basename(f)}`" for f in figs] + [""]
    with open(os.path.join(a.report, "partB_summary.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(a.report, "partB_tables.json"), "w") as f:
        json.dump(tables, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"wrote {os.path.join(a.report, 'partB_summary.md')} and {len(figs)} figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
