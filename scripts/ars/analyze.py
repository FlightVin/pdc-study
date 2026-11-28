"""Figures and tables for study "ars" from preserved run data (project.md §16). Run on a compute node.

Usage: python scripts/ars/analyze.py <run_root> <out_dir>
Writes <out_dir>/figures/*.png|svg and <out_dir>/tables/*.csv|md, plus data.json (all plotted numbers).
Primary metric: raw undiscounted evaluation score. Agent steps on the x-axis. No cross-game averaging of raw scores.
Partial data are labelled with the latest common evaluation step.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GAMES = ("Breakout", "Qbert", "Seaquest", "Asterix")
METHODS = ("c51", "hlgauss")
LABEL = {"c51": "C51", "hlgauss": "HL-Gauss"}
COLOR = {"c51": "#1f77b4", "hlgauss": "#d62728"}
MODES = ("0.25", "0.00")


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def load(root):
    data = {}
    for g in GAMES:
        for m in METHODS:
            for s in (1, 2):
                rid = f"ars-{m}-{g.lower()}-s{s}"
                d = os.path.join(root, rid)
                ev = {}
                for f in glob.glob(os.path.join(d, "eval", "eval-*.jsonl")):
                    if not os.path.exists(f + ".DONE"):
                        continue
                    b = os.path.basename(f)
                    step, mode = int(b[5:15]), b.split("sticky")[1][:4]
                    ev.setdefault(mode, {})[step] = jl(f)
                data[rid] = {"game": g, "method": m, "seed": s, "eval": ev,
                             "episodes": jl(os.path.join(d, "metrics", "episodes.jsonl")),
                             "events": jl(os.path.join(d, "metrics", "events.jsonl")),
                             "diag": jl(os.path.join(d, "metrics", "train_diag.jsonl")),
                             "probes": {int(os.path.basename(p)[6:16]): json.load(open(p))
                                        for p in glob.glob(os.path.join(d, "probe", "probe-*.json"))},
                             "liveness": json.load(open(os.path.join(d, "liveness.json")))
                             if os.path.exists(os.path.join(d, "liveness.json")) else {}}
    return data


def curve(run, mode):
    pts = sorted(run["eval"].get(mode, {}).items())
    return np.array([p for p, _ in pts]), np.array([np.mean([e["return_raw"] for e in eps]) for _, eps in pts])


def auc(x, y, horizon=10_000_000):
    """Mean raw score over [0, horizon] by the trapezoid rule on evaluation points; None unless both ends exist."""
    if len(x) == 0 or x[0] != 0 or x[-1] != horizon:
        return None
    return float(np.trapezoid(y, x) / horizon)


def main(root, out):
    fig_dir, tab_dir = os.path.join(out, "figures"), os.path.join(out, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)
    data = load(root)
    summary = {"curves": {}, "final": {}, "auc": {}}

    # 1. Learning curves: rows = games, columns = sticky modes; both seeds thin, mean thick.
    fig, axes = plt.subplots(4, 2, figsize=(11, 13), sharex=True)
    for i, g in enumerate(GAMES):
        for j, mode in enumerate(MODES):
            ax = axes[i, j]
            for m in METHODS:
                xs, ys = [], []
                for s in (1, 2):
                    x, y = curve(data[f"ars-{m}-{g.lower()}-s{s}"], mode)
                    summary["curves"][f"{m}/{g}/s{s}/sticky{mode}"] = {"steps": x.tolist(), "raw_mean": y.tolist()}
                    if len(x):
                        ax.plot(x / 1e6, y, color=COLOR[m], lw=0.8, alpha=0.6, ls="-" if s == 1 else "--")
                        xs.append(x)
                        ys.append(y)
                if len(xs) == 2:
                    n = min(len(xs[0]), len(xs[1]))
                    if n and np.array_equal(xs[0][:n], xs[1][:n]):
                        ax.plot(xs[0][:n] / 1e6, (ys[0][:n] + ys[1][:n]) / 2, color=COLOR[m], lw=2.2,
                                label=f"{LABEL[m]} (mean of seeds)")
            ax.set_title(f"{g}, eval sticky {mode}")
            ax.set_ylabel("raw score (10 ep.; 100 at 10M)")
            ax.grid(alpha=0.3)
            if i == 3:
                ax.set_xlabel("training agent steps (millions)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("ARS evaluation learning curves (thin: seed 1 solid, seed 2 dashed)")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(fig_dir, f"curves_eval.{ext}"), dpi=120)
    plt.close(fig)

    # 2. Training-episode returns (separate from held-out evaluation), smoothed over 100 episodes.
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, g in zip(axes.ravel(), GAMES):
        for m in METHODS:
            for s in (1, 2):
                ep = data[f"ars-{m}-{g.lower()}-s{s}"]["episodes"]
                if len(ep) < 2:
                    continue
                x = np.array([e["env_steps"] for e in ep]) / 1e6
                y = np.array([e["return_raw"] for e in ep], float)
                k = min(100, len(y))
                ys = np.convolve(y, np.ones(k) / k, mode="valid")
                ax.plot(x[k - 1:], ys, color=COLOR[m], lw=1, ls="-" if s == 1 else "--", label=f"{LABEL[m]} s{s}")
        ax.set_title(f"{g}: training-episode raw return (100-episode moving mean)")
        ax.set_xlabel("training agent steps (millions)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(fig_dir, f"curves_train_return.{ext}"), dpi=120)
    plt.close(fig)

    # 3. Final table (10M, 100 episodes per mode) and AUC.
    rows = []
    for g in GAMES:
        for m in METHODS:
            for s in (1, 2):
                r = data[f"ars-{m}-{g.lower()}-s{s}"]
                for mode in MODES:
                    eps = r["eval"].get(mode, {}).get(10_000_000)
                    x, y = curve(r, mode)
                    a = auc(x, y)
                    row = {"game": g, "method": m, "seed": s, "sticky": mode,
                           "final_n": len(eps) if eps else 0,
                           "final_raw_mean": float(np.mean([e["return_raw"] for e in eps])) if eps else None,
                           "final_raw_std": float(np.std([e["return_raw"] for e in eps])) if eps else None,
                           "final_raw_median": float(np.median([e["return_raw"] for e in eps])) if eps else None,
                           "final_clipped_mean": float(np.mean([e["return_clipped"] for e in eps])) if eps else None,
                           "final_len_mean": float(np.mean([e["length"] for e in eps])) if eps else None,
                           "final_truncations": sum(e["termination"] == "truncation" for e in eps) if eps else None,
                           "auc_mean_raw_0_10M": a, "latest_eval_step": int(x[-1]) if len(x) else None}
                    rows.append(row)
    with open(os.path.join(tab_dir, "final_and_auc.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| game | method | seed | sticky | n | final raw mean ± std | median | clipped mean | truncated | AUC 0–10M |",
          "|---|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    fmt = lambda v, d=1: "—" if v is None else f"{v:,.{d}f}"  # noqa: E731
    for r in rows:
        md.append(f"| {r['game']} | {LABEL[r['method']]} | {r['seed']} | {r['sticky']} | {r['final_n']} | "
                  f"{fmt(r['final_raw_mean'])} ± {fmt(r['final_raw_std'])} | {fmt(r['final_raw_median'])} | "
                  f"{fmt(r['final_clipped_mean'])} | {r['final_truncations']} | {fmt(r['auc_mean_raw_0_10M'])} |")
    open(os.path.join(tab_dir, "final_and_auc.md"), "w").write("\n".join(md) + "\n")
    summary["final"] = rows
    gm = ["| game | sticky | C51 s1 / s2 | C51 mean | HL-Gauss s1 / s2 | HL-Gauss mean | AUC C51 (mean) | AUC HL-Gauss (mean) |",
          "|---|---:|---|---:|---|---:|---:|---:|"]
    for g in GAMES:
        for mode in MODES:
            cell = {}
            for m in METHODS:
                rr = [r for r in rows if r["game"] == g and r["method"] == m and r["sticky"] == mode]
                f = [r["final_raw_mean"] for r in rr]
                a = [r["auc_mean_raw_0_10M"] for r in rr]
                cell[m] = (" / ".join(fmt(v) for v in f),
                           fmt(float(np.mean(f))) if None not in f else "—",
                           fmt(float(np.mean(a))) if None not in a else "—")
            gm.append(f"| {g} | {mode} | {cell['c51'][0]} | {cell['c51'][1]} | {cell['hlgauss'][0]} | "
                      f"{cell['hlgauss'][1]} | {cell['c51'][2]} | {cell['hlgauss'][2]} |")
    open(os.path.join(tab_dir, "final_by_game.md"), "w").write("\n".join(gm) + "\n")

    # 3b. Normalization and support summary per run (definitions differ between methods; see metrics.md).
    sup = []
    for rid, r in data.items():
        dg, sc = r["diag"], [e for e in r["events"] if e.get("event") == "scale_change"]
        row = {"run_id": rid, "diag_records": len(dg), "scale_changes": len(sc),
               "scale_decreases": sum(e["new_d"] < e["old_d"] for e in sc),
               "final_D": sc[-1]["new_d"] if sc else None,
               "last_scale_change_step": sc[-1]["env_step"] if sc else None,
               "q_pred_top_quantile_max": max((d["q_pred_q"][-1] for d in dg if "q_pred_q" in d), default=None),
               "nonfinite_total": sum(sum(v for k, v in d.items() if k.startswith("nonfinite") and
                                          isinstance(v, (int, float))) for d in dg)}
        if r["method"] == "c51":
            o = [d.get("c51_mass_above", 0) + d.get("c51_mass_below", 0) for d in dg]
            row.update({"c51_out_mass_mean": float(np.mean(o)) if o else None,
                        "c51_out_mass_max": max(o, default=None),
                        "c51_records_out_gt_1e-3": sum(v > 1e-3 for v in o),
                        "c51_proj_err_abs_max": max((d.get("c51_proj_err_abs_mean", 0) for d in dg), default=None)})
        else:
            o = [(d.get("hl_frac_above") or 0) + (d.get("hl_frac_below") or 0) for d in dg]
            row.update({"hl_out_frac_mean": float(np.mean(o)) if o else None, "hl_out_frac_max": max(o, default=None),
                        "hl_records_out_gt_0": sum(v > 0 for v in o),
                        "hl_scalar_clip_count_max": max(((d.get("hl_scalar_clip_count") or 0) for d in dg), default=None),
                        "hl_label_nonfinite_total": sum((d.get("hl_label_nonfinite") or 0) for d in dg),
                        "hl_enc_err_abs_max": max(((d.get("hl_enc_err_abs_mean") or 0) for d in dg), default=None)})
        sup.append(row)
    keys = []
    for row in sup:
        keys += [k for k in row if k not in keys]
    with open(os.path.join(tab_dir, "support_and_scale.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(sup)
    summary["support_and_scale"] = sup

    # 4. Final per-episode distributions (box plots), when available.
    fig, axes = plt.subplots(2, 4, figsize=(15, 6))
    for j, g in enumerate(GAMES):
        for i, mode in enumerate(MODES):
            ax = axes[i, j]
            vals, labels = [], []
            for m in METHODS:
                for s in (1, 2):
                    eps = data[f"ars-{m}-{g.lower()}-s{s}"]["eval"].get(mode, {}).get(10_000_000)
                    if eps:
                        vals.append([e["return_raw"] for e in eps])
                        labels.append(f"{LABEL[m]}\ns{s}")
            if vals:
                ax.boxplot(vals, tick_labels=labels)
            ax.set_title(f"{g} @10M, sticky {mode}")
            ax.grid(alpha=0.3)
    fig.suptitle("Final evaluation: 100 episodes per run and mode (raw score)")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(fig_dir, f"final_distributions.{ext}"), dpi=120)
    plt.close(fig)

    # 5. Normalization and support diagnostics over training.
    fig, axes = plt.subplots(4, 4, figsize=(19, 13))
    for i, g in enumerate(GAMES):
        for m in METHODS:
            for s in (1, 2):
                r = data[f"ars-{m}-{g.lower()}-s{s}"]
                ls = "-" if s == 1 else "--"
                sc = [e for e in r["events"] if e.get("event") == "scale_change"]
                if sc:
                    x = [0] + [e["env_step"] for e in sc]
                    y = [sc[0]["old_d"]] + [e["new_d"] for e in sc]
                    axes[i, 0].step(np.array(x) / 1e6, y, where="post", color=COLOR[m], ls=ls, lw=1)
                dg = r["diag"]
                if dg:
                    x = np.array([d["env_steps"] for d in dg]) / 1e6
                    if m == "c51":
                        y = [d.get("c51_mass_above", 0) + d.get("c51_mass_below", 0) for d in dg]
                        axes[i, 1].plot(x, y, color=COLOR[m], ls=ls, lw=1)
                    else:
                        y = [(d.get("hl_frac_above") or 0) + (d.get("hl_frac_below") or 0) for d in dg]
                        axes[i, 2].plot(x, y, color=COLOR[m], ls=ls, lw=1)
                    axes[i, 3].plot(x, [d.get("grad_l2/all") for d in dg], color=COLOR[m], ls=ls, lw=1)
        axes[i, 0].set_title(f"{g}: normalizer denominator D")
        axes[i, 0].set_yscale("log")
        axes[i, 1].set_title(f"{g}: C51 target mass outside support")
        axes[i, 2].set_title(f"{g}: HL-Gauss fraction of targets outside [-10,10]")
        axes[i, 3].set_title(f"{g}: global gradient L2 (training minibatch)")
        axes[i, 3].set_yscale("log")
        for ax in axes[i]:
            ax.grid(alpha=0.3)
            ax.set_xlabel("training agent steps (millions)")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(fig_dir, f"diagnostics_training.{ext}"), dpi=120)
    plt.close(fig)

    # 6. Probe diagnostics (effective rank, fc zero fraction).
    fig, axes = plt.subplots(2, 4, figsize=(15, 6))
    for j, g in enumerate(GAMES):
        for m in METHODS:
            for s in (1, 2):
                pr = data[f"ars-{m}-{g.lower()}-s{s}"]["probes"]
                if not pr:
                    continue
                st = sorted(pr)
                ls = "-" if s == 1 else "--"
                axes[0, j].plot(np.array(st) / 1e6, [pr[k]["fc_cov"]["effective_rank"] or np.nan for k in st],
                                color=COLOR[m], ls=ls, lw=1)
                axes[1, j].plot(np.array(st) / 1e6, [pr[k]["act/fc"]["zero_frac"] for k in st], color=COLOR[m],
                                ls=ls, lw=1)
        axes[0, j].set_title(f"{g}: fc effective rank (probe)")
        axes[1, j].set_title(f"{g}: fc zero fraction (probe)")
        for ax in axes[:, j]:
            ax.grid(alpha=0.3)
            ax.set_xlabel("training agent steps (millions)")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(fig_dir, f"diagnostics_probe.{ext}"), dpi=120)
    plt.close(fig)

    # 7. Compute summary.
    comp = []
    for rid, r in data.items():
        L = r["liveness"]
        ck = [e for e in r["events"] if e.get("event") == "checkpoint"]
        sps = L.get("steps_per_s_attempt")
        wall = L["env_steps"] / sps if sps and L.get("env_steps") else None
        comp.append({"run_id": rid, "env_steps": L.get("env_steps"), "frames": L.get("frames"),
                     "updates": L.get("updates"), "episodes": L.get("episodes"),
                     "train_wall_s_from_liveness": round(wall, 1) if wall else None,
                     "frames_per_s": round(L["frames"] / wall, 1) if wall else None,
                     "updates_per_s": round(L["updates"] / wall, 1) if wall else None,
                     "restarts": L.get("restarts"), "checkpoints": len(ck),
                     "checkpoint_seconds_total": round(sum(e["seconds"] for e in ck), 1),
                     "steps_per_s_attempt": L.get("steps_per_s_attempt"), "host": L.get("host")})
    with open(os.path.join(tab_dir, "compute.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comp[0]))
        w.writeheader()
        w.writerows(comp)
    summary["compute"] = comp
    json.dump(summary, open(os.path.join(out, "data.json"), "w"), indent=1, default=float)
    print("analysis written to", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
