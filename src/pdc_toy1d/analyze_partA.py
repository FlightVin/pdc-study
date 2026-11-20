"""Figures and tables of Part A from the ``--out`` files of :mod:`pdc_toy1d.run_partA` (project.md §5.2 "Figures";
brief p1d-learn "Protocol and outputs"). Plain matplotlib; runs on harvested files (project.md §5.5).

Usage::

    python -m pdc_toy1d.analyze_partA --in <out dir> [<out dir> ...] --figs <dir> [--stage tabular] [--ckpt -1]

Writes, for the chosen stage and checkpoint (default: the last one of each learner):

- ``distance_vs_state_<stage>_<metric>.png`` for metric in w1, w2, abs_mean_err: one panel per variant, one line per
  head (every learner's base head and each PDC learner's deepest level), seed mean with the 95 % bootstrap band;
- ``ladder_<stage>_<V>_<learner>.png`` per PDC learner: level k (rows) x state (columns), coloured by W1 to the full
  GT, W1 to the own level-k target (true V) and W1 to the own level-k target (learned base value);
- ``partA_<stage>_<V>.md``: one table per variant (state means of each metric, with the bootstrap interval of the
  state mean over seeds).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List

import numpy as np

VARIANT_ORDER = ("D", "C", "S", "G", "T")
LEARNER_ORDER = ("mse", "hlgauss", "c51", "pc51", "qr", "pdc_hlc51_L4", "pdc_hlc51_L8", "pdc_mseqr_L4",
                 "pdc_mseqr_L8")


def load_reports(dirs: List[str], stage: str) -> Dict[str, Dict[str, dict]]:
    """{variant: {learner: dict(meta=..., agg=..., agg_state_mean=..., checkpoints=...)}}."""
    out: Dict[str, Dict[str, dict]] = {}
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, f"report_{stage}_*_*.json"))):
            with open(path) as fh:
                meta = json.load(fh)
            with np.load(path[:-5] + ".npz") as z:
                rec = dict(meta=meta, agg=z["agg"], checkpoints=z["checkpoints"],
                           agg_state_mean=z["agg_state_mean"] if "agg_state_mean" in z.files else None)
            out.setdefault(meta["variant"], {})[meta["learner"]] = rec
    return out


def _metric(rec: dict, name: str) -> np.ndarray:
    """(3, H, n_ck, N) for a per-state metric; 'abs_mean_err' uses |seed mean| of the mean error."""
    names = rec["meta"]["metrics"]
    if name == "abs_mean_err":
        m = np.abs(rec["agg"][names.index("mean_err")][0])
        nan = np.full_like(m, np.nan)
        return np.stack([m, nan, nan])            # |seed mean of the error|; no band
    return rec["agg"][names.index(name)]


def _lines(rec: dict):
    """(head index, label) of the heads drawn in the distance-vs-state figure."""
    heads = rec["meta"]["heads"]
    name = rec["meta"]["learner"]
    out = [(0, name if len(heads) == 1 else f"{name}:base")]
    if len(heads) > 1:
        out.append((len(heads) - 1, f"{name}:{heads[-1]}"))
    return out


def fig_distance_vs_state(reps, stage: str, metric: str, ckpt: int, figs: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variants = [v for v in VARIANT_ORDER if v in reps]
    fig, axes = plt.subplots(1, len(variants), figsize=(4.2 * len(variants), 3.8), squeeze=False)
    for ax, v in zip(axes[0], variants):
        for learner in [x for x in LEARNER_ORDER if x in reps[v]]:
            rec = reps[v][learner]
            x = _metric(rec, metric)
            if not np.any(np.isfinite(x)):
                continue
            for h, label in _lines(rec):
                y = x[:, h, ckpt, :]
                states = np.arange(y.shape[-1])
                style = "--" if h > 0 else "-"
                ax.plot(states, y[0], style, label=label, lw=1.2)
                if metric != "abs_mean_err":
                    ax.fill_between(states, y[1], y[2], alpha=0.15)
        ax.set_title(f"variant {v}")
        ax.set_xlabel("state")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.grid(alpha=0.3)
    axes[0][-1].legend(fontsize=6, loc="best")
    fig.suptitle(f"Part A, {stage}: {metric} to the full-return GT at the last checkpoint (mean over seeds, 95 % band)",
                 fontsize=9)
    fig.tight_layout()
    path = os.path.join(figs, f"distance_vs_state_{stage}_{metric}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def fig_ladder(rec: dict, stage: str, variant: str, ckpt: int, figs: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = rec["meta"]["metrics"]
    heads = rec["meta"]["heads"]
    L = len(heads) - 1
    panels = [("w1", "W1 to the full GT"), ("w1_own_true", "W1 to own level-k target (true V)"),
              ("w1_own_learned", "W1 to own level-k target (learned base value)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.45 * L + 2.0), squeeze=False)
    for ax, (m, title) in zip(axes[0], panels):
        z = rec["agg"][names.index(m)][0, 1:, ckpt, :]           # (L, N) seed means
        im = ax.imshow(z, aspect="auto", origin="lower", cmap="viridis",
                       extent=(-0.5, z.shape[1] - 0.5, 0.5, L + 0.5))
        ax.set_yticks(np.arange(1, L + 1))
        ax.set_xlabel("state")
        ax.set_ylabel("level k")
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"{rec['meta']['learner']}, variant {variant}, {stage}, update {int(rec['checkpoints'][ckpt])}",
                 fontsize=9)
    fig.tight_layout()
    path = os.path.join(figs, f"ladder_{stage}_{variant}_{rec['meta']['learner']}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _fmt(trip) -> str:
    m, lo, hi = (float(x) for x in trip)
    if not np.isfinite(m):
        return "–"
    return f"{m:.4f} [{lo:.4f}, {hi:.4f}]"


def table_variant(reps_v: Dict[str, dict], stage: str, variant: str, ckpt: int) -> str:
    """Markdown table: state means of each metric at the checkpoint, with the bootstrap interval over seeds."""
    cols = ("w1", "w2", "abs_mean_err", "abs_sd_err", "w1_own_true", "w1_own_learned")
    lines = [f"# Part A, {stage}, variant {variant}", "",
             "State means at the last checkpoint: seed mean [95 % bootstrap interval of the seed mean]. "
             "`abs_mean_err` and `abs_sd_err` are means over states of |error| per seed.", "",
             "| learner | head | lr | updates | flags | " + " | ".join(cols) + " | clipped mass |",
             "|---|---|---|---|---|" + "---|" * len(cols) + "---|"]
    for learner in [x for x in LEARNER_ORDER if x in reps_v]:
        rec = reps_v[learner]
        meta = rec["meta"]
        sm = rec["agg_state_mean"]
        sm_names = meta.get("state_mean_metrics", [])
        flags = ",".join(k for k, v in meta["flags"].items() if v) or "–"
        for h, head in enumerate(meta["heads"]):
            cells = []
            for c in cols:
                if sm is None or c not in sm_names:
                    cells.append("–")
                else:
                    cells.append(_fmt(sm[sm_names.index(c), :, h, ckpt]))
            clip = meta["clipped_target_mass"].get(head, float("nan"))
            lines.append(f"| {learner} | {head} | {meta['lr']:.4g} | {meta['updates']} | {flags} | "
                         + " | ".join(cells) + f" | {clip:.2e} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="dirs", nargs="+", required=True)
    ap.add_argument("--figs", required=True)
    ap.add_argument("--stage", default="tabular", choices=["tabular", "mlp"])
    ap.add_argument("--ckpt", type=int, default=-1, help="checkpoint index (default: the last)")
    a = ap.parse_args(argv)
    os.makedirs(a.figs, exist_ok=True)
    reps = load_reports(a.dirs, a.stage)
    if not reps:
        raise SystemExit(f"no report_{a.stage}_*.json files in {a.dirs}")
    written = []
    for metric in ("w1", "w2", "abs_mean_err"):
        written.append(fig_distance_vs_state(reps, a.stage, metric, a.ckpt, a.figs))
    for v, by in reps.items():
        for learner, rec in by.items():
            if len(rec["meta"]["heads"]) > 1:
                written.append(fig_ladder(rec, a.stage, v, a.ckpt, a.figs))
        path = os.path.join(a.figs, f"partA_{a.stage}_{v}.md")
        with open(path, "w") as fh:
            fh.write(table_variant(by, a.stage, v, a.ckpt))
        written.append(path)
    for p in written:
        print(p)


if __name__ == "__main__":
    main()
