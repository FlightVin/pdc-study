"""Learning-curve grid for study "arx" (owner instruction 2026-12-01 11:30). Run on a compute node; read-only on run data.

Rows: games. Columns: plain/mean, LayerNorm/mean, plain/upper-tail, LayerNorm/upper-tail behavior. Each panel overlays
C51, HL-Gauss and PDC (upper-tail panels: C51 and PDC only; HL-Gauss not applicable). X: training agent steps (0-50M,
identical everywhere). Y: raw mean-policy evaluation return, identical limits within each game's row. Thin lines:
individual seeds; thick line: mean of the two seeds, drawn ONLY when both seeds of that method x condition have finished
(TRAIN_DONE and EVAL_DONE). Runs still training are drawn as thin partial lines up to their last finished evaluation and
labelled "in progress"; nothing is extrapolated and incomplete seed sets are never averaged. Evaluation is always the
mean policy; "upper-tail" refers to the training behavior only. One grid per sticky setting (0.25 primary, 0).
Continuations (plain C51/HL-Gauss) take 0-10M from the read-only milestone tree, as analyze_arx.py does.

Usage: python -I curve_grid.py --manifest run_manifest.json --arx ARX_RUNS --ars ARS_RUNS --out DIR [--phase 1]
Writes DIR/curve_grid_sticky025.png, DIR/curve_grid_sticky000.png and DIR/curve_grid_status.json (per-panel status
and every plotted point).
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from analyze_arx import plt, GAMES, METHODS, LABEL, COLOR, STYLE, INK, INK2, M10, eval_points

COLS = (("plain", "mean", "plain network · mean behavior"),
        ("layernorm", "mean", "LayerNorm · mean behavior"),
        ("plain", "upper_tail", "plain network · upper-tail behavior"),
        ("layernorm", "upper_tail", "LayerNorm · upper-tail behavior"))
MODES = (("0.25", "025"), ("0.00", "000"))


def run_curves(e, arx, ars):
    """Return (status, {mode: (x, y)}) for one manifest entry. status: finished | in_progress | not_started."""
    d = os.path.join(arx, e["run_id"])
    if not os.path.isdir(d):
        return "not_started", {}
    done = os.path.exists(os.path.join(d, "TRAIN_DONE")) and os.path.exists(os.path.join(d, "EVAL_DONE"))
    ev = eval_points(d)
    if e["kind"] == "continuation":
        for mode, pts in eval_points(os.path.join(ars, e["run_id"])).items():
            for step, rets in pts.items():
                if step <= M10:
                    ev.setdefault(mode, {})[step] = rets
    out = {}
    for mode, pts in ev.items():
        xs = sorted(pts)
        out[mode] = (np.array(xs, float), np.array([np.mean(pts[s]) for s in xs]))
    if not out:
        return "not_started", {}
    return ("finished" if done else "in_progress"), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--arx", required=True)
    ap.add_argument("--ars", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = [e for e in json.load(open(a.manifest))["runs"] if e["phase"] == a.phase]
    games = [g for g in GAMES if any(e["game"] == g for e in man)]
    R = {}
    for e in man:
        st, cv = run_curves(e, a.arx, a.ars)
        R[(e["game"], e["arch"], e["behavior"], e["method"], e["seed"])] = (st, cv)
    status = {"generated_from": a.arx, "panels": {}, "points": {}}
    for mode, tag in MODES:
        fig, axes = plt.subplots(len(games), len(COLS), figsize=(4.0 * len(COLS), 2.7 * len(games)), squeeze=False,
                                 sharex=True, sharey="row")
        for i, g in enumerate(games):
            for j, (arch, beh, title) in enumerate(COLS):
                ax = axes[i][j]
                notes = []
                for m in METHODS:
                    if beh == "upper_tail" and m == "hlgauss":
                        continue
                    seeds = [(s, R.get((g, arch, beh, m, s))) for s in (1, 2)]
                    seeds = [(s, v) for s, v in seeds if v is not None]
                    if not seeds:
                        continue
                    sts = [v[0] for _, v in seeds]
                    for s, (st, cv) in seeds:
                        if mode in cv:
                            x, y = cv[mode]
                            ax.plot(x / 1e6, y, color=COLOR[m], lw=0.8, alpha=0.5, ls=STYLE[m])
                            status["points"][f"{g}|{arch}|{beh}|{m}|s{s}|{mode}"] = {"status": st, "x": x.tolist(),
                                                                                     "y": y.tolist()}
                    complete = len(seeds) == 2 and all(t == "finished" for t in sts)
                    if complete:
                        cs = [v[1][mode] for _, v in seeds]
                        common = sorted(set(cs[0][0].tolist()) & set(cs[1][0].tolist()))
                        mean = [np.mean([y[list(x).index(p)] for x, y in cs]) for p in common]
                        ax.plot(np.array(common) / 1e6, mean, color=COLOR[m], lw=2.0, ls=STYLE[m])
                    else:
                        reach = []
                        for s, (st, cv) in seeds:
                            if st == "finished":
                                reach.append(f"s{s} done")
                            elif mode in cv:
                                reach.append(f"s{s} {cv[mode][0][-1] / 1e6:.1f}M")
                            else:
                                reach.append(f"s{s} not started")
                        notes.append(f"{LABEL[m]} in progress ({', '.join(reach)}); no mean")
                    status["panels"][f"{g}|{arch}|{beh}|{m}|{mode}"] = {"seeds": dict((f"s{s}", v[0]) for s, v in seeds),
                                                                       "mean_drawn": complete}
                if beh == "upper_tail":
                    notes.append("HL-Gauss: not applicable")
                if notes:
                    ax.text(0.02, 0.98, "\n".join(notes), transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
                            color=INK2)
                ax.set_xlim(0, 50)
                if i == 0:
                    ax.set_title(title, color=INK, fontsize=9.5)
                if j == 0:
                    ax.set_ylabel(f"{g}\nevaluation return (raw)", color=INK)
                if i == len(games) - 1:
                    ax.set_xlabel("training agent steps (M)")
        hs = [plt.Line2D([], [], color=COLOR[m], ls=STYLE[m], lw=2) for m in METHODS]
        hs += [plt.Line2D([], [], color=INK2, lw=0.8, alpha=0.6), plt.Line2D([], [], color=INK2, lw=2)]
        fig.subplots_adjust(top=0.90, hspace=0.25, wspace=0.08)
        fig.suptitle(f"Mean-policy evaluation return, sticky {mode}", y=0.985, color=INK)
        fig.legend(hs, [LABEL[m] for m in METHODS] + ["single seed", "mean of 2 finished seeds"], loc="upper center",
                   ncol=5, bbox_to_anchor=(0.5, 0.965), frameon=False)
        fig.savefig(os.path.join(a.out, f"curve_grid_sticky{tag}.png"))
        plt.close(fig)
    json.dump(status, open(os.path.join(a.out, "curve_grid_status.json"), "w"))
    n = {k: sum(1 for v in status["panels"].values() if v["mean_drawn"] == k) for k in (True, False)}
    print("panels with mean", n[True], "without (incomplete)", n[False])


if __name__ == "__main__":
    main()
