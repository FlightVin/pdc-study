"""PDC decision tree (report §3, below the table between Figures 3 and 4).

Usage: .venv-analysis/bin/python analysis/pdc_heads.py <results_root> <out_dir>
Input: the same runs as analysis/analyze.py (Step 2 = algo "dqn", stack 4, sticky 0.25, status "complete").
For each PDC base loss (pdc-hlg-* = HL-Gauss base, pdc-mse-* = MSE base) it pairs runs of the same game and seed:
  level loss: pdc-<b>-c51-<h> − pdc-<b>-qr-<h>   (does C51 beat QR? per acting head h, and pooled)
  acting head: pdc-<b>-<l>-rand − pdc-<b>-<l>-base   (does the random head beat the base head? per level loss l)
  base loss: pdc-hlg-<l>-<h> − pdc-mse-<l>-<h>   (root of the tree; the same pairs as Figure 4's base-loss row)
Score: training return over the last 10 % of agent steps (score_last10), as HNS; this is the primary read, as in
the table above Figure 4. The evaluation read (eval_greedy) is computed as a secondary read.
Test: exact two-sided sign test on the pairs (ties dropped), H0: each direction has probability 1/2.
Output: pdc_tree.json (all counts, means, p-values) and fig_pdc_tree.png.
"""
import json
import os
import sys
from math import comb

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import INK, INK2, hns, load  # noqa: E402

GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
BASES = [("hlg", "HL-Gauss base"), ("mse", "MSE base")]


def sign_p(k, n):
    """Exact two-sided sign test: k positive of n non-tied pairs."""
    if n == 0:
        return None
    lo = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    hi = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * min(lo, hi))


def pairs(A, read, a1, a0):
    """Paired differences (a1 − a0) in HNS and in raw score, same game and seed."""
    out = []
    for g in GAMES:
        for s in sorted({r["seed"] for r in A}):
            x1 = [r.get(read) for r in A if (r["arm"], r["game"], r["seed"]) == (a1, g, s)]
            x0 = [r.get(read) for r in A if (r["arm"], r["game"], r["seed"]) == (a0, g, s)]
            if x1 and x0 and x1[0] is not None and x0[0] is not None:
                out.append(dict(game=g, seed=s, a1=a1, a0=a0, raw=x1[0] - x0[0], hns=hns(g, x1[0]) - hns(g, x0[0])))
    return out


def summ(P):
    pos = sum(p["hns"] > 0 for p in P)
    neg = sum(p["hns"] < 0 for p in P)
    d = dict(n=len(P), pos=pos, neg=neg, ties=len(P) - pos - neg, p=sign_p(pos, pos + neg),
             mean_hns=float(np.mean([p["hns"] for p in P])) if P else None)
    d["per_game"] = {}
    for g in GAMES:
        Q = [p for p in P if p["game"] == g]
        if Q:
            qp, qn = sum(p["hns"] > 0 for p in Q), sum(p["hns"] < 0 for p in Q)
            d["per_game"][g] = dict(n=len(Q), pos=qp, neg=qn, p=sign_p(qp, qp + qn),
                                    mean_hns=float(np.mean([p["hns"] for p in Q])),
                                    mean_raw=float(np.mean([p["raw"] for p in Q])))
    return d


def analyse(A, read):
    res = {}
    P = [p for l in ("c51", "qr") for h in ("base", "rand") for p in pairs(A, read, f"pdc-hlg-{l}-{h}", f"pdc-mse-{l}-{h}")]
    res["base: hlg − mse"] = summ(P)
    for b, _ in BASES:
        lev = {h: pairs(A, read, f"pdc-{b}-c51-{h}", f"pdc-{b}-qr-{h}") for h in ("base", "rand")}
        res[f"{b} | level: c51 − qr"] = summ(lev["base"] + lev["rand"])
        for h in ("base", "rand"):
            res[f"{b} | level: c51 − qr | head {h}"] = summ(lev[h])
        hd = {l: pairs(A, read, f"pdc-{b}-{l}-rand", f"pdc-{b}-{l}-base") for l in ("c51", "qr")}
        res[f"{b} | head: rand − base"] = summ(hd["c51"] + hd["qr"])
        for l in ("c51", "qr"):
            res[f"{b} | head: rand − base | level {l}"] = summ(hd[l])
    res["_pairs_sample"] = pairs(A, read, "pdc-hlg-c51-rand", "pdc-hlg-c51-base")
    return res


def verdict(d):
    """The report's rule: one direction in >= 10/12, 5/6 or 3/3 pairs (20/24 for 24 pairs, the same 5/6 share)."""
    need = {12: 10, 6: 5, 3: 3, 24: 20, 48: 40}.get(d["n"], int(np.ceil(5 * d["n"] / 6)))
    return "+" if d["pos"] >= need else "−" if d["neg"] >= need else "0"


# Verdict text under each node (written from the counts printed by main(); checked against pdc_tree.json).
REC = {
    "root": "→ HL-Gauss base (Qbert 9/12, Asterix 8/12: no clear effect there)",
    "hlg": "→ C51 levels (Qbert 3/6: no clear effect there)",
    "mse": "→ QR levels (24/24, every game)",
    "hlg/c51": "no clear effect: either head",
    "hlg/qr": "depends on the game: random head on\nQ, S, A (9/9); base head on Breakout (0/3)",
    "mse/c51": "→ random head (12/12),\nbut this branch loses to QR levels",
    "mse/qr": "no clear effect: either head",
}


def fig_tree(plt, R, out):
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(12, 6.0))
    ax.set_xlim(0, 12); ax.set_ylim(0.85, 6.9); ax.axis("off")
    FILL = {"+": "#e6f4ec", "−": "#fbe9e4", "0": "#f2f1ed"}

    def gtxt(d):            # per-game wins, in the report's game order
        return "   ".join(f"{g[0]} {d['per_game'][g]['pos']}/{d['per_game'][g]['n']}" for g in GAMES if g in d["per_game"])

    def box(x, y, w, h, title, d, rec):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=FILL[verdict(d)], ec=INK2, lw=1))
        p = d["p"]
        ptxt = f"sign test p = {p:.3f}" if p >= 0.001 else "sign test p < 0.001"
        ax.text(x, y + h / 2 - 0.1, title, ha="center", va="top", fontsize=8.2, color=INK, fontweight="bold")
        ax.text(x, y + 0.08, f"{d['pos']}/{d['n']} pairs > 0 ({ptxt})", ha="center", va="center", fontsize=7.8, color=INK)
        ax.text(x, y - 0.17, gtxt(d), ha="center", va="center", fontsize=7.4, color=INK2)
        ax.text(x, y - h / 2 - 0.08, rec, ha="center", va="top", fontsize=7.6, color=INK, style="italic")

    def edge(x0, y0, x1, y1, lab):
        ax.plot([x0, x1], [y0, y1], color=INK2, lw=1)
        ax.text((x0 + x1) / 2 + (0.12 if x1 > x0 else -0.12), (y0 + y1) / 2, lab, ha="left" if x1 > x0 else "right",
                va="center", fontsize=8, color=INK2)

    box(6, 6.25, 4.4, 0.95, "1. Base loss: HL-Gauss − MSE", R["base: hlg − mse"], REC["root"])
    for bi, (b, bname) in enumerate(BASES):
        xb = 3 if bi == 0 else 9
        edge(6 + (-1.2 if bi == 0 else 1.2), 5.55, xb, 4.85, bname)
        box(xb, 4.35, 4.4, 0.95, "2. Level loss: C51 − QR", R[f"{b} | level: c51 − qr"], REC[b])
        for li, l in enumerate(("c51", "qr")):
            xl = xb - 1.45 + 2.9 * li
            edge(xb + (-0.9 if li == 0 else 0.9), 3.6, xl, 2.95, f"{l.upper()} levels")
            box(xl, 2.45, 2.75, 0.95, "3. Acting head: random − base", R[f"{b} | head: rand − base | level {l}"],
                REC[f"{b}/{l}"])
    ax.text(0.05, 0.9, "Each box compares two PDC variants on pairs of runs with the same game and seed; the count is "
            "the pairs where the first-named variant has the higher training return (HNS).\nPer-game counts: B Breakout, "
            "Q Qbert, S Seaquest, A Asterix. Fill: green = the first-named variant wins by the report's rule (≥ 10/12, "
            "5/6 or 3/3 pairs; 20/24, 40/48);\nred = it loses by that rule; grey = no clear effect. Exact two-sided sign "
            "test over all pairs of the box. Italic: what the counts support.", fontsize=7.5, color=INK2, va="bottom")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_pdc_tree.png"), dpi=140)
    plt.close(fig)


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    runs = [r for r in load(root) if r["game"] != "Pong"]
    A = [r for r in runs if r["algo"] == "dqn" and r["status"] == "complete" and r["stack"] == 4 and r["sticky"] == 0.25]
    res = dict(primary_read="score_last10 (training return, HNS)", test="exact two-sided sign test, ties dropped",
               training=analyse(A, "score_last10"), eval_greedy=analyse(A, "eval_greedy"))
    json.dump(res, open(os.path.join(out, "pdc_tree.json"), "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_tree(plt, res["training"], out)
    for read in ("training", "eval_greedy"):
        print(f"== {read}")
        for k, d in res[read].items():
            if k.startswith("_"):
                continue
            pg = "  ".join(f"{g[:2]} {v['pos']}/{v['n']} {v['mean_hns']:+.3f} (raw {v['mean_raw']:+.1f})"
                           for g, v in d["per_game"].items())
            print(f"{k:42s} {d['pos']:2d}/{d['n']:2d} neg {d['neg']:2d} p={d['p']:.4f} mean {d['mean_hns']:+.3f} | {pg}")


if __name__ == "__main__":
    main()
