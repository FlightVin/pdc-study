"""Learning-curve figures for report 01 §5 (standard library only).

Usage: python3 -I curves.py <results_dir> <out_dir>
Reads <results_dir>/pmt-final-<name>-s<seed>/*/eval.jsonl and curve.jsonl for seeds 1-3 and writes SVG small multiples:
- fig_eval_curves.svg: evaluation HNS IQM at 25k, 50k, 75k, 100k steps; thin lines = individual seeds (IQM over 26
  games), thick line = pooled IQM over 26 games x 3 seeds (as in the report's tables);
- fig_train_curves.svg: training-return HNS IQM in 5,000-step windows (per game: mean raw return of the training
  episodes that ended in the window, weighted by count; a game with no episode in a window keeps its last value;
  then HNS and IQM over 26 games), same line encoding;
- fig_control_curves.svg: evaluation curves of the four designs of the learning-rate / target controls, overlaid.
Also prints a check: each run's last-10 % training IQM from the bins against its stored summary value.
"""
import glob
import json
import os
import sys

GAMES = ["Alien", "Amidar", "Assault", "Asterix", "BankHeist", "BattleZone", "Boxing", "Breakout", "ChopperCommand",
         "CrazyClimber", "DemonAttack", "Freeway", "Frostbite", "Gopher", "Hero", "Jamesbond", "Kangaroo", "Krull",
         "KungFuMaster", "MsPacman", "Pong", "PrivateEye", "Qbert", "RoadRunner", "Seaquest", "UpNDown"]
REF = [(227.8, 7127.7), (5.8, 1719.5), (222.4, 742.0), (210.0, 8503.3), (14.2, 753.1), (2360.0, 37187.5), (0.1, 12.1),
       (1.7, 30.5), (811.0, 7387.8), (10780.5, 35829.4), (152.1, 1971.0), (0.0, 29.6), (65.2, 4334.7), (257.6, 2412.5),
       (1027.0, 30826.4), (29.0, 302.8), (52.0, 3035.0), (1598.0, 2665.5), (258.5, 22736.3), (307.3, 6951.6),
       (-20.7, 14.6), (24.9, 69571.3), (163.9, 13455.0), (11.5, 7845.0), (68.4, 42054.7), (533.4, 11693.2)]

# name, label, colour (fixed categorical order; colour follows the design in every figure)
DESIGNS = [("c51", "C51 (lr 3e-4)", "#2a78d6"), ("pdc-hl-c51", "PDC HL-Gauss + C51", "#eb6834"),
           ("c51-precond", "Preconditioned C51", "#1baf7a"), ("hl", "HL-Gauss", "#eda100"),
           ("qr", "QR", "#e87ba4"), ("pdc-mse-qr", "PDC MSE + QR", "#008300"),
           ("c51-lr1e-4", "C51 (lr 1e-4)", "#6250d6"), ("twohot", "Two-hot", "#e34948")]
MAIN = DESIGNS[:6]
CONTROL = [DESIGNS[0], DESIGNS[6], DESIGNS[7], DESIGNS[3]]
SEEDS = (1, 2, 3)
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6b68", "#e4e4e1", "#fcfcfb"


def iqm(xs):
    xs = sorted(xs)
    n = len(xs)
    lo, hi = n // 4, n - n // 4
    return sum(xs[lo:hi]) / (hi - lo)


def hns(g, score):
    r, h = REF[g]
    return (score - r) / (h - r)


def run_dir(root, name, s):
    d = glob.glob(f"{root}/pmt-final-{name}-s{s}/*/eval.jsonl")
    return os.path.dirname(d[0]) if d else None


def eval_curve(d):
    out = {}
    for line in open(os.path.join(d, "eval.jsonl")):
        r = json.loads(line)
        if r.get("kind", "eval") == "eval":
            out[r["step"]] = [float(x) for x in r["hns"]]
    return out


def train_curve(d, window=5000):
    rows = [json.loads(l) for l in open(os.path.join(d, "curve.jsonl"))]
    last = [None] * 26
    out = {}
    acc = [[0.0, 0] for _ in range(26)]
    for r in rows:
        for g in range(26):
            if r["n"][g] and r["ret"][g] is not None:
                acc[g][0] += r["ret"][g] * r["n"][g]
                acc[g][1] += r["n"][g]
        if r["step"] % window == 0:
            for g in range(26):
                if acc[g][1]:
                    last[g] = acc[g][0] / acc[g][1]
            acc = [[0.0, 0] for _ in range(26)]
            if all(v is not None for v in last):
                out[r["step"]] = [hns(g, last[g]) for g in range(26)]
    return out


def last10(d):
    rows = [json.loads(l) for l in open(os.path.join(d, "curve.jsonl"))]
    acc = [[0.0, 0] for _ in range(26)]
    for r in rows:
        if r["step"] > 90000:
            for g in range(26):
                if r["n"][g] and r["ret"][g] is not None:
                    acc[g][0] += r["ret"][g] * r["n"][g]
                    acc[g][1] += r["n"][g]
    if not all(a[1] for a in acc):
        return None
    return iqm([hns(g, acc[g][0] / acc[g][1]) for g in range(26)])


def series(root, name, kind):
    """{seed: {step: [26 hns]}} for the seeds present."""
    out = {}
    for s in SEEDS:
        d = run_dir(root, name, s)
        if d:
            out[s] = eval_curve(d) if kind == "eval" else train_curve(d)
    return out


def summarise(per_seed):
    steps = sorted(set.intersection(*[set(v) for v in per_seed.values()]))
    seed_lines = {s: [(t, iqm(v[t])) for t in steps] for s, v in per_seed.items()}
    pooled = [(t, iqm([x for v in per_seed.values() for x in v[t]])) for t in steps]
    return seed_lines, pooled


# ------------------------------------------------------------------ SVG
def svg_panels(panels, title, path, ymax, xticks, ncol=3, w=300, h=210, overlay=False, note=""):
    """panels: list of (label, colour, seed_lines, pooled). overlay=True draws all in one panel."""
    pad_l, pad_r, pad_t, pad_b = 46, 14, 34, 34
    if overlay:
        ncol, rows = 1, 1
        w, h = 620, 330
    else:
        rows = -(-len(panels) // ncol)
    W, H = ncol * w + 20, rows * h + 64
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
         f'<text x="10" y="22" font-size="15" font-weight="600" fill="{INK}">{title}</text>']
    if note:
        o.append(f'<text x="10" y="40" font-size="11.5" fill="{MUTED}">{note}</text>')
    xmax = 100000
    groups = [panels] if overlay else [[p] for p in panels]
    for i, grp in enumerate(groups):
        cx, cy = 10 + (i % ncol) * w, 48 + (i // ncol) * h
        x0, x1, y0, y1 = cx + pad_l, cx + w - pad_r, cy + h - pad_b, cy + pad_t

        def X(t):
            return x0 + (x1 - x0) * t / xmax

        def Y(v):
            return y0 - (y0 - y1) * max(0.0, min(v, ymax)) / ymax

        for k in range(0, int(round(ymax / 0.1)) + 1):   # gridlines exactly at multiples of 0.1
            v = 0.1 * k
            o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
            o.append(f'<text x="{x0 - 6}" y="{Y(v) + 4:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="end">{v:.1f}</text>')
        for t in xticks:
            o.append(f'<text x="{X(t):.1f}" y="{y0 + 15}" font-size="10.5" fill="{MUTED}" text-anchor="middle">{t // 1000}k</text>')
        o.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#b9b9b5" stroke-width="1"/>')
        if not overlay:
            o.append(f'<text x="{x0}" y="{cy + 20}" font-size="12.5" font-weight="600" fill="{INK}">{grp[0][0]}</text>')
        for label, col, seed_lines, pooled in grp:
            for s, pts in seed_lines.items():
                d = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in pts)
                o.append(f'<polyline points="{d}" fill="none" stroke="{col}" stroke-opacity="0.38" stroke-width="1.2" '
                         f'stroke-linejoin="round" stroke-linecap="round"/>')
            d = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in pooled)
            o.append(f'<polyline points="{d}" fill="none" stroke="{col}" stroke-width="2.4" stroke-linejoin="round" '
                     f'stroke-linecap="round"/>')
            t, v = pooled[-1]
            o.append(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="4" fill="{col}" stroke="{SURF}" stroke-width="2"/>')
            if not overlay:
                o.append(f'<text x="{X(t) - 6:.1f}" y="{Y(v) - 9:.1f}" font-size="11" fill="{INK}" text-anchor="end">{v:.2f}</text>')
        if overlay:   # legend with values, text in ink, colour swatch beside it
            ends = sorted(((p[3][-1][1], p) for p in grp), key=lambda z: -z[0])
            for j, (v, (label, col, _, _)) in enumerate(ends):
                ly = y1 + 6 + j * 18
                o.append(f'<line x1="{x0 + 12}" y1="{ly}" x2="{x0 + 34}" y2="{ly}" stroke="{col}" stroke-width="2.4" stroke-linecap="round"/>')
                o.append(f'<text x="{x0 + 40}" y="{ly + 4}" font-size="11.5" fill="{INK}">{label}: {v:.2f} at 100k</text>')
    o.append('</svg>')
    with open(path, "w") as f:
        f.write("\n".join(o))


def main(root, out):
    os.makedirs(out, exist_ok=True)
    print("check: last-10% training IQM from curve bins vs stored summary")
    for name, _, _ in DESIGNS:
        for s in SEEDS:
            d = run_dir(root, name, s)
            if not d:
                continue
            stored = json.load(open(os.path.join(d, "summary.json"))).get("train_hns_iqm")
            mine = last10(d)
            print(f"  {name:12s} s{s}: bins {mine if mine is None else round(mine, 4)}  stored {stored}")
    ev = {n: summarise(series(root, n, "eval")) for n, _, _ in DESIGNS}
    tr = {n: summarise(series(root, n, "train")) for n, _, _ in MAIN}
    for n, (sl, pooled) in ev.items():
        print("eval", n, [(t, round(v, 3)) for t, v in pooled], "seed range at 100k",
              [round(p[-1][1], 3) for p in sl.values()])
    svg_panels([(l, c, *ev[n]) for n, l, c in MAIN], "Evaluation score during training (HNS IQM)",
               os.path.join(out, "fig_eval_curves.svg"), 0.7, [25000, 50000, 75000, 100000],
               note="Thin lines: individual seeds (IQM over 26 games). Thick line: pooled IQM over 26 games × 3 seeds; value at 100k.")
    svg_panels([(l, c, *tr[n]) for n, l, c in MAIN], "Training return during training (HNS IQM, 5,000-step windows)",
               os.path.join(out, "fig_train_curves.svg"), 0.7, [0, 25000, 50000, 75000, 100000],
               note="Thin lines: individual seeds. Thick line: pooled IQM over 26 games × 3 seeds; value at 100k.")
    svg_panels([(l, c, *ev[n]) for n, l, c in CONTROL], "Control experiments: evaluation score (HNS IQM)",
               os.path.join(out, "fig_control_curves.svg"), 0.6, [25000, 50000, 75000, 100000], overlay=True,
               note="All at lr 1e-4 except C51 (lr 3e-4). Thin lines: individual seeds; thick: pooled IQM.")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
