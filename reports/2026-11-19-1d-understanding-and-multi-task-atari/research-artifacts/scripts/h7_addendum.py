"""H7 addendum to report 01: longer training (to 500k joint steps) and the sticky-off control (standard library only).

Usage: python3 -I h7_addendum.py <results_dir> <out_dir>
Reads evaluation logs:
- 0-100k: <results_dir>/pmt-final-<base>-s<seed>/*/eval.jsonl (the 100k runs H7 resumed from);
- 150k-500k: <results_dir>/pmt-h7-ext-<name>-s<seed>/*/eval.jsonl;
- sticky-off, 50k-500k from scratch: <results_dir>/pmt-h7-nosticky-<name>-s1/*/eval.jsonl.
Steps on the 50k grid only (pmt-final also has 25k and 75k; dropped for one grid).
Prints: an independent check of every stored hns_iqm (HNS recomputed from raw mean returns, IQM recomputed),
per-run tables, pooled IQM per design (26 games x seeds, as in report 01), readings (a), (b), (c), the noise mean
(450k and 500k), and the PDC per-head table at 500k. Writes fig_h7_curves.svg.
"""
import glob
import json
import os
import sys

REF = [(227.8, 7127.7), (5.8, 1719.5), (222.4, 742.0), (210.0, 8503.3), (14.2, 753.1), (2360.0, 37187.5), (0.1, 12.1),
       (1.7, 30.5), (811.0, 7387.8), (10780.5, 35829.4), (152.1, 1971.0), (0.0, 29.6), (65.2, 4334.7), (257.6, 2412.5),
       (1027.0, 30826.4), (29.0, 302.8), (52.0, 3035.0), (1598.0, 2665.5), (258.5, 22736.3), (307.3, 6951.6),
       (-20.7, 14.6), (24.9, 69571.3), (163.9, 13455.0), (11.5, 7845.0), (68.4, 42054.7), (533.4, 11693.2)]
GRID = list(range(50000, 500001, 50000))
# key, label, colour (same colours as report 01 figures), base expid, seeds with sticky on
DESIGNS = [("c51", "C51 (lr 1e-4)", "#6250d6", "c51-lr1e-4", [1, 2]),
           ("pdc-hl-c51", "PDC HL-Gauss + C51", "#eb6834", "pdc-hl-c51", [1, 3]),
           ("hl", "HL-Gauss", "#eda100", "hl", [1, 2])]
SURF, INK, MUTED, GRIDC = "#fcfcfb", "#1d1d1b", "#6b6b66", "#ececea"


def iqm(xs):
    xs = sorted(xs)
    n = len(xs)
    lo, hi = n // 4, n - n // 4
    return sum(xs[lo:hi]) / (hi - lo)


def hns(means):
    return [(m - r) / (h - r) for m, (r, h) in zip(means, REF)]


def load(root, pattern):
    f = glob.glob(f"{root}/{pattern}/*/eval.jsonl")
    assert len(f) == 1, (pattern, f)
    return [json.loads(l) for l in open(f[0])]


CHECKS = []


def rows_to_curve(rows, tag):
    out = {}
    for r in rows:
        if r.get("kind", "eval") != "eval" or r["step"] not in GRID:
            continue
        h = hns(r["mean"])
        CHECKS.append((tag, r["step"], abs(iqm(h) - r["hns_iqm"]), max(abs(a - b) for a, b in zip(h, r["hns"]))))
        out[r["step"]] = h
    return out


def curves(root):
    """{(key, sticky, seed): {step: [26 hns]}}"""
    c = {}
    for key, _, _, base, seeds in DESIGNS:
        for s in seeds:
            cur = rows_to_curve(load(root, f"pmt-final-{base}-s{s}"), f"{key} s{s} base")
            ext = load(root, f"pmt-h7-ext-{key}-s{s}")
            cur.update(rows_to_curve(ext, f"{key} s{s} ext"))
            c[(key, True, s)] = cur
    for key in ("c51", "hl"):
        c[(key, False, 1)] = rows_to_curve(load(root, f"pmt-h7-nosticky-{key}-s1"), f"{key} sticky-off")
    return c


def pooled(c, key, sticky, seeds, step):
    return iqm([x for s in seeds for x in c[(key, sticky, s)][step]])


def fmt(v):
    return f"{v:+.3f}"


def main(root, out):
    c = curves(root)
    bad = [x for x in CHECKS if x[2] > 5e-5 or x[3] > 1e-4]
    print(f"check: {len(CHECKS)} evaluations; stored hns_iqm vs recomputed from raw returns: "
          f"max |diff| {max(x[2] for x in CHECKS):.2e}; per-game max {max(x[3] for x in CHECKS):.2e}; mismatches {len(bad)}")
    for k, v in sorted(c.items()):
        missing = [t for t in GRID if t not in v]
        if missing:
            print("  MISSING", k, missing)

    print("\n## Per run: HNS IQM over 26 games")
    print("| run | " + " | ".join(f"{t // 1000}k" for t in GRID) + " | mean 450k+500k |")
    print("|---|" + "---|" * (len(GRID) + 1))
    for (key, sticky, s), v in sorted(c.items(), key=lambda z: (not z[0][1], z[0][0], z[0][2])):
        vals = [iqm(v[t]) for t in GRID]
        print(f"| {key} s{s}{'' if sticky else ' sticky-off'} | " + " | ".join(f"{x:.3f}" for x in vals) +
              f" | {(vals[-2] + vals[-1]) / 2:.3f} |")

    print("\n## Pooled IQM per design, sticky on (26 games x 2 seeds)")
    print("| design | " + " | ".join(f"{t // 1000}k" for t in GRID) + " | mean 450k+500k |")
    print("|---|" + "---|" * (len(GRID) + 1))
    P = {}
    for key, label, _, _, seeds in DESIGNS:
        P[key] = [pooled(c, key, True, seeds, t) for t in GRID]
        print(f"| {label} | " + " | ".join(f"{x:.3f}" for x in P[key]) + f" | {(P[key][-2] + P[key][-1]) / 2:.3f} |")

    cols = [100000, 200000, 300000, 400000, 450000, 500000]
    idx = [GRID.index(t) for t in cols]
    print("\n## Readings (differences in HNS IQM)")
    print("| comparison | " + " | ".join(f"{t // 1000}k" for t in cols) + " | mean 450k+500k |")
    print("|---|" + "---|" * (len(cols) + 1))

    def row(name, a, b):
        d = [a[i] - b[i] for i in range(len(GRID))]
        print(f"| {name} | " + " | ".join(fmt(d[i]) for i in idx) + f" | {fmt((d[-2] + d[-1]) / 2)} |")

    for s in (1, 2):
        row(f"(a) c51 − hl, seed {s}", [iqm(c[("c51", True, s)][t]) for t in GRID],
            [iqm(c[("hl", True, s)][t]) for t in GRID])
    row("(a) c51 − hl, pooled", P["c51"], P["hl"])
    row("(b) pdc − hl, pooled (pdc seeds 1, 3; hl seeds 1, 2)", P["pdc-hl-c51"], P["hl"])
    m = lambda key, seeds: [sum(iqm(c[(key, True, s)][t]) for s in seeds) / len(seeds) for t in GRID]
    row("(b) pdc − hl, mean of seed IQMs", m("pdc-hl-c51", [1, 3]), m("hl", [1, 2]))
    row("(c) sticky off: c51 − hl, seed 1", [iqm(c[("c51", False, 1)][t]) for t in GRID],
        [iqm(c[("hl", False, 1)][t]) for t in GRID])

    print("\n## PDC per-head evaluation at 500k (each level head acts alone; HNS IQM)")
    heads = {}
    for s in (1, 3):
        r = [x for x in load(root, f"pmt-h7-ext-pdc-hl-c51-s{s}") if x["step"] == 500000][-1]
        heads[s] = {k: hns(v["mean"]) for k, v in r["heads"].items()}
        heads[s]["base"] = hns(r["mean"])
        for k, v in r["heads"].items():
            CHECKS.append(("head", s, abs(iqm(heads[s][k]) - v["hns_iqm"]), 0))
    names = sorted(k for k in heads[1] if k != "base") + ["base"]
    print("| seed | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for s in (1, 3):
        print(f"| {s} | " + " | ".join(f"{iqm(heads[s][k]):.3f}" for k in names) + " |")
    print("| pooled | " + " | ".join(f"{iqm(heads[1][k] + heads[3][k]):.3f}" for k in names) + " |")
    print(f"check: per-head stored vs recomputed max |diff| {max(x[2] for x in CHECKS if x[0] == 'head'):.2e}")

    os.makedirs(out, exist_ok=True)
    svg(c, P, os.path.join(out, "fig_h7_curves.svg"))


def svg(c, P, path):
    w, h, pad_l, pad_r, pad_t, pad_b = 480, 300, 46, 150, 34, 34
    W, H = 2 * w + 20, h + 70
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Helvetica, Arial, sans-serif">', f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
         f'<text x="10" y="22" font-size="15" font-weight="600" fill="{INK}">Evaluation score to 500k steps (HNS IQM)</text>',
         f'<text x="10" y="40" font-size="11.5" fill="{MUTED}">Thin lines: individual seeds. Thick line: pooled IQM over '
         f'26 games × 2 seeds. Right panel: one seed, trained from scratch with sticky actions off.</text>']
    ymax = 1.0
    panels = [("Sticky actions on (resumed from 100k)", [(k, l, col, True, s) for k, l, col, _, s in DESIGNS]),
              ("Sticky actions off (seed 1)", [(k, l, col, False, [1]) for k, l, col, _, _ in DESIGNS if k != "pdc-hl-c51"])]
    for i, (title, items) in enumerate(panels):
        cx, cy = 10 + i * w, 52
        x0, x1, y0, y1 = cx + pad_l, cx + w - pad_r, cy + h - pad_b, cy + pad_t
        X = lambda t: x0 + (x1 - x0) * t / 500000
        Y = lambda v: y0 - (y0 - y1) * max(0.0, min(v, ymax)) / ymax
        for k in range(0, 11, 2):
            v = 0.1 * k
            o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{GRIDC}" stroke-width="1"/>')
            o.append(f'<text x="{x0 - 6}" y="{Y(v) + 4:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="end">{v:.1f}</text>')
        for t in (100000, 200000, 300000, 400000, 500000):
            o.append(f'<text x="{X(t):.1f}" y="{y0 + 15}" font-size="10.5" fill="{MUTED}" text-anchor="middle">{t // 1000}k</text>')
        o.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#b9b9b5" stroke-width="1"/>')
        o.append(f'<text x="{x0}" y="{cy + 20}" font-size="12.5" font-weight="600" fill="{INK}">{title}</text>')
        ends = []
        for key, label, col, sticky, seeds in items:
            if sticky:
                for s in seeds:
                    pts = " ".join(f"{X(t):.1f},{Y(iqm(c[(key, True, s)][t])):.1f}" for t in GRID)
                    o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-opacity="0.38" stroke-width="1.2" '
                             f'stroke-linejoin="round"/>')
                line = list(zip(GRID, P[key]))
            else:
                line = [(t, iqm(c[(key, False, 1)][t])) for t in GRID]
            pts = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in line)
            o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4" stroke-linejoin="round" '
                     f'stroke-linecap="round"/>')
            t, v = line[-1]
            o.append(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="4" fill="{col}" stroke="{SURF}" stroke-width="2"/>')
            ends.append((v, label, col))
        ly = y1 + 4   # legend to the right of the plot, sorted by the end value; text in ink
        for v, label, col in sorted(ends, reverse=True):
            o.append(f'<line x1="{x1 + 10}" y1="{ly}" x2="{x1 + 26}" y2="{ly}" stroke="{col}" stroke-width="2.4" stroke-linecap="round"/>')
            o.append(f'<text x="{x1 + 30}" y="{ly + 4}" font-size="11" fill="{INK}">{label.split(" (")[0]}</text>')
            o.append(f'<text x="{x1 + 30}" y="{ly + 18}" font-size="10.5" fill="{MUTED}">{v:.2f} at 500k</text>')
            ly += 36
    o.append('</svg>')
    with open(path, "w") as f:
        f.write("\n".join(o))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
