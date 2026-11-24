"""Explanatory figures for report 00 (standard library only).

Usage: python3 -I figs00.py <results_dir> <out_dir>
Reads <results_dir>/p1d-a-deep/deepA/deepA_decompose_main.json (exact fixed points and per-state errors, 10 seeds)
and <results_dir>/p1d-a-rollout/rollout/rollout_check.json, and writes:
- fig00_chain.svg: the chain task and the W1 of a point mass at the true mean, 0.9^(10 - s), per state (variant C);
- fig00_perstate_C.svg: per-state W1 of each base head in variant C: learned (total, with 95 % band over seeds),
  exact fixed point, and representation floor;
- fig00_rollout.svg: W1 of a K-rollout estimate against the exact law, by K, per variant, with the learned C51 error.
Prints checks: state means of the plotted per-state values against the report's Table 2.
"""
import json
import math
import os
import sys

INK, MUTED, GRID, SURF, AXIS = "#1f1f1e", "#6b6b68", "#e4e4e1", "#fcfcfb", "#b9b9b5"
BLUE, ORANGE, GREEN, AMBER = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
HEAD = "font-family=\"Helvetica, Arial, sans-serif\""


def svg_open(W, H, title, note=""):
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {HEAD}>',
         f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
         f'<text x="12" y="24" font-size="15" font-weight="600" fill="{INK}">{title}</text>']
    if note:
        o.append(f'<text x="12" y="42" font-size="11.5" fill="{MUTED}">{note}</text>')
    return o


def logy(v, lo, hi, y0, y1):
    v = max(v, lo)
    return y0 - (y0 - y1) * (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))


# ------------------------------------------------------------------ figure 1: the task
def fig_chain(out):
    W, H = 820, 360
    o = svg_open(W, H, "The chain task (variant C)",
                 "One action, move right; discount 0.9. A fair coin pays +1 or −1 on the move from state 10 to 11; all other rewards are 0.")
    x0, dx, yc = 40, 38, 92
    for s in range(20):
        cx = x0 + s * dx
        fill = "#dbe8f8" if s <= 10 else SURF
        o.append(f'<circle cx="{cx}" cy="{yc}" r="13" fill="{fill}" stroke="{AXIS}" stroke-width="1.2"/>')
        o.append(f'<text x="{cx}" y="{yc + 4}" font-size="10.5" fill="{INK}" text-anchor="middle">{s}</text>')
        if s < 19:
            o.append(f'<line x1="{cx + 13}" y1="{yc}" x2="{cx + dx - 15}" y2="{yc}" stroke="{AXIS}" stroke-width="1.2"/>')
    cx = x0 + 10.5 * dx
    o.append(f'<text x="{cx}" y="{yc - 22}" font-size="11.5" fill="{INK}" text-anchor="middle">coin: ±1</text>')
    o.append(f'<line x1="{cx}" y1="{yc - 18}" x2="{cx}" y2="{yc - 6}" stroke="{INK}" stroke-width="1.2"/>')
    o.append(f'<text x="{x0 + 19 * dx + 22}" y="{yc + 4}" font-size="11" fill="{MUTED}">exit</text>')
    # bar chart: W1 of a point mass at the mean = 0.9^(10 - s) for s <= 10
    y0, y1 = 330, 186
    for k in range(0, 6):
        v = 0.2 * k
        y = y0 - (y0 - y1) * v
        o.append(f'<line x1="{x0 - 16}" y1="{y:.1f}" x2="{x0 + 19 * dx + 14}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{x0 - 20}" y="{y + 4:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="end">{v:.1f}</text>')
    for s in range(20):
        v = 0.9 ** (10 - s) if s <= 10 else 0.0
        if v > 0:
            bx = x0 + s * dx - 9
            o.append(f'<path d="M{bx},{y0} L{bx},{y0 - (y0 - y1) * v + 4:.1f} Q{bx},{y0 - (y0 - y1) * v:.1f} {bx + 4},{y0 - (y0 - y1) * v:.1f} '
                     f'L{bx + 14},{y0 - (y0 - y1) * v:.1f} Q{bx + 18},{y0 - (y0 - y1) * v:.1f} {bx + 18},{y0 - (y0 - y1) * v + 4:.1f} L{bx + 18},{y0} Z" fill="{BLUE}"/>')
    o.append(f'<line x1="{x0 - 16}" y1="{y0}" x2="{x0 + 19 * dx + 14}" y2="{y0}" stroke="{AXIS}" stroke-width="1"/>')
    o.append(f'<text x="{x0 - 16}" y="{y1 - 44}" font-size="12" fill="{INK}">True return at state s: ±0.9^(10−s) with equal probability (s ≤ 10), 0 after the coin.</text>')
    o.append(f'<text x="{x0 - 16}" y="{y1 - 28}" font-size="11.5" fill="{MUTED}">Bars: W1 between the true return and a point mass at its mean (0) = 0.9^(10−s). '
             f'A mean-only head cannot do better.</text>')
    o.append(f'<text x="{x0 + 10 * dx}" y="{y0 - (y0 - y1) - 6:.1f}" font-size="11" fill="{INK}" text-anchor="middle">1.00</text>')
    o.append(f'<text x="{x0}" y="{y0 - (y0 - y1) * 0.3487 - 6:.1f}" font-size="11" fill="{INK}" text-anchor="middle">0.35</text>')
    o.append('</svg>')
    open(os.path.join(out, "fig00_chain.svg"), "w").write("\n".join(o))


# ------------------------------------------------------------------ figure 2: per-state decomposition
def fig_perstate(dec, out):
    heads = [("C/mse/k1", "MSE"), ("C/hlgauss/k1", "HL-Gauss"), ("C/c51/k1", "C51"),
             ("C/pc51/k1", "Preconditioned C51"), ("C/qr/k1", "QR, κ = 1"), ("C/qr/k0.01", "QR, κ = 0.01")]
    ncol, w, h = 3, 300, 230
    W, H = ncol * w + 24, 2 * h + 92
    o = svg_open(W, H, "Per-state error of each base head, variant C (W1 to the true return)",
                 "")
    # legend (text in ink, keys in colour)
    ly = 44
    o.append(f'<line x1="14" y1="{ly}" x2="36" y2="{ly}" stroke="{BLUE}" stroke-width="2.4" stroke-linecap="round"/>'
             f'<text x="42" y="{ly + 4}" font-size="11.5" fill="{INK}">learned head (mean of 10 seeds, 95 % band)</text>')
    o.append(f'<line x1="300" y1="{ly}" x2="322" y2="{ly}" stroke="{INK}" stroke-width="1.6" stroke-dasharray="5 3"/>'
             f'<text x="328" y="{ly + 4}" font-size="11.5" fill="{INK}">exact fixed point of its update</text>')
    o.append(f'<line x1="520" y1="{ly}" x2="542" y2="{ly}" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="1.5 3" stroke-linecap="round"/>'
             f'<text x="548" y="{ly + 4}" font-size="11.5" fill="{INK}">best representable distribution</text>')
    lo, hi = 1e-3, 2.0
    print("check per-state means (variant C): total / fixed point / floor")
    for i, (key, label) in enumerate(heads):
        r = dec["runs"][key]["per_state"]
        tot, tlo, thi = (r["e_tot"][0][0], r["e_tot"][1][0], r["e_tot"][2][0])
        fp, rep = r["e_fp"][0], r["e_rep"][0]
        print(f"  {label:20s} {sum(tot) / 20:.3f} / {sum(fp) / 20:.3f} / {sum(rep) / 20:.3f}")
        cx, cy = 12 + (i % ncol) * w, 60 + (i // ncol) * h
        x0, x1, y0, y1 = cx + 44, cx + w - 12, cy + h - 32, cy + 30

        def X(s):
            return x0 + (x1 - x0) * s / 19

        def Y(v):
            return logy(v, lo, hi, y0, y1)

        for v in (0.001, 0.01, 0.1, 1.0):
            o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
            o.append(f'<text x="{x0 - 5}" y="{Y(v) + 4:.1f}" font-size="10" fill="{MUTED}" text-anchor="end">{v:g}</text>')
        for s in (0, 5, 10, 15, 19):
            o.append(f'<text x="{X(s):.1f}" y="{y0 + 14}" font-size="10" fill="{MUTED}" text-anchor="middle">{s}</text>')
        # state 10: the last state before the coin, which is paid on the move from state 10 to 11
        o.append(f'<line x1="{X(10):.1f}" y1="{y1 - 4}" x2="{X(10):.1f}" y2="{y0}" stroke="{MUTED}" stroke-width="1.2" '
                 f'stroke-dasharray="2 3"/>')
        o.append(f'<text x="{X(10) + 3:.1f}" y="{y1 + 6}" font-size="9.5" fill="{MUTED}">state 10 (coin)</text>')
        o.append(f'<text x="{x0}" y="{cy + 18}" font-size="12.5" font-weight="600" fill="{INK}">{label}</text>')
        o.append(f'<text x="{x1}" y="{cy + 18}" font-size="10.5" fill="{MUTED}" text-anchor="end">state mean {sum(tot) / 20:.3f}</text>')
        # band (states 0..10 carry the signal; after the coin all errors are ~0 and drop off the log axis)
        band = [(X(s), Y(thi[s])) for s in range(20)] + [(X(s), Y(tlo[s])) for s in reversed(range(20))]
        o.append('<polygon points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in band) + f'" fill="{BLUE}" fill-opacity="0.18"/>')
        o.append('<polyline points="' + " ".join(f"{X(s):.1f},{Y(rep[s]):.1f}" for s in range(20)) +
                 f'" fill="none" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="1.5 3" stroke-linecap="round"/>')
        o.append('<polyline points="' + " ".join(f"{X(s):.1f},{Y(fp[s]):.1f}" for s in range(20)) +
                 f'" fill="none" stroke="{INK}" stroke-width="1.6" stroke-dasharray="5 3"/>')
        o.append('<polyline points="' + " ".join(f"{X(s):.1f},{Y(tot[s]):.1f}" for s in range(20)) +
                 f'" fill="none" stroke="{BLUE}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>')
        o.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="{AXIS}" stroke-width="1"/>')
    o.append(f'<text x="{W / 2}" y="{H - 10}" font-size="11" fill="{MUTED}" text-anchor="middle">state (log scale on the vertical axis; values below 0.001 are drawn at 0.001)</text>')
    o.append('</svg>')
    open(os.path.join(out, "fig00_perstate_C.svg"), "w").write("\n".join(o))


# ------------------------------------------------------------------ figure 3: rollout estimation error
def fig_rollout(roll, out):
    learned_c51 = {"C": 0.039, "S": 0.025, "G": 0.062, "T": 0.259}   # report Table 1 (learned C51 head, W1)
    V = [("C", "C (coin)", BLUE), ("S", "S (random transitions)", ORANGE), ("G", "G (Gaussian noise)", GREEN),
         ("T", "T (heavy-tailed noise)", AMBER)]
    W, H = 760, 380
    o = svg_open(W, H, "How accurately K rollouts estimate the return distribution",
                 "W1 between the empirical law of K rollouts and the exact law (state mean, 10 seeds). Diamonds (beside K = 100): error of the learned C51 head.")
    x0, x1, y0, y1 = 70, 480, 340, 64
    Ks, lo, hi = [25, 100, 400], 0.008, 1.5

    def X(k):
        return x0 + (x1 - x0) * (math.log10(k) - math.log10(20)) / (math.log10(500) - math.log10(20))

    def Y(v):
        return logy(v, lo, hi, y0, y1)

    for v in (0.01, 0.03, 0.1, 0.3, 1.0):
        o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{x0 - 6}" y="{Y(v) + 4:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="end">{v:g}</text>')
    for k in Ks:
        o.append(f'<text x="{X(k):.1f}" y="{y0 + 16}" font-size="10.5" fill="{MUTED}" text-anchor="middle">K = {k}</text>')
    o.append(f'<line x1="{X(100):.1f}" y1="{y1}" x2="{X(100):.1f}" y2="{y0}" stroke="{AXIS}" stroke-width="1" />')
    o.append(f'<text x="{X(100) + 4:.1f}" y="{y1 + 10}" font-size="10" fill="{MUTED}">Atari diagnostic: K = 100</text>')
    o.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="{AXIS}" stroke-width="1"/>')
    print("check rollout W1 at K = 100:", {v: round(roll[v]["100"]["w1_mean"], 3) for v, _, _ in V})
    for j, (v, label, col) in enumerate(V):
        pts = [(X(k), Y(roll[v][str(k)]["w1_mean"])) for k in Ks]
        o.append('<polyline points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) +
                 f'" fill="none" stroke="{col}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>')
        for a, b in pts:
            o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{col}" stroke="{SURF}" stroke-width="2"/>')
        yd = Y(learned_c51[v])
        xd = X(100) + 16
        o.append(f'<path d="M{xd},{yd - 6:.1f} L{xd + 6},{yd:.1f} L{xd},{yd + 6:.1f} L{xd - 6},{yd:.1f} Z" fill="{col}" stroke="{SURF}" stroke-width="1.5"/>')
        # legend at right, text in ink
        ly = 90 + j * 22
        o.append(f'<line x1="525" y1="{ly}" x2="547" y2="{ly}" stroke="{col}" stroke-width="2.4" stroke-linecap="round"/>'
                 f'<text x="553" y="{ly + 4}" font-size="11.5" fill="{INK}">{label}</text>')
    o.append(f'<text x="525" y="{90 + 4 * 22 + 8}" font-size="11" fill="{MUTED}">Each fourfold increase in K</text>')
    o.append(f'<text x="525" y="{90 + 4 * 22 + 24}" font-size="11" fill="{MUTED}">halves the error (1/√K), except</text>')
    o.append(f'<text x="525" y="{90 + 4 * 22 + 40}" font-size="11" fill="{MUTED}">under heavy tails (T).</text>')
    o.append(f'<text x="525" y="{90 + 4 * 22 + 64}" font-size="11" fill="{MUTED}">Where a diamond lies at or below</text>')
    o.append(f'<text x="525" y="{90 + 4 * 22 + 80}" font-size="11" fill="{MUTED}">the dot beside it, 100 rollouts are</text>')
    o.append(f'<text x="525" y="{90 + 4 * 22 + 96}" font-size="11" fill="{MUTED}">as noisy as the learned head or worse.</text>')
    o.append('</svg>')
    open(os.path.join(out, "fig00_rollout.svg"), "w").write("\n".join(o))


def main(root, out):
    os.makedirs(out, exist_ok=True)
    dec = json.load(open(os.path.join(root, "p1d-a-deep/deepA/deepA_decompose_main.json")))
    roll = json.load(open(os.path.join(root, "p1d-a-rollout/rollout/rollout_check.json")))
    fig_chain(out)
    fig_perstate(dec, out)
    fig_rollout(roll, out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
