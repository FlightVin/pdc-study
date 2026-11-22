"""Summarise the six harvested diagnostic tables (report 01 section 9). Standalone: csv + statistics only.

Usage: python3 -I diag_summary.py <results_dir>
Per-game values are the means over 100 states (columns *_mean). Returns are in units of each run's per-game G_bar,
so raw values compare only within one network; the ratios W1/sd_GT and |mean err|/sd_GT are scale-free.
Aggregates over the 26 games: median and interquartile range (p25-p75).
"""
import csv
import statistics as st
import sys

ANCH = ["pdc-hl-c51", "pdc-mse-qr", "hl", "qr", "c51", "c51-precond"]


def q(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def agg(xs):
    return f"{st.median(xs):.3f} [{q(xs, .25):.3f}, {q(xs, .75):.3f}]"


def load(root, a):
    with open(f"{root}/pmt-diag-{a}/diag/table.csv") as f:
        return list(csv.DictReader(f))


def main(root):
    print("## A. Acting head vs full-return GT (per game: mean over 100 states; median [IQR] over 26 games)")
    print("| network | head | judge | W1 | |mean err| | mean err | GT sd | W1/GT sd | |mean err|/GT sd | GT sd/10 (K=100 noise) | games with GT sd 0 (left out of ratios) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for a in ANCH:
        r = [x for x in load(root, a) if x["head"] in ("main", "base") and x["ref"] == "full"]
        assert len(r) == 26, (a, len(r))
        f = lambda k: [float(x[k]) for x in r]
        w1, am, me, sd = f("w1_mean"), f("abs_mean_err_mean"), f("mean_err_mean"), f("sd_b_mean")
        nz = [i for i, v in enumerate(sd) if v > 0]
        print(f"| {a} | {r[0]['head']} ({r[0]['kind']}) | {r[0]['judge']} | {agg(w1)} | {agg(am)} | {agg(me)} | {agg(sd)} | "
              f"{agg([w1[i] / sd[i] for i in nz])} | {agg([am[i] / sd[i] for i in nz])} | {agg([v / 10 for v in sd])} | {26 - len(nz)} |")
    print()
    for a in ("pdc-hl-c51", "pdc-mse-qr"):
        t = load(root, a)
        print(f"## B. {a}: level heads (median [IQR] over 26 games)")
        print("| level | W1 to own level-k GT | W1 to full GT | own-GT sd | W1(own)/W1(L1, own) | W1(own)/own-GT sd | games with W1(own) <= 1.2 x L1 |")
        print("|---|---|---|---|---|---|---|")
        g = lambda h, ref: {x["game"]: x for x in t if x["head"] == h and x["ref"] == ref}
        l1 = g("L1", "level")
        for k in range(1, 9):
            lv, fu = g(f"L{k}", "level"), g(f"L{k}", "full")
            games = sorted(lv)
            assert len(games) == 26
            w_own = [float(lv[x]["w1_mean"]) for x in games]
            w_full = [float(fu[x]["w1_mean"]) for x in games]
            sd_own = [float(lv[x]["sd_b_mean"]) for x in games]
            ratio = [float(lv[x]["w1_mean"]) / float(l1[x]["w1_mean"]) for x in games]
            n12 = sum(r <= 1.2 for r in ratio)
            nz = [i for i, v in enumerate(sd_own) if v > 0]
            print(f"| L{k} | {agg(w_own)} | {agg(w_full)} | {agg(sd_own)} | {agg(ratio)} | "
                  f"{agg([w_own[i] / sd_own[i] for i in nz])} ({len(nz)} games) | {n12} / 26 |")
        print()


if __name__ == "__main__":
    main(sys.argv[1])
