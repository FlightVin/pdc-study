"""H6 score ladder (report 01 §12): evaluation HNS IQM per anchor at each evaluation step, with stratified-bootstrap
95 % intervals, and differences between anchors. Standalone (json, random, statistics only).

Usage: python3 -I h6_scores.py <results_dir> [step ...]
Reads <results_dir>/pmt-final-<name>-s<seed>/*/eval.jsonl for seeds 1-3. IQM = 25 % trimmed mean of the pooled
(game x seed) scores, as report 01 §8.1. Bootstrap: within each game, resample the seeds with replacement (5,000 draws,
random seed = the recipe's index in NAMES, so recipes are resampled independently; fixed 2026-11-23 after audit). A difference A - B resamples A and B independently.
"""
import glob
import json
import random
import sys

NAMES = ["c51", "c51-lr1e-4", "twohot", "hl", "pdc-hl-c51", "c51-precond", "qr", "pdc-mse-qr"]
SEEDS = (1, 2, 3)


def load(root, name, step):
    """{seed: [26 HNS]} for the seeds that have an evaluation at `step`."""
    out = {}
    for s in SEEDS:
        fs = glob.glob(f"{root}/pmt-final-{name}-s{s}/*/eval.jsonl")
        if not fs:
            continue
        for line in open(fs[0]):
            d = json.loads(line)
            if d.get("step") == step and d.get("kind", "eval") == "eval":
                out[s] = [float(x) for x in d["hns"]]
    return out


def iqm(xs):
    xs = sorted(xs)
    n = len(xs)
    lo, hi = n // 4, n - n // 4
    return sum(xs[lo:hi]) / (hi - lo)


def pooled(runs):
    return [x for r in runs for x in r]


def boot(runs, rng, B=5000):
    """runs: list of per-seed lists (26 games each). Returns B bootstrap IQMs."""
    G = len(runs[0])
    out = []
    for _ in range(B):
        xs = []
        for g in range(G):
            for _ in range(len(runs)):
                xs.append(runs[rng.randrange(len(runs))][g])
        out.append(iqm(xs))
    return out


def ci(v):
    v = sorted(v)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def main(root, steps):
    for step in steps:
        data = {n: load(root, n, step) for n in NAMES}
        data = {n: d for n, d in data.items() if d}
        print(f"\n## step {step}")
        print("| anchor | seeds | IQM [95 % CI] | per seed |")
        print("|---|---|---|---|")
        bs = {}
        for n, d in data.items():
            runs = [d[s] for s in sorted(d)]
            rng = random.Random(NAMES.index(n))  # one generator per recipe: A and B are resampled independently
            bs[n] = boot(runs, rng)
            lo, hi = ci(bs[n])
            print(f"| {n} | {len(runs)} | {iqm(pooled(runs)):.3f} [{lo:.3f}, {hi:.3f}] | "
                  f"{', '.join(f'{iqm(r):.3f}' for r in runs)} |")
        pairs = [("c51", "c51-lr1e-4"), ("c51-lr1e-4", "hl"), ("c51-lr1e-4", "twohot"), ("twohot", "hl"),
                 ("pdc-hl-c51", "hl"), ("c51-lr1e-4", "pdc-hl-c51"), ("c51", "hl")]
        print("\n| difference | Δ IQM [95 % CI] | games A > B (seed means) |")
        print("|---|---|---|")
        for a, b in pairs:
            if a not in data or b not in data:
                continue
            ra = [data[a][s] for s in sorted(data[a])]
            rb = [data[b][s] for s in sorted(data[b])]
            d0 = iqm(pooled(ra)) - iqm(pooled(rb))
            dv = [x - y for x, y in zip(bs[a], bs[b])]
            lo, hi = ci(dv)
            ma = [sum(r[g] for r in ra) / len(ra) for g in range(26)]
            mb = [sum(r[g] for r in rb) / len(rb) for g in range(26)]
            wins = sum(x > y for x, y in zip(ma, mb))
            print(f"| {a} − {b} | {d0:+.3f} [{lo:+.3f}, {hi:+.3f}] | {wins} / 26 |")


if __name__ == "__main__":
    st = [int(x) for x in sys.argv[2:]] or [25000, 50000, 75000, 100000]
    main(sys.argv[1], st)
