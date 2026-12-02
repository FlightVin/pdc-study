"""For every within-condition method pair, game and measure (50M final score, 0-50M curve area, late-training mean),
report whether the difference has the same sign for both seeds and both sticky settings. Source: analysis/tables/summary.csv.
Usage: python3 consistency_all_measures.py > analysis/tables/consistency_all_measures.md"""
import csv, itertools
S = {(r["game"], r["arch"], r["behavior"], r["method"], r["seed"], r["sticky"]): r for r in csv.DictReader(open("analysis/tables/summary.csv"))}
L = {"c51": "C51", "hlgauss": "HL-Gauss", "pdc": "PDC"}
print("| network | behavior | game | comparison | final 50M | curve area 0–50M | late-training mean |\n|---|---|---|---|---|---|---|")
for a, b, ms in (("plain", "mean", ("c51", "hlgauss", "pdc")), ("layernorm", "mean", ("c51", "hlgauss", "pdc")), ("plain", "upper_tail", ("c51", "pdc")), ("layernorm", "upper_tail", ("c51", "pdc"))):
    for x, y in itertools.combinations(ms, 2):
        for g in ("Breakout", "Qbert", "Seaquest", "Asterix"):
            cells = []
            for m in ("final50m_mean", "area_0_50m", "late_mean"):
                d = [float(S[(g, a, b, x, s, t)][m]) - float(S[(g, a, b, y, s, t)][m]) for s in "12" for t in ("0.25", "0.00")]
                cells.append(f"{L[x]} higher" if all(v > 0 for v in d) else f"{L[y]} higher" if all(v < 0 for v in d) else "—")
            print(f"| {a} | {b.replace('_', '-')} | {g} | {L[x]} vs {L[y]} | " + " | ".join(cells) + " |")
