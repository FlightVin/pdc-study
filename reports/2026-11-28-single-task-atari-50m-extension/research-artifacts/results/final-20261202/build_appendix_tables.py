"""Build the per-run appendix tables (A.1a, A.1b, A.2, A.4, A.5, A.6, A.7) from the final analysis outputs in this
directory. Pure formatting of CSV values; no new computation except seed means. Usage: python3 build_appendix_tables.py > appendix_tables.md"""
import csv

G = ["Breakout", "Qbert", "Seaquest", "Asterix"]
ML = {"c51": "C51", "hlgauss": "HL-Gauss", "pdc": "PDC"}
BL = {"mean": "mean", "upper_tail": "upper-tail"}
ORDER = [("plain", "mean"), ("plain", "upper_tail"), ("layernorm", "mean"), ("layernorm", "upper_tail")]


def n(x, nd=1):
    x = float(x)
    return f"{x:,.{nd}f}"


def sgn(x, nd=1):
    x = float(x)
    return f"{x:+,.{nd}f}"


S = list(csv.DictReader(open("analysis/tables/summary.csv")))
for mode, tag in (("0.25", "A.1a Per-run evaluation summary, sticky 0.25 (primary)"), ("0.00", "A.1b Per-run evaluation summary, sticky 0")):
    print(f"### {tag}\n")
    print("Final = mean of 100 episodes at 50M (± standard error over episodes). 10M = mean of 100 episodes (continuations: from the 10M milestone run). Area = trapezoidal area under the evaluation curve divided by the step span. Last 5M = mean (± standard deviation) of the 20 evaluation points from 45.25M to 50M.\n")
    print("| network | behavior | game | method | seed | 10M | 50M ± SE | area 0–50M | area 0–10M | area 10–50M | last 5M mean ± sd |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for arch, beh in ORDER:
        for g in G:
            for m in ("c51", "hlgauss", "pdc"):
                for s in ("1", "2"):
                    r = [x for x in S if (x["arch"], x["behavior"], x["game"], x["method"], x["seed"], x["sticky"]) == (arch, beh, g, m, s, mode)]
                    if not r:
                        continue
                    r = r[0]
                    print(f"| {arch} | {BL[beh]} | {g} | {ML[m]} | {s} | {n(r['at10m_mean'])} | {n(r['final50m_mean'])} ± {n(r['final50m_se'])} | "
                          f"{n(r['area_0_50m'])} | {n(r['area_0_10m'])} | {n(r['area_10_50m'])} | {n(r['late_mean'])} ± {n(r['late_sd'])} |")
    print()

P = list(csv.DictReader(open("analysis/tables/paired.csv")))
print("### A.2 Seed-matched method differences within each condition (50M score and 0–50M area)\n")
print("A difference is *consistent* when the 50M difference has the same sign for both seeds and both sticky modes.\n")
print("| network | behavior | game | comparison | 50M, sticky 0.25 (s1 / s2) | 50M, sticky 0 (s1 / s2) | area, sticky 0.25 (s1 / s2) | consistent |")
print("|---|---|---|---|---|---|---|---|")
for arch, beh in ORDER:
    for g in G:
        for p in P:
            if (p["arch"], p["behavior"], p["game"]) != (arch, beh, g):
                continue
            c = p["final_consistent"].replace("-", "−")
            print(f"| {arch} | {BL[beh]} | {g} | {p['comparison']} | {sgn(p['final_s1_0.25'])} / {sgn(p['final_s2_0.25'])} | "
                  f"{sgn(p['final_s1_0.00'])} / {sgn(p['final_s2_0.00'])} | {sgn(p['area_s1_0.25'])} / {sgn(p['area_s2_0.25'])} | {c} |")
print()

H = list(csv.DictReader(open("hns/hns_per_run.csv")))
print("### A.4 Human-normalized score per run (final 50M evaluation)\n")
print("HNS = (mean raw return − random) / (human − random), unclipped; reference values from DQN Zoo `atari_data.py` (commit 359945d): Breakout 1.7 / 30.5, Qbert 163.9 / 13,455.0, Seaquest 68.4 / 42,054.7, Asterix 210.0 / 8,503.3 (random / human).\n")
print("| network | behavior | game | method | HNS s1 / s2 (sticky 0.25) | seed mean | HNS s1 / s2 (sticky 0) | seed mean |")
print("|---|---|---|---|---|---|---|---|")
for arch, beh in ORDER:
    for g in G:
        for m in ("c51", "hlgauss", "pdc"):
            v = {(x["seed"], x["sticky"]): float(x["hns"]) for x in H if (x["arch"], x["behavior"], x["game"], x["method"]) == (arch, beh, g, m)}
            if not v:
                continue
            row = [f"| {arch} | {BL[beh]} | {g} | {ML[m]} "]
            for mode in ("0.25", "0.00"):
                a, b = v[("1", mode)], v[("2", mode)]
                row.append(f"| {a:.3f} / {b:.3f} | {(a + b) / 2:.3f} ")
            print("".join(row) + "|")
print()

I = list(csv.DictReader(open("hns/hns_iqm.csv")))
print("### A.5 IQM of HNS (original four games; 8 runs per cell = 4 games × 2 seeds; 2 lowest and 2 highest dropped)\n")
print("| network | behavior | method | sticky 0.25 | sticky 0 |\n|---|---|---|---|---|")
for arch, beh in ORDER:
    for m in ("c51", "hlgauss", "pdc"):
        v = {x["sticky"]: x for x in I if (x["game_set"], x["arch"], x["behavior"], x["method"]) == ("original4", arch, beh, m)}
        if not v:
            continue
        assert all(x["complete"] == "True" for x in v.values())
        print(f"| {arch} | {BL[beh]} | {ML[m]} | {float(v['0.25']['iqm_hns']):.3f} | {float(v['0.00']['iqm_hns']):.3f} |")
print()

B = list(csv.DictReader(open("behavior/behavior_counters.csv")))
print("### A.6 Behavior counters and coverage proxy (C51 and PDC runs)\n")
print("Changed share = fraction of greedy training actions where the upper-tail score chose a different action from the mean value. Coverage = mean number of distinct coarse screen cells visited per 250K-step window, over the windows from 40M to 50M (40 windows per run); the plain controls record coverage only from their move to the amendment code, so only this history-independent per-window measure is compared.\n")
print("| network | game | method | behavior | changed share s1 / s2 | coverage s1 / s2 |\n|---|---|---|---|---|---|")
for arch in ("plain", "layernorm"):
    for g in G:
        for m in ("C51", "PDC"):
            for beh in ("mean", "upper_tail"):
                v = {x["seed"]: x for x in B if (x["arch"], x["game"], x["method"], x["behavior"]) == (arch, g, m, beh)}
                if not v:
                    continue
                cs = " / ".join(f"{float(v[s]['changed_share']):.3f}" if v[s]["changed_share"] else "—" for s in ("1", "2"))
                cv = " / ".join(f"{float(v[s]['cov_cells_per_window_40_50m']):,.0f}" for s in ("1", "2"))
                print(f"| {arch} | {g} | {m} | {BL[beh]} | {cs} | {cv} |")
print()

T = list(csv.DictReader(open("cmp/comparison_per_game.csv")))
Q = list(csv.DictReader(open("cmp/comparison_iqm.csv")))
met = "training return, last 1M frames (eps 0.01, sticky 0.25)"
print("### A.7 Training return over the last 1M frames (behavior policy, ε 0.01, sticky 0.25; raw mean of 2 seeds [HNS])\n")
print("| network | behavior | method | Breakout | Qbert | Seaquest | Asterix | run-level IQM | game-level IQM |\n|---|---|---|---|---|---|---|---|---|")
for arch, beh in ORDER:
    for m in ("c51", "hlgauss", "pdc"):
        lab = f"ours {m} {arch} {beh}"
        rows = {x["game"]: x for x in T if x["label"] == lab and x["metric"].startswith("training")}
        if not rows:
            continue
        k = [x for x in Q if x["label"] == lab and x["metric"] == met][0]
        cells = " | ".join(f"{float(rows[g]['raw_mean']):,.1f} [{float(rows[g]['hns_mean']):.3f}]" for g in G)
        print(f"| {arch} | {BL[beh]} | {ML[m]} | {cells} | {float(k['iqm_run_level']):.3f} | {float(k['iqm_game_level']):.3f} |")
print()
