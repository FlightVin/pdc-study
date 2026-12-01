"""Analysis plan §2 item 4: (method difference)_LayerNorm − (method difference)_plain per game, seed and sticky mode,
from analyze_arx.py's data.json (paired 50M differences). Usage: python3 architecture_interaction.py > behavior/architecture_interaction.md"""
import json
d = json.load(open("analysis/data.json"))
P = {(p["game"], p["arch"], p["behavior"], p["comparison"]): p for p in d["paired"]}
print("| game | contrast | sticky 0.25 (s1 / s2) | sticky 0 (s1 / s2) | consistent |\n|---|---|---|---|---|")
for g in ("Breakout", "Qbert", "Seaquest", "Asterix"):
    for c in ("C51 − HL-Gauss", "PDC − HL-Gauss", "PDC − C51"):
        ln, pl = P[(g, "layernorm", "mean", c)], P[(g, "plain", "mean", c)]
        v = {(s, t): ln[f"final_s{s}_{t}"] - pl[f"final_s{s}_{t}"] for s in (1, 2) for t in ("0.25", "0.00")}
        sg = {x > 0 for x in v.values()}
        cons = ("yes, +" if sg == {True} else "yes, −") if len(sg) == 1 else "no"
        print(f"| {g} | ({c})_LayerNorm − ({c})_plain | {v[(1,'0.25')]:+,.1f} / {v[(2,'0.25')]:+,.1f} | {v[(1,'0.00')]:+,.1f} / {v[(2,'0.00')]:+,.1f} | {cons} |")
