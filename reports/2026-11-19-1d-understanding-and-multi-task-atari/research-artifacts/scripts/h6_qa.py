"""H6 action-value diagnostic summary (report 01 §12). Standalone (json, statistics only).

Usage: python3 -I h6_qa.py <results_dir>
Reads <results_dir>/pmt-qa-<name>-s<seed>/*/qa/qa.json. Per network and head: median over the 26 games of
- agree: fraction of states where the head's best action equals the acting head's;
- regret: mean over states of Q(s, a_acting) - Q(s, a_head), in normalised return units (Q from rollouts);
- regret_best: mean over states of max_a Q(s, a) - Q(s, a_head) (includes the rollout-noise bias of the max, equal for
  every head of one network);
- err_dep / gt_sd: the head's action-dependent error (its error minus that error's mean over actions; sd over actions)
  divided by the true spread of Q over actions; below 1 the head can rank actions, above 1 its errors swamp the
  differences it must rank;
- spearman: rank correlation of the head's 18 means with the 18 true values, mean over states.
Then the mean over seeds of those medians; and the torso-feature srank / dormant fraction (pooled over games).
"""
import glob
import json
import statistics as st
import sys

NETS = ["pdc-hl-c51", "hl", "c51", "twohot", "c51-lr1e-4"]
KEYS = ("agree", "regret_vs_acting", "regret_vs_best", "dep_ratio", "spearman", "pred_gap", "err_offset")


def load(root, name, seed):
    fs = glob.glob(f"{root}/pmt-qa-{name}-s{seed}/qa/qa.json") + glob.glob(f"{root}/pmt-qa-{name}-s{seed}/*/qa/qa.json")
    return json.load(open(fs[0])) if fs else None


def per_head(js):
    heads = js["meta"]["heads"]
    out = {}
    for h in heads:
        vals = {k: [] for k in KEYS}
        for g, d in js["games"].items():
            x = d[h]
            vals["agree"].append(x["agree"])
            vals["regret_vs_acting"].append(x["regret_vs_acting"])
            vals["regret_vs_best"].append(x["regret_vs_best"])
            vals["dep_ratio"].append(x["err_action_sd"] / max(d["gt_action_sd"], 1e-9))
            vals["spearman"].append(x["spearman"])
            vals["pred_gap"].append(x["pred_gap"])
            vals["err_offset"].append(x["err_offset"])
        out[h] = {k: st.median(v) for k, v in vals.items()}
    return out


def main(root):
    for name in NETS:
        runs = {s: load(root, name, s) for s in (1, 2, 3)}
        runs = {s: j for s, j in runs.items() if j}
        if not runs:
            continue
        ph = {s: per_head(j) for s, j in runs.items()}
        heads = runs[min(runs)]["meta"]["heads"]
        print(f"\n## {name} (seeds {sorted(runs)}; medians over 26 games, then mean over seeds)")
        print("| head | agree with acting | regret vs acting | regret vs best | action-dep. error / true action sd | "
              "Spearman | predicted top-2 gap | mean offset |")
        print("|---|---|---|---|---|---|---|---|")
        for h in heads:
            m = {k: st.mean(ph[s][h][k] for s in ph) for k in KEYS}
            print(f"| {h} | {m['agree']:.3f} | {m['regret_vs_acting']:+.4f} | {m['regret_vs_best']:.4f} | "
                  f"{m['dep_ratio']:.2f} | {m['spearman']:.3f} | {m['pred_gap']:.4f} | {m['err_offset']:+.3f} |")
        gt = [st.median(d["gt_action_sd"] for d in j["games"].values()) for j in runs.values()]
        print(f"true action sd (median over games, mean over seeds): {st.mean(gt):.4f}")
        rep = [j["rep_pooled"] for j in runs.values()]
        print("representation (pooled over games): srank " + ", ".join(str(r["srank"]) for r in rep)
              + "; dormant " + ", ".join(f"{r['dormant']:.3f}" for r in rep)
              + "; feature norm " + ", ".join(f"{r['norm']:.1f}" for r in rep))


if __name__ == "__main__":
    main(sys.argv[1])
