"""Remaining planned analyses for study "arx" (analysis plan §3-§5), over the 80 finished phase-1 runs.
Analysis only: reads run directories, writes summaries; never touches training code or run data.
Run on a compute node: python -I pending_analyses.py --manifest run_manifest.json --arx ARX --ars ARS --out DIR

Outputs (DIR/pending.json plus markdown tables):
 1. matched10m.md   — upper-tail minus mean-behavior at the matched 10M budget (100-episode evaluation; continuations'
                      10M evaluation from the read-only milestone tree), per game, architecture, method, seed, sticky.
 2. discovery.md    — discovery measures: distinct single-step raw reward values first seen by 10M and by 50M (from
                      first_reward_events where recorded from step 0, else "n/a"); running maximum single-step raw
                      reward from reward_stats.jsonl (all runs, 250K windows; continuations join the milestone ≤10M);
                      best training episode return by 10M and 50M.
                      "Discovery followed by sustained improvement" (plan §3), operationalized here (post hoc
                      definition, recorded in analysis_plan.md §7): an event is a 250K window in which the running
                      maximum single-step raw reward rises, at step t in [1M, 45M]. Pre level = mean evaluation return
                      (sticky 0.25) over the points in [t-2M, t). The event is followed by sustained improvement when
                      each of the five 1M blocks in (t, t+5M] has a mean evaluation return above the pre level.
                      Descriptive per run; never causal.
 3. mechanism.md    — upper-tail quantities over the last 5M training steps (train_diag ut/*; medians of the per-batch
                      medians): premium U - mu, premium / atom spacing, share of greedy decisions changed, mean-value
                      sacrifice of changed decisions, bonus / top-2 mean gap; training vs evaluation return.
 4. projection.md   — PDC level-4 projection error (mean |projected - preprojection mean|, preprojection mass outside
                      the support) and level-4 minus base mean, whole run and last 5M, with the behavior effect.
 5. diagnostics.md  — PDC trunk-gradient ratio and cosine (aux sum vs base, last 5M); probe feature effective rank and
                      action gap at 10M and 50M; LayerNorm near-zero-variance fraction (max over training) and final
                      gain medians; any non-finite flag.
"""
import argparse, glob, json, math, os
import numpy as np

M10, M50 = 10_000_000, 50_000_000


def jl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(x) for x in f if x.endswith("\n")]


def eval_curve(d, mode):
    out = {}
    for f in glob.glob(f"{d}/eval/eval-*-sticky{mode}.jsonl"):
        if not os.path.exists(f + ".DONE"):
            continue
        step = int(os.path.basename(f).split("-")[1])
        r = [x["return_raw"] for x in jl(f)]
        if r:
            out[step] = (float(np.mean(r)), len(r))
    return out


def merged_curve(e, arx, ars, mode):
    c = eval_curve(f"{arx}/{e['run_id']}", mode)
    if e["kind"] == "continuation":
        for s, v in eval_curve(f"{ars}/{e['run_id']}", mode).items():
            if s <= M10:
                c[s] = v
    return c


def merged_rows(e, arx, ars, rel, key):
    rows = jl(f"{arx}/{e['run_id']}/{rel}")
    if e["kind"] == "continuation":
        rows = [r for r in jl(f"{ars}/{e['run_id']}/{rel}") if r[key] <= M10] + [r for r in rows if r[key] > M10]
    return rows


def med(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.median(v)) if v else None


def mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else None


def fmt(x, nd=2):
    if x is None:
        return "n/a"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--arx", required=True)
    ap.add_argument("--ars", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = [e for e in json.load(open(a.manifest))["runs"] if e["phase"] == 1]
    assert len(man) == 80, len(man)
    by = {e["run_id"]: e for e in man}
    R = {}
    for e in man:
        rid, d = e["run_id"], f"{a.arx}/{e['run_id']}"
        assert os.path.exists(d + "/TRAIN_DONE") and os.path.exists(d + "/EVAL_DONE"), rid
        r = {"game": e["game"], "arch": e["arch"], "behavior": e["behavior"], "method": e["method"], "seed": e["seed"],
             "kind": e["kind"]}
        cv = {m: merged_curve(e, a.arx, a.ars, m) for m in ("0.25", "0.00")}
        r["eval10m"] = {m: cv[m].get(M10) for m in cv}
        r["eval50m"] = {m: cv[m].get(M50) for m in cv}
        # discovery
        cov = jl(d + "/metrics/coverage.jsonl")
        fre = None
        if cov and cov[-1].get("first_reward_events_started_env_step") == 0:
            ev = {float(k): v for k, v in cov[-1]["first_reward_events"].items()}
            fre = {"n10m": sum(1 for v in ev.values() if v <= M10), "n50m": len(ev),
                   "values": sorted(ev)}
        r["first_reward_events"] = fre
        rs = merged_rows(e, a.arx, a.ars, "metrics/reward_stats.jsonl", "env_steps")
        runmax, events, cur = [], [], -math.inf
        for x in sorted(rs, key=lambda x: x["env_steps"]):
            mx = x["agent_step"]["max"]
            if mx is not None and mx > cur:
                if cur > -math.inf:
                    events.append(x["env_steps"])
                cur = mx
            runmax.append((x["env_steps"], cur))
        r["maxreward_10m"] = max((v for s, v in runmax if s <= M10), default=None)
        r["maxreward_50m"] = cur if runmax else None
        r["n_rs_windows"] = len(rs)
        eps = merged_rows(e, a.arx, a.ars, "metrics/episodes.jsonl", "env_steps")
        r["best_train_10m"] = max((x["return_raw"] for x in eps if x["env_steps"] <= M10), default=None)
        r["best_train_50m"] = max((x["return_raw"] for x in eps), default=None)
        r["train_last1m"] = mean([x["return_raw"] for x in eps if 49_750_000 < x["env_steps"] <= M50])
        c = cv["0.25"]; steps = sorted(c)
        sus = []
        for t in events:
            if not (1_000_000 <= t <= 45_000_000):
                continue
            pre = [c[s][0] for s in steps if t - 2_000_000 <= s < t]
            blocks = [[c[s][0] for s in steps if t + k * 1_000_000 < s <= t + (k + 1) * 1_000_000] for k in range(5)]
            if not pre or any(not b for b in blocks):
                continue
            p = float(np.mean(pre))
            sus.append({"t": t, "pre": p, "post5m": float(np.mean(sum(blocks, []))),
                        "sustained": all(float(np.mean(b)) > p for b in blocks)})
        r["events"] = sus
        # mechanism, projection, diagnostics from train_diag
        td = jl(d + "/metrics/train_diag.jsonl")
        late = [x for x in td if x.get("env_steps", 0) > 45_000_000]
        q = lambda rows, k, i: [x[k][i] for x in rows if isinstance(x.get(k), list) and len(x[k]) > i and x[k][i] is not None]
        sc = lambda rows, k: [x[k] for x in rows if isinstance(x.get(k), (int, float))]
        r["ut_late"] = None
        if any("ut/premium_q" in x for x in late):
            r["ut_late"] = {"premium_med": med(q(late, "ut/premium_q", 3)),
                            "premium_over_spacing_med": med(q(late, "ut/premium_over_spacing_q", 3)),
                            "frac_changed": mean(sc(late, "ut/frac_changed")),
                            "sacrifice_changed": mean(sc(late, "ut/sacrifice_changed_mean")),
                            "bonus_over_gap_med": med(q(late, "ut/bonus_over_top2_gap_q", 3)),
                            "mean_gap_med": med(q(late, "ut/mean_gap_q", 3)),
                            "n_rows": len([x for x in late if "ut/premium_q" in x])}
        r["proj4"] = None
        if e["method"] == "pdc":
            k = "pdc/level4/"
            r["proj4"] = {"proj_abs_all": mean(sc(td, k + "proj_change_abs_mean")),
                          "proj_abs_late": mean(sc(late, k + "proj_change_abs_mean")),
                          "pre_out_all": mean([x[k + "pre_mass_above"] + x[k + "pre_mass_below"] for x in td
                                               if isinstance(x.get(k + "pre_mass_above"), (int, float))
                                               and isinstance(x.get(k + "pre_mass_below"), (int, float))]),
                          "minus_base_late": mean(sc(late, k + "minus_base_mean")),
                          "n_rows": len(sc(td, k + "proj_change_abs_mean"))}
            hv = [x for x in late if "heavy/pdc/trunk_grad_ratio/aux_sum" in x]
            r["pdc_trunk"] = {"ratio": mean(sc(hv, "heavy/pdc/trunk_grad_ratio/aux_sum")),
                              "cos": mean(sc(hv, "heavy/pdc/trunk_grad_cos/aux_sum")), "n": len(hv)}
        nf = [x.get(k) for x in td for k in ("nonfinite/grads", "nonfinite/loss_inputs", "nonfinite/params")]
        r["nonfinite_any"] = any(bool(v) for v in nf if v is not None)
        r["td_rows"] = len(td); r["td_first_step"] = td[0].get("env_steps") if td else None
        pr = {}
        for s in (M10, M50):
            f = f"{d}/probe/probe-{s:010d}.json"
            if e["kind"] == "continuation" and s == M10:
                f = f"{a.ars}/{rid}/probe/probe-{s:010d}.json"
            if os.path.exists(f):
                p = json.load(open(f))
                pr[str(s)] = {"rank": (p.get("fc_cov") or {}).get("effective_rank"), "action_gap": p.get("action_gap_mean")}
        r["probe"] = pr
        if e["arch"] == "layernorm":
            pf = sorted(glob.glob(d + "/probe/probe-*.json"))
            nz = []
            for f in pf[::4]:
                p = json.load(open(f))
                nz += [p.get(f"ln/{l}/near_zero_var_frac") for l in ("ln1", "ln2", "ln3", "ln_fc")]
            last = json.load(open(pf[-1]))
            r["ln"] = {"near_zero_var_max": max((x for x in nz if x is not None), default=None),
                       "gain_med_final": {l: (last.get(f"ln/{l}/gain_q") or [None] * 3)[2] for l in ("ln1", "ln2", "ln3", "ln_fc")},
                       "probes_scanned": len(pf[::4])}
        R[rid] = r
        print("done", rid, flush=True)
    json.dump(R, open(f"{a.out}/pending.json", "w"), indent=1)

    G = ("Breakout", "Qbert", "Seaquest", "Asterix")
    def rid(m, arch, beh, g, s):
        return f"ars-{m}{'-ln' if arch == 'layernorm' else ''}{'-ut' if beh == 'upper_tail' else ''}-{g.lower()}-s{s}"

    # 1. matched 10M
    L = ["| arch | game | method | seed | upper-tail − mean at 10M, sticky 0.25 | sticky 0 | 50M, sticky 0.25 (for reference) |", "|---|---|---|---|---|---|---|"]
    cons = []
    for arch in ("plain", "layernorm"):
        for g in G:
            for m in ("c51", "pdc"):
                signs = set()
                for s in (1, 2):
                    u, b = R[rid(m, arch, "upper_tail", g, s)], R[rid(m, arch, "mean", g, s)]
                    v = {}
                    for mode in ("0.25", "0.00"):
                        assert u["eval10m"][mode] and b["eval10m"][mode] and u["eval10m"][mode][1] == 100 == b["eval10m"][mode][1], (g, m, s, mode)
                        v[mode] = u["eval10m"][mode][0] - b["eval10m"][mode][0]
                        signs.add(v[mode] > 0)
                    d50 = u["eval50m"]["0.25"][0] - b["eval50m"]["0.25"][0]
                    L.append(f"| {arch} | {g} | {m.upper()} | {s} | {v['0.25']:+,.1f} | {v['0.00']:+,.1f} | {d50:+,.1f} |")
                cons.append((arch, g, m, "consistent +" if signs == {True} else "consistent −" if signs == {False} else "mixed"))
    L += ["", "Consistency at 10M (both seeds, both sticky settings):", ""] + [f"- {a_} {g} {m.upper()}: {c}" for a_, g, m, c in cons]
    open(f"{a.out}/matched10m.md", "w").write("\n".join(L) + "\n")

    # 2. discovery
    L = ["| arch | game | method | behavior | seed | reward values seen 10M / 50M | max single-step reward 10M / 50M | best training episode 10M / 50M | events | sustained |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for arch in ("plain", "layernorm"):
        for g in G:
            for m in ("c51", "hlgauss", "pdc"):
                for beh in ("mean", "upper_tail"):
                    for s in (1, 2):
                        k = rid(m, arch, beh, g, s)
                        if k not in R:
                            continue
                        r = R[k]; f = r["first_reward_events"]
                        fre_s = f"{f['n10m']} / {f['n50m']}" if f else "n/a"
                        L.append(f"| {arch} | {g} | {m} | {beh} | {s} | {fre_s} | "
                                 f"{fmt(r['maxreward_10m'], 0)} / {fmt(r['maxreward_50m'], 0)} | {fmt(r['best_train_10m'], 0)} / {fmt(r['best_train_50m'], 0)} | "
                                 f"{len(r['events'])} | {sum(x['sustained'] for x in r['events'])} |")
    open(f"{a.out}/discovery.md", "w").write("\n".join(L) + "\n")

    # 3. mechanism
    L = ["| arch | game | method | behavior | seed | premium U−μ (median) | premium / spacing | changed share | sacrifice when changed | bonus / top-2 gap (median) | top-2 mean gap (median) | train last 1M | eval 50M (0.25) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arch in ("plain", "layernorm"):
        for g in G:
            for m in ("c51", "pdc"):
                for beh in ("mean", "upper_tail"):
                    for s in (1, 2):
                        r = R[rid(m, arch, beh, g, s)]; u = r["ut_late"] or {}
                        L.append(f"| {arch} | {g} | {m} | {beh} | {s} | {fmt(u.get('premium_med'), 4)} | {fmt(u.get('premium_over_spacing_med'), 3)} | "
                                 f"{fmt(u.get('frac_changed'), 3)} | {fmt(u.get('sacrifice_changed'), 4)} | {fmt(u.get('bonus_over_gap_med'), 2)} | "
                                 f"{fmt(u.get('mean_gap_med'), 4)} | {fmt(r['train_last1m'], 1)} | {fmt(r['eval50m']['0.25'][0], 1)} |")
    open(f"{a.out}/mechanism.md", "w").write("\n".join(L) + "\n")

    # 4. projection
    L = ["| arch | game | behavior | seed | level-4 |proj change| (all / last 5M) | level-4 preprojection mass outside (all) | level-4 − base mean (last 5M) | behavior effect at 50M (0.25) |",
         "|---|---|---|---|---|---|---|---|"]
    for arch in ("plain", "layernorm"):
        for g in G:
            for beh in ("mean", "upper_tail"):
                for s in (1, 2):
                    r = R[rid("pdc", arch, beh, g, s)]; p = r["proj4"]
                    eff = ""
                    if beh == "upper_tail":
                        b = R[rid("pdc", arch, "mean", g, s)]
                        eff = f"{r['eval50m']['0.25'][0] - b['eval50m']['0.25'][0]:+,.1f}"
                    L.append(f"| {arch} | {g} | {beh} | {s} | {p['proj_abs_all']:.2e} / {p['proj_abs_late']:.2e} | {p['pre_out_all']:.2e} | {p['minus_base_late']:+.4f} | {eff} |")
    open(f"{a.out}/projection.md", "w").write("\n".join(L) + "\n")

    # 5. diagnostics
    L = ["| run | train_diag rows (first step) | non-finite flag | probe rank 10M / 50M | probe action gap 10M / 50M | PDC trunk ratio / cos (aux sum vs base, last 5M) | LN near-zero-var max | LN final gain medians (ln1, ln2, ln3, fc) |",
         "|---|---|---|---|---|---|---|---|"]
    for k in sorted(R):
        r = R[k]; p = r["probe"]; t = r.get("pdc_trunk"); l = r.get("ln")
        g = lambda s, f: (p.get(str(s)) or {}).get(f)
        tr_s = (fmt(t["ratio"]) + " / " + fmt(t["cos"], 3)) if t else "n/a"
        L.append(f"| {k} | {r['td_rows']} ({r['td_first_step']}) | {r['nonfinite_any']} | {fmt(g(M10, 'rank'), 1)} / {fmt(g(M50, 'rank'), 1)} | "
                 f"{fmt(g(M10, 'action_gap'), 4)} / {fmt(g(M50, 'action_gap'), 4)} | {tr_s} | "
                 f"{fmt(l['near_zero_var_max'], 3) if l else 'n/a'} | {', '.join(fmt(v, 2) for v in l['gain_med_final'].values()) if l else 'n/a'} |")
    open(f"{a.out}/diagnostics.md", "w").write("\n".join(L) + "\n")
    print("runs", len(R), "events", sum(len(r["events"]) for r in R.values()), "nonfinite runs", sum(r["nonfinite_any"] for r in R.values()))


if __name__ == "__main__":
    main()
