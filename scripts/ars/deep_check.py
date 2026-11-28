"""Read-only audit of ars run directories against run_manifest.json (deep reviews). Prints one JSON per run.

Usage (compute node): python scripts/ars/deep_check.py <run_root> <manifest.json>
"""
import glob, json, os, sys


def lines(p):
    if not os.path.exists(p):
        return []
    out = []
    for l in open(p):
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            out.append({"_bad_line": True})
    return out


def main(root, manifest):
    man = {r["run_id"]: r for r in json.load(open(manifest))["runs"]}
    for d in sorted(glob.glob(os.path.join(root, "ars-*"))):
        rid = os.path.basename(d)
        rec = {"run_id": rid}
        cfgp = os.path.join(d, "config.json")
        if os.path.exists(cfgp):
            cj = json.load(open(cfgp))
            m = man.get(rid)
            rec["config_hash_match"] = m is not None and cj["config_hash"] == m["config_hash"]
            rec["config_diffs"] = sorted(k for k in m["config"] if cj["config"].get(k) != m["config"][k]) if m else "no manifest row"
            rec["impl"], rec["git_commit"] = cj.get("impl"), cj.get("git_commit", "")[:8]
        live = json.load(open(os.path.join(d, "liveness.json"))) if os.path.exists(os.path.join(d, "liveness.json")) else {}
        rec["live"] = {k: live.get(k) for k in ("env_steps", "updates", "episodes", "frames", "denominator",
                                                 "steps_per_s_attempt", "restarts", "checkpoints", "time")}
        ev = lines(os.path.join(d, "metrics", "events.jsonl"))
        sc = [e for e in ev if e.get("event") == "scale_change"]
        rec["scale_changes"] = len(sc)
        rec["scale_first_last"] = [(e["env_step"], e["cause"], round(e["new_d"], 3)) for e in (sc[:3] + sc[-2:])]
        rec["scale_decreases"] = sum(1 for e in sc if e["new_d"] < e["old_d"])
        rec["restarts_events"] = sum(1 for e in ev if e.get("event") == "restart")
        diag = lines(os.path.join(d, "metrics", "train_diag.jsonl"))
        if diag:
            last = diag[-1]
            keys = [k for k in last if any(s in k for s in ("loss", "alpha", "hl_frac", "hl_count", "c51_mass",
                                                            "proj_err_abs", "enc_err_abs", "nonfinite", "grad_l2/all",
                                                            "update_ratio/all", "label_mass", "scalar_target_q",
                                                            "q_pred_q", "pred_entropy", "target_entropy"))]
            rec["diag_n"] = len(diag)
            rec["diag_last"] = {k: last[k] for k in keys} | {"updates": last.get("updates"), "env_steps": last.get("env_steps")}
            rec["nonfinite_total"] = sum((x.get("nonfinite/grads") or 0) + (x.get("nonfinite/params") or 0)
                                         + (x.get("nonfinite/loss_inputs") or 0) for x in diag)
            rec["diag_bad_lines"] = sum(1 for x in diag if x.get("_bad_line"))
        st = json.load(open(os.path.join(d, "models", sorted(os.listdir(os.path.join(d, "models")))[-1]))) \
            if os.path.isdir(os.path.join(d, "models")) and any(f.endswith(".json") for f in os.listdir(os.path.join(d, "models"))) else None
        jsons = sorted(f for f in os.listdir(os.path.join(d, "models")) if f.endswith(".json")) if os.path.isdir(os.path.join(d, "models")) else []
        if jsons:
            c = json.load(open(os.path.join(d, "models", jsons[-1])))["counters"]
            rec["model_counters_latest"] = {k: c.get(k) for k in ("env_steps", "training_steps", "updates", "target_copies",
                                                                  "sampled_transitions", "first_update_training_step",
                                                                  "first_update_env_step", "first_target_copy_training_step")}
            rec["models"] = len(jsons)
        rec["eval_done"] = sorted(os.path.basename(p)[5:] for p in glob.glob(os.path.join(d, "eval", "*.DONE")))
        rec["probes"] = len(glob.glob(os.path.join(d, "probe", "probe-*.json")))
        gens = sorted(glob.glob(os.path.join(d, "ckpt", "gen-*")))
        rec["ckpt_gens"] = [(os.path.basename(g), os.path.exists(os.path.join(g, "COMPLETE"))) for g in gens]
        eps = lines(os.path.join(d, "metrics", "episodes.jsonl"))
        if eps:
            s = [e["env_steps"] for e in eps]
            rec["episodes_monotone"] = all(a < b for a, b in zip(s, s[1:]))
            last20 = eps[-20:]
            rec["train_return_raw_last20_mean"] = sum(e["return_raw"] for e in last20) / len(last20)
            rec["truncations"] = sum(1 for e in eps if e["termination"] == "truncation")
        print(json.dumps(rec, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:3])
