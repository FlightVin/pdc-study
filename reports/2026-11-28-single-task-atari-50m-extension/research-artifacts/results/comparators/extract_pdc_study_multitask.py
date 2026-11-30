"""Copy stored final evaluation returns of the pdc-study multi-task runs (study 2) and the ars single-task runs into one JSON.
Read-only on all inputs. Every number is copied from a file; nothing is estimated."""
import csv, glob, json, os, sys

REPO = "/Users/vineethbhat/Desktop/Research/pdc-study"
WS = REPO + "/slurm-agentic-engineering/results"
R01 = REPO + "/reports/2026-11-19-1d-understanding-and-multi-task-atari"
R01MD = R01 + "/01 — multi-task-atari.md"
R01J = R01 + "/research-artifacts/results/report01-final/report01.json"
ARS = REPO + "/reports/2026-11-26-debugging-multi-and-single-task-atari"
OUT = sys.argv[1]

rel = lambda p: os.path.relpath(p, REPO)

# HNS references used by study 2 (random, human), order = task id order.
REF_SRC = rel(R01 + "/research-artifacts/scripts/h7_addendum.py") + " lines 18-21 (REF); DQN Zoo atari_data.py per mta-spec.md line 74"
REF = [(227.8, 7127.7), (5.8, 1719.5), (222.4, 742.0), (210.0, 8503.3), (14.2, 753.1), (2360.0, 37187.5), (0.1, 12.1),
       (1.7, 30.5), (811.0, 7387.8), (10780.5, 35829.4), (152.1, 1971.0), (0.0, 29.6), (65.2, 4334.7), (257.6, 2412.5),
       (1027.0, 30826.4), (29.0, 302.8), (52.0, 3035.0), (1598.0, 2665.5), (258.5, 22736.3), (307.3, 6951.6),
       (-20.7, 14.6), (24.9, 69571.3), (163.9, 13455.0), (11.5, 7845.0), (68.4, 42054.7), (533.4, 11693.2)]

COMMON_S2 = {
    "study": "study2-multitask-2026-11-19",
    "report": rel(R01MD),
    "policy": "one shared network (Impala encoder + 32-d task embedding, dueling heads) for all 26 games; acting head = the only head (PDC: base head)",
    "policy_source": "01 — multi-task-atari.md §3.1 lines 186-207; mta-spec.md lines 24-31",
    "action_set": "full (18 actions) for every game",
    "action_set_source": "01 — multi-task-atari.md Appendix C line 677; mta-spec.md line 13; config.json n_actions=18",
    "frame_skip": 4,
    "frame_skip_source": "mta-spec.md line 12 (frame_skip=4) and line 20 ('One agent step = 4 frames'); config.json frame_skip=4",
    "per_game_split": "lockstep / equal: one joint step = one decision in every game, so each game gets exactly the same number of agent steps (26 envpool pools stepped together)",
    "per_game_split_source": "01 — multi-task-atari.md line 200; mta-spec.md lines 8 and 20",
    "eval_epsilon": 0.001,
    "eval_episodes_per_game": 10,
    "eval_episodes_source": "01 — multi-task-atari.md §3.3 line 229-231; config.json eval_games=10, eps_eval=0.001",
    "episode_cap": "27,000 agent steps (108,000 frames), train and eval (truncation)",
    "episode_cap_source": "mta-spec.md lines 14,17-18; config.json max_episode_steps=27000, eval_max_steps=27000",
    "checkpoint": "final network at the last training step (eval record at step == steps_target); no best-checkpoint selection",
    "checkpoint_source": "report01_tables.md line 53 ('the eval.jsonl record at step = steps_target')",
    "reward_processing": "no clipping; per-game dynamic rescale r*8/max(Gbar,1) for training targets only; scores are raw unclipped game scores",
    "reward_source": "mta-spec.md lines 21-22, 44-47",
    "life_loss": "terminal for bootstrapping only; game continues; eval episode = full game",
    "hns_reference": {"games_order": None, "random_human": REF, "source": REF_SRC},
    "raw_return_field": "eval.jsonl 'mean' (per game, mean of 10 eval games of the acting head); 'score' holds the 10 per-episode returns",
    "data_location_note": "raw eval.jsonl files are harvested distillates in the harness workspace slurm-agentic-engineering/results/<expid>/<run>/ (cited by research-artifacts/scripts/h7_addendum.py and stopped-study3/HANDOVER.md line 34); the report directory itself stores only HNS (report01.json)",
}


def proto(budget_steps, sticky_train, sticky_eval, noop, noop_src, sticky_src, extra=None):
    p = dict(COMMON_S2)
    p.update({
        "agent_steps_per_game": budget_steps,
        "frames_per_game": budget_steps * 4,
        "total_agent_steps_all_games": budget_steps * 26,
        "total_frames_all_games": budget_steps * 26 * 4,
        "budget_note": "agent steps = joint steps per game; frames = agent steps x 4; totals = x 26 games",
        "budget_source": "01 — multi-task-atari.md line 200 (100,000 joint steps), Appendix C line 675 (400,000 frames per game); config.json cfg.steps",
        "sticky_train": sticky_train, "sticky_eval": sticky_eval, "sticky_source": sticky_src,
        "noop_starts": noop, "noop_source": noop_src,
    })
    if extra:
        p.update(extra)
    return p


NOOP1 = "exactly one no-op per reset (envpool noop_max=1), train and eval"
NOOP1_SRC = "config.json noop_max=1; audits/2026-11-20-audit-3-protocol.md row 13; 01-experiment-record.md line 465"
STICKY_ON_SRC = "config.json sticky=0.25; 01 — multi-task-atari.md line 229-230 ('ε = 0.001 and sticky actions on'), Appendix C line 676"

CONDITIONS = {
    # key: (glob of run dirs, label, lr, primary seeds in report, note)
    "s2-100k-hl": ("pmt-final-hl-s*", "HL-Gauss, lr 1e-4", "report Table 1 uses seeds 1-3; seeds 4-5 are extra (Appendix B line 660-662), not in the comparison"),
    "s2-100k-c51-lr3e-4": ("pmt-final-c51-s*", "C51 tuned, lr 3e-4", "report Table 1 uses seeds 1-3; seed 4 extra (Appendix B)"),
    "s2-100k-c51-lr1e-4": ("pmt-final-c51-lr1e-4-s*", "C51 at shared lr 1e-4 (control)", "report Table 2 / §5.2; seeds 1-3"),
    "s2-100k-twohot": ("pmt-final-twohot-s*", "Two-hot scalar target on C51 atoms, lr 1e-4 (control)", "report Table 2 / §5.2; seeds 1-3"),
    "s2-100k-qr": ("pmt-final-qr-s*", "QR, lr 1e-4", "Table 1 seeds 1-3; seed 4 extra"),
    "s2-100k-c51-precond": ("pmt-final-c51-precond-s*", "Preconditioned C51, lr 1e-4", "Table 1 seeds 1-3; seed 4 extra"),
    "s2-100k-pdc-hl-c51": ("pmt-final-pdc-hl-c51-s*", "PDC HL-Gauss base + 8 C51 levels (base head acts), lr 1e-4", "Table 1 seeds 1-3; seed 4 extra; per-head returns in 'level_heads_raw_mean'"),
    "s2-100k-pdc-mse-qr": ("pmt-final-pdc-mse-qr-s*", "PDC MSE base + 8 QR levels (base head acts), lr 1e-4", "Table 1 seeds 1-3"),
    "s2-100k-grid": ("pmt-grid-*", "Learning-rate grid, selection seed 0 (design and lr in each record)", "selection seed; excluded from the report's comparison (§3.2 lines 214-225); selection seed scores are optimistic (§5.1 line 321-323)"),
    "s2-500k-sticky": ("pmt-h7-ext-*", "500k extension, sticky 0.25 (continued from the 100k checkpoint with replay)", "report §9; C51 lr1e-4 s1,s2; HL-Gauss s1,s2; PDC HL+C51 s1,s3 (two best of four seeds at 100k: selection bias, §9.3 lines 600-605)"),
    "s2-500k-nosticky": ("pmt-h7-nosticky-*", "500k from scratch, sticky 0, up to 30 no-ops", "report §9.5; one seed each (C51 lr1e-4, HL-Gauss)"),
}


def final_record(path):
    lines = open(path).read().splitlines()
    rows = [(i + 1, json.loads(l)) for i, l in enumerate(lines) if l.strip()]
    return rows


report01 = json.load(open(R01J))
r01_hns = {}
for design, m in report01["main"].items():
    for ps in m["per_seed"]:
        r01_hns[ps["run"]] = ps["eval_hns"]

records, conds, checks = [], {}, []
games_ref = None
for ckey, (pat, label, note) in CONDITIONS.items():
    runs = sorted(glob.glob(f"{WS}/{pat}/*/eval.jsonl"))
    runs = [r for r in runs if "/.prev" not in r]
    seeds, designs = [], set()
    for ev in runs:
        d = os.path.dirname(ev)
        cfg = json.load(open(d + "/config.json"))
        summ = json.load(open(d + "/summary.json"))
        cf = cfg["cfg"]
        games = cf["games"]
        games_ref = games_ref or games
        assert games == games_ref
        rows = final_record(ev)
        tgt = cf["steps"]
        fin = [(ln, r) for ln, r in rows if r.get("kind", "eval") == "eval" and r["step"] == tgt]
        assert len(fin) == 1, (ev, [r["step"] for _, r in rows])
        ln, r = fin[0]
        assert summ["status"] == "done" and summ["step"] == tgt, ev
        runname = os.path.relpath(d, WS)
        seeds.append(cfg["seed"])
        designs.add((cf["anchor"], cfg["lr"]))
        cross = r01_hns.get(runname)
        if cross is not None:
            checks.append(max(abs(a - b) for a, b in zip(cross, r["hns"])))
        for gi, g in enumerate(games):
            rec = {
                "study": "study2-multitask-2026-11-19", "condition": ckey, "condition_label": label,
                "design": cf["anchor"], "lr": cfg["lr"], "game": g, "task_id": gi, "seed": cfg["seed"],
                "eval_step_agent_steps_per_game": r["step"],
                "raw_mean_return": r["mean"][gi],
                "episode_returns": r["score"][gi],
                "n_episodes": len(r["score"][gi]),
                "n_truncated_at_cap": sum(r["truncated"][gi]),
                "hns_stored": r["hns"][gi],
                "run_hns_iqm_stored": r["hns_iqm"],
                "source": f"{rel(ev)} line {ln} (kind=eval, step={r['step']}, fields mean[{gi}], score[{gi}], truncated[{gi}], hns[{gi}])",
                "config_source": rel(d + "/config.json"),
                "commit": cfg.get("commit"),
                "in_report_main_comparison": None,
            }
            if "heads" in r:
                rec["level_heads_raw_mean"] = {h: r["heads"][h]["mean"][gi] for h in r["heads"]}
                rec["level_heads_source"] = f"{rel(ev)} line {ln} heads.<L1..L8>.mean[{gi}]"
            if ckey.startswith("s2-100k") and ckey != "s2-100k-grid":
                rec["in_report_main_comparison"] = cfg["seed"] in (1, 2, 3)
                rec["report01_json_hns"] = cross[gi] if cross is not None else "not in report01.json (control runs and extra seeds are not stored there)"
            elif ckey == "s2-500k-sticky":
                rec["in_report_main_comparison"] = True
            elif ckey == "s2-500k-nosticky":
                rec["in_report_main_comparison"] = True
            else:
                rec["in_report_main_comparison"] = False
            records.append(rec)
    if ckey == "s2-500k-sticky":
        p = proto(500000, 0.25, 0.25, NOOP1, NOOP1_SRC, STICKY_ON_SRC, {
            "budget_source": "01 — multi-task-atari.md §9.1 lines 559-567; config.json cfg.steps=500000",
            "continuation": "resumed from the pmt-final 100k checkpoint with replay restored (2026-11.md line 2096); first 100k = the pmt-final run of the same design/seed",
            "eval_schedule": "every 50k to 500k (report line 573)"})
    elif ckey == "s2-500k-nosticky":
        p = proto(500000, 0.0, 0.0, "envpool noop_max=30 (up to 30 random no-ops at reset; report says 'up to 30'), train and eval",
                  "config.json noop_max=30; 01 — multi-task-atari.md lines 569-571; DECISIONS.md lines 761-762 (both training and evaluation pools read --sticky/--noop-max)",
                  "config.json sticky=0.0; DECISIONS.md lines 761-762 (eval in the same setting)", {
                      "budget_source": "01 — multi-task-atari.md §9.1 lines 569-571; config.json cfg.steps=500000",
                      "eval_schedule": "every 50k to 500k"})
    else:
        p = proto(100000, 0.25, 0.25, NOOP1, NOOP1_SRC, STICKY_ON_SRC, {"eval_schedule": "every 25k to 100k (report line 229)"})
    p["hns_reference"] = dict(p["hns_reference"], games_order=games_ref)
    p.update({"label": label, "note": note, "seeds_present": sorted(seeds),
              "designs_lr": sorted([list(x) for x in designs]), "n_runs": len(runs),
              "raw_per_game_per_seed_available": True})
    conds[ckey] = p

# Caveats stated by the reports themselves.
caveats_s2 = [
    "Sticky actions 0.25 on in training and eval, unlike DrQ(eps) reference; L2 task-embedding norm; shift-only augmentation; stratified batch: comparisons with BRC approximate (report lines 209-213, 509-514).",
    "Exactly one no-op per reset (not DrQ's 0-29 random no-ops) for all sticky-on runs (audit-3 row 13).",
    "Only 10 eval games per game per run; 3 seeds at 100k (main), 2 seeds at 500k, 1 seed sticky-off (report §7, §9).",
    "PDC 500k seeds 1 and 3 were the two best of four at 100k: selection bias (report §9.3 lines 600-605).",
    "Bootstrap defect in control-experiment intervals was found and fixed; no conclusion changed (report §4 lines 276-279). Scores themselves were not affected.",
    "Grid runs (seed 0) are the selection seed and are optimistic (report §5.1 lines 321-323).",
    "Asterix human reference = 8503.3 in study 2 (mta-spec line 75); the 2026-11-17 study had an Asterix human-score bug (7127.7) corrected in its revision; not relevant to study 2.",
]

# ars single-task runs (2026-11-26 debugging study, report.md)
ars_csv = ARS + "/research-artifacts/results/tables/final_and_auc.csv"
ars_records = []
with open(ars_csv) as f:
    for i, row in enumerate(csv.DictReader(f)):
        ars_records.append({
            "study": "ars-singletask-2026-11-26", "condition": f"ars-{row['method']}", "condition_label": "single-task " + row["method"],
            "design": row["method"], "game": row["game"], "seed": int(row["seed"]), "eval_sticky": float(row["sticky"]),
            "eval_step_agent_steps": int(row["latest_eval_step"]),
            "raw_mean_return": float(row["final_raw_mean"]), "raw_std": float(row["final_raw_std"]),
            "raw_median": float(row["final_raw_median"]), "clipped_mean": float(row["final_clipped_mean"]),
            "n_episodes": int(row["final_n"]), "n_truncated_at_cap": int(row["final_truncations"]),
            "auc_mean_raw_0_10M": float(row["auc_mean_raw_0_10M"]),
            "source": f"{rel(ars_csv)} line {i + 2}",
            "raw_values_as_stored_string": row["final_raw_mean"],
        })
ars_proto = {
    "study": "ars-singletask-2026-11-26", "report": rel(ARS + "/report.md"),
    "policy": "one independent network per game, method and seed (single-task); Dopamine-style Nature network",
    "games": ["Breakout", "Qbert", "Seaquest", "Asterix"],
    "games_not_run": ["Pong", "SpaceInvaders", "MsPacman", "Frostbite"],
    "action_set": "minimal (Breakout 4, Qbert 6, Seaquest 18, Asterix 9)",
    "agent_steps_per_run": 10000000, "frames_per_run": "40,000,000 nominal (39.98-39.99M measured)",
    "budget_source": "report.md line 39; run_manifest.json total_env_steps=10000000",
    "frame_skip": 4, "sticky_train": 0.25, "sticky_eval": [0.25, 0.0],
    "sticky_note": "primary eval sticky 0.25, secondary 0; both reported separately (eval_sticky field)",
    "noop_starts": "none (no random no-ops, no FIRE reset)",
    "noop_source": "research-artifacts/source_audit.md line 45; project.md lines 241-242",
    "eval_epsilon": 0.001, "eval_episodes_final": 100, "checkpoint": "the 10M model; no checkpoint selection",
    "episode_cap": "27,000 agent steps", "protocol_source": "report.md lines 34-45; run_manifest.json runs[*].config",
    "reward": "raw, unclipped; rescaled by 8/D at sampling time (Study 2 normalizer)",
    "seeds": [1, 2], "methods": ["c51", "hlgauss"],
    "raw_per_game_per_seed_available": True,
    "caveats": [
        "No clipped-reward control (report.md lines 25-30).",
        "C51 Breakout final sets include episodes truncated at the 27k cap: seed 1 1/100 each mode; seed 2 12/100 (sticky 0.25), 9/100 (sticky 0) (report.md lines 104-106).",
        "Non-deterministic GPU kernels; runs not bitwise reproducible (report.md line 203).",
        "Two seeds only (report.md lines 23-24).",
    ],
}

out = {
    "generated": "2026-11-30",
    "purpose": "Final per-game evaluation returns of earlier pdc-study Atari runs, copied from stored files, for HNS comparison with the 2026-11-28 single-task 50M extension.",
    "studies_checked": {
        "reports/2026-11-19-1d-understanding-and-multi-task-atari": "study 2: the only multi-task runs (26 games, one shared network).",
        "reports/2026-11-26-debugging-multi-and-single-task-atari": "report.md (current) = study 'ars': single-task only, 4 games. report-incorrect.md and report-initial-2026-11-27.md are the cancelled study 3 (single-game agents, partial to <=250k / 475k, seed 1 only, no final scores); they contain no multi-task runs of their own, only study-2 numbers quoted for 4 games (lines 159-160 / 160-161).",
        "reports/2026-11-17-pdc-atari": "study 1: single-task only (Breakout, Qbert, Seaquest, Asterix, Pong; manifest.csv); no multi-task runs.",
    },
    "cross_check": {
        "description": "per-game HNS in eval.jsonl vs report01.json main.<design>.per_seed[*].eval_hns (seeds 1-3 of the six main designs)",
        "n_runs_compared": len(checks), "max_abs_diff": max(checks) if checks else None,
    },
    "superseded_study3_quotes_of_study2": {
        "source": "report-initial-2026-11-27.md lines 159-160; report-incorrect.md lines 160-161 (identical rows)",
        "note": "HL-Gauss / C51 raw eval means over 'all seeds of each design' for Breakout, Qbert, Seaquest, Asterix at 100k and 500k; which C51 lr and which seeds are pooled is not stated in the report (cites results/historical.md, not present in the report directory). Spot check (2026-11-30): Breakout 100k HL 19.2 = mean of HL seeds 1-5 (12.7, 18.1, 20.3, 21.8, 23.1); C51 27.9 = mean of C51 lr 1e-4 seeds 1-3 (28.0, 26.2, 29.4), not the tuned lr 3e-4 C51. Use the per-seed records instead.",
        "rows": {"100k": {"Breakout": "19.2 / 27.9", "Qbert": "807 / 641", "Seaquest": "384 / 568", "Asterix": "764 / 1,180"},
                 "500k": {"Breakout": "19.3 / 32.2", "Qbert": "1,278 / 4,766", "Seaquest": "485 / 1,020", "Asterix": "1,062 / 2,052"}},
    },
    "protocols": {"study2_multitask": conds, "ars_singletask": ars_proto},
    "caveats": {"study2_multitask": caveats_s2},
    "records_study2_multitask": records,
    "records_ars_singletask": ars_records,
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
print("records", len(records), len(ars_records), "check", len(checks), max(checks) if checks else None)
for k, c in conds.items():
    print(k, c["n_runs"], c["seeds_present"], c["designs_lr"])
