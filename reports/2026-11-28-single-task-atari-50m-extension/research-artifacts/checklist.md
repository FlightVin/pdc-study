# ARX checklist (ARS 50M extension + scope amendment + two phases + independent review + upper-tail amendment)

Live execution plan. Status: [x] done, [~] active, [!] blocked, [ ] pending. Every [x] names its evidence.

## 0. Owner obligations (NON-NEGOTIABLE; original_prompt.md)
- [x] 0.1 VERIFIED (final audit 2026-12-02, audits/2026-12-02-final-four-pass-audit.md). Exactly 80 production runs (owner 2026-12-01 12:47; was 160): 48 mean-behavior controls + 32 upper-tail (c51, pdc × 2 archs × seeds 1–2), original four games.
- [x] 0.2 No seed-3 or seed-4 work; seed 3 cancelled with nothing to stop (D-X5); run_pack refuses seeds ∉ {1,2}.
- [x] 0.3 VERIFIED (final audit 2026-12-02, audits/2026-12-02-final-four-pass-audit.md). 50,000,000 total training agent steps per run, warm-up included (continuations: 10M → 50M).
- [x] 0.4 VERIFIED (final audit 2026-12-02, audits/2026-12-02-final-four-pass-audit.md). 10M milestone byte-identical (stat manifest; read-only tree, D-X2); re-verify at the audits; deep 22: all 16 continuation source generations sha256-match and read-only.
- [x] 0.5 Plain c51/hlgauss settings unchanged (test_legacy_hash_reproduces_milestone; plain network bitwise check).
- [x] 0.6 PDC per extension §4 (test_pdc gates; orchestrator code read) — independent audit A pending.
- [x] 0.7 LayerNorm per amendment §5–§7 (test_layernorm) — independent audit A pending.
- [x] 0.8 VERIFIED (final audit 2026-12-02, audits/2026-12-02-final-four-pass-audit.md). No `src/pdc_mta` dependency; no extra conditions.
- [x] 0.9 VERIFIED (final audit 2026-12-02, audits/2026-12-02-final-four-pass-audit.md). Evaluation schedule (74 points; 100 episodes at 10M fresh runs and 50M; PDC aux readouts at 50M).
- [x] 0.10 VERIFIED (final audit 2026-12-02, audits/2026-12-02-final-four-pass-audit.md). All diagnostics present; missing ≠ zero.
- [x] 0.11 CLOSED 13:04 2 Dec with final status in state.md. Hourly and two-hourly reviews active through both phases until the final audit (81ab3210, 19ce6bba; gaps G1, G2).
- [x] 0.12 SUPERSEDED 2026-12-01 12:47: phase 2 cancelled (no phase-2 job was queued or running; 9 early ledger rows
      FAILED/CANCELLED on 11-28; recipes moved to exp/cancelled-phase2/; manifest entries marked cancelled; 4 early
      phase-2 run directories preserved, untouched).
- [x] 0.15 VERIFIED (final audit 2026-12-02, audits/2026-12-02-final-four-pass-audit.md). Upper-tail amendment: behavior only for training non-random actions; targets mean-greedy; evaluation
      mean-based; β 1, ρ 0.5, PDC level 4 fixed; gates §12 (1–12); three independent audits; external certification
      requested and marked PENDING until real reviews arrive.
- [x] 0.16 DONE in final report.md (2 Dec). Report file (owner 2026-11-29 16:09): report.md only, updated in place (preliminary → audited interim → final); never an interim-report.md. Preliminary version for completed phase-1 runs written ASAP (5.0).
- [x] 0.17 DONE in final report.md (2 Dec). Owner 2026-11-30 12:47: amend report.md with the LayerNorm results once they are all done (24 phase-1
      LayerNorm controls, ≈ Tuesday 00:45; LayerNorm upper-tail runs added with the interim). In place; preliminary label.
      Controls part DONE 2026-12-01 01:25 (report §3.10, commit ed80467). Pending: LayerNorm upper-tail with the interim.
- [x] 0.18 DONE in final report.md (2 Dec). Owner 2026-11-30 (recorded 12:56): HNS + IQM from final 50M evaluations (no clipping; fixed cited table saved with
      the artifacts; protocol differences disclosed; per-run and seed-mean HNS beside raw; IQM 25% trim over individual
      game–seed runs per method × arch × behavior; sticky 0.25 primary, 0.0 separate; controls and upper-tail separate;
      final checkpoint only; balanced sets only). Plain + LayerNorm update together when the 24 LayerNorm controls are
      done (with 0.17), with a compact IQM table. Final report: all 8 games, four-game summary kept and labelled.
      Independent verification; reproducible scripts/tables; note the 2-seed limit. Analysis only.
      Done 2026-11-30: plain controls in report §3.8 (hns_iqm.py @ 6e022a8; verified independently: 94 run values,
      6 IQMs). LayerNorm done 2026-12-01 01:00–01:25 (report §3.10; 100 run values and 12 IQMs verified
      independently). Pending: upper-tail when complete, 8-game aggregates (final).
- [x] 0.19 DONE in final report.md (2 Dec). Owner 2026-11-30: compare final per-game HNS and IQM with (1) strong published single-task Atari results
      incl. state of the art and (2) the earlier pdc-study multi-task runs. Matched budget/games/protocol preferred;
      state budget, sticky setting, evaluation protocol, per-game vs shared policy; multi-task: total vs per-game
      frames. Recompute HNS with our table from raw scores; IQMs only over the same games; unmatched = context;
      label digitized vs reported values; cite; keep extraction artifacts (results/comparators/). No new runs.
      Steps: (a) extract comparators [~]; (b) verify extracted numbers against sources; (c) same-game HNS/IQM script +
      independent check; (d) report section (plain now; LayerNorm with 0.17/0.18; 8-game at final).
      Done 2026-11-30: (a)-(c) and report §3.9 for plain controls (compare_hns.py; verify_comparison.py 5/5 agree).
      LayerNorm rows done 2026-12-01 (§3.10; training-return values verified independently, verify_ln_train.py).
      Pending: upper-tail rows when complete; 8-game version at final.
- [x] 0.20 DONE in final report.md (2 Dec). Owner 2026-11-30: §3.9 direct comparison with "Stop Regressing" (arXiv 2403.03950): paper's C51 and
      HL-Gauss on the 4 games at 200M frames (released data, else digitized and labelled); per-game raw + HNS beside
      ours; IQM only with the same convention (game-mean vs game-seed stated); verify training vs evaluation returns,
      averaging window, checkpoint rule; protocol-difference table (verified, unresolved marked); ordering and absolute
      level, plain now and LayerNorm when complete; no reward-processing attribution; Dopamine ≠ paper. No new runs.
      Done 2026-11-30: plain subsection in report §3.9 (digitized Fig. C.1, vector paths; protocol table; game-level
      IQM only). LayerNorm rows done 2026-12-01 (§3.10). Pending: none for phase 1 controls.
- [x] 0.21 Owner 2026-11-30 20:31: preliminary interim report.md with ALL known results by **14:00 EST Tuesday
      1 December**: final evaluations of every completed run, incl. upper-tail (plain upper-tail jobs end ≈ 05:00–10:00;
      layernorm upper-tail not started). Rewrite as a polished research synthesis per report_writing_instructions.md;
      repeated critique rounds by fresh sub-agents (≥ 2, until no substantive problem); per-run tables to an appendix;
      numbers independently verified. Not the audited phase-1 interim: its push does not start phase 2.
      Timers: one-shot session crons (start ≈ 10:23 Tue; finish check 13:13 Tue).
      Done 12:05 Tue: analysis of all 64 finished runs (48 controls + 16 plain upper-tail) on compute
      (results/interim-20261201/; analyze_arx, hns_iqm, train_last_iteration, compare_hns unchanged; new analysis-only
      behavior_effects.py, curve_grid.py and small table scripts); independent verifier verify_interim.py: 128 HNS,
      16 IQMs, 8 training-return IQMs, 32 behavior differences, counters all agree (verification_output.txt).
      report.md rewritten as a synthesis + report_appendix.md; 12 critique rounds by fresh sub-agents (internal QC,
      not external review); each critic claim checked against artifacts before revising; round 12 found no
      substantive problem. Pushed before 14:00; does not start phase 2.
- [x] 0.22 DONE in final report.md (2 Dec). Owner 2026-12-01 11:30: learning-curve grid subsection under report §3.3 (4 games × {plain, LayerNorm} ×
      {mean, upper-tail}; C51/HL-Gauss/PDC overlaid; shared y per row, shared x; thin seeds, thick mean only for complete
      seed sets; incomplete labelled; sticky 0.25 and 0 grids). Done 11:31: scripts/ars/curve_grid.py on compute →
      results/interim-20261201/grid/ (32 complete method×condition traces per mode; LN upper-tail 8 in progress, partial,
      no mean) → report §3.3.1, Figures 4–5. OPEN: regenerate at each report update as runs finish, until the final report.
- [~] 0.13 Independent audits (D-X16): findings and resolutions recorded; disagreements visible; claims traceable.
- [x] 0.14 DONE 13:05 2 Dec: final handover handovers/2026-12-02-1305-final-handover.md. Audit DONE 12:21 2 Dec and final report DONE (6 critique rounds); handover pending. Final four-pass audit; final report (80-run study); handover.
- [x] 0.23 DONE 13:02 2 Dec (D-X34; merged b65f85f; validated: 30/30 fault-injection tests, bitwise old=new 4/4 cases, full suite 246 pass + 2 pre-existing CPU-tolerance fails; no study runs; not applied to phase-1 runs). NON-NEGOTIABLE (owner 2026-12-01 12:47): order = (1) complete phase 1, (2) its report and audit, (3) then
      implement and validate the storage-write retry (log append train.py:141, flush_logs train.py:146, atomic write
      checkpoint.py; bounded retry on transient errno incl. 512/EIO/ESTALE/EXDEV/EINTR; rewrite tmp from scratch;
      truncate a partial log line before re-append; re-raise when exhausted), with fault-injection tests and a bitwise
      learner check, then commit. NO new study runs; NOT applied to running or restarted phase-1 runs (their pinned
      worktrees stay at c23d529 / identical run path).

## 1. Setup and continuation (done)
- [x] 1.1 Extension directory, verbatim owner instructions (4 parts), project.md §0, decisions D-X1–D-X16.
- [x] 1.2 Continuation: migration + pending action + seeding (16 runs) + bitwise tests + real-data check (D-X2, D-X7).
- [x] 1.3 New games verified (results/game_checks_2026-11-28.jsonl).
- [x] 1.4 PDC + LayerNorm implemented; 134 tests PASS on GPU at a017c94 (validation.md).

## 2. Incidents and fixes
- [x] 2.1 I-X1 GPU OOM at the first probe (3 packed runs) → per-process allocator policy (D-X13).
- [x] 2.2 I-X2 killed processes leave stale outputs → recovery.quarantine before restart (D-X15); 3 tests PASS (CPU).
- [x] 2.3 Full suite: 137 PASS at 2b8f7ff (=2982291 code) and 147 PASS at 246047c (GPU, deterministic; validation.md).
- [x] 2.4 Real resume test (11310298, general, 7c6f5fb): USR1 graceful PASS (11:19–11:24); hard requeue PASS (11:43:43).
- [x] 2.5 Resume test at the production code: PASS inside general job 11310752 (D-X18); preempt job 11310676 cancelled.
- [x] 2.6 I-X3 trainer OOM in chunk copy → block-wise copy (D-X17); 21 resume tests PASS.

## 3. Independent audits (D-X16)
- [x] 3.1 Audit A — algorithm correctness (plain unchanged vs e072643; PDC; LayerNorm; diagnostics; test adequacy).
- [x] 3.2 Audit B — execution: continuation, restart/quarantine, evaluation bookkeeping, probe, layout, duplicate writers.
- [x] 3.3 Findings resolved (audits/2026-11-28-audit-{A,B}-resolution.md); B6 disagreement recorded.
- [x] 3.4 DONE: final four-pass audit 2 Dec. Later audits: diagnostics/analysis before the interim report; again before the final report.

## 3b. Upper-tail amendment (D-X19)
- [x] 3b.1 Verbatim amendment; three-pass review before edits (audits/2026-11-28-upper-tail-amendment-three-pass-review.md).
- [x] 3b.2 Phase-1 layernorm control jobs held 13:08 (never started) so they record the new diagnostics from step 0.
- [~] 3b.3 Config (behavior fields; 160 cells; control hashes unchanged) and run_pack/recipe/manifest generators done;
      recipes NOT yet generated into exp/ (at release), manifest NOT yet regenerated (audit UT-F F3, F13).
- [~] 3b.4 Implementation + tests (behavior_scores API; both training paths; counters; coverage proxy; diagnostics;
      gates §12) — subagent; orchestrator verifies; full suite on GPU (deterministic).
- [—] 3b.5 Obsolete (production finished). Benchmark behavior scoring overhead (c51-ut, pdc-ut) and packing for 2-run preempt jobs.
- [x] 3b.6 Three independent audits done (UT-M, UT-I, UT-F); resolutions in audits/2026-11-28-upper-tail-audits-resolution.md.
- [~] 3b.6a Fixes from the audits (implementation subagent); then full suite and saved logs.
- [x] 3b.6b analysis_plan.md written before any comparative result (F2).
- [x] 3b.7 Commit; manifest (160 runs); move running plain controls to the new code (graceful); release layernorm
      controls and the 16 phase-1 upper-tail jobs (canary first). Done 17:16–17:28 (D-X22); upper-tail canary passed
      07:43 Sunday and the other 15 jobs were submitted (D-X23).
- [ ] 3b.8 External-review package; request external review; certification PENDING until received.

## 4. Phase 1 production (80 runs; original four games)
- [x] 4.1 Canary arx-p1-plain-breakout-s1 (11310660, a0ba30d): 11M checkpoint + evaluations PASS 12:03:50.
- [x] 4.2 Other 7 phase-1 plain jobs submitted 12:04–12:08 (11310752/53/57/58/64/91/95).
- [x] 4.3 Layernorm controls (8 jobs, 24 runs; family canary evidence D-X18): ALL 24 COMPLETE — seaquest-s2 11313924 COMPLETED 00:49:01 Tue (exit 0:0), verified 00:50 (fin3: TRAIN_DONE 50M, identities exact, restarts 1 each, 74+74 points, 100+100 at 10M and 50M, PDC aux 16, EVAL_DONE, no missing.json), harvested. Earlier: asterix-s1 (07:50), breakout-s1 (08:03), qbert-s2 (08:29), seaquest-s1 (09:34), asterix-s2 (10:20), breakout-s2 (10:23) and qbert-s1 (12:26) jobs COMPLETED Mon, verified (D-X25, I-X9 update); 7 jobs on general (07:39–12:39 Sunday);
      breakout-s2 hung on babel-o9-16 (I-X8), resubmitted 11325763, pending on general; seaquest-s1 restored 12:39.
- [x] 4.3b Upper-tail (16 jobs, 32 runs): ALL 32 COMPLETE 11:09 Wed (last job 11322862). canary 11313929 PASS 07:43 (D-X23), COMPLETED 03:12 Mon, artifacts verified (deep 20, 03:14); 15 submitted (preempt); the first
      layernorm upper-tail job to start is the canary for that combination.
- [x] 4.4 run_manifest.json regenerated at a0ba30d (35fd43c).
- [x] 4.5 All 80 at 50M; all evaluations, aux readouts, diagnostics; checkpoints verified. DONE 11:09 Wed 2026-12-02: fin3 sweep over all 80 (fin80.out, 11:12): 80/80 TRAIN_DONE with 5/5 counter identities, EVAL_DONE, no missing.json; 64 fresh runs 74+74 points and n=100 at 10M and 50M; 16 continuations 55+55 points here (0–10M in the read-only milestone) and n=100 at 50M; 32 PDC runs 16 aux readouts. Restarts: 35×0, 39×1, 4×2, 1×3, 1×4. 24/80 complete at 09:39
      Sunday (all plain controls), each with final 100+100 evaluations and TRAIN_DONE counters.
- [x] 4.7 I-X9 (third driver hang, babel-n5-24, 08:34 Mon): examine the checkpoint device-to-host path on a GPU standby
      DONE 01:22 Tue: stress runs 1–4 PASS (D-X28 outcome; deep 31 §5); canary 11322851 RUNNING 01:25 on general.
      ACTIVE 00:51 Tue (D-X28): code path read; stress test stress47.py (2 layernorm ut trainers with 1M-frame device replay +
      production write_chunk/device_get/model save, 2 evaluator loops starting new CUDA contexts) passed a CPU dry run;
      general standby 11346780 (1 h) PENDING (Priority, est. start 02:18). Canary 11322851 after a PASS.
      (I-X8 rule) before any layernorm upper-tail job starts; resubmit arx-p1-ut-plain-qbert-s2 after 11322837 leaves
      COMPLETING (restart from step 0).
- [x] 4.11 Layernorm upper-tail family: ALL 16 COMPLETE 11:09 Wed. canary 11322851 PASS 01:53 Tue (D-X29); 7 jobs move to general as GPUs free. Moved: 11322852 (05:39 Tue; running 05:41), 11322853 (05:46; running 05:48), 11322858 (06:38; running 06:44), 11322859 (08:15; running 08:15), 11322862 (09:02; running 09:03), 11322864 (10:15; running 10:16), 11322866 (10:33). I-X11: 11322852 FAILED 08:51 (storage write errors on babel-q5-16); one retry 11350928 on general (exclusions + q5-16), RUNNING 09:11 babel-w5-28, exact restore. I-X12: 11322859 (ln-ut seaquest-s1) FAILED 12:12 (Errno 512, babel-m5-20); one retry 11352210 on general (exclusions + q5-16, m5-20).
- [x] 4.9 I-X10: ut plain qbert-s1 and asterix-s1 failed on storage write errors 01:24–01:25; one retry each (11347230,
      11347233, general). RUNNING 01:35; restore exact (0 files quarantined), past restore points 01:38. A second failure stops for judgement.
- [ ] 4.10 Evaluator robustness: Worker.load should not require `target` for evaluations (I-X10); with the 4.6 batch.
- [x] 4.8 D-X27 graceful move of ut plain qbert-s2 (11338203) off babel-q5-24 (rate ≈ 380–405 vs 590–650; node
  contention, deep 30). Owner approved 23:01; done 23:02–23:05, now on babel-t5-28; restore exact, ≈ 800 steps/s (23:09).
- [ ] 4.6 I-X8 code finding: run quarantine only under the trainer lock (run_pack/recovery order); test; release with
      the next code change (not mid-phase).

## 5. Interim report (phase 1)
- [~] 4.W W&B logging (I-X5): phase-1 backfill done and verified (20:58); recurring job 11321268 at f878ec2 (I-X7 finished-run cut fix; replaced 11316133 at 04:35) RUNNING since 06:48, 16 finished runs uploaded to 50M and verified; phase 2 cancelled.
- [x] 5.0 Preliminary report.md (24 plain controls) written 16:20 2026-11-29: analyze_arx.py at adde5fa on standby
      11322227; 7 figures; tables in results/prelim-adde5fa/; 204 table cells checked against the CSVs by script;
      5 values recomputed from raw files. Labelled PRELIMINARY; not audited; not the interim; phase 2 not started.
  - [x] 5.0a CLOSED 2 Dec: disclosed in final report §3.1 (cause unknown; gradient growth from ≈30M). Investigate PDC Seaquest s2 late decline (training return ≈ 3,000 at 28M → ≈ 600 at 50M; 50M eval 782)
        and C51 Seaquest s1 late decline (report §3.4) before the interim report.
        First look (deep 15): s2 gradient norm ×3 and level-4−base gap ×2 from ≈ 30M; next: per-module gradient
        norms and trunk-gradient cosines (aux vs base) for s1 vs s2.
        Deep 16: per-module gradient norms: s2 growth largest in the trunk (conv1 ×3.3), heads less (base ×2.1,
        level 4 ×1.5); aux heads not larger than base. Next: per-head trunk-gradient cosines from saved models.
        Deep 21: C51 Seaquest s2 also lower at 50M (1,811.8) than at 10M (2,468.6); include it.
  - [x] 5.0b CLOSED 2 Dec: disclosed in final report §3.3.3 (behavior collapse; evaluation unaffected). PDC upper-tail Breakout s1 behavior collapse from ≈ 25M (deep 20): training return 23 → 4, coverage window
        32K → 3.7K cells, bonus-changed share 0.29 → 0.42; mean evaluation equal to plain PDC (11.2 vs 10.7). Assess
        with seed 2 and other games in the exploration comparison; no tuning (β, ρ, k fixed).
        Deep 24: no early collapse to 6–7M in qbert-s1, seaquest-s1, breakout-s2; PDC breakout-s2 coverage dipped at
        4–5M and recovered; PDC bonus-changed share 0.31–0.46 vs C51 0.19–0.31.
- [—] 5.1 Superseded by the final analysis, report and audit (2 Dec). analyze.py for 4 games × 3 methods × 2 archs × 2 seeds; interactions; 10M milestone comparison.
  Plain c51/hlgauss continuations: join the 0–10M evaluations from the read-only milestone (this study's directory has
  55 points, not 74) before any learning-curve comparison (deep 25).
  Take each run's behavior from run_manifest.json, never from config.json (pre-move controls lack the field; deep 4 D4-1).
  Take segment commits from config.json + ledger + sacct and code_segments.jsonl (it starts at 1ee3331; deep 14).
  Action counters: plain controls count from a restore, random + greedy = env − counters_started_env_step − 1 (deep 16; F11).
  Finished fresh runs: random + greedy = env = training_steps − 1 (horizon train-check without action; deep 20).
- [—] 5.2 Superseded by the final analysis, report and audit (2 Dec). Interim report (report.md, in place) labelled "original-four-game subset; full study incomplete"; results, seed variability,
      normalization effects, PDC diagnostics, incidents, limitations.
- [—] 5.3 Superseded by the final analysis, report and audit (2 Dec). Audit of the interim report (four passes + independent auditor); push.

## 6. Phase 2 production — CANCELLED 2026-12-01 12:47 (owner); kept for the record
- [—] 6.1 Launch arx-p2-* (plain on general, layernorm on preempt); restored runs: c51-pong-s1/s2, c51-spaceinvaders-s2
      from their checkpoints; c51-spaceinvaders-s1 from scratch (old outputs quarantined).
- [—] 6.2 All 80 at 50M; evaluations and diagnostics. (cancelled)

## 7. Final
- [x] 7.1 DONE except external review (3b.8, PENDING): report, audit, handover, reviews closed 13:04 2 Dec. Final report (80 runs; four-game aggregates only); final four-pass audit; independent audits; external-review package; handover;
      ACTIVE 2 Dec: final analysis 11:13–11:17 (results/final-20261202/, verifier all agree); pending analyses (matched 10M, discovery,
      mechanism, projection, diagnostics) 11:20–11:25 (pending_analyses.py); target==online all 80 (target_all.out); draft 1
      committed 2f474a2; critique round 1 running. Then: revise, more rounds, four-pass audit, then 0.23 storage fix.
      close reviews.
  - [x] 7.1a DONE 2 Dec: report §2.5 and appendix C. Disclose in appendix C (deep 39 17:05; scope corrected deep 41 21:04): in all 24 plain controls, action counters and code_segments.jsonl start at the move to amendment code (16 C51/HL-Gauss continuations at 22.0–24.1M; 8 fresh plain PDC runs at 11.8–13.7M; commits 9b988e0 / 114d790). Identity r + g = env − started − 1 holds in all 24. Earlier provenance rests on CONTINUATION.json + checkpoint hashes (continuations) and the ledger commit SHAs (fresh PDC).
