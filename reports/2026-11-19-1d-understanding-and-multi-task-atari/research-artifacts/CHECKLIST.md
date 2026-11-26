# CHECKLIST — study 2 (updated 2026-11-20 10:26 EST, review 11)

Legend: [x] done · [~] active · [!] blocked · [ ] pending. Owner: O = orchestrator; SA-x = sub-agent (verified by O).
Deadlines from project.md §0.1 (H1): M1 Fri 14:00 · M2 Fri 20:00 · M3 Fri 24:00 · M4 Sat 04–12 · M5 Sun 12:00 ·
M6 Sun 24:00 · M7 Mon 06:00 · M8 Mon 10:30 · M9 Mon 11:00.

## 0. Non-negotiable owner instructions (project.md §0, H0, H1)
- [x] Hourly review scheduled (cron 9eedf91f, :07; first fire 00:26). Re-create after any restart (§8.3). O.
- [ ] Budget every submission: ≤ 8 general / ≤ 24 preempt GPUs, ≤ 30 CPU cores (preempt_cpu_qos), standby included. O.
- [ ] Never touch other projects' jobs/dirs; never delete `~/ae-pdc/results/pdc-*`; vault/OGPO read-only; sketches read-only.
- [ ] Standing rules: no unexecuted work as results; no forced positives; no "done" while jobs run; privacy (no name/
      email/keys in logs or external requests; sanitise $USER in harvested files).
- [ ] Every research artifact under reports/2026-11-19-…/research-artifacts/, mirrored at each review; commit + push.
- [ ] Deadline Mon 11:00 holds; apply §0.1 fallbacks at their triggers; preempt/spare speed by the upside rule.
- [x] H2 (owner 12:39–13:25): username removed from all three commits; history rewritten, pushed 13:25 (IMPLEMENTATION-LOG). O.
- [x] H2: Part B mechanism checks C1–C3 — SUPERSEDED by H3 (19:10): jobs 11226775/76 cancelled 19:13 before start. O.
- [x] H3 (owner ≈ 19:10): Part B stopped; its report 00 sections marked "Superseded for now" (text kept, 19:14). O.
- [x] H4 (owner, received by 22:45): harvest cap may be raised to 10 MB → `AE_HARVEST_MAX_KB=10240` in config.sh (22:45). O.
- [~] H5 (owner, Sun 19:42): c51 at lr 1e-4, seeds 1–3 (pmt-final-c51-lr1e-4-s1..s3) submitted 19:44 on preempt (11250627–29, d8112c5), after the diagnostics take their general slots; addendum to report 01 after the deadline. O.
- [~] H7 (owner; revised Mon 13:45, then 18:10: every run to 400,000 steps with a final evaluation there, PDC per-head too): c51 lr1e-4 s1/s2, hl s1/s2, pdc-hl-c51 s3/s1 (resumed from 100k) + sticky-off c51, hl s1 (scratch, noop 30); then a report 01 addendum (DECISIONS 13:00, 13:45, 18:10).
  - [x] 18:05–18:08: all 7 live runs checkpointed by SIGUSR1 and cancelled; recipes regenerated (400k, --eval-all-heads for PDC, log carry-over); babel-m5-32 excluded (hung 11258672).
  - [x] 8 runs running (18:53): each resumed at its checkpoint step toward 400k; 7 carried logs (pdc s3 curve 100k–131k in its old results dir, merge at analysis).
  - [x] (superseded 2026-11-25 by 500k; 400k reached by c51 s1–2, hl s1–2, sticky-off hl, PDC s1, s3) finish (re-forecast review 104, Tue 13:11, rates 09:25–13:11 incl. evaluations): hl s2 Tue ≈ 16:10; hl s1, c51 s2, c51 s1 Tue ≈ 22:45 – Wed ≈ 00:10; sticky-off hl Wed ≈ 10:30; PDC Wed ≈ 11:30–12:00; sticky-off c51 Wed ≈ 16:30.
  - [x] 2026-11-25 11:00 (owner): extended to 500k, deadline Thu 09:00; PDC 400k per-head evaluation stopped (owner option 2). 10:57 USR1 checkpoints, 3 jobs cancelled; recipes regenerated; canary 11276536 healthy; 7 others submitted (DECISIONS 2026-11-25).
  - [ ] 8 runs reach 500k: forecast (review 135) c51/hl ≈ 22:00–23:00, sticky-off c51 ≈ 03:15, PDC s1 ≈ 03:30, PDC s3 ≈ 06:45–07:00 (7.4k steps/h on babel-p9-20; per-head ≈ 5.1 h; critical); 7 of 8 done (sticky-off c51 02:20, 0.961; PDC s1 02:44, 0.571); check at each hourly review; if PDC s3 passes ≈ 08:00, tell the owner.
  - [ ] then: harvest, curves at every 50k, PDC per-head eval at 500k, compare at 400k (common to all) and at 500k; noise check = mean of the 450k and 500k evaluations per run (single evaluations swing ±0.1–0.15, review 111); merge 0–100k from pmt-final and pdc s3 100k–131k; addendum, audit.
  - [x] checkpoint/replay check · [x] --sticky/--noop-max + test · [x] recipes · [x] canaries (13:25) · [~] runs (8 released 13:07–13:27) · [ ] analysis · [ ] addendum
- [x] H6 (owner, Sun 20:00; done Mon 10:51): diagnose why recipes win or lose before the deadline (PROJECT.md H6): extra seeds cancelled 20:03, 15 final-network diagnostics held; H5 c51 lr 1e-4 moved to general 20:03; twohot ablation (anchor 7) ×3; action-value diagnostic (run_qa) on pdc-hl-c51, hl, c51 final networks; report 01 opening section on training and architecture; observation (b). O.
  - [x] §0 training/architecture section written (829ad03). [x] tests job passed (45 passed). [x] diagnostics pdc-hl-c51 s2/s3 done (FINDINGS 21:42, 21:56).
  - [~] Q1 ladder: c51 lr 1e-4 s1–s3, twohot s1–s3 running (general). [~] Q2 checks: pdc-hl-c51 s1, s2 done (one-step choices of levels = base), s3 running; noise check done; head-follow s1–s3 done (levels lose over several steps; tracks evaluation); switch-rate run s1 done (dithering partial); c51 s1 check done; hl s1, c51 s2 running; Q1 50k read (distributional backup); report §12 drafted; s2/s3 held for general; c51/hl s1–s3 on preempt (DECISIONS 22:30). [~] 9 diagnostics (pdc-mse-qr, qr, c51-precond) on preempt; c51/hl diagnostics held until their checks end.
  - [x] h6_qa.py and h6_scores.py run; report 01 §12 (Q1, Q2, torso, observation (b)) and §10 updated; audit 5 done 08:10.
  - [x] twohot s3 100k → final table; twohot torso → §12.4; numbers re-checked; header; report 01 certified 10:51 (G2.8, M8, M9).
- [x] H3: Part A deeper diagnosis and verification with the freed compute; design + predictions in DECISIONS before
      runs; new report 00 section with its own audit. Priority: Phase 2 critical path, then this, then upside. O.
      - [x] Design + predictions P-D1…D6, P-N1, V1–V4, P-S1, P-M1 (DECISIONS 19:19); brief RA/briefs/p1d-deepA.md (861190f). O.
      - [x] Code sub-agent (worktree): fixedpoint.py, deep_partA.py, --report-updates, analyze_deepA.py, tests (8 commits). SA.
      - [x] Review diff (defaults unchanged; FP math; independence of V1 code); merged 20423ea (DECISIONS 20:02). O.
      - [x] Recipe p1d-a-deep (tests → D + V1 + V4 → S → V3 → N → M), phases syntax-checked; submitted 20:02 (11229404, fe774d1,
            preempt); on general since 22:35:32 (babel-s5-28). Tests: 127 passed (V2); decompose ok 22:37:30; V1: 48,000 W1 values
            recomputed, max |Δ| 2.9e-7, 0 over 1e-3. COMPLETED 23:11:53 (all 6 phases ok; 1,505 KB). O.
      - [x] Harvested 23:13; analyze_deepA.py → RA/results/deepA/: 11 supported, P-D3 undecided, V4 refuted (2 of 18). O.
      - [x] Post-hoc check (labelled): QR κ 1 moderate-step sweep W1 = exact FP (C 0.2714 vs 0.2711). O.
      - [x] Report 00 §6.7 written (23:20); §6.4 corrected (2 statements + 1 clarification, dated); §8 item 2 note. O.
      - [x] Audit of §6.7 (sub-agent; RA/audits/2026-11-20-audit-H3-report00-s6.7.md): 62 rows, 1 high (H53: §6.2/§9
            "upper bounds" false), 2 medium (H33, H48), 17 low. All fixed in report 00 at 23:49 (each checked against the
            harvested JSON first). O/SA.
      - [x] Auditor re-checked the fixes (16 fixed, 4 partly, 2 new low): the 6 remaining corrections applied at 23:53;
            report 00 status → complete (G1 + H3 addition). M5 met (due Sun 12:00). SA/O.

## 1. Start-up (project.md §2) — P1.0 / G2.0 (part)
- [x] `bin/ae paths`; PROJECT.md symlink; required reading in full (log 23:30). O.
- [x] venv2 + scripts/env_study2.sh + scripts/study2/{build_venv2.sh, startup_checks.py, devrun.sh} (commits faec574, 9ab94ff). O.
- [x] Start-up checks: envpool 26/26, ale-py 26/26 + clone/restore, W&B ok, JAX GPU (devrun, 23:2x). O.
- [x] p1d-env (11219851) cancelled: superseded by the same checks on the standby (DECISIONS 23:31). O.
- [x] Limits re-measured 23:37, unchanged (CARD project notes). O.
- [ ] IMPLEMENTATION-LOG entry with venv2 versions (done 23:40) — mirror. O.

## 2. Phase 1 — Part A (1-D sketch §1–§7; project.md §5.2) — due M3 (tabular), M5 (all)
- [x] P1.1 `src/pdc_wdist/` (cc43347; 26 tests pass, rerun by O 23:3x) + tests (point masses, coin, Gaussians, scipy W1, W2 brute force, inequalities, speed). SA-wdist.
- [x] P1.2 `src/pdc_toy1d/{chain,gt,gt_run}.py` (aa480ed; 32 tests; T bulk check 20/20, FINDINGS 23:53) + tests (closed forms D/C, GT mean = V, level-k identity A2, MC rule, T outside mass). SA-chain.
- [x] P1.3 heads + tabular learners (befc076; 33 tests) (9 learners) + MLP (variant C) + driver + tests (projection, HL edge bias, PC51 direction,
      QR vs reference, convergence on D, PDC level 1 on C). SA-learn (launched ≈23:40; brief inv/p1d-learn).
- [x] Part A settings fixed (DECISIONS 01:00: random init, kappa 0.01 control, R7, ranges, supports). O.
- [x] P1.4 canary: p1d-a-tab-C cancelled (no CPU start, E3 at 02:07) → p1d-a-tabg-C (11221390, general, 20k/40k). All 9 learners done; step sizes interior;
      7/9 extended to 40k and still falling 7–37 % over 36k→40k → budget raised to 200k (DECISIONS 02:17). Keep as budget-sensitivity check. O.
- [x] GT jobs: full 10⁶-episode MC check per variant (5): C, D, S, G 20/20; T unclipped 18/20 as registered (FINDINGS 04:37). O.
- [ ] T clipped [−10, 10] check rerun on gt200 T (in the analysis job). O.
- [x] P1.5 tabular sweeps + reporting seeds at 200k: p1d-a-tab200 (11221576) COMPLETED 04:26, harvested (npz → $S2/p1d/tab200_results,
      DECISIONS 04:29). Extensions to 400k 23/48 non-D runs; edges: MSE on G, T (FINDINGS 04:37). O.
- [x] P1.5b Analysis job p1d-ab-analyze (11222806, 7b21caa; collect step done by hand, prefix bug): figures/tables, convergence
      (10/45 κ1 still > 5 % at T, mostly noise floor), T clipped 20/20, Part B summary. Harvested; report 00 §6.1–§6.2, §7 written. O.
- [x] P1.5c Reading job p1d-a-reading (11223049, 170c08f): A2, A4, A6 tables and MLP neighbour-lr robustness; report 00 §6.3–6.5 (df76625). O.
- [x] A6 control (DECISIONS 05:35): sweep with a lower lr range, choose by mean error on seeds 0–2, report 10 seeds; C/S/G/T × {C51, PC51,
      QR κ1, QR κ0.01, MSE}. Recipe exp/p1d-a-a6.sh + scripts/study2/a6_select.py (de7f4a8) ran 07:32–07:43 on a preempt GPU as a CPU host (11223696, DECISIONS 07:28); 680 runs; read in report 00 §6.3 and FINDINGS 07:48. O.
- [x] Read A1–A6 per variant; report 00 §6.3–§6.5 and §8 Part A written (ladders checked per state, figures stay on the cluster). O. (M3)
- [~] P1.6 MLP stage on C: κ1 (p1d-a-mlp-C) and κ0.01 (p1d-a-mlp-C-k001g, 11222923) done + harvested. Selection noise: chosen lr often a
      one-point dip; L4 κ0.01 bimodal (4/10 seeds diverge-like). Robustness: neighbour-lr reports in p1d-a-reading; then record the reading. O.
- [x] P1.7 rollout check K ∈ {25, 100, 400} × 10 seeds (p1d-a-rollout 11222985; FINDINGS 05:32; report 00 §6.6). O.
- [ ] Figures: distance vs state per variant; PDC ladders (to full GT and to own target). O/SA.
- [x] Predictions A1–A6 marked with evidence in report 00 (A6 from its control, 07:48). O.
- [ ] Optional controls (only if time): two-path control; PDC with 3-step base. O decides.

## 3. Phase 1 — Part B (1-D sketch §8; project.md §5.3) — built Sat, run Sat–Sun — SUPERSEDED FOR NOW (H3, 2026-11-20 19:10)
- [x] Code: task B, B2, tabular PDC critic (N = 4 next actions, 101 atoms), 6 arm types, oracle enumeration, actions-only U_k,
      evaluation; tests incl. reproduce §4.5 table to 3 decimals. SA-explore; 187ca78, 47 tests (R14 data-consistent oracle, R15 m3 warm-up).
- [x] Part B jobs (E3, DECISIONS 04:28): p1d-b-m2 (11221702) done 04:40, p1d-b-m13 (11221703) done 04:51; both harvested. O.
- [~] E3 slot sequence: k001 (CPU, cancelled 05:18, > 30× slower) → p1d-ab-analyze (done) → k001g (done) → p1d-a-rollout (done) →
      p1d-a-reading (done 05:56) → pmt-grid-hl-lr1e-4 moved to general, running since 05:58 (DECISIONS 05:57). O.
- [~] Part B mechanism checks (owner H2; design + predictions DECISIONS 13:30; replaces the log 05:15 anomaly item):
      - [x] Brief RA/briefs/p1d-mech.md (689fbc9); code sub-agent (7 commits, merged ff to main 7db438e after review): options q_step 1/n, frozen exact Q0 target, level step,
            n_cand 16 (superset stream), choice share, Q0 snapshots, warm-up-end levels; defaults bit-identical; tests. SA-mech.
      - [x] Review diff (critic, control loop, driver; defaults unchanged); merged; verdict rules fixed (DECISIONS 14:06). O.
      - [x] SUPERSEDED (H3): jobs p1d-b-mech (11226775: tests, reproduction, C1, C2, k 8 baseline) and p1d-b-mech3 (11226776: tests, C3a, C3b), cancelled 19:13 before start;
            submitted 14:05 at 420650a; pending (preempt: 640 waiting at 16:27, start estimate Sun 20:45). If not started by
            21:30 → general slots ≈ 21:51 and 22:59 (DECISIONS 16:28). Tests are each job's first phase. O.
      - [-] SUPERSEDED (H3): analysis on the laptop (tables per prediction P1.1–P3.5). O.
      - [-] SUPERSEDED (H3): report 00 §7.4 + §8 mechanism statuses; audit of the new section. O/SA.
- [x] Measurement 1 spread check (p ∈ {0.5, 0.7, 0.9, 0.99}); §4.5 reproduced to 3 decimals (report 00 §7.1). O.
- [x] Measurement 2 control: 16 configs × N {10, 20, 40} × T {0.02, 0.05, 0.2} × 30 seeds (registered sizes; report 00 §7.2). O.
- [x] Measurement 3 B2a/B2b (report 00 §7.3). O.
- [x] Predictions B1–B4 marked; outcome table read (report 00 §4, §8; G1). O.

## 4. Phase 1 close — G1 (due M5 Sun 12:00)
- [x] Report 00 complete (coverage, predictions, interpretation, limitations); audit by a sub-agent (recompute sample); certification. O/SA-audit. G1 CERTIFIED 09:10.
      08:31: G1 audit sub-agent started (brief RA/briefs/p1d-audit-g1.md; output RA/audits/2026-11-20-audit-G1-report00.md); then fix → re-verify → certify.
      Audit done (97 rows: 5 high, 20 medium, 24 low); all 25 high/medium re-checked; 24 fixed (82dffa4); [x] R04 figures
      (p1d-figs 11224403); [x] re-verification (6 partly fixed + 6 new errors, 1 high; all 12 fixed and checked by O); [x] low findings
      (22/24 in report, R96 in FINDINGS, R36 recorded); [x] certification statement in §11.
- [x] Log "G1 passed"; mirror; push.

## 5. Phase 2 — build (project.md §6.1–§6.3) — G2.0–G2.3, due M1/M2
- [x] mta-spec.md v1 (research-artifacts). O.
- [x] Storage step 0: ckpt/ 15 GB, 174 files deleted 23:38; HANDOVER.md updated (IMPLEMENTATION-LOG 23:38). O.
- [x] Heads/net/losses/reference/atari_refs (47d3ae9; 39/40, timing test contended) + tests (every target vs reference; PC51 gradient; double Q; GPU update time). SA-heads.
- [x] Envs/replay/train/logging/checkpoint (9719612; 26 tests + 3 opt-in; Gbar floor 1.0) + tests (stack rebuild, n-step masking, stratified batch, Ḡ, resume determinism). SA-loop.
- [x] Integration: real anchors in the loop (canaries, grid); real-config test per anchor (36ba683); K-packed not used (one run per GPU). O.
- [x] Horizon check + value-bias hooks verified: canary eval records and grid 25k records hold both (FINDINGS 06:11). O.
- [x] §6.7 diagnostic code (83777c0; adapter.load_run 3fff4cf; 54 tests pass, re-run by O; real-network rate 7,403 agent steps/s): ale-py states + equivalence test vs envpool frames; rollouts; GT per level k; pdc_wdist measures. SA-diag.
- [x] Canary: 6 jobs pmt-canary-* (11220966–72, general L40S, 6,000 steps; all harvested: 2.67–2.71 sps, 25.3 GB; PDC 2.0 sps, 31.6 GB; DECISIONS 02:25) → time/update, env time, GPU util, memory, K = 1/2(/4) throughput, ckpt size;
      read first metric line of each. O. → re-forecast; apply fallback "> 16 h per packed 100k run → grid 50k".
- [x] Audits 1–3 by separate sub-agents (1: 80 rows, 3: 82 rows, 2: 66 rows; 0 high; all medium fixed in 91967f9 and 36ba683) (code vs spec; tests; protocol vs BRC + Atari-100k incl. HNS refs) → dated files;
      fix + re-verify. Audit 4 = C51 canary curve vs BRC Table 5 / published numbers, recorded. SA-audit ×3, O.

## 6. Phase 2 — before the grid (§6.4) — G2.4, due M2 Fri 20:00
- [x] Tie-rule margin 0.0087 HNS (DECISIONS 23:42; scripts/tie_margin.py, f59295c). O.
- [x] Storage threshold 400 GB (DECISIONS 23:42). O.
- [x] W&B naming + selection script tested on canary output (scripts/study2/select_lr.py, db0015b; DECISIONS 02:25). O.
- [x] du-log CPU job pmt-dulog (11220757) started 06:43; samples every 3 h into results/pmt-dulog/*/du.log (06:43: 174 G of 500 G). O.

## 7. Phase 2 — grid / final / diagnostic — G2.5–G2.7
- [~] Grid: 6 anchors × lr {3e-5, 1e-4, 3e-4}, seed 0, 100k (18 runs). Canary pmt-grid-pdc-hl-c51-lr1e-4 (11221633, general) submitted 02:25 →
      first learning line OK (2.02 sps) → released 02:59 after audit 2: 6 PDC general (11221633, 11221947–56), 12 preempt (11221958–94),
      c51-lr1e-4 moved to general (upside item 1). Keep moving pending preempt → general as slots free. O.
      04:10 hl-lr3e-5 started on preempt; hl-lr1e-4 preempted 04:09 at step 3,286 (no checkpoint), pending again.
      10:15 c51-precond-lr1e-4 preempted at step 42,996 (checkpoint written, requeued); pending (Priority). Move it to general
      when c51-lr1e-4 ends (≈ 15:47; watcher event general-slot-free) unless it started on preempt (DECISIONS 11:28). O.
      12:09 qr-lr3e-4 preempted at step 83,227 (checkpoint kept, requeued); Features widened to +L40|A6000 (DECISIONS 12:28).
      Slot order: c51-lr1e-4 slot (≈ 15:21) → c51-precond-lr1e-4; hl-lr1e-4 slot (≈ 17:31) → qr-lr3e-4 if still pending. O.
      14:29 c51-precond-lr3e-5 (74,786) and 14:40 hl-lr3e-5 (91,037) preempted, checkpoints kept. 15:21 c51-precond-lr1e-4 → general
      (DECISIONS 15:21); started 15:24, resumed from ckpt-000042996 with replay (verified). 16:26 c51-lr3e-4 preempted at
      step 95,444 (checkpoint kept); 16:29 qr-lr1e-4 preempted at 93,779 (checkpoint kept). 17:24 hl-lr1e-4 done but
      requeued by Slurm → held, cancelled, harvested; c51-lr3e-4 → general 17:27 (DECISIONS 17:29). Next general slots:
      hl-lr3e-5, qr-lr3e-4, qr-lr1e-4, c51-precond-lr3e-5, then finals (PDC first). O.
- [x] hl-lr1e-4 done 17:24 and harvested (4 of 18 grid runs done). O.
- [x] pdc-mse-qr-lr1e-4 done 17:38 and harvested (5 of 18); hl-lr3e-5 → general 17:38. O.
- [x] qr-lr3e-5 17:42, pdc-hl-c51-lr3e-5 17:45, pdc-hl-c51-lr1e-4 17:48, c51-lr3e-4 18:06 done, harvested (9 of 18). O.
- [x] c51 grid read: best 3e-4 at the edge → edge run pmt-grid-c51-lr1e-3 (11228612, submitted 18:11; DECISIONS 18:10). O.
- [x] c51-lr1e-3 COMPLETED 05:56 (11228612; not PREEMPTED), harvested. c51 selected lr 3e-4 (0.3725 / 0.4628 / 0.5402 / 0.3181 at
      1e-3; reading of review 30, case a); finals s1–s3 (11234009/10/14) + pmt-diag-c51 (11234015) at ae47eb5 (preempt). hl s2 → general 05:58, runs 05:59. O.
- [x] c51-precond-lr3e-4 18:12, pdc-hl-c51-lr3e-4 18:25 done, harvested (11 of 18). O.
- [x] pdc-mse-qr-lr3e-5 done 18:42, harvested (12 of 18). pdc-hl-c51 final s1 → general 18:45. O.
- [x] pdc-mse-qr-lr3e-4 done 18:55 (13 of 18). pdc-mse-qr selected lr 1e-4 (0.2385 / 0.2622 / 0.1568); finals s1–s3
      (11228941/43/44) + pmt-diag-pdc-mse-qr (11228945) submitted 18:56 at eab48d9. pdc-hl-c51 s1 runs (18:47), s2 → general 18:56. O.
- [x] hl-lr3e-5 done 19:04 (requeued by Slurm → held, cancelled, harvested; 14 of 18). hl selected lr 1e-4 (tie rule,
      +0.0032); finals s1–s3 (11229008/10/12) + pmt-diag-hl (11229013) submitted at ad4d17f. pdc-hl-c51 s2 runs 18:59, s3 19:08. O.
- [x] qr-lr1e-4 done 19:18 (requeued by Slurm → held, cancelled, harvested; 15 of 18). pdc-mse-qr s1 → general 19:21. O.
- [x] qr-lr3e-4 done 20:23 (requeue handled; 16 of 18). qr selected lr 1e-4 (0.3698 / 0.3807 / 0.3241); finals s1–s3
      (11229539–41) + pmt-diag-qr (11229542) at 6c11bc6. pdc-mse-qr s2 → general 20:24. O.
- [x] c51-precond-lr3e-5 done 21:52 (IQM HNS 0.2898; recorded PREEMPTED and requeued → held, DONE and 4 evaluation
      rows verified, cancelled, harvested; 17 of 18). pdc-mse-qr s3 (11228944) → general, runs 21:55. O.
- [x] c51-precond-lr1e-4 done 22:33 (requeue handled; 18 of 18). c51-precond selected lr 1e-4 (0.2898 / 0.3805 /
      0.2834); finals s1–s3 (11230716/17/19) + pmt-diag-c51-precond (11230722) at bc6b485 (preempt). p1d-a-deep
      (11229404) → general, runs 22:35:32. O.
- [x] pdc-hl-c51 selected lr 1e-4 (centre best: 0.3075 / 0.4221 / 0.3059); finals s1–s3 (11228734–36) and
      pmt-diag-pdc-hl-c51 (11228737) submitted 18:28 at 16c5763 (preempt; to general by DECISIONS 18:28). O.
- [x] c51-lr1e-4 done 15:19 and harvested (3 of 18 grid runs done). O.
- [x] Fix: fresh restart (no checkpoint) appends to old logs: train.py truncate + test (b362505; DECISIONS 05:14). Finals at ≥ b362505. O.
- [x] First grid runs done and harvested: hl-lr3e-4 13:10, c51-lr3e-5 13:22 (status done, 100k, 4 evaluations). O.
- [ ] Grid curve reader: keep only rows after the last step reset (grid runs keep the old behaviour). O.
- [x] Grid health at 25k: eval 29–33 min (bounded by the 27k-step cap; FINDINGS 06:11); horizon ≥ 20 kept windows in 21–26/26 games per level;
      PDC finals wall 22 → 30 h (DECISIONS 06:11). O.
- [ ] Upside: 10 other grid settings on preempt if running at release. O.
- [x] Selection per anchor with tie rule (+ edge lr if best at edge) → release that anchor's finals at once (C8). 6 of 6 done 05:59 Sat; report 01 §7 written. O. (M4)
- [~] Finals: 6 × seeds 1–3 at 100k (18 runs); upside seeds 4–5, 200k target; per-head PDC eval. O. (M7 Mon 06:00)
      18 released; 18 done (M7 met 11:28; all six anchors s1–s3; c51 s3 11:28; c51-precond s1–s2; c51 s1–s2; qr s3 05:13; FINDINGS 10:16–05:14); 0 running; last (c51 s3) Sun ≈ 11:30–12:40.
      Upside item 3 (DECISIONS 03:27): [~] seed 4 × 6 anchors, submitted 03:28 (11244341, -343, -344, -345, -349, -351; preempt), move to general in order (pdc-mse-qr running since 03:42; pdc-hl-c51 since 04:38; hl since 05:11; qr since 05:14; c51-precond since 05:25; c51 since 06:23): hl DONE 16:35, c51-precond DONE 17:18, qr DONE 17:26, c51 DONE 17:33 (all harvested), the two PDC runs running; [~] seed 5 per later slot only if its upper forecast ends before Mon 06:00 (PDC first): pdc-mse-qr s5 submitted 06:23 (11245243, preempt), moved to general 09:16; [~] non-PDC s5 at the c51 s3 slot: hl s5 submitted 07:26 (11245553, preempt; DECISIONS 07:26); qr s5 (11246542) and c51-precond s5 (11246543) submitted 10:26 (preempt) for the next slots (review 64 order: qr s5, c51-precond s5, c51 s5, canary); qr s5 running on general since 16:40; c51-precond s5 running on general since 17:18; c51 s5 moved to general 17:29; [~] c51 s5 (11247282) submitted 12:26 (preempt) for the c51-precond s4 slot (upper end Mon ≈ 05:25).
      [~] Upside item 4 (DECISIONS 12:27): diagnostic on the 18 final networks (seeds 1–3; ≈ 2 h each); 18 recipes (make_diag_final.sh);
      canary pmt-diag-pdc-hl-c51-s1 (11247288) submitted 12:27 (preempt), running on general since 17:40 (c51 s4 slot; loaded ckpt-000100000); [~] other 17: canary first game ok (Alien 161 s); 14 submitted 17:47 (preempt; PDC first); [x] c51 s1–s3 submitted after 7a0a09c (11249766–68). [x] canary DONE 19:41, harvested (FINDINGS 19:43; matches §9). pdc-hl-c51-s2 (11249728) running on general since 19:43 (canary slot).  pdc-hl-c51-s3 (11249746) running on general since 19:48 (hl s5 slot).
      Generator: copy make_grid.sh → make_finals.sh (seeds 1–3, selected lr, group pmt-final, --eval-all-heads for PDC,
      constraint L40S|6000Ada|A100_80GB; DECISIONS 03:01). P1.6b MLP κ 0.01 control p1d-a-mlp-C-k001 (11222002, CPU) queued.
- [x] Diagnostic on 6 grid networks (seed 0, selected lr), 100 states/game, K = 100. O. (M6 met 05:20; analysed 05:26)
      - [x] Check select_lr.py on runs with an early restart: safe (DECISIONS 08:28). O.
      - [x] Canary pmt-diag-canary (11224087): passed; 9.1–9.4k agent steps/s; ≈ 1–4 h per network (FINDINGS). O.
      - [x] Generator exp/make_diag.sh <anchor> <lr> (final 100k checkpoint only). O.
      - [x] At each selection: make_diag.sh + ae submit pmt-diag-<anchor> (preempt): 6 released. O.
      - [x] Runs: 6 of 6 done (pdc-mse-qr Sat 13:29; pdc-hl-c51 Sun 03:03; hl 03:11; qr 04:36; c51-precond 05:11; c51 05:20); tables checked (FINDINGS 13:30–05:22). M6 met 05:20. O.
      - [x] Analysis (report 01 §9, 05:26; scripts/diag_summary.py; FINDINGS 05:26). Audit in audit 4. O.
- [ ] Storage rules: replay ckpts only for stoppable runs; latest only; delete grid ckpts after evaluation; keep 6 grid weights. O.

## 8. Phase 2 close — G2.8 (due M8 Mon 10:30)
- [x] Report 01 analysis package accepted (fbe7b88; 10 tests pass on Babel; canary smoke matches stored IQMs; DECISIONS 05:36). O.
- [x] Smoke report01 on grid partials at 25k (08:29, Babel, live folders, read-only): rc 0, 18 runs read, all PARTIAL, 0 dedupe drops (verified
      against the files); stale summary.json in the 3 restarted runs until their next evaluation (DECISIONS). O.
- [x] report01 on the 18 finished finals (seeds 1–3) + 19 grid runs (11:32, Babel, dulog allocation; 0 PARTIAL; 6 IQMs recomputed
      independently on the laptop, all agree to 3 decimals). Outputs: RA/results/report01-final/. O.
- [~] Report 01: [x] every anchor and every pairwise comparison (IQM + CI, per-game wins, lr-1e-4 view; §8.1, 11:32);
      [x] §8.2 PDC per-head interval view; [x] §8.3 value bias (Q-E3), mechanism logs; [x] §8.4 horizon check (Q-E2) (11:35);
      [x] diagnostic (§9); [x] §10 interpretation, limitations, decisions (13:27; 10.1 partial until seeds 4–5 and item 4 end). O.
- [~] Final audit (sub-agent recomputation) + certification: audit 4 started 17:37 (brief pmt-audit-4, report at 3df8381); [x] fixes (17:50: 3 high, 9 medium and 11 low fixed, 8 low left as wording; §11); [~] certification: partial (H1 work), final after the extension runs; manifests p1d/pmt; mirror; push. O/SA-audit.
- [ ] Deliver both reports Mon 11:00 with a short message (coverage, results, open items). O.
