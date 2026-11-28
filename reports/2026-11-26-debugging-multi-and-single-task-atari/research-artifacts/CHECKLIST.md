Updated 2026-11-26 17:25 EST (amendment A4). Status: [x] done, [~] active, [!] blocked, [ ] pending.
Every item names its evidence. Requirement source in brackets (P = project.md §, O = original_prompt.md).

## 0. Owner instructions (NON-NEGOTIABLE)
- [x] 0.1 Read project.md, original_prompt.md, prior reports/handovers/spec [O start 1–2]. Evidence: log 13:05.
- [~] 0.2 Hourly review every hour, survives context resets and restarts [O start 4, P15]. Session cron a9b77d76
      (`7 * * * *`); re-created at every session start from workspace PROJECT.md bootstrap note. Verify first fire.
- [ ] 0.3 No silent reduction of games, seeds, steps, evals, levels, validation, reporting, monitoring [O, P15.3].
      Checked in every hourly audit table.
- [x] 0.4 Initial report Fri 2026-11-27 21:00 EST + dated snapshot; training continues [O, P16]. Done Fri 20:33 EST (4.4).
- [ ] 0.5 Use all 8 general GPUs for main runs; preempt for PDC (A first, then B) [O compute]. A3 (15:27): preempt GPUs
      that PDC leaves free may run main runs; PDC keeps first access.
- [x] 0.7 A1 (2026-11-26 13:58): harvest cap 25 MB. Evidence: config.sh AE_HARVEST_MAX_KB=25600.
- [~] 0.8 A2 (2026-11-26 14:49 recorded, NON-NEGOTIABLE): training sticky 0.25 for A, B, PDC; every checkpoint evaluated
      under sticky_on (0.25, primary) and sticky_off (0, sensitivity), 10 complete episodes each, eps 0.001, condition
      + eval seeds in every record; report both separately; backfill missing conditions from saved checkpoints; record
      unrecoverable ones; verify in each hourly review. Implementation: sent to dms-core 14:4x (before 14:49). Backfill: none needed
      (no evaluation exists at 14:49).
- [~] 0.9 A4 (2026-11-26 17:22, owner): targets Group A + A PDC 250k (eval every 25k → 10 points); Group B + B PDC
      10M (35 points through 1.25M, then every 250k → 70 points); both sticky conditions, 10 episodes each; A-vs-B only
      at matched points ≤ 250k (emphasis 100k, 250k); B > 250k = extended training; deadline unchanged. Applied:
      config.py DMS_EVAL_POINTS (70), tests, make_dms.py, runs.csv (17:22). Nothing to resume/backfill (no run).
      To verify: every launcher, stopping condition, progress display, completion check and report uses A4 targets.
- [x] 0.10 A5 (2026-11-27 08:22, owner): general order B seed 1 → A seed 2 → B seed 2; PDC stays on preempt. Applied
      08:24–08:27 (D12): 16 seed-2 jobs moved to general with `after:` start dependencies. Verify at each start event.
- [~] 0.11 A6 (2026-11-27 08:22, owner): report section "Comparison with prior results" right after Results; compare A, B,
      PDC with Farebrother et al. 2024 (arXiv 2403.03950, sections + appendices) and study 1 report + addendum. See 4.6.
- [~] 0.13 A8 (2026-11-27 21:13, owner, NON-NEGOTIABLE): stop all studies; `project.md` → `project-incorrect.md`; start no job
      without owner instruction; keep hourly reviews. Applied 21:16: 33 held + 8 requeue-held = 41 held, 0 running; ae-watch stopped.
      Open until the owner gives further instructions.
- [x] 0.12 A7 (2026-11-27 21:03, owner): report states that early C51 leads neither contradict nor test the paper's
      late-training claim (verbatim text in project.md A7). Applied in report.md 21:05; keep in the final report (4.5).
- [ ] 0.6 Storage < 95 % of 500 G; may delete older study-2 PDC checkpoints only for that [O compute].

## 1. Implementation (depends: 0.1)
- [x] 1.1 dms-core (report 17:0x; my re-run test_dms_core.py 18 passed 18:20 on babel-t5-32): single game, Group B net, eval schedule (35), episode records, counters, 2 recovery ckpts +
      milestones, diag hook, bench (brief `briefs/dms-core.md`).
- [x] 1.2 dms-diag: §14 diagnostics module `diag3.py` (brief `briefs/dms-diag.md`). Orchestrator re-run 15:36 on
      11286785 (tree incl. dms-core in-progress edits): `JAX_PLATFORMS=cpu python -m pytest -q tests/pmt/test_dms_diag.py`
      → `17 passed in 430.52s`. Not yet tested against the real Trainer (wiring in 1.3).
- [x] 1.3 Reviewed net/config/anchor diffs; tests re-run by me: dms_core 18 passed (18:20), dms_diag 17 passed (15:36),
      npz test 2 passed (18:41). Full suite (agent): 180 passed, 2 failed (study-2 tests, GPU OOM in-suite; one passes alone).
- [x] 1.4 Architecture record (`architecture.md`) (P5.3): source+commit, layers, param counts, init, A vs B differences → `architecture.md`.
- [~] 1.5 Resolved configs for 6 families + manifest (P10, P18) before production. `runs.csv` (48 rows, target_steps,
      eval_points) written 17:22 by `exp/make_dms.py`; job IDs, commit and checkpoint paths added at submission.
- [x] 1.6 Production commits 84fc80c (3 Breakout canaries) and e2dafb6 (45 runs).

## 2. Validation and canaries (depends: 1)
- [ ] 2.1 Targeted tests P10 items 1–10 (map each to a test name and result).
- [x] 2.2 Packing bench (D6, D10): one learner per GPU. Packing bench (nature/impala × K) → packing decision (DECISIONS).
- [~] 2.3 Canary per family (A hl/c51 Breakout s1 running: first lines OK; A PDC, B pending on preempt; B dev canary OK).
      Canary per family A-hl, A-c51, B-hl, B-c51, A-pdc, B-pdc: finite losses, valid probs, updates counted,
      eval files, memory, throughput, diag output.
- [ ] 2.5 Dual-condition eval test: both conditions per point, sticky reaches pools (0.25 / 0), resume redoes only the missing condition, backfill from milestone file.
- [x] 2.4 Interrupted-resume canary: dev canary 18:23–18:37 (4 Nature learners; flag → 143 → resume → 0). Production
      requeue path not yet exercised. Interrupted-resume canary (kill at USR1, requeue, counters continue, no duplicate evals).

## 3. Production runs (depends: 2) — 48 runs; A4 targets: A 250k (10 points), B 10M (70 points); × 2 conditions × 10 episodes
- [ ] 3.1 Group A main: 4 games × {hl, c51} × seeds {1,2} = 16; 250k; seed 1 general, seed 2 preempt (D9).
- [ ] 3.2 Group B main: 16; 10M; 4 preempt jobs × 4 processes (D9).
- [ ] 3.3 PDC A: 8; 250k; preempt, first priority.
- [ ] 3.4 PDC B: 8; 10M; 2 preempt jobs × 4 processes; measure its speed on the first job.
- [x] 3.5 ae-watch armed 18:49 (task bcf4guyhf). ae-watch armed; preemption recovery; checkpoint freshness checks each hour.
- [ ] 3.6 Storage check each hour (du log job).
- [ ] 3.7 Evaluation coverage per run and checkpoint, both conditions: table `eval_coverage.csv` (run × checkpoint ×
      {sticky_on, sticky_off} → episodes done / 10), produced by script each review. Current (Fri 21:08): 438 / 3,840 evaluations (A seed 1: 7 runs complete at 250k, c51-seaquest at 225k; B seed 1: 7 runs, 6 to 950k; `scripts/check_evals.py` 438/438 ok, D13 cap rule). ACTIVE.
- [ ] 3.8 Backfill queue: checkpoints with a missing condition and a milestone file → backfill job; without a file →
      listed as unrecoverable with the reason. Current (Fri 21:08): empty; no condition missing.

## 4. Analysis and reports (depends: 3 partial)
- [~] 4.1 (ACTIVE; Fri 01:10: `pull_results.sh` + `analyze.py` built and run on live data: coverage.md, scores.csv,
      gaps.csv/md, curves_*.svg; 32 scores = check_evals.py count. Left: diagnostics panel, aggregates check at 100k) Analysis scripts (sticky_on primary and sticky_off sensitivity reported separately everywhere; A-vs-B at
      matched points ≤ 250k, emphasis 100k and 250k; Group B > 250k and its 10M endpoint as a separate extended section) (`scripts/`): coverage, learning curves (4 panels, both seeds), matched-step gaps
      (A c51−hl, B c51−hl, A gap − B gap, PDC − hl), HNS with audited table (Asterix human 8503.3).
- [x] 4.2 (done Fri 03:09: `scripts/historical.py` → results/historical.{csv,md}, 88 rows; spot-checked vs stored eval
      means: h7-ext c51 s1 Qbert 500k 4,762.5, final hl s1 Breakout 100k 12.7) Historical recomputation: study-2 eval on these 4 games at 100k/500k (harness `results/pmt-final-*`,
      `pmt-h7-ext-*`).
- [~] 4.3 Diagnostics summaries (support, normalization). ACTIVE (Fri 02:09): `scripts/diag_summary.py` → results/diag_summary.{csv,md},
      17 rows (A seed 1). Left: PDC level-head columns when PDC runs exist; short reading for the report.
- [x] 4.4 Initial report + snapshot `report-initial-2026-11-27.md` by Fri 21:00 EST. Done Fri 20:33 EST (data cut-off 20:33; log "2026-11-27 20:33 Initial report").
- [~] 4.6 A6 "Comparison with prior results" (after Results; in initial and final report). Subtasks:
      - [x] 4.6.1 (Fri 08:35: `results/prior_sources.md`, verified section at end) Source notes `results/prior_sources.md`: paper setup (network, games, budget in agent steps vs frames,
        reward processing, support/bins/sigma, update frequency, evaluation incl. sticky), HL-Gauss vs C51 per-game and
        curve evidence, representation/optimization diagnostics; each value with figure/table/appendix id; plot reads
        labelled "estimated from plot".
      - [x] 4.6.2 (Fri 08:35: in `results/prior_sources.md`; numbers checked against report/addendum) Study-1 notes: `reports/2026-11-17-pdc-atari/report.md` + `addendum-2026-11-18.md` corrections; HL vs
        C51 vs PDC per game, horizon, training return vs evaluation, sticky condition.
      - [x] 4.6.3 (Fri 10:09: report.md "Comparison with prior results" → Setup) Compact comparison table (network, games, budget, reward processing, support, update frequency,
        evaluation conditions) for paper / study 1 / study 2 / study 3 A / study 3 B.
      - [~] 4.6.4 (draft Fri 10:09, preliminary; refresh with A 250k, B, PDC) Matched games and horizons where data permit; agreements, reversals, plausible explanations, what blocks
        a causal conclusion; PDC where a baseline exists; missing evidence listed.
      - [~] 4.6.6 A6a: every paper and study-1 value stated beside current results. `scripts/prior_compare.py` →
        `results/prior_comparison.{md,csv}` (76 rows, Fri 08:41); rerun after each analyze.py. Compact table `results/prior_comparison_compact.md` inserted into report.md "Values side by side" (Fri 11:08); refresh at each report.
      - [ ] 4.6.5 Refresh at final report with complete A, B, PDC data.
- [ ] 4.5 Final report: figures, raw eval summaries, manifest, config differences, deviations.

## 5. Final audit and close (depends: 4.5)
- [ ] 5.1 Reconcile manifest vs sacct, checkpoints, eval files; counts by script.
- [ ] 5.2 Independent recomputation of reported numbers (audit agent).
- [ ] 5.3 Handover complete; release allocations; stop monitoring.
