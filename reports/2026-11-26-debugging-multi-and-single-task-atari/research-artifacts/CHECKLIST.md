Updated 2026-11-26 13:05 EST (study start). Status: [x] done, [~] active, [!] blocked, [ ] pending.
Every item names its evidence. Requirement source in brackets (P = project.md §, O = original_prompt.md).

## 0. Owner instructions (NON-NEGOTIABLE)
- [x] 0.1 Read project.md, original_prompt.md, prior reports/handovers/spec [O start 1–2]. Evidence: log 13:05.
- [~] 0.2 Hourly review every hour, survives context resets and restarts [O start 4, P15]. Session cron a9b77d76
      (`7 * * * *`); re-created at every session start from workspace PROJECT.md bootstrap note. Verify first fire.
- [ ] 0.3 No silent reduction of games, seeds, steps, evals, levels, validation, reporting, monitoring [O, P15.3].
      Checked in every hourly audit table.
- [ ] 0.4 Initial report Fri 2026-11-27 21:00 EST + dated snapshot; training continues [O, P16].
- [ ] 0.5 Use all 8 general GPUs for main runs; preempt for PDC (A first, then B) [O compute]. A3 (15:27): preempt GPUs
      that PDC leaves free may run main runs; PDC keeps first access.
- [x] 0.7 A1 (2026-11-26 13:58): harvest cap 25 MB. Evidence: config.sh AE_HARVEST_MAX_KB=25600.
- [~] 0.8 A2 (2026-11-26 14:49 recorded, NON-NEGOTIABLE): training sticky 0.25 for A, B, PDC; every checkpoint evaluated
      under sticky_on (0.25, primary) and sticky_off (0, sensitivity), 10 complete episodes each, eps 0.001, condition
      + eval seeds in every record; report both separately; backfill missing conditions from saved checkpoints; record
      unrecoverable ones; verify in each hourly review. Implementation: sent to dms-core 14:4x (before 14:49). Backfill: none needed
      (no evaluation exists at 14:49).
- [ ] 0.6 Storage < 95 % of 500 G; may delete older study-2 PDC checkpoints only for that [O compute].

## 1. Implementation (depends: 0.1)
- [~] 1.1 dms-core: single game, Group B net, eval schedule (35), episode records, counters, 2 recovery ckpts +
      milestones, diag hook, bench (brief `briefs/dms-core.md`).
- [x] 1.2 dms-diag: §14 diagnostics module `diag3.py` (brief `briefs/dms-diag.md`). Orchestrator re-run 15:36 on
      11286785 (tree incl. dms-core in-progress edits): `JAX_PLATFORMS=cpu python -m pytest -q tests/pmt/test_dms_diag.py`
      → `17 passed in 430.52s`. Not yet tested against the real Trainer (wiring in 1.3).
- [ ] 1.3 Review both diffs; run `tests/pmt` myself on a standby; paste results here.
- [ ] 1.4 Architecture record (P5.3): source+commit, layers, param counts, init, A vs B differences → `architecture.md`.
- [ ] 1.5 Resolved configs for 6 families + manifest `manifest.csv` (P10, P18) before production.
- [ ] 1.6 Commit + push; record the production commit.

## 2. Validation and canaries (depends: 1)
- [ ] 2.1 Targeted tests P10 items 1–10 (map each to a test name and result).
- [ ] 2.2 Packing bench (nature/impala × K) → packing decision (DECISIONS).
- [ ] 2.3 Canary per family A-hl, A-c51, B-hl, B-c51, A-pdc, B-pdc: finite losses, valid probs, updates counted,
      eval files, memory, throughput, diag output.
- [ ] 2.5 Dual-condition eval test: both conditions per point, sticky reaches pools (0.25 / 0), resume redoes only the missing condition, backfill from milestone file.
- [ ] 2.4 Interrupted-resume canary (kill at USR1, requeue, counters continue, no duplicate evals).

## 3. Production runs (depends: 2) — 48 runs, each 1.25M steps, 35 checkpoints × 2 conditions × 10 episodes
- [ ] 3.1 Group A main: 4 games × {hl, c51} × seeds {1,2} = 16 (general).
- [ ] 3.2 Group B main: 16 (general; schedule from bench).
- [ ] 3.3 PDC A: 8 (preempt, first priority).
- [ ] 3.4 PDC B: 8 (preempt, as capacity frees).
- [ ] 3.5 ae-watch armed; preemption recovery; checkpoint freshness checks each hour.
- [ ] 3.6 Storage check each hour (du log job).
- [ ] 3.7 Evaluation coverage per run and checkpoint, both conditions: table `eval_coverage.csv` (run × checkpoint ×
      {sticky_on, sticky_off} → episodes done / 10), produced by script each review. Current: 0 / 3,360 evaluations.
- [ ] 3.8 Backfill queue: checkpoints with a missing condition and a milestone file → backfill job; without a file →
      listed as unrecoverable with the reason. Current: empty (no runs).

## 4. Analysis and reports (depends: 3 partial)
- [ ] 4.1 Analysis scripts (sticky_on primary and sticky_off sensitivity reported separately everywhere) (`scripts/`): coverage, learning curves (4 panels, both seeds), matched-step gaps
      (A c51−hl, B c51−hl, A gap − B gap, PDC − hl), HNS with audited table (Asterix human 8503.3).
- [ ] 4.2 Historical recomputation: study-2 eval on these 4 games at 100k/500k (harness `results/pmt-final-*`,
      `pmt-h7-ext-*`).
- [ ] 4.3 Diagnostics summaries (support, normalization).
- [ ] 4.4 Initial report + snapshot `report-initial-2026-11-27.md` by Fri 21:00 EST.
- [ ] 4.5 Final report: figures, raw eval summaries, manifest, config differences, deviations.

## 5. Final audit and close (depends: 4.5)
- [ ] 5.1 Reconcile manifest vs sacct, checkpoints, eval files; counts by script.
- [ ] 5.2 Independent recomputation of reported numbers (audit agent).
- [ ] 5.3 Handover complete; release allocations; stop monitoring.
