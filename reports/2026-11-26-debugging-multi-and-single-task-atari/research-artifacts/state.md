# ARS state

Updated 2026-11-28 05:15 EST. Stage: **analysis and report** (production complete 05:03 EST).

## Study identity and fixed scope
- Study id `ars`: single-task Atari, C51 vs HL-Gauss, unclipped rewards with Study 2 dynamic normalization
  (project.md, original_prompt.md of 2026-11-27 22:52). Replaces the stopped Study 3 (files in `stopped-study3/`).
- 16 runs = {Breakout, Qbert, Seaquest, Asterix} × {c51, hlgauss} × seeds {1, 2}; 10M training agent steps each
  (warm-up included). Train sticky 0.25; evaluate sticky 0.25 and 0 at 19 points; 100 fresh episodes per mode at 10M.
- Namespace: expids `ars-<method>-<game>-s<seed>`; remote `/data/user_data/vineethb/pdc-study/ars/`; code
  `src/atari_rescale/` (fresh; no `src/pdc_mta` dependency); tests `tests/ars/`.

## Source assumptions (source_audit.md)
- Recipe reconstructed from the paper (App. A, Tables B.1–B.3) and Dopamine 485ea99; not claimed as the authors' code.
- Explicit project values override Dopamine where they differ: Adam lr 2.5e-4 / eps 3.125e-4 (Dopamine JAX C51 gin
  falls back to 6.25e-5 / 1.5e-4); i.i.d. uniform replay sampling (Dopamine JAX C51: stratified, equal priorities).
- HL-Gauss: published transform, no scalar clamp (reconstruction choice); log-space implementation of the same quantity.
- Study 2 normalizer contract verified against its reports and code; it matches project.md §8 (segments end at life
  loss, game over, truncation; fallback = max(1, largest |per-step reward|); first segment replaces the fallback).

## Progress (05:15)
- Preflight passes 1–4 PASS (validation.md, 00:46); configuration frozen (D12: code 52a714b; submit sha 13f2ba3).
- Production COMPLETE: 8 jobs (11304857/58/59/69/70/71/72/74) COMPLETED exit 0, 04:03–05:03; restarts 0.
- Verified (05:12, standby 11307344, read-only script): 16/16 TRAIN_DONE + EVAL_DONE; exactly 10,000,000 steps;
  updates/sampled/target copies match the schedule; 19 points × 2 modes with 10 episodes (100 `final` at 10M);
  41 probes and 41 models per run; gen-10M sha256 verified; final seed lists identical per game/mode, disjoint from
  intermediate lists.
- Analysis: `scripts/ars/analyze.py` (commit 49cb199) → `../figures/*.png`, `results/tables/*`, `results/data.json`;
  remote copy `ars/analysis/final-20261128`. Paper Fig. C.1 values at iteration 40 read by pixel script (approximate).
- Open defect F1/D15 (`wall_train_s` unpopulated; informational). ae-watch finished (ARS-production-done).
- Active: general standby 11307344 (analysis; cancel when the report is done).

## Review schedule (session cron; the harness has no durable scheduler, see decisions D3)
| review | task id | schedule | created | last run | next due |
|---|---|---|---|---|---|
| ARS HOURLY REVIEW | 1079a998 | minute 17, hourly | 2026-11-27 22:56 | 05:19 (cron) | 06:19 |
| ARS DEEP REVIEW | f19afc79 | minute 47, every 2 h | 2026-11-27 22:56 | 05:17 (deep 3; traced hlgauss-qbert-s1 incl. final eval) | 07:17 per CronList (next trace: c51-seaquest-s1) |
Prompt texts: CronList; restore rule in Claude memory `ars-review-restore`.

## Blockers
None.

## Next actions
1. Write report.md (main results, diagnostics, compute, contextual comparison with Stop Regressing at ~40M frames and
   the 2026-11-17 report).
2. Final handover; final four-pass audit; close both review crons with a recorded final status; cancel standby.
