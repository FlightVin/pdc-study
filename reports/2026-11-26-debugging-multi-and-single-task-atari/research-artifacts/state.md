# ARS state

Updated 2026-11-28 00:50 EST. Stage: **production** (launched 00:44 EST 2026-11-28).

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

## Progress (00:50)
- Preflight passes 1–4 PASS (validation.md, 00:46); configuration frozen (D12: code 52a714b; submit sha 13f2ba3).
- Production: 8 jobs `ars-pack-<game>-s<seed>` (2 runs per L40S, D10; fused path, D11) submitted 00:44 on general:
  11304857 breakout-s1, 11304858 breakout-s2, 11304859 qbert-s1, 11304869 qbert-s2, 11304870 seaquest-s1,
  11304871 seaquest-s2, 11304872 asterix-s1, 11304874 asterix-s2 (state: `ae status`). ae-watch armed (task bimqztstu, re-armed 00:47 after a first-scan report of old cancelled dms jobs;
  48 h, fires when all 8 complete; failures always reported).
- Expected: ~830 steps/s per run → ~3.4 h training per run once started, plus final 100-episode evaluations.
- Test work done: resume/packing test job 11304346 COMPLETED (forced requeue 00:02, resumed, exit 0 at 600k).

## Review schedule (session cron; the harness has no durable scheduler, see decisions D3)
| review | task id | schedule | created | last run | next due |
|---|---|---|---|---|---|
| ARS HOURLY REVIEW | 1079a998 | minute 17, hourly | 2026-11-27 22:56 | 04:19 (cron) | 05:19 |
| ARS DEEP REVIEW | f19afc79 | minute 47, every 2 h | 2026-11-27 22:56 | 03:17 (deep 2; traced c51-breakout-s2) | 05:17 per CronList (next trace: hlgauss-qbert-s1 incl. final eval) |
Prompt texts: CronList; restore rule in Claude memory `ars-review-restore`.

## Blockers
None.

## Next actions
1. Watch first metrics of each job as it starts (liveness, train_diag, events); hold pending jobs if a defect appears.
2. Hourly/deep reviews per schedule; continue optimization work (dispatch floor, evaluation overlap) on a separate
   standby without touching production.
3. On completion: verify 16 × TRAIN_DONE/EVAL_DONE, final evaluations, checkpoints; analysis; report; final audit.
