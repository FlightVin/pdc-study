# ARS state

Updated 2026-11-27 23:10 EST. Stage: **implementation and validation** (no production run started).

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

## Progress
- Old Study 3: no job queued or running (squeue 22:52, 22:58, 23:05). Old remote study3 data deleted earlier.
- Code written (not yet run): config, env, network, targets, normalizer, replay, learner (+diagnostics), stats,
  checkpoint, train loop, evaluation/probe worker; tests in `tests/ars/`.
- Compute: limits measured 22:5x via sacctmgr: general 8 GPU / 128 CPU / 10 jobs per user; preempt 24 GPU / 256 CPU /
  24 jobs; preempt had 898 pending jobs. Standbys requested: 1 CPU (11303836), 2 general L40S (11303948/49), pending.

## Review schedule (session cron; the harness has no durable scheduler, see decisions D3)
| review | task id | schedule | created | last run | next due |
|---|---|---|---|---|---|
| ARS HOURLY REVIEW | 1079a998 | minute 17, hourly | 2026-11-27 22:5x | none yet | 23:17–23:19 |
| ARS DEEP REVIEW | f19afc79 | minute 47, every 2 h | 2026-11-27 22:5x | none yet | 01:17 (scheduler jitter) |
Prompt texts: CronList; restore rule in Claude memory `ars-review-restore`.

## Blockers
None. Waiting for a standby to create the environment and run tests.

## Next actions
1. On a standby: create venv under the ars root (jax[cuda], flax, optax, ale-py, opencv-headless, zstandard, mpmath,
   pytest); record versions; run tests/ars; fix.
2. Benchmark the reference path for both methods on 4 games; start optimization_log.md.
3. Write validation.md passes 1–4; job recipes; forced interrupt/resume test on a real job.
