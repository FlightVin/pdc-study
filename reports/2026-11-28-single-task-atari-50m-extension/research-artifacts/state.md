# ARX state (ARS 50M extension)

Updated 2026-11-28 12:08 EST. Stage: **PHASE 1 RUNNING (plain)**; layernorm gated on the preempt resume test.

## Scope (original_prompt.md: extension, scope amendment, two phases, independent review; project.md §0)
- 96 runs = 8 games × {c51, hlgauss, pdc} × {plain, layernorm} × seeds {1, 2}; 50M total agent steps each.
- Phase 1: original four games (48 runs; 16 are 10M→50M continuations) → audited interim report → phase 2: added
  four games (48 runs), automatic after the interim report is pushed (D-X14).
- Seed 3 cancelled before any seed-3 work existed (D-X5). 10M milestone read-only, byte-identity re-checked at audits.

## Established (evidence)
- Continuation faithful (bitwise tests; 3 real runs × 100K steps); PDC and LayerNorm pass their gates (134 tests on
  GPU at a017c94; validation.md). New games verified (results/game_checks_2026-11-28.jsonl).
- Benchmark, 3 runs per L40S, fresh: 900–1,011 steps/s per run (plain); 727 (layernorm pdc, slowest).

## Incidents (decisions.md)
- I-X1 (10:41) GPU OOM at the first probe with 3 packed runs → per-process allocator policy (D-X13).
- I-X2 (10:50) cancelled/preempted processes die without signal checkpoints (GraceTime=0, SIGKILL ~1 s after
  SIGTERM); stale outputs beyond the restore point → recovery.quarantine before every restart (D-X15). Progress since
  each run's last checkpoint was lost at the 10:50 phase reorganisation (≤ 250K steps per run).

## In progress
- Phase-1 plain jobs at production code a0ba30d (submission commits a0ba30d/35fd43c): canary 11310660 passed its 11M
  checkpoint + evaluations (12:03:50); 7 more submitted 12:04–12:08 (5 running, 3 waiting for general GPUs).
- Resume-test rerun at the production commit on preempt (11310676, pending): gate for the layernorm canary.
- Incidents I-X1 (eval OOM at probe), I-X2 (stale outputs after kills), I-X3 (trainer OOM in chunk copy): fixed and
  revalidated (D-X13, D-X15, D-X17). Audits A and B resolved (audits/*-resolution.md); 147 tests PASS at 246047c.
- ae-watch armed for job events.

## Blockers
- Layernorm (24 runs, preempt) waits for the preempt resume test; preempt queue start times unknown.

## Review schedule (session crons; restore from this text if missing — memory rule `ars-review-restore`)
| review | task id | schedule | created | last run | next due | failures |
|---|---|---|---|---|---|---|
| ARX HOURLY REVIEW | 6b134ce6 | minute 17, hourly | 2026-11-28 09:35 | 11:30 (review 2) | 12:17 slot | gap G1 |
| ARX DEEP REVIEW | e44b5e0c | minute 47, every 2 h | 2026-11-28 09:35 | 11:17 (deep 1; audits A/B) | 13:47 slot | none |
Prompt texts: `reviews/cron_prompts.md` (restore from there if missing; memory rule `ars-review-restore`).
History: 2ecb792d / cb90a4a5 created 08:54–08:57 with pre-amendment scope (72 runs, seeds 1–3); deleted 09:35 and
replaced by the amended prompts above (no duplicate loops; CronList checked).
G1 (gap): the first hourly firing, scheduled 09:22, did not run: session crons fire only while the session is idle,
and the session was mid-turn 08:54–09:35. Next hourly firing 10:30.

## Next actions
1. Canary passes → release 7 phase-1 plain jobs (general). Resume test passes → layernorm canary, then 7 more.
2. Resolve audit findings; regenerate run_manifest.json for the phase layout; ETA from measured steady state.
