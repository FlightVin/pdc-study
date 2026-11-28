# ARX state (ARS 50M extension)

Updated 2026-11-28 16:49 EST. Stage: **PHASE 1 RUNNING (plain controls)**; upper-tail release blocked on audit fixes (D-X21).

## Scope (original_prompt.md: extension, scope amendment, two phases, independent review; project.md §0)
- 160 runs = 96 mean-behavior controls (8 games × {c51, hlgauss, pdc} × {plain, layernorm} × seeds {1, 2}) + 64
  upper-tail runs (c51, pdc; both archs; seeds 1–2; all fresh); 50M total agent steps each (upper-tail amendment).
- Phase 1: original four games (80 runs; 16 are 10M→50M continuations) → audited interim report → phase 2: added
  four games (80 runs), automatic after the interim report is pushed (D-X14).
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
- Phase-1 plain controls: 8 general jobs, 24 runs (code a0ba30d), healthy; ~22M (continuations) and ~11.5M (PDC) at 16:41.
- Upper-tail amendment: code 1ee3331; audits UT-M (no major), UT-I (1 High: probe builder), UT-F (3 High: coverage
  comparability, analysis plan, manifest) done; resolutions recorded; code fixes in progress (implementation
  subagent); analysis_plan.md written pre-results.
- Pinned CPU suite 11313568 pending; GPU standby 11311263 pending (preempt queue).
- Phase-1 layernorm controls held (pinned 125de74; to be cancelled and resubmitted at the release commit).

## Forecast (80 + 80 runs; measured ~650 steps/s per run, 3 per GPU on general, 2 per GPU planned on preempt)
| scenario | phase-1 training ends | interim report | phase 2 ends + final report |
|---|---|---|---|
| A: release tonight; preempt grants 24 GPUs within hours | Monday morning (upper-tail and layernorm runs ≈ 21–25 h after start) | Monday afternoon | Wednesday |
| B: preempt grants about half | Monday night–Tuesday | Tuesday | Thursday–Friday |
| C: preempt grants nothing (56 runs on 8 general GPUs after the plain controls end Sunday ~09:00; 24 slots → ~2.3 waves × ~21 h) | Tuesday night–Wednesday | Wednesday–Thursday | about one week later (phase 2 on general only) |

## Blockers
- Layernorm (24 runs, preempt) waits for the preempt resume test; preempt queue start times unknown.

## Review schedule (session crons; restore from this text if missing — memory rule `ars-review-restore`)
| review | task id | schedule | created | last run | next due | failures |
|---|---|---|---|---|---|---|
| ARX HOURLY REVIEW | 81ab3210 | minute 17, hourly | 2026-11-28 13:13 | 16:37 (review 7) | 17:17 slot | gap G1 |
| ARX DEEP REVIEW | 19ce6bba | minute 47, every 2 h | 2026-11-28 13:13 | 14:53 (deep 2) | 16:47 slot | gap G2 |
Prompt texts: `reviews/cron_prompts.md` (restore from there if missing; memory rule `ars-review-restore`).
History: 2ecb792d / cb90a4a5 created 08:54–08:57 with pre-amendment scope (72 runs, seeds 1–3); deleted 09:35 and
replaced by the amended prompts above (no duplicate loops; CronList checked).
G1 (gap): the first hourly firing, scheduled 09:22, did not run: session crons fire only while the session is idle,
and the session was mid-turn 08:54–09:35. Next hourly firing 10:30.

## Next actions
1. Canary passes → release 7 phase-1 plain jobs (general). Resume test passes → layernorm canary, then 7 more.
2. Resolve audit findings; regenerate run_manifest.json for the phase layout; ETA from measured steady state.
