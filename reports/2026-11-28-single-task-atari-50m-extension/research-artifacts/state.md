# ARX state (ARS 50M extension)

Updated 2026-11-28 10:47 EST. Stage: **PRODUCTION STARTING** (plain general canary relaunched after incident I-X1; PDC/LayerNorm not released).

## Scope (original_prompt.md: extension + scope amendment; project.md §0)
- 96 runs = 8 games × {c51, hlgauss, pdc} × {plain, layernorm} × seeds {1, 2}; 50M total agent steps each.
- 16 plain c51/hlgauss runs on the original four games continue from the 10M milestone; 80 runs start fresh.
- Seed 3 cancelled by the amendment before any seed-3 work existed (D-X5). No seed 4.
- 10M milestone (commit e072643; `ars/runs`) is read-only and must stay byte-identical (stat manifest, D-X2).

## Established (evidence)
- All 16 milestone checkpoints: exactly 10M steps, 1,248 target copies, updates match schedule, episode in progress,
  unfinished normalization segment saved (read 08:57, standby 11309136).
- Legacy hash reproduction: each continuation differs from the completed configuration only in horizon and
  evaluation schedule (test_legacy_hash_reproduces_milestone).
- Continuation is faithful: bitwise tests (ref/fused × mid-episode/episode-end) PASS; 100K-step continuation of 3
  real milestone runs PASS (updates +25,000 each; migration + horizon_continuation events once; restarts 0).
- New games verified (results/game_checks_2026-11-28.jsonl): ale-py 0.12.1 ROMs and MD5s, minimal action sets
  (Pong 6, SpaceInvaders 6, MsPacman 9, Frostbite 18), raw integer rewards, life-loss segmentation (Pong: no lives,
  segments end at game over).
- 38 tests PASS (run between 08:57 and 09:22) (test_core, test_continuation, test_env for 8 games).

## In progress
- PDC + LayerNorm implementation and tests: subagent (network.py, learner.py, evaluate.py, tests/ars/test_pdc.py,
  test_layernorm.py). Orchestrator reviews the diff and reruns the full suite before acceptance.
- Pending orchestrator work: wire retention into the evaluation worker; recipes and manifest for 96 runs;
  benchmarks per method × architecture; four-pass preflight (validation.md).

## Decisions: decisions.md D-X1–D-X10.
- Storage (10:04): 441 GB free of 500 GB after the owner-directed deletion (D-X10); retention rule D-X3 stays in force.

## Blockers
- Production submission needs a clean pinned commit; waits for the PDC/LayerNorm merge and full-suite pass.

## Review schedule (session crons; restore from this text if missing — memory rule `ars-review-restore`)
| review | task id | schedule | created | last run | next due | failures |
|---|---|---|---|---|---|---|
| ARX HOURLY REVIEW | 6b134ce6 | minute 17, hourly | 2026-11-28 09:35 | 10:46 (review 1; I-X1 disclosed) | 11:17 slot | gap G1 |
| ARX DEEP REVIEW | e44b5e0c | minute 47, every 2 h | 2026-11-28 09:35 | — | 11:17 (reported by CronCreate) | none |
Prompt texts: `reviews/cron_prompts.md` (restore from there if missing; memory rule `ars-review-restore`).
History: 2ecb792d / cb90a4a5 created 08:54–08:57 with pre-amendment scope (72 runs, seeds 1–3); deleted 09:35 and
replaced by the amended prompts above (no duplicate loops; CronList checked).
G1 (gap): the first hourly firing, scheduled 09:22, did not run: session crons fire only while the session is idle,
and the session was mid-turn 08:54–09:35. Next hourly firing 10:30.

## Next actions
1. Review and accept PDC/LayerNorm; full suite; commit; freeze configuration; manifest.
2. Launch plain continuations + plain fresh c51/hlgauss first; PDC and LayerNorm after their gates.
