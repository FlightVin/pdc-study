# ARX state (ARS 50M extension)

Updated 2026-12-01 12:47 EST (from `date`). Stage: **PHASE 1 RUNNING (16 layernorm upper-tail runs); phase 2 CANCELLED**; 64/80 complete.

## Scope (original_prompt.md: extension, scope amendment, two phases, independent review; project.md §0)
- SCOPE CHANGE 2026-12-01 12:47 (owner): phase 2 CANCELLED. Study = 80 runs on the original four games: 48 mean-behavior
  controls ({c51, hlgauss, pdc} × {plain, layernorm} × seeds {1, 2}) + 32 upper-tail runs (c51, pdc; both archs);
  50M total agent steps each; 16 controls are 10M→50M continuations. Phase-2 artifacts preserved, marked cancelled.
- Order: finish phase 1 → final report + audit → storage-write retry fix (validated, committed; no new study runs;
  not applied to phase-1 runs) (checklist 0.23).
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
- I-X5 W&B logging missing → sidecar uploader; I-X6 CPU-model fixture mismatch (no regression); I-X7 uploader stopped
  at 49.75M on finished runs → fixed f878ec2.

## In progress
- Phase 1: 80/80 runs COMPLETE 11:09 Wed (ut layernorm seaquest-s2 11322862 COMPLETED 11:09, both runs verified (fin3; 0 restarts) and harvested 11:11; fin3 sweep over all 80 at 11:12 passes; no study job remains; stall monitor stopped 11:12). Next: final analysis DONE 11:17 (verified); remaining planned analyses DONE 11:25; final report draft 1 committed (2f474a2); critique rounds, then four-pass audit (0.23 step 2), then the storage fix (step 3). Earlier: (ut layernorm asterix-s1 11322864 COMPLETED 09:04 Wed, both runs verified (fin3; 0 restarts) and harvested 09:05; ut layernorm breakout-s2 11350928 COMPLETED 08:39 Wed, both runs verified (fin3; 1 restart each) and harvested 08:40; ut layernorm asterix-s2 11322866 COMPLETED 07:09 Wed, both runs verified (fin3; 0 restarts) and harvested 07:10; ut layernorm seaquest-s1 11352210 COMPLETED 07:04 Wed, both runs verified (fin3; 1 restart each) and harvested 07:05; ut layernorm qbert-s2 11322858 COMPLETED 04:09 Wed, both runs verified (fin3; 0 restarts) and harvested 04:10; canary ut layernorm breakout-s1 11352455 COMPLETED 03:58 Wed, both runs verified (fin3; 2 restarts each) and harvested 04:01; CPU standby 11325265 reached its time limit 03:45 (W&B sync job hosts checks); ut layernorm qbert-s1 11322853 COMPLETED 03:32 Wed, both runs verified (fin3) and harvested 03:52; canary C51 run finished training and evaluation by 03:04 Wed (deep 44), The 03:52 harvest also recorded 8 old cancelled `arx-gen-*` jobs (11310035–11310061, 0 KB) that were never harvested; no data involved. 64 before: all 32 plain upper-tail runs done: ut plain seaquest-s1 11322838 COMPLETED 10:32 Tue, verified and harvested 10:33; ut plain asterix-s2 11322845 COMPLETED 10:12 Tue, verified and harvested 10:14; ut plain breakout-s2 11322835 COMPLETED 09:10 Tue, verified and harvested 09:13; all 8 plain upper-tail jobs except asterix-s2 and seaquest-s1 done; ut plain asterix-s1 retry 11347233 COMPLETED 08:11 Tue, verified and harvested 08:15; ut plain qbert-s2 11338203 COMPLETED 06:34 Tue, verified and harvested 06:38; ut plain qbert-s1 retry 11347230 COMPLETED 05:43 Tue, verified and harvested 05:46; ut plain seaquest-s2 11322841 COMPLETED 05:37 Tue, verified and harvested 05:38; all 24 layernorm controls done: seaquest-s2 00:49 Tue; 24 plain controls, 2 upper-tail canary runs 03:12 Mon, layernorm asterix-s1 07:50, breakout-s1 08:03, qbert-s2 08:29, seaquest-s1 09:34, asterix-s2 10:20, breakout-s2 10:23 and qbert-s1 12:26 Mon); the 24: all 24 plain controls at 50M (09:39), each with 100+100 final evaluations and TRAIN_DONE
  counters.
- Layernorm controls (15:36): 7 jobs training on general (seaquest-s1 restored 12:39, breakout-s2 restored 15:38 on
  o9-20, both after I-X8 hangs). Seaquest-s2 11313924 (stopped 15:34 off slow node babel-w9-22, D-X24; signal
  checkpoints 5.12M–5.86M) restarted 03:16 Mon on babel-x9-32; restore exact (0 files quarantined).
- Upper-tail: canary 11313929 PASS 07:43 (D-X23); COMPLETED 03:12 Mon (both runs 50M, 100+100 final evaluations, 16 PDC aux readouts, EVAL_DONE; verified 03:14; harvested); plain breakout-s2 11322835 (07:51) and qbert-s1 11322836 (08:05) on general (D-X25); qbert-s2 11322837 hung on babel-n5-24 08:34, cancelled 08:53 (I-X9), resubmitted 09:32:58 as 11338203 (moved to general 09:36) (node drained by admins, failed GPU health check); seaquest-s1 11322838 on general since ≈ 09:00; asterix-s2 11322845 moved to general 12:28, running since 12:29 on babel-p5-24; 8 layernorm upper-tail jobs queued on preempt. No layernorm upper-tail start before the I-X9 checkpoint-path check (4.7). The first
  layernorm upper-tail job is the canary for that combination.
- Code: src identical to 31c5b70 in every run (pins 114d790, 9b988e0, c23d529).
- W&B: uploader 11321268 (f878ec2; I-X7) running; finished runs on W&B to 50M, verified.
- Standbys: CPU 11322227 ended 19:48; replacement 11325265 queued 11:52; read-only checks on W&B sync job 11321268 meanwhile; 11315270 ended ≈ 11:21; GPU 11311263 pending.

## Forecast (general only; layernorm 612–646 steps/s per run on EPYC nodes, 466–527 on a Xeon 4314 node; upper-tail 750–762 at 2 per GPU)
| item | estimate |
|---|---|
| canary 50M | done 03:12 Monday |
| first layernorm wave | 3 jobs done 07:50–08:29 Monday; 3 more ≈ 09:50–10:35; qbert-s1 ≈ 13:05; seaquest-s2 ≈ Tuesday 00:45 |
| phase-1 training complete | ≈ Wednesday 2 December midday–afternoon (review 48: layernorm upper-tail jobs start Tuesday after the plain upper-tail jobs; speed unmeasured); earlier if preempt grants GPUs |
| final report + audit, then storage fix | after phase 1 (phase 2 cancelled) |

## Reporting requirements (owner 2026-11-30)
- report.md gets the LayerNorm results (0.17) together with HNS and IQM (0.18) when the 24 phase-1 LayerNorm controls
  are complete (≈ Tuesday 00:45). Reference: DQN Zoo atari_data.py @ 359945d. Final report: 8-game and 4-game aggregates.
- Comparison with published single-task results and earlier pdc-study multi-task runs (0.19): same-game HNS/IQM only.
- Direct comparison with "Stop Regressing" C51/HL-Gauss (0.20): plain now, LayerNorm with the 24 controls.
- Learning-curve grid (owner 2026-12-01 11:30, 0.22): report §3.3.1, regenerated as runs finish (scripts/ars/curve_grid.py).
- Preliminary report.md (0.21) DONE 12:05 Tue: 64 finished runs incl. 16 plain upper-tail; verified; 12 critique rounds, last with no substantive problem; phase 2 since cancelled (owner 12:47).
- (was) Preliminary interim report.md with all known results (incl. upper-tail) due **14:00 EST Tue 1 Dec** (0.21);
  rewritten per report_writing_instructions.md with repeated sub-agent critique; does not start phase 2.

## Incidents today
- D-X32 (13:34): canary retry 11352455 moved off a slow RTX A6000 (owner approved); clean signal checkpoints; requeued with A6000 nodes excluded.
- I-X12 (12:06–12:15): shared-storage event; storage write errors stopped ln-ut seaquest-s1 11322859 (m5-20) and the ln-ut breakout-s1 canary 11322851 (q9-20); integrity verified; one retry each, 11352210 and 11352220.
- (detail) I-X12 (12:12): storage write error on babel-m5-20 stopped ln-ut seaquest-s1 11322859; integrity verified; one retry 11352210 (m5-20 excluded). Third such failure today; write-retry fix proposed, not applied mid-phase.
- I-X11 (08:48): storage write errors on babel-q5-16 stopped ln-ut breakout-s2 11322852; integrity verified; one retry 11350928 (q5-16 excluded) RUNNING 09:11 on babel-w5-28, exact restore (0 moved)
- I-X10 (01:24–01:25): storage write errors stopped ut plain qbert-s1 and asterix-s1; retries 11347230/11347233 running
  since 01:35, restore exact.

## Blockers
- Preempt: 0/24 GPUs for this study since Saturday ≈ 17:20 (Priority). All progress is on the 8 general GPUs.
- (resolved 23:05) ut plain qbert-s2 (11338203) moved off contended babel-q5-24 to babel-t5-28 (D-X27, owner approved).
- Repack of plain PDC runs (proposed 23:33–06:34) was not approved; no repack was done. Moot once plain runs end.

## Review schedule (session crons; restore from this text if missing — memory rule `ars-review-restore`)
| review | task id | schedule | created | last run | next due | failures |
|---|---|---|---|---|---|---|
| ARX HOURLY REVIEW | 2a0d4d3b (was 81ab3210; re-created 12:50 Tue with the 80-run scope) | minute 17, hourly | 2026-11-28 13:13 | 11:23 Wed (review 99) | 12:17 slot | gap G1 |
| ARX DEEP REVIEW | 47af2408 (was 19ce6bba; re-created 12:50 Tue with the 80-run scope) | minute 47, every 2 h | 2026-11-28 13:13 | 11:03 Wed (deep 48) | 12:47 slot | gap G2 |
| INTERIM REPORT START (one-shot) | 498bc1a5 | Tue 1 Dec 10:23 | 2026-11-30 20:31 | — | Tue 10:23 | — |
| INTERIM REPORT FINISH CHECK (one-shot) | 078a4d67 | Tue 1 Dec 13:13 | 2026-11-30 20:31 | — | Tue 13:13 | — |
Prompt texts: `reviews/cron_prompts.md` (restore from there if missing; memory rule `ars-review-restore`).
History: 2ecb792d / cb90a4a5 created 08:54–08:57 with pre-amendment scope (72 runs, seeds 1–3); deleted 09:35 and
replaced by the amended prompts above (no duplicate loops; CronList checked).
G1 (gap): the first hourly firing, scheduled 09:22, did not run: session crons fire only while the session is idle,
and the session was mid-turn 08:54–09:35. Next hourly firing 10:30.

## Next actions
1. As each plain job ends: verify its final artifacts, harvest, move the next pending job to general (D-X23 order).
2. Check the layernorm upper-tail canary when it starts; then the rest of that family.
3. Audit items F5, F11, D4-1; analyze.py and the interim report when phase 1 completes; external review package.
