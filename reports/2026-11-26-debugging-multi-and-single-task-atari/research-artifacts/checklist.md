# ARS checklist

Live execution plan for study "ars" (project.md, original_prompt.md). Status: [x] done, [~] active, [!] blocked,
[ ] pending. Every [x] names its evidence.

## 0. Owner obligations (NON-NEGOTIABLE; all verified in audits/2026-11-28-final-four-pass-audit.md)
- [x] 0.1 Exactly 16 production runs: {Breakout, Qbert, Seaquest, Asterix} × {C51, HL-Gauss} × seeds {1, 2}.
- [x] 0.2 Exactly 10,000,000 training agent steps per run, warm-up included; evaluation steps excluded.
- [x] 0.3 Unclipped rewards with Study 2 dynamic normalization in every run; no clipped-reward baseline.
- [x] 0.4 Stop Regressing single-task recipe otherwise (project.md §6, §7, §9); no PDC, IMPALA, BRC, DrQ, multi-task,
      extra heads, extra seeds or other conditions.
- [x] 0.5 Train sticky 0.25; evaluate sticky 0.25 and 0 on the project schedule (§10).
- [x] 0.6 Fresh package `src/atari_rescale/`; no import/copy/adaptation/execution of `src/pdc_mta`.
- [x] 0.7 Use the full general + preempt allocation within scheduler rules; packing only where measured beneficial.
- [x] 0.8 Extensive optimization with optimization_log.md; no change to the experiment for speed.
- [x] 0.9 Four preflight passes documented with evidence before production launch (validation.md).
- [x] 0.10 Hourly and two-hourly reviews ran 2026-11-27 23:26 – 2026-11-28 05:19; closed at completion 05:24 (D17).
- [x] 0.11 No silent degradation; regression policy (§15) applied to every discrepancy.
- [x] 0.12 Final report with contextual comparison (Stop Regressing; 2026-11-17 report); final four-pass audit.

## 1. Startup (§2)
- [x] 1.1 Old Study 3 stopped: `squeue -u vineethb` shows no `ae-dms-*` job (Fri 22:5x and 23:0x checks; only CPU
      standby 11303836). Its remote study3 checkpoints/logs/results were deleted 22:0x–22:11 (log in git history).
- [x] 1.2 Old Study 3 leftovers moved to `stopped-study3/` (git mv), so new lowercase files do not collide.
- [x] 1.3 Namespace: study id `ars`; expids `ars-<method>-<game>-s<seed>`; remote root
      `/data/user_data/vineethb/pdc-study/ars/`; package `src/atari_rescale/`. No old cleanup script exists that
      matches `ars` (old deletions used literal `dms-` paths).
- [x] 1.4 Remote study3 directory empty (0 entries; checked 23:25 via standby 11303948).

## 2. Source audit (§5) → source_audit.md
- [x] 2.1 Paper (arXiv 2403.03950v1): HL-Gauss listing (no clamp), Tables B.1–B.3, target formula.
- [x] 2.2 Dopamine 485ea99: network, preprocessing, runner, replay, DQN/C51 agent schedules.
- [x] 2.3 Study 2 normalizer contract verified against reports + code (subagent audit, Fri 23:0x).
- [x] 2.4 Write source_audit.md with selected behavior, source/version, documented/inferred/choice, uncertainty.

## 3. Implementation (§3, §6–§11, §13)
- [x] 3.1 env.py: ALE direct, sticky 0.25 per frame, frame skip 4 with summed reward, max of last 2 frames,
      grayscale, INTER_AREA 84×84, minimal action set, 27,000-step cap, life-loss detection (normalizer only).
- [x] 3.2 network.py: Dopamine classification network, SAME padding, variance_scaling(1/√3, fan_in, uniform), zero
      bias, /255 input; shared init per game/seed across methods.
- [x] 3.3 replay.py: 1M single-frame ring, stack reconstruction, valid-index rules, raw reward storage.
- [x] 3.4 normalizer.py: segments (life loss, game over, truncation), suffix max, fallback, event log, checkpoint.
- [x] 3.5 targets.py: C51 projection; HL-Gauss stable log-space encoding, no clamp.
- [x] 3.6 agent/train loop: Dopamine step order, epsilon schedule, update every 4, target copy every 8,000.
- [x] 3.7 evaluation: separate process from saved models; frozen seed lists; both sticky modes.
- [x] 3.8 diagnostics: metric dictionary; per-1k/10k-update, per-250k probe, reward stats, system metrics.
- [x] 3.9 checkpointing: atomic, versioned, ≥2 generations, ≤250k steps/30 min, signal-triggered; replay chunks.
- [x] 3.10 run manifest + resolved config hash + versions.

## 4. Validation (§14) → validation.md
- [x] 4.1–4.4 Four preflight passes PASS (validation.md, 00:46); deep-review first firing pending.

## 5. Optimization (§12) → optimization_log.md
- [x] 5.1 Reference benchmark (8 cells), profile, C1+C2 adopted, C4 rejected, C5 2/GPU, O1 adopted (optimization_log.md).
      Continue during production: dispatch floor, evaluation overlap, affinity.

## 6. Production
- [x] 6.1a Freeze config (D12) and launch 8 two-run jobs (00:44; job ids in state.md).
- [x] 6.1b All 16 runs at 10M; all evaluations incl. final 100-episode sets; checkpoints verified (05:12; state.md).

## 7. Analysis, report, final audit (§16, §17)
- [x] 7.1 Figures/tables (dc4f315); report.md (75d1af2); contextual comparison; final four-pass audit 41/41 (05:23);
      reviews closed 05:24 (D17).
      From deep review 2: training wall time from liveness/sacct, never `wall_train_s` (D15); C51 outside-support
      mass and HL-Gauss out-of-interval rates reported separately with definitions; evaluation truncation counts.
