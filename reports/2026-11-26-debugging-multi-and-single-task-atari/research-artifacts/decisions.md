# ARS decisions

Dated decisions with their reason. Times EST.

## D1 2026-11-27 22:55 — Study identity and namespace
`ars` (atari reward-scaling). Expids `ars-<method>-<game>-s<seed>`, remote root `/data/user_data/vineethb/pdc-study/ars/`,
package `src/atari_rescale/`. Old Study 3 artifacts moved to `research-artifacts/stopped-study3/` (git mv) because the
required lowercase files (state.md, checklist.md, decisions.md) collide with the old uppercase files on macOS.
No old cleanup script exists; old deletions used literal `dms-` paths, which cannot match `ars`.

## D2 2026-11-27 22:57 — Old-study cleanup scope
Verified: no `ae-dms-*` job in squeue; remote `study3/` emptied 22:0x–22:11 on the owner's instruction. Not deleted
(outside the owner's stated scope "logs, state, checklist, results, remote checkpoints"): old pinned code checkouts and
generated job scripts under `~/ae-pdc/code|jobs/dms-*`, two dev worktrees, online W&B runs. They cannot affect `ars`.

## D3 2026-11-27 22:58 — Review scheduling mechanism
The harness (`slurm-agentic-engineering`) has no scheduler of its own; `docs/OPERATOR.md` names Claude Code scheduled
check-ins as the mechanism. Used CronCreate (hourly at :17, two-hourly at :47). Limitation, disclosed: these jobs live
only in this Claude session (auto-expire after 30 days). Mitigation: Claude memory rule `ars-review-restore` re-creates
both at every session start from the prompt text in state.md; a gap is an incident.

## D4 2026-11-27 23:00 — Explicit project settings over reference defaults
Adam lr 2.5e-4, eps 3.125e-4 (project.md §6) although Dopamine JAX C51 binds the regression defaults. Replay sampling
i.i.d. uniform over valid indices (project.md §6 "Uniform") although Dopamine JAX C51 samples stratified over equal
priorities. Both recorded in source_audit.md; neither is a scientific condition change requested by the owner.

## D5 2026-11-27 23:00 — HL-Gauss target handling
No author training caller exists in the paper or Dopamine 485ea99. Selected: the published Fig. A.1 transform without a
scalar clamp, computed in log space (exact same quantity; finite limit where Fig. A.1 is 0/0). Labelled a
reconstruction choice (project.md §9).

## D6 2026-11-27 23:00 — Normalizer order and resume
Scale statistics update after each env step and before that step's train-check, so every update uses the scale of
exactly the stored data (Study 2: same contract, one step later in its loop). Pending segment rewards are checkpointed
(project.md §8), unlike Study 2, which dropped them on resume.

## D7 2026-11-27 23:05 — Fixed probe
One common probe per game (1,024 transitions) is sampled with RNG `seed_key('ars-probe', game)` from the replay of
`ars-c51-<game>-s1` at 250k steps and frozen. Probe diagnostics are computed offline by the evaluation worker from
models saved every 250k steps (online + target parameters and the normalizer scale), so they never touch training state
and do not wait on other runs.

## D8 2026-11-28 00:02 — Recovery on immediate cancellation
A forced `scontrol requeue` on general cancels the job at once (no grace window), so no signal checkpoint is written;
the run resumes from its latest verified generation (≤ 250k steps or 30 min old) with exact restored state and truncated
logs. On preempt, USR1 → `$AE_PREEMPT_FLAG` → the launcher signals trainers, which checkpoint at the next step.

## D9 2026-11-28 00:10 — GPU kernel determinism
Measured (Breakout c51, 280k–300k, babel-p9-24): default kernels 793.7 steps/s; `--xla_gpu_deterministic_ops=true`
679.1 steps/s (−14 %). Default kernels give run-to-run floating-point differences (2 uninterrupted runs: max parameter
difference 6e-4 after ~400 updates), so no run is bitwise reproducible; saved state and its restore remain exact
(verified bitwise under deterministic kernels in tests). Production uses default kernels; tests use the deterministic
flag. Reports must not claim bitwise reproducibility.

## D10 2026-11-28 00:43 — Packing and pool
Two independent learners (c51 and hlgauss of one game/seed) plus their evaluation workers per GPU; 8 jobs on the 8
general L40S GPUs (non-preemptible, 2-day wall). Measured: 1/GPU 854, 2/GPU 828–839, 4/GPU 629–665 steps/s per run.
The preempt pool is not needed: 16 runs fit the general allocation at near-solo speed, and preempt had 898 pending jobs.

## D11 2026-11-28 00:44 — Adopt the fused device path for production
Equivalent to the reference path (test_fastpath.py) and equal or faster (same node: +16 % under contention, equal when
idle). Production impl = `fused`, recorded in run_manifest.json, config.json, model metadata and restart events.

## D12 2026-11-28 00:45 — Frozen production configuration
Code commit 52a714b (manifest `frozen_git_commit`); the submission commit adds only documentation. Configuration =
`config.Config` defaults (hashes per run in run_manifest.json). Changes after this point: ordinary fixes and equivalent
optimizations with recorded validation only (project.md §14).

## D13 2026-11-28 00:50 — Canary policy for the production family
All 8 jobs were submitted together. The canary role was filled by test job 11304346 (same launcher, production
configuration, packed, real requeue), whose code differed from the frozen commit only by equivalence-tested changes
(fused-path call split, O1, cache/env settings). The first production job's metrics were checked at 00:46 (57k steps,
951 steps/s, no errors) before the remaining jobs started; pending jobs are held if any defect appears.

## D14 2026-11-28 01:21 — Analysis dependency
Installed matplotlib 3.11.2 into the ars venv for `scripts/ars/analyze.py` (analysis only). Verified after install that
the training dependencies used by running jobs are unchanged (numpy 2.4.6, jax 0.10.2, flax 0.12.8, optax 0.2.9,
opencv 5.1.0, ale-py 0.12.1, zstandard 0.25.0); running processes had already imported them. The analysis script ran on
partial data (all figures and tables produced).

## D15 2026-11-28 03:25 — Unpopulated `wall_train_s` counter (deep review 2, F1)
`counters.wall_train_s` in model metadata and checkpoints is initialized to 0.0 and never incremented (train.py:104).
Running jobs stay on the pinned commit (no restart for an informational field). Training wall time is taken from
liveness/system records and sacct; analysis and report must not read `wall_train_s`. Disclosed in the report.

## D16 2026-11-28 05:18 — Analysis key defect F2 (deep review 3)
`analyze.py` read `hl_clip_count`; the emitted key is `hl_scalar_clip_count`. Only one support-table column was
affected; fixed, rerun, re-verified (true count 0 in all 19,960 HL-Gauss records). Disclosed in deep review 3 and the report.

## D17 2026-11-28 05:24 — Study completion and review closure
All §17 completion criteria met (final four-pass audit, 41/41 rows verified). Review crons 1079a998 (hourly) and
f19afc79 (deep) deleted with CronDelete at 05:24; general standby 11307344 cancelled at 05:24. No ars job remains.
