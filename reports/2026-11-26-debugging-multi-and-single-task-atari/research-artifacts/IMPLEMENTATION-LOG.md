# Implementation log — study 3 (machinery, not results)

## 2026-11-26 ~13:00 — Study start
- Harness workspace held study 2's state; verified byte-identical to the study-2 archive in
  `reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts/` (cmp on STATE, CHECKLIST, FINDINGS,
  DECISIONS, IMPLEMENTATION-LOG, project.md) before reuse of the workspace for study 3.
- Limits (`sacctmgr -n -P show qos preempt_qos,preempt_cpu_qos,normal`, 13:05): normal gres/gpu=8, cpu=128/job,
  10/50; preempt_cpu_qos cpu=64, 32/job, 20/50; preempt_qos gres/gpu=24, cpu=256/job, 24/100. No own jobs running.
- Queue 13:10: general 171 R / 164 PD; preempt 346 R / 733 PD.
- `/home` 30 G of 100 G. `/data/user_data/$USER` 298 G of 500 G (study2 139 G, of which pmt/ckpt 136 G).
- `ae pool gen` ignores an env override of `AE_DBG_GEN_POOL` (config.sh sets 2): two general standbys started
  (11286784 babel-t5-24, 11286785 babel-o9-28, L40S, 13 h). Both used for parallel development.
- Hourly review: session cron a9b77d76 `7 * * * *`. CronCreate jobs are session-only; persistence across restarts
  is by (1) the workspace PROJECT.md bootstrap note, (2) an auto-memory entry, (3) HANDOVER "Monitoring". Each
  session start must run CronList and re-create the job if absent.

## 2026-11-26 13:27 — Workspace PROJECT.md was a symlink into the study-2 archive
- Symptom: `git status` showed `reports/2026-11-19-.../research-artifacts/project.md` modified (−1309 lines).
- Cause: `slurm-agentic-engineering/PROJECT.md` was a symlink (created 2026-11-19 23:20) to the study-2 project.md;
  writing the study-3 pointer through it overwrote the archive. The `state/*` files were regular files (checked).
- Fix: `git checkout` restored the archive (verified: no diff against c9cb4c4 under the study-2 folder); the
  workspace PROJECT.md is now a regular file. Rule: `ls -la` a workspace file before overwriting it.

## 2026-11-26 13:27 — Estimated timestamps corrected
- The start documents were stamped 13:35–13:45 by estimate; file mtimes show 13:05. Corrected to 13:05 / ~13:00.
  Rule (auto-memory "timestamps from date"): take every stamp from `date`.

## 2026-11-26 18:11 — Hung GPU on babel-o9-28
- Symptom: `nvidia-smi` via srun did not return; core-test re-run made no progress for 73 min.
- Evidence: processes in Dl state, wchan os_acquire_rwlock_wr (NVIDIA driver), oldest from ~15:21.
- Fix: cancelled standby 11286785; excluded babel-o9-28 in config.sh and all study-3 recipes; new standbys.
- Rule: wrap every nvidia-smi in `timeout 20`; treat a D-state GPU process as a node fault, not slowness.
