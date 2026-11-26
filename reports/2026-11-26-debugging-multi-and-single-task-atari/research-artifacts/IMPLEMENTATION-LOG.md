# Implementation log — study 3 (machinery, not results)

## 2026-11-26 13:20 — Study start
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
