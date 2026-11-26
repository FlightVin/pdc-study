# Handover — study 3: debugging multi-task and single-task Atari

Read first: `project.md` (protocol), `original_prompt.md` (owner instructions), `STATE.md`, `CHECKLIST.md`,
`DECISIONS.md`, `log/2026-11.md` (hourly reviews). Report: `../report.md` (from the first verified results).

## Monitoring (restore after any restart)
- Hourly review = Claude Code session cron, schedule `7 * * * *`, newest prompt in `log/2026-11.md` (v2: entry "Amendment A4 applied; hourly review prompt v2").
  It is session-only: at every session start, run CronList; if no hourly review exists, create it again with that
  prompt. Keep exactly one.
- Event monitoring: `slurm-agentic-engineering/bin/ae-watch` as a background task; re-arm after each event.

## Code and configuration
- Trainer: `src/pdc_mta` (`python -m pdc_mta.train`), study-3 flags `--games --net --eval-schedule dms`.
  Production commit: not yet fixed.
- Sources reused: study-2 trainer (224a26c / db4a9b9); study-1 network `src/pdc_initial/nets.py`.

## Compute side (Babel)
- Study-3 data root: `/data/user_data/$USER/pdc-study/study3/` (checkpoints `ckpt/<expid>/`, milestones inside).
- Harness root `~/ae-pdc`; project clone `~/projects/pdc-study`; environment `/data/user_data/$USER/pdc-study/venv2`.
- Study-2 checkpoints `/data/user_data/$USER/pdc-study/study2/pmt/ckpt/` (136 G): preserve unless storage
  passes 95 % (owner permission for older PDC checkpoints only).

## Runs
None submitted yet. The manifest will be `manifest.csv` in this folder.
