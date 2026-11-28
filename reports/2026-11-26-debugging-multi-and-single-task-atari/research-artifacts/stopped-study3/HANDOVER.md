# Handover — study 3: debugging multi-task and single-task Atari

Read first: `project.md` (protocol), `original_prompt.md` (owner instructions), `STATE.md`, `CHECKLIST.md`,
`DECISIONS.md`, `log/2026-11.md` (hourly reviews). Report: `../report.md` (from the first verified results).

## Monitoring (restore after any restart)
- Hourly review = Claude Code session cron, schedule `7 * * * *`, newest prompt in `log/2026-11.md` (v2: entry "Amendment A4 applied; hourly review prompt v2").
  It is session-only: at every session start, run CronList; if no hourly review exists, create it again with that
  prompt. Keep exactly one.
- Event monitoring: `slurm-agentic-engineering/bin/ae-watch` as a background task; re-arm after each event. The default
  limit is 15 h (`--max-hours`); use `--max-hours 48`. Current: armed Fri 09:51, `--suppress-done dms- --when-complete
  dms-a-(hl|c51)-[a-z]+-s1:8:A-main-seed1-done --interval 120 --max-hours 48`.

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
All 48 submitted; see "Production" below and `manifest.csv`.

## Analysis (laptop; from `research-artifacts/`)
1. `ssh babel python3 - < scripts/progress.py` — per-run step, steps/s, evaluation counts.
2. `ssh babel python3 - < scripts/check_evals.py` — A2 audit of every (run, point, condition).
3. `bash scripts/pull_results.sh` — copy distillates to `data/live/`. A `tar: file changed as we read it` warning can leave the pull stale: check that analyze.py's "evaluations complete" equals the check_evals count, and rerun the pull if not.
4. `/Users/vineethbhat/Desktop/Research/pdc-study/.venv-analysis/bin/python -I scripts/analyze.py data/live results ../figures`
   — coverage, scores, gaps, figures. Then `python3 -I scripts/diag_summary.py data/live results`.
5. `python3 -I scripts/historical.py ../../../slurm-agentic-engineering/results results` — study-2 comparison (rarely changes).
6. `python3 -I scripts/prior_compare.py ../../2026-11-17-pdc-atari/figures/numbers.json results` — A6 side-by-side
   table (after analyze.py and historical.py).
7. `python3 -I scripts/gap_table.py results` — gap trajectory per step.
8. `python3 -I scripts/refresh_report.py ../report.md results "<Day HH:MM> EST"` — re-embeds the generated tables and
   counts in report.md. Then reread the hand-written text.
Storage check: `ssh babel 'srun --jobid=<running dms job> --overlap df -h /data/user_data/$USER'`.
W&B (online, verified 2026-11-27 08:21 via the W&B API from a compute node; `config.json` `wandb_mode: online`):
https://forge.coreweave.com/wandb/RL-experiments/pdc-study , group `dms`; run id = `config.json` `wandb_id`.
Run files: `$PROJ_DATA/study2/wandb/` (the recipe's `S2` path). Evaluation curves there are the same numbers as
`eval_episodes.jsonl`; the report uses the files, not W&B.
D11: Group A excludes RTX A6000 (Features `L40S|6000Ada|A100_80GB|L40|H100`); Group B keeps it.

## Production (submitted 2026-11-26 18:21–18:48)
- 48 single-learner jobs; job IDs, commits and checkpoint folders in `manifest.csv` (built by `scripts/manifest.py`
  from `runs.csv` and the harness ledger). Recipes: `exp/` (generator `exp/make_dms.py`).
- Cancelled before start: `dms-b-main-breakout` (11289633; obsolete 4-learner layout, D10). Released standbys:
  11286784, 11286785 (hung GPU, babel-o9-28), 11289419, 11289420.
- Logs: Slurm log via `bin/ae logs <expid>`; trainer log `$S3/logs/<run>.log` (compute storage); curves and
  evaluations in `~/ae-pdc/results/<expid>/<sha>-<recipe>/<run>/s<seed>-lr0.0001/` (harvested by `ae harvest`).
  Diagnostic .npz: `$S3/diag3/<run>/` (except the 3 Breakout canaries at 84fc80c: in their results folder).
