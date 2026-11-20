# Brief pmt-report01 — the analysis package for report 01 (multi-task Atari, Phase 2)

## Objective
Write `src/pdc_mta/report01.py` (one module, or a small package `src/pdc_mta/analysis/`) that turns harvested run
folders into the tables, figures and JSON that report 01 needs, plus tests on synthetic data. The runs are still
training; the code must work on partial data (flag it) and on the finished runs on Monday morning.

## Where to work
- ONLY in the worktree `~/Desktop/Research/pdc-study-wt-report01` (branch `wt-report01`, from
  main at 31c30f0). Commit there. Never write in `~/Desktop/Research/pdc-study`.
- Analysis of harvested files may run on the laptop (project.md §5.5): create `.venv-analysis/` inside the worktree
  (already git-ignored) with numpy, scipy, matplotlib (pip). Use it for smoke runs only. Run the code with
  `PYTHONPATH=src .venv-analysis/bin/python -m pdc_mta.report01 ...`.
- Tests are NOT run on the laptop (project rule: tests run on Babel). Write them; the orchestrator runs them.
  Keep them numpy/scipy/matplotlib only (no jax import, directly or through imports), fast (< 60 s total).

## Read first (in this order)
1. `reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts/project.md` §6.5 (grid), §6.6
   (final comparison: the reported metric), §6.8 (mechanism logs, horizon check), §6.10 (gates), §9–§10 (report
   contents) — the requirements. `.../research-artifacts/mta-spec.md` for the evaluation protocol.
2. `src/pdc_mta/train.py`: the evaluation writer (`eval.jsonl`: search `kind="eval"`, `value_bias`, `horizon`,
   `heads`, `embedding`), the curve writer (`curve.jsonl`), `episodes.jsonl` (`[t, game, return, length, how]`) and
   `summary.json` (search `train_hns_iqm`). `src/pdc_mta/logging_utils.py`: `iqm`, `hns_list`, `training_scores`,
   `value_bias`, `truncate_after_step`. `src/pdc_mta/atari_refs.py` (HNS references, games order).
3. Real examples (harvested, small): `slurm-agentic-engineering/results/pmt-canary-*/s0-lr0.0001/` (6,000-step runs,
   one evaluation; PDC ones have `heads` only if run with --eval-all-heads) — read them from the main checkout path
   `~/Desktop/Research/pdc-study/slurm-agentic-engineering/results/` (read-only).
4. `scripts/study2/select_lr.py` (how the grid is read; reuse its conventions, do not change it).

## What the module must produce (CLI: `--final GLOB... --grid GLOB... --out DIR [--boot 5000] [--seed 0]`)
Run folders are `results/<expid>/s<seed>-lr<lr>/` with `config.json` (cfg.anchor, seed, lr), `summary.json`,
`eval.jsonl`, `curve.jsonl`, `episodes.jsonl`. Final runs: expids `pmt-final-<anchor>-s<seed>`; grid runs:
`pmt-grid-<anchor>-lr<lr>`. Anchors: hl, c51, qr, c51-precond, pdc-hl-c51, pdc-mse-qr (use `cfg.anchor` as the key).
1. **Reader.** Load every run; mark it finished only if `summary.status == "done"` and `step >= steps_target`; else
   PARTIAL (keep it, label every table that uses it). **Restart dedupe:** in `curve.jsonl`, `eval.jsonl` and
   `episodes.jsonl`, keep only the rows after the LAST point where the step (episodes: field 0) decreases (an older
   commit appended a restarted attempt to the old lines; DECISIONS 2026-11-20 04:33). Report how many rows were
   dropped per run.
2. **Main table (§6.6):** per anchor, IQM of HNS over 26 games × the final seeds, using the final evaluation
   (`eval.jsonl`, `kind == "eval"`, the record at `step == steps_target`, field `hns`), with a stratified-bootstrap
   95 % interval (rliable's method: resample seeds with replacement independently within each game, recompute the
   IQM over all game × seed scores; percentile interval). Also the same table for the training return (summary
   `train_hns`, the selection metric) as a secondary column. IQM = scipy.stats.trim_mean(x, 0.25) semantics.
3. **Every pairwise comparison (15 pairs), none singled out:** IQM difference with its stratified-bootstrap interval
   (paired by game and seed index), probability of improvement (rliable's definition, Mann–Whitney per game, averaged
   over games, with bootstrap interval), per-game win counts (mean over seeds of A > B; ties counted separately).
4. **Grid view:** each anchor at lr 1e-4 (seed 0, one run): IQM of final-evaluation HNS and of training HNS; the full
   grid table (anchor × lr) of both. Read with the same reader.
5. **PDC per-head evaluation:** for PDC anchors, the final record's `heads` (acting with each level): HNS IQM per head
   and per seed, next to the base head.
6. **Value bias (§6.8 mechanism logs):** per anchor, game and evaluation step from `value_bias` (inspect its exact
   structure in train.py / logging_utils first): does it grow over training (slope per game, sign counts), spread
   across games, and Spearman correlation across games between final bias and final HNS (per anchor, over seeds).
7. **Horizon check (PDC):** per game and level, from `horizon` in eval records: kept-window share, KS distance from
   uniform, mean (level mean − y_k). A (game, level) with fewer than 20 kept windows is reported as "too few", not as
   a number. Summarise over games (median, IQR) per level and evaluation step.
8. **Curves:** IQM over games of the training return (episodes, rolling per 5,000 steps) vs step, per anchor (mean
   over seeds, band = min–max over seeds); final-evaluation HNS per game (one panel, games on x).
9. **Per-task loss and gradient-norm spread** from `curve.jsonl` fields `m` and `gn` (inspect them): spread over games
   (max/min or CV) per anchor over training; per-head gradient norms for PDC.
Outputs to `--out`: `report01_tables.md` (all tables, each with its denominators: runs, seeds, games, PARTIAL flags),
`report01.json` (all numbers), PNG figures (dpi ≤ 110). Deterministic given `--seed`.

## Tests (`tests/pmt/analysis/test_report01.py`, synthetic run folders in tmp_path)
IQM equals scipy trim_mean; bootstrap interval contains the point estimate, is deterministic for a seed, and
shrinks with more seeds; restart dedupe (a file with a step reset keeps only the last attempt); PARTIAL labelling;
win counts and probability of improvement on a hand-computed 2-game example; "too few" horizon flag; the CLI runs
end-to-end on a synthetic final + grid set and writes the three outputs.

## Do NOT
- Do not edit any existing file outside `src/pdc_mta/report01.py` / `src/pdc_mta/analysis/` and
  `tests/pmt/analysis/` (if something elsewhere looks wrong, report it).
- Do not import jax (directly or via pdc_mta modules that import it); copy small pure functions if needed and say so.
- Do not run anything on Babel, submit jobs, or use ssh. Do not run tests on the laptop.
- Do not push, merge, or touch the main checkout. Do not write outside the worktree (except pip's cache).
- Do not invent results: smoke runs on canary/partial data are for checking the code; do not interpret them.
- Keep personal names, emails and usernames out of files and output.

## Report (your final message)
Files written, commit SHA(s) in the worktree, the exact test command for the orchestrator
(`env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -m pytest -q tests/pmt/analysis`), the smoke command and its
output summary on the canary folders, every assumption you made about a field's meaning (with file:line), and open
questions. Plain, short sentences.
