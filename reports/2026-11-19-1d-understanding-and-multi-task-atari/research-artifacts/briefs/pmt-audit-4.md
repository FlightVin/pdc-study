# Brief pmt-audit-4 — audit 4 of report 01 (Phase 2, multi-task Atari), toward gate G2.8

## Objective
Audit `reports/2026-11-19-1d-understanding-and-multi-task-atari/01 — multi-task-atari.md` (report 01) as project.md
§10 and the harness manual ("Auditing claims") require. You did not write the analysis. Your job is to find what is
wrong, unsupported or untraceable, not to confirm the report. Write the audit to one dated file. Do not fix the report;
the orchestrator fixes it from your findings.

The report is still open: seeds 4–5 (an extension, §8 "Extension" table) and a diagnostic on the final networks still
run. Audit what the report states now. Do not flag "not yet done" items that the report itself marks partial or open.

All paths are relative to the project root (abbreviation `RA` =
`reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts`; `H` = `slurm-agentic-engineering`).

## Read first
1. `RA/project.md`: §0.1 (H1 schedule, changes C1–C8, upside rule), §6 (Phase 2 design, especially §6.6–§6.7), §10
   (audits), §11 rows R-P1–R-P16. This is the requirement.
2. Report 01, whole.
3. `RA/FINDINGS.md`, `RA/DECISIONS.md` (Phase 2 entries: `pmt-*`), `RA/log/2026-11.md` only where a claim needs it.

## Evidence you may use (ground truth)
- Harvested run outputs: `H/results/pmt-*/` — per run `s<seed>-lr<lr>/eval.jsonl` (last record: `hns_iqm`, `hns` =
  26 per-game values, `heads` for PDC runs), `summary.json` (`train_hns_iqm`, `wall`), `curve.jsonl`, plus `job.sh`
  and `tail.log`. Diagnostics: `H/results/pmt-diag-<anchor>/diag/table.csv`.
- Generated analysis outputs: `RA/results/report01-final/` (`report01_tables.md`, `report01.json`, figures).
- The §9 summary script `RA/scripts/diag_summary.py` (standalone; you may run it, but also recompute key numbers your
  own way).
- Slurm records of every Phase 2 job (taken just before this audit): `<SCRATCH>/audit-4/sacct_pmt.txt`; ledger rows
  (expid → jobid, commit sha): `<SCRATCH>/audit-4/ledger_pmt.jsonl`.
- Game order and human/random reference scores: read them from the project source (`src/pdc_mta/`), read-only.
- Git history of the project repo (`git log`, `git show <sha>:<path>`), read-only.

Some numbers depend on files that stay on the cluster (checkpoints, raw diagnostic arrays, full logs). Label those
*claimed (cluster-only)* and name the file that would verify them. Do not try to reach the cluster.

## What to do
1. **Requirements.** Check each Phase 2 requirement of project.md §6 / §0.1 under H1 (grid 18 runs + selection; finals
   6 anchors × 3 seeds at 100k; per-head evaluation of PDC finals; horizon check; value bias; gradient norms;
   diagnostic on the 6 grid networks) against the report and the evidence. Check run coverage (done / planned). Check
   that Q-E1, Q-E2, Q-E3 (§4) each have a status that follows from numbers the report cites.
2. **Independent recomputation.** Recompute at least 30 reported numbers from the harvested files with your own code.
   Do not import `pdc_mta`, `pdc_wdist`, `pdc_toy1d` or the report01 analysis package (reading their source to learn a
   format or definition is fine). Choose the numbers with the most weight: the 6 IQMs and their bootstrap intervals in
   §8.1 (stratified bootstrap over seeds within games; your intervals should agree to about ±0.01), at least 4 of the
   pairwise Δ IQM values and win counts in §8.1, the per-seed table in §8, the §8.2 per-head table (sample) and its
   interval view, the selection results of §7 (sample), the §8.3 value-bias and gradient-norm figures (sample), the
   §8.4 horizon-check numbers (sample), and the §9 tables (sample from `table.csv`). Save scripts in your scratch
   folder and name them in the audit.
3. **Consistency.** Check every denominator (games, seeds, runs, states, heads), every label (*final*, *partial*,
   *open*), every status word, every job ID and commit SHA (against the ledger and sacct), every relative link, and
   every number that appears twice (same value in §4, §8, §9, §10, STATE/FINDINGS).
4. **Interpretation (§10.1).** For each of its 7 points, name the number that supports it. Flag any claim that goes
   beyond its evidence, any mechanism stated as fact without a test, and any competing explanation that should be stated.
5. **Prose.** Flag a sentence only when it is wrong, ambiguous, or hard to follow in a way that could mislead a reader.

## Output
Write `RA/audits/2026-11-22-audit-4-report01.md`:
- Purpose (one paragraph), the object (report 01 at the commit you read: `git log -1 --format=%h -- "<report path>"`),
  the sources, the method, and the severity scale: high = a wrong number, status or conclusion; medium = unsupported
  or untraceable claim, wrong label/denominator/ID; low = wording or an edge case; — = verified.
- One table: `| id | location (§, line) | claim | check (method, file) | label (verified / claimed / claimed
  (cluster-only) / unknown) | severity | finding |`. One row per checked item.
- Counts at the end, produced by a script over the table rows (rows per label and per severity). Give the command.
- Recommended fixes in the order correctness → critical path → missing evaluations → tracking.
- What you did not check. The audit does not guarantee the absence of all errors.

## Do NOT
- Do not edit report 01 or any file other than the audit file and files in `<SCRATCH>/audit-4/work/`.
- Do not use ssh, the cluster, `ae`, Slurm commands, W&B or the network. Do not run the project's tests or training.
- Do not run git commands that write (commit, checkout, stash, reset, push). Read-only git only.
- Do not read or touch the Obsidian vault or the OGPO repo. Do not open `VINEETH-TODO.md`.
- Do not put personal names, usernames, emails or home paths in the audit file (write `USER` for a username).
- Do not mark a claim verified unless you checked it against a file or command output yourself.

## Python
Use `../pdc-study-wt-report01/.venv-analysis/bin/python -I` (numpy, scipy, matplotlib). Do not install packages.

## Report (your final message)
Short and plain: the audit file path; the row counts by label and severity; every high and medium finding with its
location and the evidence; anything you could not check and why.
