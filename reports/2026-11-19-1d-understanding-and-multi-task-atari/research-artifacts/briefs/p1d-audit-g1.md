# Brief p1d-audit-g1 — gate G1 audit of report 00 (Phase 1, 1-D understanding)

## Objective
Audit `reports/2026-11-19-1d-understanding-and-multi-task-atari/00 — 1d-understanding.md` (report 00) as project.md
§10 and the harness manual ("Auditing claims") require at gate G1. You did not write the analysis. Your job is to find
what is wrong, unsupported or untraceable, not to confirm the report. Write the audit to one dated file. Do not fix
the report; the orchestrator fixes it from your findings.

All paths below are relative to the project root `/Users/USER/Desktop/Research/pdc-study` (abbreviation
`RA` = `reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts`).

## Read first
1. `RA/project.md`: §0.1 (H1 schedule, changes C1–C8), §5 (Phase 1 design: §5.1–§5.6), the "Phase 1 is complete when"
   list (near line 195), §10 (audits), §11 (reconciliations R1–R14 and their numbers). This is the requirement.
2. Report 00, whole.
3. `RA/FINDINGS.md`, `RA/DECISIONS.md` (Phase 1 entries, `p1d-*`), `RA/log/2026-11.md` (only where a claim needs it).

## Evidence you may use (ground truth)
- Harvested run outputs: `slurm-agentic-engineering/results/p1d-*/` (JSON, CSV, Markdown, small npz). Each has
  `job.sh` (the generated job script, with its commit) and `tail.log`.
- A6 control 10-seed numbers: `RA/results/a6_control_cells.json` (extracted on the cluster by the orchestrator with
  `RA/scripts/a6_extract.sh`; treat the extraction as *claimed*, and the table built from it as checkable).
- Slurm records of every Phase 1 job (taken 2026-11-20 08:31 EST with `sacct`):
  `/private/tmp/claude-501/-Users-USER-Desktop-Research-pdc-study-slurm-agentic-engineering/d1ddca06-1a70-4fbc-b9d6-aeae22548eef/scratchpad/audit-g1/sacct_p1d.txt`;
  ledger rows (expid → jobid, commit sha): `.../scratchpad/audit-g1/ledger_p1d.jsonl` (same folder).
- Git history of the project repo (`git log`, `git show <sha>:<path>`), read-only.
- Source code of the project (`src/`, `scripts/study2/`), read-only, to understand file formats and definitions.

Some arrays stay on the cluster (for example per-learner npz under `$S2`). Where a claim depends only on those, label
it *claimed (cluster-only)* and say which file would verify it. Do not try to reach the cluster.

## What to do
1. **Requirements.** Check each item of "Phase 1 is complete when" and each H1 change that concerns Phase 1 (C2, C4,
   C7) against the report and the evidence. Check run coverage (runs done / planned) against the harvested outputs.
   Check that every registered prediction A1–A6, B1–B4 has a status (supported / not supported / undecided, possibly
   per part) and that the status follows from numbers the report cites.
2. **Independent recomputation.** Recompute at least 25 reported numbers from the harvested files with your own
   numpy/json code. Do not import `pdc_toy1d`, `pdc_mta`, `pdc_wdist` or `scripts/study2/*` (reading their source to
   learn a file format or a definition is fine). Choose the numbers that carry the most weight: those behind each
   prediction status (§4), the step-size selections and the convergence verdicts (§6.2), the A4 MAD identity, the A6
   control table (from `a6_control_cells.json` and the `a6_select_*.json` files), the rollout-check table (§6.6), and the
   Part B numbers in §7.1–§7.3. If a recomputation needs a W1 between two discrete laws, implement it yourself
   (integral of |F − G| on the merged support). Save your scripts in your scratch folder (below) and name them in the
   audit.
3. **Consistency.** Check every denominator (seeds, states, runs, games), every label (*final*, *partial*,
   *provisional*), every status word, every job ID and commit SHA (against the ledger and sacct), every relative link
   (does the target exist?), and every number that appears twice (same value in §4, §6–§8 and FINDINGS?).
4. **Claims of interpretation (§8).** For each claim, name the number that supports it. Flag any claim that goes
   beyond its evidence, any mechanism stated as a fact without a test, and any competing explanation the report
   should state but does not.
5. **Prose.** Flag a sentence only when it is wrong, ambiguous, or hard to follow in a way that could mislead a reader.

## Output
Write `RA/audits/2026-11-20-audit-G1-report00.md`:
- Purpose (one paragraph), the object (report 00 at the commit you read: `git log -1 --format=%h -- "<report path>"`),
  the sources, the method, and the severity scale: high = a wrong number, status or conclusion; medium = unsupported
  or untraceable claim, wrong label/denominator/ID; low = wording or an edge case; — = verified.
- One table: `| id | location (§, line) | claim | check (method, file) | label (verified / claimed / claimed
  (cluster-only) / unknown) | severity | finding |`. One row per checked item.
- Counts at the end, produced by a script over the table rows (rows per label and per severity). Give the command.
- A list of recommended fixes in the order correctness → critical path → missing evaluations → tracking.
- The audit does not guarantee the absence of all errors; say what you did not check.

## Do NOT
- Do not edit report 00 or any file other than the audit file and files in your scratch folder
  `/private/tmp/claude-501/-Users-USER-Desktop-Research-pdc-study-slurm-agentic-engineering/d1ddca06-1a70-4fbc-b9d6-aeae22548eef/scratchpad/audit-g1/work/`.
- Do not use ssh, the cluster, `ae`, Slurm commands, W&B or the network. Do not run the project's tests or training.
- Do not run git commands that write (commit, checkout, stash, reset, push). Read-only git only.
- Do not read or touch the Obsidian vault or the OGPO repo.
- Do not put personal names, usernames, emails or home paths in the audit file (write `USER` for a username).
- Do not mark a claim verified unless you checked it against a file or command output yourself.

## Python
Use `/Users/USER/Desktop/Research/pdc-study-wt-report01/.venv-analysis/bin/python -I` (numpy, scipy,
matplotlib). Do not install packages into it. If you need another package, say so instead.

## Report (your final message)
Short and plain: the audit file path; the row counts by label and severity; every high and medium finding with its
evidence (file, number); what you could not check and why. Aim to finish within about 90 minutes.
