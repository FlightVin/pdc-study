# Brief p1d-audit-h3 — audit of report 00 §6.7 (H3 Part A deep check) and its corrections

## Objective
Audit the new section §6.7 of `reports/2026-11-19-1d-understanding-and-multi-task-atari/00 — 1d-understanding.md`
(report 00) and the dated corrections it caused in §6.4 and §8 item 2. You did not write the code, the analysis or
the section. Find what is wrong, unsupported or untraceable; do not confirm. Write the audit to one dated file. Do not
fix the report; the orchestrator fixes it from your findings.

Paths are relative to the project root (`RA` = `reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts`).
`<SCRATCH>` is the scratch folder named in your prompt.

## Read first
1. `RA/project.md`: Amendment H3 (near the end) and its "Reading applied".
2. `RA/DECISIONS.md`: entries 2026-11-20 19:19 (design and predictions), 20:02 (code accepted, coded readings) and the
   latest entry (analysis). These are the requirement: the predictions and their refutation rules were fixed before
   the run.
3. Report 00: §6.3, §6.4, §6.5, §6.7, §8 (Part A), §10 (last rows); the status header (first paragraph).

## Evidence you may use (ground truth)
- Harvested job outputs: `slurm-agentic-engineering/results/p1d-a-deep/` (`deepA/*.json`, `deepA/*.md`,
  `deepA/v2_pytest.txt`, `deepA/m_r5/`, `deepA/m_lower/`, `job.sh` with the commit, `tail.log`).
- Earlier Part A outputs: `slurm-agentic-engineering/results/p1d-a-tab200/<V>/partA*/` (sweeps and reports per
  learner), `slurm-agentic-engineering/results/p1d-a-mlp-*`, `slurm-agentic-engineering/results/p1d-a-reading/`.
- The analysis output: `RA/results/deepA/deepA_tables.md`, `RA/results/deepA/deepA_verdicts.json`.
- Source code, read-only: `src/pdc_toy1d/fixedpoint.py`, `deep_partA.py`, `tabular.py`, `heads.py`, `chain.py`,
  `gt.py`, `run_partA.py`; `scripts/study2/analyze_deepA.py`; `tests/p1d/test_fixedpoint.py`. The recipe:
  `RA/exp/p1d-a-deep.sh`.
- Git history (read-only): `git log`, `git show`.

The per-seed learned tables and the fixed-point tables stay on the cluster. Where a claim depends only on them, label
it *claimed (cluster-only)* and name the file that would verify it. Do not try to reach the cluster.

## What to do
1. **Numbers.** Recompute every number in §6.7 (tables and text) and in the §6.4 / §8 corrections from the harvested
   JSON with your own numpy/json code. Do not import `pdc_toy1d`, `pdc_mta`, `pdc_wdist` or `scripts/study2/*`
   (reading their source to learn a format or a definition is fine). Check rounding, ranges ("0.055–0.52"),
   per-variant lists, and every "x times" ratio. Save your scripts under `<SCRATCH>/audit-h3/` and name them.
2. **Verdicts.** For each prediction (P-D1…P-D6, P-N1, P-S1, P-M1, V1–V4) check that (a) the rule coded in
   `analyze_deepA.py` matches the DECISIONS text (19:19, with the 20:02 coded readings), and (b) the verdict follows
   from the numbers. Flag any rule that differs from what was registered.
3. **Method.** Review whether the fixed point computed in `fixedpoint.py` is the zero of the expected update that the
   tabular learner in `tabular.py` / `heads.py` actually performs, head by head (MSE, HL-Gauss, C51, preconditioned
   C51, QR with Huber κ, PDC levels: which value or law each level's target uses). State the equation you checked and
   the code lines. A fixed point of a different update would invalidate the decomposition; this is the most important
   check. Also check that the V1 code is independent of `pdc_wdist` and of the run code, as §6.7 claims.
4. **Claims of interpretation** (§6.7 "What this shows", "Effect on the certified results", the §8 item 2 note). For
   each, name the number that supports it. Flag any claim beyond its evidence and any competing explanation the
   section should state. One check in §6.7 was added after the fact (the QR κ = 1 sweep comparison); check that it is
   labelled as such and that its numbers are right (`p1d-a-tab200/<V>/partA/sweep_tabular_<V>_qr.json`).
5. **Consistency.** Job ID, commit, times (against `job.sh`, `tail.log`, the ledger `slurm-agentic-engineering/state/LEDGER.jsonl`),
   file paths and links, denominators (seeds, states, runs, statements), and numbers that appear twice (§6.7 against
   §6.3–§6.5, §4, §8, FINDINGS).
6. **Prose.** Flag a sentence only when it is wrong, ambiguous or misleading.

## Output
Write `RA/audits/2026-11-20-audit-H3-report00-s6.7.md`:
- Purpose (one paragraph); the object (report 00 at `git log -1 --format=%h -- "<report path>"`); sources; method;
  severity scale: high = a wrong number, verdict or conclusion; medium = unsupported or untraceable claim, wrong
  label, denominator or ID, a rule that differs from its registration; low = wording or edge case; — = verified.
- One table: `| id | location (§, line) | claim | check (method, file) | label (verified / claimed / claimed (cluster-only) / unknown) | severity | finding |`.
- A summary with counts per label and per severity, computed by a script (name it), not by hand.
- A short list of the high and medium findings with the exact correction you propose.

## Do NOT
- Do not edit report 00, any state file, any code or any result file. Write only the audit file and your scratch scripts.
- Do not run project code or tests (no `pytest`, no imports of `pdc_*` or `scripts/study2/*`). numpy and json only.
- Do not use ssh, the cluster, `ae`, Slurm, W&B or the network.
- Do not commit, push, merge or switch branches.
- Do not write personal names, usernames or home paths into the audit (use relative paths and `<SCRATCH>`).
- Do not claim the audit guarantees there are no errors.

## Report (your final message)
Short: the audit file path; counts per severity; each high and medium finding in one line; what you could not check
and why.
