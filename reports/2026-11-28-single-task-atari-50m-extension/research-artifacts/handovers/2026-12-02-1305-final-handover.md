# ARX final handover — 2026-12-02 13:05 EST

Purpose: record the final state of the ARS 50M extension, so a fresh orchestrator or the owner can find every result
and continue without reconstructing the session. Read in this order: original_prompt.md (all owner instructions; the
last governs), project.md §0, state.md, checklist.md, decisions.md (D-X1–D-X34), then report.md and
report_appendix.md.

## Status
- **Complete:** 80/80 phase-1 runs; final report; final four-pass audit; storage-write fix (checklist 0.23).
- **Cancelled:** phase 2 (owner 2026-12-01 12:47). Its four preserved run directories and recipes are untouched.
- **Pending:** external review. It has not been requested, and the study is not externally certified (3b.8).
- **Deferred:** two run-management code findings with no effect on results: 4.6 (quarantine only under the trainer
  lock) and 4.10 (the evaluator should not need `target`). They go with the next code change.

## Where everything is
| item | location |
|---|---|
| final report | `../report.md`, `../report_appendix.md`, figures in `../figures/` |
| analysis outputs and scripts | `results/final-20261202/` (pipeline `run_final.sh`; `pending/`; `audit/`; `verification_output.txt`); scripts in `scripts/ars/` |
| final audit | `audits/2026-12-02-final-four-pass-audit.md` (43 rows: 39 verified, 2 claimed, 2 unknown) |
| analysis plan and post-hoc changes | `analysis_plan.md` §7 |
| job-end verification of all 80 runs | `results/fin80.out`; target equals online at 50M in all 80 runs: `results/final-20261202/target_all.out` |
| storage-fix validation | `results/tests/storage-retry/` (bitwise old/new, suite outputs); decision D-X34; code b65f85f |
| reviews | `reviews/` (hourly through review 100, deep through deep 48) |
| run data (compute) | `/data/user_data/vineethb/pdc-study/arx/runs/<run_id>` (80 runs + 4 preserved phase-2); read-only 10M milestone `.../ars/runs/` (byte-identical, 3,532 entries) |
| W&B | project pdc-study, group `arx` (uploader job 11321268) |

## Main results (details in report.md)
1. Plain network: HL-Gauss is the strongest method. PDC has the lowest IQM and is never above HL-Gauss.
2. LayerNorm is the largest effect. C51 gains most, and the method order depends on the network.
3. The upper-tail exploration policy did not improve the final evaluated policy. Its one consistent final-score effect
   is a loss: LayerNorm PDC on Qbert. No measured mechanism shows a benefit.
4. Caveats: two seeds; four games; mixed run origins for the plain runs; no clipped-reward control.

## Compute at handover
- No study job exists. W&B sync job 11321268 is still running; it uploads finished runs and has about 3.7 days left.
- GPU standby 11311263 is released at handover (its last use was the storage-fix validation).
- Scratch on Babel: `~/ae-pdc/run/hns-arx/f1202/` (analysis) and `~/ae-pdc/run/storefix/` (two git worktrees).
  Remove the worktrees with `git worktree remove` when they are no longer needed.

## Review schedules
The hourly and deep review crons were closed at handover with a final status in state.md. Re-create them from
`reviews/cron_prompts.md` only if the owner restarts work on this study.
