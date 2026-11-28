# ARS final handover — 2026-11-28 05:25 EST

**Study identity.** `ars`: single-task Atari, C51 vs HL-Gauss, unclipped rewards with Study 2's dynamic normalization.
- Specification: `project.md`; owner prompt: `original_prompt.md`.
- This study replaced the stopped Study 3, which must not be restarted.

**Fixed scope.** 16 runs = {Breakout, Qbert, Seaquest, Asterix} × {C51, HL-Gauss} × seeds {1, 2}.
- 10M training agent steps per run.
- Training with sticky 0.25; evaluation with sticky 0.25 and 0 at 19 points.
- 100 fresh evaluation episodes per mode at 10M.

**Source assumptions.**
- The paper and Dopamine 485ea99 are references only; this is a reconstruction (source_audit.md).
- The project's Adam values and i.i.d. uniform replay override Dopamine's defaults (D4).
- HL-Gauss uses the published transform with no clamp (D5).
- The Study 2 normalizer contract was verified.

**Run progress.** COMPLETE.
- 16/16 runs at exactly 10,000,000 steps, 0 restarts.
- All evaluations are done, including the final 100-episode sets in both modes.
- Final checkpoints are sha256-verified.

**Active jobs.** None. All 8 production jobs (11304857/58/59/69/70/71/72/74) COMPLETED with exit 0 (04:03–05:03).
The standby was cancelled at 05:24.

**Review schedules.** Closed at 05:24 (D17). Hourly 1079a998 and deep f19afc79 were deleted. The last hourly review
ran at 05:19 and the last deep review at 05:17.

**Incidents.**
- I1: a late first review (disclosed).
- F1/D15: `wall_train_s` is unpopulated (informational).
- F2/D16: a wrong analysis key, fixed.
- D9: non-deterministic GPU kernels, so runs are not bitwise reproducible.

**Blockers.** None.

**Deliverables.**
- `report.md` with figures in `figures/`.
- Tables and data in `research-artifacts/results/`.
- Final audit: `audits/2026-11-28-final-four-pass-audit.md`.
- Run data on Babel: `/data/user_data/vineethb/pdc-study/ars/{runs,analysis/final-20261128}`, about 30 G. It is kept
  for audit; delete it only on the owner's instruction.

**Next concrete actions.** None are authorized. Report §7 lists bounded follow-ups for the owner to decide:
1. a matched clipped-reward control;
2. more seeds on Qbert and Asterix;
3. a Breakout value-compression diagnostic.
