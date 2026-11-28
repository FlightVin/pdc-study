# Resolution of independent audit A (algorithm correctness), 2026-11-28

Audit report: `2026-11-28-audit-A-algorithm.md` (auditor subagent, read-only, no job control; code at 2982291).
Auditor verdict: no critical or major finding; 4 minor findings, 5 notes. The auditor's approval is not evidence by
itself; its evidence is the scripts in the session scratchpad `auditA/` (CPU standby 11309978) and the citations in its
report. Status values: FIXED (code changed, test added, rerun), DOCUMENTED (no code change; meaning recorded),
ACCEPTED (no change, reason given), OPEN.

| id | severity | resolution | evidence | status |
|---|---|---|---|---|
| A1 | minor (test gap) | Added `tests/ars/test_plain_legacy.py`: vendored verbatim copies of `network.py`, `learner.py`, `targets.py` at e072643 (`tests/ars/legacy_e072643/`, from `git show`), and a bitwise comparison of the current plain learner against them for c51/hlgauss × Breakout/Seaquest over 4 steps (normal, diag, heavy, target copy): states, every legacy metric, q-values, and the exact metric key set. | test run result recorded in validation.md (deterministic GPU) | FIXED (pending run) |
| A2 | minor (test robustness) | The relative gradient-agreement tolerance in `test_total_loss_one_adam_step_and_target_copy` raised from 1e-4 to 2e-3, citing the auditor's measured jitted-vs-eager floor (~4e-4 even for standalone HL-Gauss). The discriminating check in that test, the parameter update equal to one bias-corrected Adam step from the stored moments within 2 ulp, is unchanged. | tests/ars/test_pdc.py | FIXED |
| A3 | minor (diagnostic meaning) | Kept the legacy keys' meaning (for PDC, `heavy/logit_std_mean` and `heavy/logit_range_mean` average all 9 heads, as since the first PDC run, so no key changes meaning inside a run) and documented it as an explicit exception in metrics.md; added base-only `heavy/pdc/base_logit_std_mean` and `heavy/pdc/base_logit_range_mean`. They are absent (not 0) in the canary PDC run's lineage before its restart at the new commit. Plain values unchanged (test_plain_legacy). | src/atari_rescale/learner.py (heavy block); metrics.md | FIXED (documented + new keys) |
| A4 | minor (diagnostic meaning) | `pdc/base/target_mean` is the mean of the encoded HL-Gauss target H(y) under the bin centers, not y; it saturates near ±9.8 when \|y\| > 10. The unencoded scalar target is `scalar_target_q` (quantiles of y). Recorded in metrics.md and to be stated in the report's metric definitions. | metrics.md (extension section) | DOCUMENTED |
| N1 | note | Pairing: PDC and standalone HL-Gauss share the initial trunk/base tensors (init key `seed_key("ars-init", game, seed)`) and the training environment seed (`seed_key("ars-train-env", game, seed)`). Exploration, replay and diagnostic RNG streams are keyed by run id, so each run has its own streams (the 10M study's convention; amendment §7 "Each production run has its own … environment and RNG streams"). Extension §4.2 asks that adding auxiliary heads not consume or alter the base's initialization or training RNG streams: within a PDC run, the auxiliary heads draw no training randomness (acting uses the base; replay sampling and epsilon draws are identical in count), and their initialization uses separate name-folded keys. The report will state exactly what "paired" covers. | train.py `Run.__init__` RNG keys; network.py name-based init; test_init_trunk_and_base_equal_standalone_hlgauss | DOCUMENTED |
| N2 | note | Near-zero input-variance threshold for LayerNorm diagnostics: variance < 1e-6 (a chosen threshold, not from the spec). Recorded in metrics.md. | learner.py `ln_activation_stats` | DOCUMENTED |
| N3 | note | `hl_scalar_clip_count` is a constant 0 by construction (no clamp exists); it is the only constant-zero metric and is labelled so in metrics.md. | learner.py | ACCEPTED |
| N4 | note | PDC probe keys `q_mean`, `q_std`, `action_gap_mean`, `hl_*` describe the base head only; per-level values are under `pdc/level<k>/…`. Analysis code must read them that way (recorded in metrics.md; analysis tests will check). | evaluate.py `probe_diagnostics` | DOCUMENTED |
| N5 | note | The bootstrap-action unit test cannot see online parameters; the end-to-end loss test covers online-vs-target use, and the auditor's run confirmed it. | test_pdc.py | ACCEPTED |

Open questions from the auditor and answers:
1. RNG wording in extension §4.2 (N1): interpreted as above; no disagreement remains open, but the interpretation is
   recorded so reviewers can contest it.
2. Float32 floor (~4e-4 relative for jitted conv gradients): equivalence claims in reports will state their tolerance
   and the measured floor.
3. The auditor's bitwise results are CPU-only; GPU equivalence rests on the deterministic-kernel tests
   (test_plain_legacy on GPU, test_fastpath, test_continuation). Recorded in validation.md.
