# Audit UT-M: mathematical correctness of the upper-tail training behavior score

Date: 2026-11-28. Auditor: independent sub-agent. Commit audited: `1ee3331` (laptop checkout, clean).
Spec: `original_prompt.md`, last amendment, §4–§7 and §12 (lines 1108–1515).

## Purpose and verdict

This audit checks that the training behavior score is computed as the amendment defines it.
It found no critical or major error. The statistic, both behavior scores, the head index and the decoding vectors
match the spec. They also match an independent float64 reference to within FP32 rounding (max error 3.4e-6).
The findings below are one minor gap (numerical tolerances are not enforced in production) and four notes.

## How the evidence was produced

- Code was read at `1ee3331` on the laptop. No project code ran on the laptop.
- Project code ran only on the CPU standby: `srun --jobid=11309978 --overlap`, `JAX_PLATFORMS=cpu`, from
  `~/ae-pdc/work/ars-dev2`.
- Tree check: `git -C ~/ae-pdc/work/ars-dev2 diff --stat 1ee3331 -- src` printed no `src` changes. The remote
  HEAD is `9f964b6` with uncommitted `src` edits, but the working tree equals `1ee3331` for `src/`.
  `tests/ars/test_upper_tail.py` is absent remotely, so the repository tests were NOT run. I ran my own script.
- Independent reference (`ref64`): U = (1/ρ)·∫_{1−ρ}^{1} F⁻¹(u) du, from the bottom-up CDF in float64. This
  differs in method from the code (top-down reverse cumsum) and from the test reference (top-down greedy loop).
- Script: `/private/tmp/claude-501/-Users-vineethbhat-Desktop-Research-pdc-study-slurm-agentic-engineering/748c41bb-37db-40cc-9d7c-bce8c18740ba/scratchpad/audit_ut.py`.
  Mutation script (pure numpy, my code, laptop): `.../scratchpad/mut.py` in the same folder.

## Findings

| id | severity | file:line | problem | evidence | fix |
|---|---|---|---|---|---|
| UT-M1 | minor | `src/atari_rescale/learner.py:199-202` | Spec §5 asks for numerical tolerances on accumulated mass and nonnegativity. The tolerance (1e-5) exists only in the design review (P2.3) and in tests (`test_upper_tail.py:164-168,184,560`). Production only logs `ut/mass_err_max`, `ut/w_min` and `ut/prob_sum_err_max`, with no threshold or flag. Two of the three checks cannot fail on finite input: `w = min(p, max(0, ·))` gives w ≥ 0 and w ≤ p because softmax gives p ≥ 0. | 4000 softmax rows from FP32 logits at scales 0.1 to 80: `w_min = 0.0`, `max(w − p) = 0.0`, `max |Σw − 0.5| = 1.19e-7`, `max |Σp − 1| = 3.58e-7`. NaN still propagates through `jnp.minimum`/`jnp.max`, and `ut/nonfinite_score` (`learner.py:204`) counts it. No value is concealed. | Record the 1e-5 tolerances in `project.md` or `validation.md`. Add a diagnostic counter for rows where `|Σw−ρ| > 1e-5` or `|Σp−1| > 1e-5`. Say plainly that `w_min` detects only non-finite values. |
| UT-M2 | note | `src/atari_rescale/targets.py:65-78` | Atoms must be ascending, but nothing checks it. Descending atoms silently give the LOWER tail. | Hand-check with reversed order (p = 0.25, 0.5, 0.25 on z = 4, 0, −2): the code gives U = −1.0; `ref64` gives 2.0. Production always passes the ascending `c51_support` = `jnp.linspace(-10, 10, 51)` (`targets.py:20-21`, `learner.py:83`), so production is not affected. | Optional: in `Learner.__init__`, assert that `self.support` is strictly increasing. |
| UT-M3 | note | `src/atari_rescale/config.py:36` | The comment describes the C51 score as `mu + beta*(U_rho - mu)`. The code uses S = U exactly at β = 1 (`learner.py:136`), as spec §6 requires. | The two forms are equal in exact arithmetic. Only the comment differs from the code. | Change the comment to "C51: U_rho (β = 1)". |
| UT-M4 | note | `tests/ars/test_upper_tail.py:195-221` | The §12.3 hand-check alone cannot detect two plausible bugs. Both return 2.0 on it: (a) an inclusive instead of exclusive tail sum, and (b) an unweighted mean of the upper half of the nonzero categories. | Mutation run on the gate-2 cases plus the hand case, tolerance 2e-5: (a) is caught by 8 of 10 cases and missed by `sym` and `hand`; (b) is caught by 4 of 10. Every mutation tested is caught by at least one gate-2 case. **There is no gap overall.** | None needed. Optional: add a hand-check whose middle atom is not at 0. |
| UT-M5 | note | `src/atari_rescale/train.py:533,537`; `scripts/ars/run_pack.py:56,100` | β, ρ and k are not asserted at their production values. Other values are reachable through `--override` / `--test-override`, which are labelled "tests only" but have no guard. | `production_configs()` (`config.py:147-153`) uses the defaults (1.0, 0.5, 4). The run confirmed this: `cfg_defaults = [1.0, 0.5, 4]`. A non-default value changes `config_hash`, because `to_dict` keeps these keys for upper-tail runs (`config.py:116-121`). | Optional: make `run_pack.py` refuse `--test-override` unless a test environment variable is set. |

## Verified items

| # | claim | status | evidence |
|---|---|---|---|
| V1 | The weights are w_j = min(p_j, max(0, ρ − Σ_{l>j} p_l)), by probability mass. | verified | `targets.py:69-71`. The inclusive reverse cumsum is shifted left by one and padded with 0, which gives the exclusive tail mass exactly; there is no `incl − p` cancellation. |
| V2 | U = Σ w z / ρ (divided by ρ, not by Σw) and μ = Σ p z. | verified | `targets.py:77-78`. |
| V3 | The boundary atom contributes a fractional amount. | verified | `split_exact_mid` (0.5 @ −2, 0.5 @ 3.2): U = 3.2000000477 vs 3.2. `uniform` @ ρ = 0.5 (25.5 atoms): 5.0980396 vs 5.0980392. |
| V4 | Point masses and endpoint masses are handled. | verified | `pm_low`, `pm_high`, `pm_mid` and `split_exact_ends` at ρ ∈ {0.5, 1, 0.01, 1e-4}: \|U − ref\| ≤ 1.1e-12 and \|Σw − ρ\| ≤ 2.2e-10. ρ = 1 gives U = μ (`split_exact_ends@1.0` = 0.0, `asym@1.0` = −3.6). |
| V5 | Many tiny probabilities are handled. | verified | `tiny_many` (1e-6 on all atoms plus a dominant atom) at all four ρ: \|U − ref\| ≤ 6.5e-7. `tiny_top` (1e-7 at +10): U = 2.0e-6, error 4e-15. |
| V6 | FP32 error is small on realistic inputs. | verified | 4000 random softmax rows: max \|U − ref64\| = 1.92e-6, max \|μ − ref64\| = 2.58e-6. |
| V7 | The statistic is computed on probabilities, never on logits. | verified | `learner.py:133,141`: `jax.nn.softmax` comes before `T.upper_tail_mean`. |
| V8 | C51: S = U_0.5(Z), and Q_mean = μ on the C51 atoms. | verified | `learner.py:132-136`. Hand-check through `behavior_scores`: S = 1.99999964 (spec 2), q = 0.49999964 (spec 0.5). |
| V9 | PDC: S = Q0 + U(Z_4) − μ(Z_4). Z_4 is head index 4 (`level4`) on the C51 atoms; Q0 is head 0 on the HL-Gauss centers. | verified | `learner.py:137-143`. Layout `[B, A, H, N]` with head-major names `out, level1..8`: `network.py:108-109,123-127`. Hand-check with `level3` and `level5` set to a different distribution: S − Q0 = 1.5 exactly (spec 1.5) and Q0 = 1.17647076 (CENTERS[28] = 1.17647059). |
| V10 | No clipping or projection is applied to S. | verified | `learner.py:124-146` has no clip. The `jnp.maximum(0, ·)` at `targets.py:71` is part of the spec formula, not clipping. |
| V11 | The `float(beta) == 1.0` branch is safe under jit. | verified | `beta` comes from the frozen `self.cfg`, a Python float, at trace time (`learner.py:157,167`). A traced β raises `ConcretizationTypeError` for C51 (measured), so the branch cannot be silently wrong. PDC multiplies by β with no branch; ×1.0 is exact in FP32. `int(level)` is also static. |
| V12 | Production uses β = 1, ρ = 0.5, k = 4. | verified | `config.py:38-41,147-153`, `evaluate.py:159`. The run printed `cfg_defaults = [1.0, 0.5, 4]`. |
| V13 | Gate 9 detects a wrong head and the HL-Gauss centers used for Z_4. | verified | With the test's `sharpen()` parameters, the median \|premium\| is 4.79. Using centers instead of atoms changes the premium by up to 0.111. Using `level3` instead of `level4` changes it by up to 2.71. The test tolerance is 5e-4. The code matches `ref64` to 3.4e-6. |
| V14 | Gates 2, 3, 4 and 9 detect the spec's forbidden methods. | verified | Mutations caught by the gate-2 cases plus the hand case (out of 10): top-25 atom mean 10, top-26 atom mean 10, unweighted upper half of categories 4, max atom 6, single 0.75-quantile 6, probability-weighted mean above atom 26 7, lower tail 7, centers instead of atoms 10. Logits instead of probabilities is caught at learner level by gate 3, because the −1e4 table logits would give a nonsense score. Gate 3 also checks PDC `S = Q0 + 1.5` at tolerance 1e-5, so a missing −μ, a missing Q0, or Q0 on the atoms (an error of 0.024) all fail. |

## Open questions

1. The repository tests (`tests/ars/test_upper_tail.py`) were not run in this audit. The remote work tree does
   not contain the file. Their pass status at `1ee3331` is **claimed**, not verified here.
2. `jnp.cumsum` on GPU may use a different reduction order from the CPU. The error bound in V6 was measured on
   the CPU only. A GPU deviation of the same order (about 1e-6) is expected but **unknown**.
