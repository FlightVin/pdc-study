# Audit A: algorithm correctness (2026-11-28)

Purpose: find errors in the C51, HL-Gauss, PDC and LayerNorm algorithm code at commit `2982291`. The audit compares
the code with the extension (§3, §4, §5, §7) and the scope amendment (§5, §6, §7, §11).

Result: no critical or major defect found. Four minor findings and five notes follow. Each "verified" row cites the
code and the evidence.

Method:
- Read `network.py`, `learner.py`, `targets.py`, `fastpath.py`, `evaluate.py`, `config.py`, `train.py` (diff only) and
  `tests/ars/test_pdc.py`, `test_layernorm.py`, `test_learner.py`, `test_fastpath.py`.
- Ran four auditor-written scripts on the CPU standby `11309978` (`JAX_PLATFORMS=cpu`, writes only under `/tmp`).
  The scripts are in the session scratchpad `auditA/` (`check1.py` to `check5.py`).
- The remote tree `~/ae-pdc/work/ars-dev2` has the same file hashes as `2982291` for `network`, `learner`, `targets`,
  `fastpath`, `evaluate`, `config`, `train`, `test_pdc` and `test_layernorm` (shasum compared).
- `targets.py` is byte-identical between `e072643` and `2982291` (`git show | diff`, no output).

## 1. Findings

| id | severity | file:line | what is wrong | evidence | suggested fix |
|---|---|---|---|---|---|
| A1 | minor (test gap) | `tests/ars/test_layernorm.py:191-215` | The "plain unchanged" check (amendment §9.10) puts the pre-amendment NETWORK into the NEW `Learner` for both sides. It does not compare the refactored learner (`_targets`, `_train_step`, `_diag`) with the pre-amendment learner. A regression in the plain learner path would pass. | Lines 195-197: `new = Learner(cfg, 4); old = Learner(cfg, 4); old.net = PreAmendmentNetwork(...)`. The audit closed the gap: `check1.py` imports the `e072643` learner and network as a separate package. Plain C51 and HL-Gauss (Breakout A=4, Seaquest A=18, 6 steps, diag on steps 0/2/4, heavy on step 2, sync after step 3) gave `BITWISE_EQUAL` for state, all metric values, `q_values`, labels and aux (`TOTAL_BAD 0`). | Add a test that loads the `e072643` `learner.py` and `network.py` (vendored as test fixtures) and compares states and metrics bitwise, as `check1.py` does. |
| A2 | minor (test robustness) | `tests/ars/test_pdc.py:325` | The one-Adam-step check requires `‖mu/(1-b1) − g‖ ≤ 1e-4‖g‖`. That tolerance is at the float32 noise floor of the jitted train step's conv1/conv2 gradients. It may fail on other batches or hardware without any defect. | `check5.py`, standalone HL-Gauss (validated code): eager grad vs train-step gradient, relative error 3.96e-4 (conv1) and 4.39e-4 (conv2); conv3 and fc ≈1e-6. PDC shows the same pattern (8.5e-5, 1.2e-4). With sharper heads (`check4.py`) the global PDC error was 3.0e-4, above the test's 1e-4. Eager and jitted `jax.grad` agree to ≤4e-8, so the difference comes from the fused train-step program, not from PDC. | Compare per layer with a tolerance measured on standalone HL-Gauss, or compare the step with a jitted reference gradient of the same program. |
| A3 | minor (diagnostic semantics) | `learner.py:313-314` vs `evaluate.py:124` | For PDC, the training diagnostic `heavy/logit_std_mean` and `heavy/logit_range_mean` average over all 9 heads. The probe diagnostic `logit_std_mean` uses the base head only. The two keys share a name but measure different things, and neither is comparable to the standalone value. | `learner.py:230,313`: `all_logits` is `[B, A, H, N]` for PDC. `evaluate.py:118-124`: `logits = logits[:, :, 0]` before `logit_std_mean`. | Record base-only values under the existing keys and the all-head average under a `pdc/` key. Alternatively, document the difference in the metric schema. |
| A4 | minor (diagnostic semantics) | `learner.py:350,356` | `pdc/base/target_mean` is the mean of the encoded histogram `H(y)` decoded with the bin centers. It is not the scalar target `y`. For `|y| > 10` it saturates near ±9.8. The name suggests `y`, which is in `scalar_target_q`. | `tmean = self.head_means(labels)`; labels row 0 is `H(y)`. `check2.py`: rows with `y = 20.02` and `y = −18.0` have all base mass on the edge bin (label max 1.0). | Document it in the schema as "decoded target histogram mean", or rename it. The level keys behave as the spec intends (projected target mean). |
| N1 | note | `train.py:91-92`, `config.py:87-90` | Exploration (`act_rng`) and replay sampling (`replay_rng`) are seeded by `run_id`, and `run_id` contains the method and arch. PDC therefore does not share the HL-Gauss run's exploration or replay streams, and LayerNorm runs do not share the plain runs' streams. The pairing exists at initialization only. This matches the 10M study's convention (C51 and HL-Gauss already differ) and amendment §7 ("each production run has its own ... RNG streams"). Extension §4.2 ("must not consume or alter the base's ... training RNG streams") can be read either way. | Code read. The init key is `seed_key("ars-init", game, seed)` (`train.py:95`), method- and arch-free. Bitwise trunk/base pairing is tested (`test_pdc.py:137-153`, `test_layernorm.py:175-187`). | Say in the report that pairing covers the initial tensors and the environment seed only. |
| N2 | note | `learner.py:28,49` | `near_zero_var_frac` uses the threshold `1e-6`, a free choice not set by the spec. LN `eps` is `1e-5`. | Code read. | Record the threshold in the metric schema (it is already in the code comment). |
| N3 | note | `learner.py:275` | `hl_scalar_clip_count` is a constant 0 by design (no clamp exists). It is the only diagnostic written as 0 without being measured. It is not a missing metric. | Code read. `check2.py` lists all scalar metrics equal to 0. All others are counts of non-finite values or zero fractions that were measured. | None needed. |
| N4 | note | `evaluate.py:124` | For PDC the probe's `q_mean`, `q_std`, `action_gap_mean` and `hl_*` keys describe the base head (correct per spec). Per-level probe metrics are `pdc/level<k>/*`. Analysis code must not read the base-only keys as all-head values. | Code read. | None needed. |
| N5 | note | `test_pdc.py:193-217` | The bootstrap-action check confirms `a*` = target-base argmax. It cannot show that the online network is never used, because `_targets` only receives target params. The end-to-end loss test (`test_pdc.py:293-308`, target ≠ online) does cover that. | `check2.py`: target-base `a*` differed from online-base `a*` in 16/16 rows; the train-step loss matched labels built from the target network (relative diff 9.5e-8). | None needed. |

## 2. Verified items

| item | status | evidence |
|---|---|---|
| Plain C51/HL-Gauss: outputs, targets, losses, gradients, updates, acting values, all diagnostic values | verified (bitwise) | `check1.py` vs the `e072643` learner and network: `BITWISE_EQUAL` for 2 methods × 2 games, `TOTAL_BAD 0`. Diff read: the plain branch of `_trunk` (`network.py:57-63`) has the same ops and module names as the old network. `learner.py:126-144` is the old `_targets` plus an explicit `elif`. `_diag` uses `self.layers == PARAM_LAYERS` for plain (`learner.py:67`) and `all_logits = logits` for non-PDC (`:230`). |
| `targets.py` unchanged | verified | `git show e072643:… | diff - …` gives no output. |
| `fastpath.py` change has no algorithmic effect | verified | The only diff is `frames_restored` (`fastpath.py:177-181`): it deletes the zero buffer before `device_put`, a memory change. The update and acting calls are unchanged (`:58`, `:63`, `:68`). |
| `evaluate.py` plain behavior | verified | `run_episodes` default `q_fn = learner.q_values` (`:56`). The 10M seed kind is unchanged: `FINAL_EVAL_POINTS[10M] = "final"` (`config.py:24`), and the old rule `step == total_env_steps` (10M) also gave "final". Probe loop keys are the same four layers (`:95`). The plain `hl_enc_err` uses `labels` unchanged (`:136-138`). |
| 9 heads, layout `[B, A, H, N]`, independent head parameters | verified | `network.py:123-127`: head-major concat, then `reshape(B, H, A, N)` and `transpose(0, 2, 1, 3)`. This matches each head's Dense layout `(A·N)` → `(A, N)`. `check2.py` builds probabilities per head as `feat @ kernel_k` (independent of the fused layout) and matches the code's targets (max diff ≤2.6e-6 on heads 1-8) and losses (rel 9.5e-8). |
| Per-head softmax over categories only | verified | `learner.py:104,112,123,187`: `axis=-1` on `[…, N]`. |
| Separate decoding: base with HL-Gauss centers, levels with C51 atoms | verified | `learner.py:78-82` (`head_values` row 0 = centers, rows 1-8 = atoms). `check2.py`: expected value, spread and target mean for base, level 1 and level 8 match the float64 reference (<1e-4). |
| Acting from the online base only | verified | `learner.py:99-105` (`logits[:, :, 0]`). `train.py:146` and `fastpath.py:63,68` use `_q_values`. `check2.py`: `q_values` equals the float64 online base mean. |
| Common `a*` from the TARGET base | verified | `learner.py:154-157`. `check2.py`: `a* equal: True`. The online-base argmax differs in 16/16 rows, and level argmaxes differ in 1-16/16 rows, so a wrong selector would have been detected. |
| `y = r + γ m Q0_target(s', a*)`; `t0 = H(y)`; `t1 = Π_C(δ_y)` (sharp) | verified | `learner.py:158-160`. `check2.py`: level 1 max diff 2.6e-6 against an explicit two-hot reference. Base max diff 1.45e-6 against an erf reference on the 14/16 rows where erf is finite. The 2 rows with `|y| > 10` put all mass on the edge bin, as `targets.py:12` documents. |
| `t_k` from TARGET level k−1 at `a*`, k = 2..8 | verified | `learner.py:166-171`: `take_along_axis(…, axis=1)` selects `a*` from `[B, A, H, N]`. `p_star[:, 1:lv]` gives heads 1..7, the bootstrap sources for levels 2..8, and `concat([t1, tk])` gives levels 1..8. `check2.py`: max diff ≤1.9e-6 for levels 2-8. The wrong alternatives differ clearly: self-bootstrap by 0.61, online level k−1 by 0.59. |
| Terminal targets | verified | `check2.py`: a terminal row has base = `H(r)` (<1e-5) and every level = `Π_C(δ_r)` (<3e-5). Also `test_pdc.py:220-233`. |
| stop_gradient on all targets | verified | `learner.py:125`. `test_pdc.py:256-272` (zero gradient to target params, and the labels do depend on them). |
| Loss = sum of 9 per-head batch means, coefficient 1 | verified | `learner.py:183-188,199`; `config.py:56` (`pdc_aux_weight = 1.0`). `check2.py`: loss relative diff 9.5e-8, base 9.5e-7, aux sum 3.8e-6 against an independent per-head loss. |
| One Adam step, one minibatch | verified | `learner.py:208-210`. `check2.py`: Adam count 1. Code gradient vs independent gradient: relative error 2.7e-7. Kernel gradients of `out` and `level8` vs float64 closed form: 6.3e-8 and 1.2e-7. One minibatch per update: `test_pdc.py:493`. |
| Aux losses do not reach the base head; they reach the trunk and their own heads | verified | `check2.py`: aux gradient on `out` is exactly 0.0. `test_pdc.py:275-289` checks the exact non-zero sets per head, both archs. |
| Full target copy | verified | `learner.py:222-223`; `fastpath.py:59-60` (`tree_map` over the whole tree). `test_pdc.py:329-331`. |
| Zero-aux-weight equivalence | verified (test read) | `test_pdc.py:399-426`: 5 steps plus a sync, both archs, `atol 1e-6` on trunk and base. The levels never move. The test discriminates: with weight 0, a doubled or leaked trunk gradient would exceed `1e-6`. |
| Synthetic chain recursion | verified (test read) | `test_pdc.py:438-474`: a direct numpy k-step composition, and the exact point mass for γ = 1. |
| LayerNorm: 4 modules, conv → LN → ReLU, dense → LN → ReLU | verified | `network.py:64-76`. No LN before conv1, after flatten, after ReLU or on the heads. |
| LN axis, population variance, eps inside sqrt, gain/bias `[C]` init 1/0 | verified | `network.py:37-47` (`axis=-1` on NHWC = channels; `mean(square(x−mu))`; `sqrt(var + 1e-5)`). Tests: `test_layernorm.py:137-156` (float64 reference; the H×W×C alternative and eps = 1e-6 are both rejected), `:160-171` (batch independence), `:111-133` (full forward vs float64 reference). |
| Conv/dense biases kept; +1,344 params; paired init | verified (test read) | `test_layernorm.py:103-104`, `:175-187` (3 games × 3 methods, every plain tensor bitwise equal). |
| All 9 heads read the same post-LN, post-ReLU features | verified | `network.py:121`. |
| Heavy trunk-gradient diagnostics (norms, ratios, cosines, zero norm → NaN) | verified | `learner.py:372-398`: a VJP with 10 cotangent rows (identity plus an aux-sum row). `check2.py`: worst error over base, levels 1-8 and aux_sum is 7.1e-5 (relative for norms and ratios, absolute for cosines). Zero norm → NaN: `test_pdc.py:386-393`. LN groups `trunk_wb` and `trunk_ln`: `test_pdc.py:369-378`. |
| Diagnostics do not change the update and use no RNG | verified | `check2.py`: diag+heavy vs no-diag parameters, max diff 0.0 on CPU. The code has no RNG calls in `_diag` or `_pdc_diag`. Heavy runs only when diag is on (`learner.py:215`, `fastpath.py:114-115`). |
| Per-level diagnostics (pre-projection mass, projection change, level − base) | verified | `check2.py`: `proj_change_signed_mean` and `pre_mass_below` for levels 1 and 3 match the reference. `learner.py:363-370`. |
| Missing metrics are absent or null, not 0 | verified | `evaluate.py:36-44` and `train.py:53-54` map non-finite values to None. Plain runs have no `ln/` keys (`test_layernorm.py:242`) and no `trunk_ln`/`trunk_wb` keys (`test_pdc.py:380`). Constant 0: only `hl_scalar_clip_count` (N3). |
| Aux-level readout at 50M (10 episodes, labelled diagnostic) | verified | `evaluate.py:192-196,207-221`. |

## 3. Open questions

1. Does extension §4.2's "must not alter the base's training RNG streams" mean only that adding heads consumes no
   RNG? That holds. Or does it require PDC to share HL-Gauss's exploration and replay streams? It does not (N1).
2. The jitted train step's conv1/conv2 gradients differ from eager `jax.grad` by about 4e-4 relative, in standalone
   HL-Gauss as well (`check5.py`). This is float32 behavior of the validated code. Should the report state it as the
   numerical floor for every equivalence claim?
3. Production runs on GPU. All of the audit's bitwise results are CPU results. The GPU equivalence of the fused and
   reference paths relies on the existing `atol 1e-5` tests (`test_pdc.py:482-515`, `test_layernorm.py:246-270`).
