# ARX metric dictionary (extension additions)

All metrics of the completed 10M study keep their definitions, units and cadence:
`../../2026-11-26-debugging-multi-and-single-task-atari/research-artifacts/metrics.md`. This file adds the metrics
of the 50M extension (PDC, LayerNorm, recovery, retention) and records definitions that reviewers must not misread.
Code references: `src/atari_rescale/learner.py` (`_diag`, `_pdc_diag`, `ln_activation_stats`), `evaluate.py`
(`probe_diagnostics`, auxiliary readouts), `recovery.py`, `retention.py`.

## Conventions
- A metric that cannot be computed is absent or null (NaN in JAX → null in JSON), never 0. Exception, by
  construction: `hl_scalar_clip_count` is always 0 because no scalar clamp exists (audit A, N3).
- For PDC, the pre-existing scalar and HL-Gauss keys describe the BASE head (head 0, the acting head): `loss` (=
  `loss_total`), `q_pred_q`, `action_gap_q`, `pred_*`, `target_*`, `scalar_target_q` (quantiles of the scalar target
  y = r + γ m Q0_target(s′, a*)), `hl_*`; probe `q_mean`, `q_std`,
  `action_gap_mean`, `hl_*` (audit A, A3/N4). Do not read them as all-head values.

## PDC (every diagnostic step unless marked heavy = every 10,000 updates)
| key | meaning |
|---|---|
| `loss_base`, `loss_aux_sum`, `loss_total` | batch-mean CE of the base; sum of the 8 level batch-mean CEs; base + 1.0 × aux sum (every step's metrics; logged at the diagnostic cadence). `loss_total` is a sum of 9 losses and is not comparable in scale with a single-head loss. |
| `pdc/base/target_mean` | mean over the batch of the decoded encoded target, Σ_i H(y)_i c_i, NOT y itself; saturates near ±9.8 when \|y\| > 10 (audit A, A4). y itself: `scalar_target_q`. |
| `pdc/<head>/{loss, expected_value, target_mean, entropy, target_entropy, spread}` | per head (`base`, `level1`..`level8`) on the taken action; expected value and spread use the head's own value vector (bin centers for the base, C51 atoms for levels). |
| `pdc/<head>/{pred,target}_mass_{first,last}` | probability on the first/last category, batch mean. |
| `pdc/level<k>/minus_base_mean`, `…_abs` | level-k mean minus base mean on identical (s, a). |
| `pdc/level<k>/pre_mass_below`, `pre_mass_above` | preprojection mass outside [−10, 10] (level 1: indicator that y is outside). |
| `pdc/level<k>/proj_change_signed_mean`, `…_abs_mean` | mean of the projected target minus mean of the preprojection distribution. |
| `grad_l2/<head>`, `param_l2/<head>`, `update_l2/<head>` | per output head (`out` = base, `level1`..`level8`). |
| heavy `heavy/pdc/<group>_grad_{l2,ratio,cos}/<base\|level<k>\|aux_sum>` | shared-trunk gradient of one loss on the same batch and parameters as the update; groups `trunk` (all shared parameters incl. LayerNorm), `trunk_wb` (conv/dense only), `trunk_ln` (LayerNorm affine only); ratio = ‖aux‖/‖base‖; cos with the base gradient; zero norm → null. Unweighted: `aux_sum` equals the real auxiliary gradient because the coefficient is 1. |
| heavy `heavy/logit_std_mean`, `heavy/logit_range_mean` (PDC) | EXCEPTION to the base-head convention: for PDC these average all 9 heads (unchanged since the first PDC run). Base-only: `heavy/pdc/base_logit_{std,range}_mean` (added at the commit after 2982291; absent before it in the canary PDC run's lineage). The probe's `logit_std_mean` is base-only. |
| probe `pdc/level<k>/{q_mean, minus_base_mean, minus_base_abs_mean, greedy_agreement, proj_change_abs_mean}` | on the fixed probe; greedy agreement = fraction of probe states where level k's greedy action equals the base's. |
| eval `eval/auxlevel<k>-<step>-sticky<mode>.jsonl` | 50M only: level k acting greedily (ε 0.001), 10 episodes per sticky mode, seed list `aux50m`; kind `aux50m_diagnostic`. Diagnostic readouts, never the PDC score (the score is base-acting). |

## LayerNorm (arch `layernorm` only; plain runs have none of these keys)
| key | meaning |
|---|---|
| `ln/<m>/{gain,bias}_{q,mean,grad_l2,update_l2,nonfinite}` | affine parameter quantiles [0, .05, .5, .95, 1], mean, gradient and Adam-update L2 norms, nonfinite count; `<m>` ∈ ln1, ln2, ln3, ln_fc. |
| heavy `heavy/ln/<m>/{pre_mean, pre_std, pre_vec_std_q, pre_vec_norm_q, near_zero_var_frac, post_mean, post_std, post_neg_frac, relu_zero_frac, nonfinite_pre, nonfinite_post}` | activations of the training batch: before LN, after LN (before ReLU), after ReLU. `near_zero_var_frac` = fraction of normalized vectors with input variance < 1e-6 (a chosen threshold; audit A, N2). Probe: the same set under `ln/<m>/…`. |

## Recovery and retention
| file | meaning |
|---|---|
| `<run>/recovery.jsonl` | one line per quarantine (restore point, destination, number of files); never truncated (D-X15). |
| `<run>/discarded/<time>-from-<E>/MANIFEST.json` | the files moved there (outputs of a discarded lineage). |
| `<run>/eval/retention.jsonl` | model-file retention actions (D-X3): `online_only` or `delete`, with the step. |
| model `.json` field `retention` | `online_only` or `deleted` after retention; the metadata file always stays. |
