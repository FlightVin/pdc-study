# ARX validation: four-pass preflight (extension + scope amendment)

Purpose: evidence that the 96-run configuration is in scope, correct, measurable, recoverable and fast enough before
each run family is released (extension §9; amendment §9, §13). Status: PASS / OPEN / FAIL. Times EST, 2026-11-28.

Test environment: venv `/data/user_data/vineethb/pdc-study/ars/venv` (unchanged since the 10M study: Python 3.11,
jax 0.10.2, flax 0.12.8, optax 0.2.9, ale-py 0.12.1, opencv 5.1.0, zstandard 0.25.0), NVIDIA L40S, general standbys
11309136 (babel-m5-24) and 11309137 (babel-o9-32). Command:
`ARS_DETERMINISTIC=1 source scripts/ars/env.sh; python -m pytest -q tests/ars` → **134 passed in 590.35 s** at code
commit a017c94 (finished 10:29:58).

## Pass 1 — Scope and instruction fidelity
| check | evidence | status |
|---|---|---|
| exactly 96 unique cells, seeds 1–2 only (amendment §9.1) | `test_scope_matrix`; run_manifest.json (96 runs; 16 continuation, 80 fresh) | PASS |
| no seed-3 work submittable or restartable (§9.2) | `config.SEEDS=(1,2)`; `run_pack.py` refuses other seeds (`test_recipe_layout_and_run_pack_guard`); recipes cover the 96 cells once; D-X5 (no seed-3 job ever existed) | PASS |
| 50M total steps incl. warm-up; continuations 10M→50M | `Config.total_env_steps=50_000_000`; migration from exactly 10M; manifest remaining steps 4.64e9 = 16×40M + 80×50M | PASS |
| plain c51/hlgauss settings unchanged | `test_legacy_hash_reproduces_milestone` (only horizon and evaluation schedule differ); plain network bitwise equal to the pre-amendment class (test_layernorm check 10) | PASS |
| no pdc_mta dependency; no extra conditions | `grep -rn pdc_mta src/atari_rescale tests/ars scripts/ars` → docstring only; no clipped baseline, QR, other norms, resets | PASS |
| milestone preserved | stat manifest before seeding; `ars/runs` read-only (D-X2); continuations write only under `arx/runs` | PASS (re-verify at audit) |
| new games verified | results/game_checks_2026-11-28.jsonl; ROM MD5 and action meanings per game in run_manifest.json | PASS |

## Pass 2 — Implementation, PDC targets and gradients, LayerNorm, continuation
| check | evidence | status |
|---|---|---|
| PDC: 9 heads, layout [B, A, H, N], per-head softmax, separate decoding, base-only acting | test_pdc (`test_nine_heads_*`, `test_separate_decoding_and_base_only_acting`); code read by the orchestrator before 10:29 (learner `_q_values`, `_pdc_targets`) | PASS |
| PDC targets: common target-base a*; level 1 = Π_C(δ_y); level k from target level k−1; terminal → H(r), Π_C(δ_r); mass, boundaries | `test_targets_common_action_level1_and_level_recursion` (independent float64 projection + discriminating checks), `test_terminal_targets_reduce_to_reward`, `test_mass_nonnegativity_and_boundaries`, synthetic chain test | PASS |
| PDC loss and gradients: sum of 9 batch means, coefficient 1; one Adam step; aux gradients reach trunk and own heads, exactly 0 on `out`; no gradient into targets; all-head target copy | `test_total_loss_one_adam_step_and_target_copy`, `test_aux_losses_reach_trunk_and_own_heads_not_base_head`, `test_no_gradients_enter_targets` | PASS |
| PDC init: trunk + base equal to standalone HL-Gauss; zero-aux-weight TEST config reproduces HL-Gauss (max diff 1.49e-8 plain, 9.31e-8 LN; tolerance 1e-6) | `test_init_trunk_and_base_equal_standalone_hlgauss`, `test_zero_aux_weight_reproduces_standalone_hlgauss` | PASS |
| LayerNorm: shapes, padding, exactly 4 modules, channel/feature axes, eps 1e-5, affine [C] init 1/0, numpy reference (ordinary, constant, near-constant), batch independence, +1,344 params, paired init with plain | test_layernorm checks 3–9 (22 tests) | PASS |
| fused vs reference paths agree (PDC; LayerNorm c51 and pdc) | `test_fused_matches_reference_pdc`; test_layernorm check 11 | PASS |
| continuation faithful | bitwise continuation tests (ref/fused × mid-episode/episode-end); 3 real milestone runs × 100K steps (updates +25,000 each; migration events once; restarts 0) | PASS |
| architecture mismatch rejected at load | `test_layernorm_run_rejects_plain_checkpoint` | PASS |

## Pass 3 — Measurement, evaluation and recovery
| check | evidence | status |
|---|---|---|
| evaluation schedule: 74 points; 100 episodes at 10M (list `final`) and 50M (`final50m`); PDC aux readouts at 50M (`aux50m`) | `test_scope_matrix`; `test_worker_builds_pdc_and_aux_items_only_for_pdc_at_50m`; frozen seed lists in run_manifest.json | PASS |
| evaluation and probes do not mutate training state (all methods, both archs) | test_eval; test_layernorm check 14 | PASS |
| diagnostics present for PDC heads, trunk-gradient decomposition, LayerNorm; missing ≠ 0 | test_pdc heavy-diagnostic test; test_layernorm diagnostics keys; plain runs have no `ln` keys | PASS |
| retention only after probe + evaluations; never in milestone dirs | `test_retention_applied_only_after_probe_and_evals`; D-X3 | PASS |
| unit interrupt/resume (PDC, LayerNorm hlgauss/pdc) | `test_checkpoint_resume_preserves_all_heads_and_optimizer`; test_layernorm check 15 | PASS |
| real forced requeue of a packed preempt job with the new families | arx-test-pack-resume (job 11309984) | OPEN |

## Pass 4 — Performance and launch readiness
| check | evidence | status |
|---|---|---|
| throughput per production job type (gen / pre-plain / ln), 3 runs per GPU | scripts/ars/bench_arx.sh on 11309137 | OPEN |
| packed continuation throughput | 658–687 steps/s per run, 3 continuations on one L40S (D-X2 validation) | PASS |
| storage | 441 GB free after D-X10; retention D-X3 | PASS |
| reviews installed | CronList 6b134ce6 (hourly), e44b5e0c (deep); gap G1 disclosed | PASS |
| run manifest without unresolved ambiguity | run_manifest.json (frozen commit a017c94) | PASS |
| canary per run family | plain c51/hlgauss: arx-gen-breakout-s1 (11309985); pdc and layernorm: after Pass 3–4 | OPEN |

## Upper-tail amendment pass (gates §12; code 1ee3331 → audit fixes 31c5b70)
Evidence logs: results/tests/ut_batches_31c5b70_cpu.log (CPU standby 11309978, JAX_PLATFORMS=cpu,
ARS_DETERMINISTIC=1; 11 batches, all passed, ended 17:09:32). The same code (31c5b70) differs from the batch run only
by the linear-time coverage merge, whose coverage/old-checkpoint/no-effect/interrupt tests were rerun: 9 passed
(17:15:00). GPU-kernel runs of these gates: NOT YET (no GPU standby has started); pinned full CPU suite: job 11313892.
| gate | test(s) (tests/ars/test_upper_tail.py unless noted) | result (CPU) |
|---|---|---|
| 1 160 cells, seeds 1–2 | test_core::test_scope_matrix; run_manifest.json (160 runs, 31c5b70) | PASS |
| 2 independent reference | test_gate2_* (point masses, symmetric/asymmetric, fractional boundary, endpoints, near-zero; ρ ∈ {0.5, 0.25, 1}) | PASS |
| 3 hand-check | test_gate3_hand_check_direct_and_through_behavior_scores | PASS |
| 4 β = 0, ρ = 1 (test-only) | test_gate4_* (c51, pdc) | PASS |
| 5 targets/losses/grads/updates unchanged by behavior | test_gate5_* (c51, pdc; plain, layernorm) bitwise | PASS |
| 6 ranking split | test_gate6_* (training = upper-tail argmax; bootstrap and evaluation = mean argmax) | PASS |
| 7 warm-up, ε schedule, act RNG | test_gate7_* | PASS |
| 8 ref vs fused, ties, PDC head indexing | test_gate8_* | PASS |
| 9 PDC uses level 4; all 8 levels train | test_gate9_* | PASS |
| 10 controls unchanged | test_gate10_*; test_control_trajectories_equal_pre_amendment_code (4 cases vs 908baec, ref and fused, bitwise: replay, counters, parameters, RNG states, normalizer, diagnostics); test_plain_legacy | PASS |
| 11 evaluation does not mutate state | test_gate11_* | PASS |
| 12 interrupt/resume, cross-behavior refusal, old checkpoints | test_gate12_* | PASS |
| pairing | test_paired_initialization_every_upper_tail_cell (c51/pdc × plain/layernorm × seeds 1–2); manifest: all 64 upper-tail init digests equal their controls' | PASS |
| coverage proxy | test_coverage_key_matches_direct_numpy; coverage cost (cov_cost.py, run between 17:09 and 17:15): 12.6 µs/step, 8 B/key, merge 0.06 s at 10M keys after the linear-time merge | PASS |
Known CPU-only tolerance failures (pre-existing at HEAD before the amendment, pass on GPU): test_pdc
`test_targets_common_action_level1_and_level_recursion[layernorm]` (1.5e-6 vs 1e-6) and
`test_zero_aux_weight_reproduces_standalone_hlgauss[layernorm]` (2.66e-5 vs 1e-6).

## Pinned CPU suite at 31c5b70 (job 11313892, babel-n5-20; 2026-11-28 22:21–23:08)
217 passed, 4 failed (control-regression digests vs a fixture made on a different CPU model). Incident I-X6 in
decisions.md: on one node, 908baec and 31c5b70 give identical digests in all 4 cases. With the fixture keyed by CPU
model (9739504), the test passes 4/4 on babel-v5-32 and 4/4 on babel-y5-16. Gate 10 (controls unchanged) remains PASS.
Logs: results/tests/suite_31c5b70_cpu_babel-n5-20_11313892.txt, results/tests/control_regression_9739504_two_cpu_models.txt.
GPU suite: still pending (no GPU standby has started).
