# ARS validation: four preflight passes

Purpose: evidence that the production configuration is in scope, correct, measurable, recoverable and fast enough
before launch (project.md §14). Each row names its evidence. Status: PASS / OPEN / FAIL. Times EST, 2026-11-27/28.

Test environment: venv `/data/user_data/vineethb/pdc-study/ars/venv` (Python 3.11; jax 0.10.2, flax 0.12.8,
optax 0.2.9, ale-py 0.12.1, opencv 5.1.0, zstandard 0.25.0), NVIDIA L40S (driver 610.43.02), general standbys
11303948 (babel-p9-24) and 11303949 (babel-m5-16). Test command:
`env XLA_FLAGS=--xla_gpu_deterministic_ops=true PYTHONPATH=src $ARS/venv/bin/python -m pytest -q tests/ars`.

## Pass 1 — Scope and instruction fidelity
| check | evidence | status |
|---|---|---|
| exactly 16 production cells | `config.production_configs()` → 16 unique run ids; `test_scope_matrix` | PASS |
| only dynamically rescaled raw rewards | env sums raw frame rewards (`env.py`); no clip in replay/learner; normalizer per project §8; `test_preprocessing_and_actions` asserts integer rewards | PASS |
| exactly 10M agent steps per run | `Config.total_env_steps = 10_000_000`; loop stops at env_steps == horizon (`train.py`) | PASS |
| no baseline reruns or additions | recipes contain only the 16 runs (8 packed jobs); no PDC/IMPALA/BRC/DrQ/multi-task code in `src/atari_rescale` | PASS |
| fresh implementation, no `src/pdc_mta` dependency | `grep -rn pdc_mta src/atari_rescale` → docstring only; imports are stdlib, numpy, jax, flax, optax, cv2, ale_py, zstandard | PASS |
| study namespace and cleanup isolation | decisions D1, D2; expids `ars-*`, root `.../pdc-study/ars/`; no old cleanup script exists | PASS |
| allocation access within budget | sacctmgr (22:5x): general 8 GPU/128 CPU, preempt 24 GPU/256 CPU; test job 11304346 ran on general | PASS |

## Pass 2 — Algorithm and implementation
| check | evidence | status |
|---|---|---|
| architecture shapes, SAME padding, init, parameter count | `test_architecture_shapes_and_counts` (21×21×32, 11×11×64, 7,744 flatten; variance_scaling bound; zero bias) | PASS |
| same init across methods | `test_same_init_across_methods` | PASS |
| action meanings | `config.json` per run records meanings and count; `test_preprocessing_and_actions` | PASS |
| reward accumulation, no hidden clipping | `env.step` sums `ale.act` rewards over 4 frames; clipped return only as a diagnostic | PASS |
| normalizer: hand cases, fallback, first-segment decrease, truncation zero tail, state round trip | `test_normalizer_*` (3 tests) | PASS |
| current-scale sampling, one snapshot per minibatch | `train_check` passes one `alpha` per update; learner multiplies raw rewards once | PASS (code) |
| segmentation separate from TD terminal | life loss ends a segment only; terminal = game over (`train.py`, `replay.add`) | PASS (code) |
| C51 projection: interior, exact atom, boundary, outside, mass | `test_c51_projection` (9 cases vs explicit lower/upper reference) | PASS |
| HL-Gauss vs high precision (central, boundary, outside, far outside) | `test_hl_gauss_matches_high_precision` (12 targets, mpmath 60 digits), `test_hl_gauss_far_outside_is_finite_limit` | PASS |
| bootstrap action from target network, terminal mask, stop-gradient | `test_target_uses_target_network_and_mask`; `jax.lax.stop_gradient` on labels | PASS |
| only online parameters change in an update; Adam count | `test_train_step_updates_only_online_and_counts` | PASS |
| replay validity: padding, terminal stacks, truncation, cursor range, wraparound, uniformity | `test_replay_padding_and_validity`, `test_replay_wraparound_invalid_range_and_sampling` | PASS |
| schedule boundaries and counts (gate incl. padding, update every 4, target copy, epsilon endpoints) | `test_schedule_counts[c51/hlgauss]`, `test_epsilon_schedule_endpoints` | PASS |
| Adam settings | `Learner.tx = optax.adam(2.5e-4, b1=0.9, b2=0.999, eps=3.125e-4)`; no clipping/weight decay | PASS (code) |
| optimized path equals reference | `test_fused_matches_reference` (counters, replay metadata, frames identical; parameters within 1e-5) | PASS |

## Pass 3 — Measurement, evaluation and recovery
| check | evidence | status |
|---|---|---|
| metrics emitted with units/denominators | metric dictionary (metrics.md) | OPEN |
| evaluations in both sticky modes, no mutation of training state | `test_eval_and_probe_do_not_touch_training_state` (model digests unchanged, both modes, eps 0.001, cap) | PASS |
| frozen evaluation seeds; disjoint final list; final checkpoint rule | `test_seed_lists_frozen_and_disjoint`; final model = 10M (no selection) | PASS |
| fixed probe does not mutate training state | same test (probe built with separate RNG; computed from saved models) | PASS |
| exact emulator restore | `test_restore_into_fresh_instance_is_exact` (4 games × 2 sticky modes) | PASS |
| interrupt/resume preserves state and counters (unit) | `test_interrupt_resume_matches_uninterrupted` (bitwise), `test_fused_resume` | PASS |
| forced interruption on a real job | job 11304346 (`ars-test-pack-resume`): requeue after the 250k checkpoint | OPEN |
| traceability to code/config/checkpoint/job | `config.json` (commit, config hash, versions, ROM MD5), model `.json` (job, commit, impl), events.jsonl (restart lineage) | PASS (code) |

## Pass 4 — Performance and launch readiness
| check | evidence | status |
|---|---|---|
| profiling and initial optimization sweep | optimization_log.md | OPEN |
| reported speeds include required work | bench runs the production loop incl. diagnostics; checkpoint/eval measured separately | OPEN |
| adopted optimizations pass equivalence | `test_fastpath.py` | PASS (fused path) |
| resources, memory, storage, packing measured | test job 11304346 (2 runs/GPU) | OPEN |
| review cycles installed and tested | CronList 1079a998, f19afc79; first manual hourly review 23:26 | OPEN (first cron firing) |
| run manifest without unresolved ambiguity | run_manifest.json | OPEN |
