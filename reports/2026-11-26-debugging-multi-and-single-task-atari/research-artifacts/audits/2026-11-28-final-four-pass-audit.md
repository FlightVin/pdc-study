# ARS final four-pass audit — 2026-11-28 05:23 EST

**Purpose.** Verify the completed study against `project.md` and `original_prompt.md` before closing the reviews
(project.md §17).

**Method.** Each row is checked against ground truth: Slurm, files on `/data` read from standby 11307344, git, and
independent scripts. Status is verified / claimed / unknown. A script counts the rows at the end.

## Pass 1 — Scope and instruction fidelity
| # | requirement | evidence | status |
|---|---|---|---|
| 1.1 | exactly 16 production runs (4 games × 2 methods × 2 seeds) | 16 run dirs under `ars/runs`; 8 `ars-pack-*` ledger rows, 2 runs each; 05:12 verification | verified |
| 1.2 | exactly 10,000,000 agent steps per run, warm-up included | `env_steps` 10,000,000 in all 16 10M models and TRAIN_DONE files | verified |
| 1.3 | unclipped rewards with Study 2 normalization in every run; no clipped baseline | config `norm_numerator 8`, `norm_gamma 0.99`, `norm_floor 1` (hash match); α × D = 8 in traces (deep 2, deep 3); reward_stats max 7 / 525 (raw) | verified |
| 1.4 | no PDC, IMPALA, BRC, DrQ, multi-task, extra heads, seeds or conditions | ledger and squeue: only ars-pack, the ars test job and standbys; package contains only C51/HL-Gauss | verified |
| 1.5 | train sticky 0.25; evaluate sticky 0.25 and 0 on the §10 schedule | config `sticky_train 0.25`, `eval_sticky_modes [0.25, 0.0]`, 19 eval points; 05:12: 0 missing points | verified |
| 1.6 | fresh package; no import/copy/adaptation/execution of `src/pdc_mta` | `git grep pdc_mta 13f2ba3 -- src/atari_rescale scripts/ars tests/ars` → disclaimer docstring only | verified |
| 1.7 | distinct namespace; old study not restarted; no broad deletion repeated | expids `ars-*`, root `pdc-study/ars`; no `dms-*` job since 22:06 2026-11-27; no deletion commands in this study | verified |
| 1.8 | full allocation used within rules; packing only where measured beneficial | 8/8 general GPUs during production; preempt not needed (D10, measured); packing 2/GPU measured (optimization_log) | verified |
| 1.9 | no change of the experiment for speed | fused path equivalence (test_fastpath); schedule counts exact in all 16 runs | verified |
| 1.10 | comparisons contextual; no controlled reward-processing claim | report §1.4, §4, §6 | verified |

## Pass 2 — Algorithm and implementation
| # | requirement | evidence | status |
|---|---|---|---|
| 2.1 | architecture, SAME padding, init, shared init across methods | validation.md pass 2 tests; manifest | verified |
| 2.2 | §6 settings (γ, n, replay, batch, update period, target period, Adam, ε schedule, FP32, support) | resolved config of every run equals the manifest (hash); full key listing in deep review 2 | verified |
| 2.3 | upstream schedule boundaries recorded: first update, first target copy, epsilon endpoints | first update at training step 19,676–19,900; first target copy 24,000 (model counters); ε endpoints by unit test only | verified (ε: test evidence) |
| 2.4 | replay exposure ≈ 8 sampled transitions per agent step | sampled = 32 × updates; updates = (10M − first)/4 + 1 in all 16 runs | verified |
| 2.5 | C51 projection correct; mass conserved | test_c51_projection; label mass error ≤ 4.8e-7 in production diagnostics | verified |
| 2.6 | HL-Gauss published transform, no clamp, stable | test vs mpmath; scalar clip count 0 in 19,960 records (correct key, F2); independent erf recomputation (deep 3) | verified |
| 2.7 | target network selects and evaluates; stop-gradient; terminal mask | test_target_uses_target_network_and_mask | verified |
| 2.8 | normalizer contract (segments, fallback, monotone after the first segment, events) | unit tests; production: 0 decreases in 16 runs; fallback and first-segment events in traces | verified |
| 2.9 | segmentation separate from TD terminal | code and tests; production episodes end only at game over or the cap | verified |
| 2.10 | no code drift after freeze | `git diff 13f2ba3 HEAD -- src/atari_rescale` empty | verified |

## Pass 3 — Measurement, evaluation and recovery
| # | requirement | evidence | status |
|---|---|---|---|
| 3.1 | 10 episodes per mode at intermediate points; 100 fresh per mode at 10M | 05:12: 16 × 19 × 2 files, counts exact, `kind final` at 10M | verified |
| 3.2 | frozen seeds; same list across methods and seeds per game/mode; final list disjoint | 1 distinct final list per game/mode; no overlap with the 5M lists; deep review 2 checked 4M | verified |
| 3.3 | final model = 10M; no selection | report and analysis use only the 10M model | verified |
| 3.4 | evaluation and probe do not mutate training state | test_eval_and_probe_do_not_touch_training_state; separate processes on saved models | verified |
| 3.5 | diagnostics per §11 (per-1k, per-10k, per-250k probe, reward stats, system) | 2,495 train_diag records per run with heavy keys; 41 probes; reward_stats; system logs | verified |
| 3.6 | missing values distinct from zeros | null for empty HL excess; F1 `wall_train_s` reads 0.0 although unpopulated (disclosed D15) | verified with disclosed exception |
| 3.7 | checkpoints: atomic, ≥ 2 verified generations, ≤ 250k steps | 40 checkpoints per run; gen-9.75M and gen-10M COMPLETE; sha256 recomputed for gen-10M (16/16) | verified |
| 3.8 | forced interruption and resume tested | job 11304346 (requeue, exact resume) | verified |
| 3.9 | traceability: commit, config hash, job | model meta: commit 13f2ba3, config hash, impl, job id; eval records carry the config hash | verified |

## Pass 4 — Performance, reporting and completion
| # | requirement | evidence | status |
|---|---|---|---|
| 4.1 | optimization log with hypotheses, repeated benchmarks, rejected approaches, production overheads | optimization_log.md (C1–C8, O1, packing, final summary) | verified |
| 4.2 | throughput reported separately (steps, frames, updates, checkpoint overhead) | compute.csv; report §3.4 | verified |
| 4.3 | report main results first: curves per game, both seeds, both modes; final table; distributions; AUC | report §3; figures 1–3; Table 1 | verified |
| 4.4 | report numbers match data | independent recomputation of 32 final/AUC rows from raw eval files: 32/32 match; report Table 1 vs CSV: 32 cells checked, 5 rounding differences (half-even vs half-up) corrected | verified |
| 4.5 | normalization, support and optimization diagnostics reported with separate definitions | report §3.3; support_and_scale.csv | verified |
| 4.6 | compute cost, preemptions, recovery outcomes | report §3.4 (28.5 GPU-h; 0 preemptions, 0 restarts) | verified |
| 4.7 | contextual comparison table (reward, support, architecture, budget, exposure, environment, evaluation, seeds) | report §6.1 | verified |
| 4.8 | paper values at ≈ 40M frames labelled approximate; no 200M endpoints as matched | report §6.2; `scripts/ars/paper_fig_c1.py` with stored panels | verified |
| 4.9 | figures and tables regenerable from preserved data | analyze.py (commit 26a5410 tree) on `ars/runs`; output reproduced at 05:18 | verified |
| 4.10 | incidents and defects documented | report §5; decisions D15, D16; reviews | verified |
| 4.11 | state, checklist and handover agree with artifacts | state.md, checklist.md and handover 2026-11-28-0525 updated in the closing commit | verified |
| 4.12 | review schedules closed with a recorded final status | CronDelete 1079a998 and f19afc79 at 05:24; state.md "Review schedule" | verified |

## Corrections made during this audit
- Report Table 1 and §4: 5 values used half-up rounding where the generated tables use Python's half-even rounding.
  I changed the report to match the generated tables: 1,457; 1,266; 6,602; 8,970; 2,258.
- The report status line said "complete" before this audit existed. It now reads "runs and evaluations complete;
  final audit pending" and is updated with this audit.

## Unresolved
None that blocks completion. Open scientific questions are listed in report §4 and §7.

## Row count (script)
41 rows; status first word counts: {'verified': 41}.
