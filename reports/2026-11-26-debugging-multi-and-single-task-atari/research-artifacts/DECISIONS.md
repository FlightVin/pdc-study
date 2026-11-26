# Decisions — study 3 (dated, with reasons)

Times are America/New_York, taken from `date`.

## 2026-11-26 ~13:00 — D1 Implementation base
Extend `src/pdc_mta` (study-2 trainer; tested; production commit 224a26c, last code change db4a9b9) behind new
flags (`--games`, `--net`, `--eval-schedule dms`, …). Study-2 defaults stay unchanged so its tests keep passing.
Reason: project.md §2 asks to reuse tested implementations; one code path for A, B and PDC avoids unintended training
differences (§5.3).

## 2026-11-26 ~13:00 — D2 Group B network definition
Re-implement the study-1 Nature-DQN network from `src/pdc_initial/nets.py` (study 1 ran it as `pdc/nets.py`; moved
at e046b0f): conv 32 8×8/4, 64 4×4/2, 64 3×3/1, Dense 512, ReLU, SAME padding, xavier-uniform kernels, zero biases,
plain linear (non-dueling) output layer per head. Reason: project.md §5.2 keeps its "original activations,
normalization choices and output-head structure"; the init is part of that definition. Group A keeps flax default
init. Both differences go into the architecture record and the config-difference table.

## 2026-11-26 ~13:00 — D3 Milestone parameter files
At each of the 35 evaluation points, save online parameters only (no target, optimiser or replay) under
`<ckpt>/milestones/`. Reason: storage (298 G of 500 G used); recovery checkpoints carry full state (2 retained).

## 2026-11-26 ~13:00 — D4 Diagnostics computed in-process at all 35 evaluation points
On 1,024 replay windows per learner drawn with a separate key (`fold_in(seed, 0xD1A6 + eval_index)`). Reason:
§14 needs the run's replay at that step; replay is not retained per milestone. Sample count fixed before any result.

## 2026-11-26 ~13:00 — D5 Development on two general standbys before production
Jobs 11286784, 11286785 (L40S, 13 h). They are released before the main runs need all 8 general GPUs.
