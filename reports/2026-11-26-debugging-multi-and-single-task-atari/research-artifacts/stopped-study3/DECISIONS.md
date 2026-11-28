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

## 2026-11-26 17:00 — D6 One learner per process (no vmap packing)
Evidence: dms-core bench (L40S, Breakout, 1,000 timed joint steps, production diagnostics cadence): Nature c51 K=1
191.2 steps/s, K=2 44.0 aggregate, K=8 52.9; IMPALA c51 K=1 2.75, K=2 1.76 aggregate; IMPALA PDC K=1 2.07. vmap
packing lowers aggregate throughput for both networks. Group B learners run as several separate processes on one
GPU (`scripts/study3/run_group.sh`), 4 per GPU; this multi-process layout is unbenchmarked and is checked on the first
Group B job (throughput per learner vs the K=1 bench).

## 2026-11-26 17:00 — D7 Pool and GPU plan (owner instructions + A3)
| family | runs | jobs | pool | GPUs |
|---|---|---|---|---|
| B main | 16 | 4 (one per game, 4 processes) | general | 4 |
| A main seed 1 | 8 | 8 (1 learner) | general | 8 (4 at once; 4 more when B main frees its GPUs) |
| A main seed 2 | 8 | 8 | preempt (A3) | 8 |
| A PDC | 8 | 8 | preempt (first priority) | 8 |
| B PDC | 8 | 2 (4 processes) | preempt | 2 |
Peak: 8 general, 18 preempt (≤ 24). Submission order gives PDC first access to preempt: A PDC, then B PDC, then A
main seed 2. Reason: general holds the main comparison (owner: all 8 general GPUs for main runs); B main is short
(1.8 h training per learner at K=1 + ≤ 3 h evaluation) and frees its GPUs for A seed 1; A3 lets A seed 2 use spare
preempt GPUs so both A seeds progress now instead of after ~5 days.
Forecast from the bench (training only, K=1, L40S): A main 126 h; A PDC 168 h; plus evaluation and diagnostics.
Faster GPUs (A100) shorten this; preemptions lengthen it.

## 2026-11-26 17:00 — D8 Canary policy
Each family's first job is a production job (same recipe, seeds fixed in advance), used as the canary before the
rest of its family is released: B main Breakout (also the multi-process check and the interrupted-resume canary via
a deliberate USR1 → requeue), then A hl/c51/pdc Breakout seed 1. Release the family after the canary shows finite
losses, counted updates, curve lines, a 25k evaluation under both conditions and a diag3 line (B) or its first
training lines (A; its first evaluation at 25k comes ~2.5 h later and is checked then). project.md §10 permits this
reuse; recorded here before any score is seen.

## 2026-11-26 17:25 — D9 Pool plan after amendment A4 (supersedes D7's row for B main)
A4 makes Group B long (10M steps ≈ 14.5 h training + ≤ 6.4 h evaluation per learner) and Group A short (250k ≈ 25 h).
| family | runs | jobs | pool | GPUs | submission order |
|---|---|---|---|---|---|
| A main seed 1 | 8 | 8 | general | 8 | canaries first |
| A PDC | 8 | 8 | preempt | 8 | 1 (PDC first access) |
| B PDC | 8 | 2 × 4 processes | preempt | 2 | 2 |
| A main seed 2 | 8 | 8 | preempt (A3) | 8 | 3 |
| B main | 16 | 4 × 4 processes | preempt (A3) | 4 | 4 |
Peak: 8 general, 22 preempt (≤ 24). Reason: all 8 general GPUs run main runs (owner); A seed 1 then finishes in one
~26 h wave on non-preemptible GPUs, close to the initial report; PDC has first access to preempt; spare preempt runs
the other main runs (A3). If a preempt family does not start, move it to general when A seed 1 frees GPUs (~Fri 20:00).

## 2026-11-26 18:42 — D10 One learner per GPU for Group B too (supersedes D6's multi-process layout and D9's rows)
Evidence (dev canary on standby 11289419, L40S, 4 Nature learners as separate processes on one GPU, 18:23–18:37):
36–45 joint steps/s per learner including compile, evaluation and checkpoints, i.e. ~160 aggregate vs 191 for one
learner alone (bench). Sharing gives no gain and would make a 10M run take ~64 h instead of ~15 h.
The same canary verified: USR1-flag interrupt → all 4 saved and exited 143 at 18:25:50; resume → all reached 30k
and exited 0; both sticky conditions evaluated at each point; diag3 0.5–0.8 s; 2 checkpoints kept.
New layout (48 single-learner jobs; submission order = preempt priority):
| family | runs | pool | note |
|---|---|---|---|
| A main seed 1 | 8 | general | running now (Breakout canaries) / submitted next |
| A PDC | 8 | preempt | first priority |
| B PDC | 8 | preempt | second priority |
| A main seed 2 | 8 | preempt (A3) | |
| B main seed 1 | 8 | general | start when A seed 1 frees general (~Fri 20:00) |
| B main seed 2 | 8 | preempt (A3) | start when preempt slots free |
Demand: 16 general (8 at a time), 32 preempt (24 at a time). Diagnostic .npz files go to `$S3/diag3/` (compute storage)
via `DMS_DIAG_NPZ_ROOT` (diag3 change, test `test_write_outputs_npz_root` passed 18:41); diag.jsonl is harvested.
The two Group A Breakout seed-1 canaries and the A PDC Breakout canary use the earlier recipe (npz harvested; 10
points × ~250 KB fits the cap).

## D11 2026-11-26 20:23 — No RTX A6000 for IMPALA (Group A) runs
**Evidence.** `dms-a-c51-asterix-s1` (job 11289775) got an RTX A6000 on babel-n5-16 (`ae logs` nvidia-smi line,
`AllocTRES gres/gpu:a6000`). It ran at 1.43 steps/s, while the seven runs on other GPUs ran at 2.51–2.78 (curve
`sps`, 20:08). At 1.43 steps/s, 250k steps take ~48 h: past the general 2-day wall and ~1 day late.
**Decision.** (1) Removed A6000 from the `Features` of all 16 pending Group A / A PDC jobs (`ae slurm update`,
20:12–20:16; now `L40S|6000Ada|A100_80GB|L40|H100`). (2) After checkpoint `ckpt-000009154` (20:22), ran `ae slurm
requeuehold 11289775`, set the same `Features`, and released it. The run resumes from step 9,154 with the same job ID;
loss ≈ 1 min of training. The 8 Group B seed-1 jobs were held while it waits, so that it gets the next general GPU;
they are released when it starts. (3) Group B keeps A6000: its speed there is unmeasured, not shown slow.
**Scope.** Scheduling only. Recipes (`exp/dms-*.sh`) still list A6000; the Slurm job records differ from the recipe in
`Features` only. Results do not depend on the GPU model beyond floating-point nondeterminism.

## D12 2026-11-27 08:27 — Run order on `general`: B seed 1, then A seed 2, then B seed 2 (owner A5)
Reason: owner instruction A5. `preempt` started none of 32 jobs in 13.6 h (Thu 18:48 → Fri 08:24), so the seed-2 main
runs had no realistic start there. Action (via `ae slurm`, by job ID): hold → update `Partition=general QOS=normal
TimeLimit=2-00:00:00 Dependency=after:<8 ids>` → release, for A seed 2 (11289802–11289816, after all 8 B seed-1 jobs
11289820–11289836) and B seed 2 (11289840–11289850, after all 8 A seed-2 jobs). `ae slurm update` refuses `Nice`, so
start dependencies enforce the order. Effect: these jobs can no longer start on `preempt` (A3 option given up for them);
PDC (16 jobs) stays on `preempt`. Time limit 2 days fits A (~27 h) and B (~21 h). Recipes unchanged.

## D13 2026-11-27 21:15 — Evaluation episodes that reach the 27,000-step cap are valid

**Evidence.** `check_evals.py` flagged dms-b-c51-breakout-s1, 425k, sticky_off: episode 5 ended by `truncation` at length 27,000 (score 7.0); the other 9 ended by game over. The protocol caps episodes at 27,000 agent steps (project.md §7) and treats the limit as a truncation; study 2 used the same `eval_max_steps` 27,000.
**Decision.** An evaluation episode that ends by truncation at exactly 27,000 steps counts as one of the ten episodes, with its score as recorded. `check_evals.py` now accepts it, still fails any other non-game-over ending, and reports `cap_truncations=N` per point. The check before this change was stricter than the protocol; the change does not weaken any other test.
**Effect.** 438/438 points ok at 21:08; 1 point with 1 cap truncation. Reported in the report's Deviations table.
