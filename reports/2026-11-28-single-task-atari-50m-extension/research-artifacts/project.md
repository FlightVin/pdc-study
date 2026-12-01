# Single-task Atari to 50M: C51, HL-Gauss and PDC, plain and LayerNorm, with dynamically rescaled raw rewards

## 0. Extension governance (read first; added 2026-11-28)

This file is the completed 10M study's project.md (`../../2026-11-26-debugging-multi-and-single-task-atari/`,
milestone commit e072643) with the owner's two extension instructions layered on top. Order of authority:
00. Owner instruction 2026-12-01 12:47 (original_prompt.md, last part): PHASE 2 CANCELLED. Study scope = the 80 phase-1 runs (original four games). Phase-2 artifacts are preserved and marked cancelled. After the phase-1 report and audit, implement and validate the storage-write retry fix (no new study runs; not applied to phase-1 runs) and commit it. This governs over everything below where they conflict.
0. Owner instructions after the scope amendment, in order: two phases; independent review; maximum useful utilization; upper-tail behavior amendment (`original_prompt.md`, last four parts). Later instructions govern where they conflict.
1. Scope amendment of 2026-11-28 (two seeds, LayerNorm architecture): `original_prompt.md`, second part.
2. 50M extension of 2026-11-28 (eight games, PDC, 50M): `original_prompt.md`, first part, where not changed by (1).
3. Sections 1–17 below, where not changed by (1) or (2).

### 0.1 Binding scope (supersedes §1 and the 16-run / 10M limits in §1, §13, §14, §17)
| item | value |
|---|---|
| games | original four: Breakout, Qbert, Seaquest, Asterix. (The added four, Pong, SpaceInvaders, MsPacman, Frostbite, were cancelled with phase 2 on 2026-12-01 12:47.) |
| methods | C51; HL-Gauss; PDC-HLG-C51-L8 (HL-Gauss base head 0 acts; 8 C51 level heads; summed loss, coefficient 1) |
| architectures | `plain` (validated network, unchanged); `layernorm` (4 LayerNorm modules, amendment §5) |
| seeds | 1 and 2 only. Seed 3 was cancelled by the amendment before any seed-3 job existed (decision D-X5) |
| horizon | 50,000,000 total training agent steps per run, warm-up included (not 50M additional) |
| runs | 80 (since 2026-12-01 12:47) = 48 mean-behavior controls (4 × 3 × 2 × 2; 16 are 10M→50M continuations) + 32 upper-tail runs (4 games × {c51, pdc} × 2 archs × seeds 1–2; all fresh). Formerly 160; the 80 phase-2 runs are cancelled and out of scope (manifest entries kept with status 'cancelled'). |
| behavior | `mean` (controls: ε-greedy on the mean value) or `upper_tail` (ε-greedy on S: C51 S = U_0.5(Z); PDC S = Q0 + U_0.5(Z4) − μ(Z4)); β 1, ρ 0.5, level 4 fixed; targets mean-greedy and evaluation mean-based in every run (upper-tail amendment §3–§10) |
| run ids | plain: `ars-<method>-<game>-s<seed>` (legacy scheme kept); layernorm: `ars-<method>-ln-<game>-s<seed>`; upper-tail: `ars-<method>[-ln]-ut-<game>-s<seed>` |
| data root | `/data/user_data/vineethb/pdc-study/arx/runs/`; the 10M runs under `.../ars/runs/` are a read-only milestone |
| execution order | phase 1 (80 runs) → final report and audit for the 80-run study → storage-write retry fix implemented, validated and committed (no new study runs; never applied to phase-1 runs). Phase 2 cancelled 2026-12-01 12:47 (supersedes D-X14). |
| report file | one `report.md` in the study directory, updated in place: preliminary (completed phase-1 runs only), then the audited interim (phase 1; its push starts phase 2), then final (owner instruction 2026-11-29 16:09); no interim-report.md; amend it with the LayerNorm results once the 24 phase-1 LayerNorm controls are complete (owner 2026-11-30 12:47); HNS and IQM from the final 50M evaluations per the owner instruction of 2026-11-30 (recorded 12:56): fixed cited human/random table (DQN Zoo atari_data.py @ 359945d), per-run and seed-mean HNS beside raw scores, IQM (25% trim) over individual game–seed runs per method × arch × behavior, sticky 0.25 primary and 0.0 separate, controls and upper-tail separate, no incomplete sets, four-game and (final) eight-game aggregates kept distinct, independent verification; comparison with published single-task results (incl. state of the art) and the earlier pdc-study multi-task runs (owner 2026-11-30, checklist 0.19): same human/random table, same-game IQMs only, protocol/budget/sticky/policy-sharing stated, unmatched = context, digitized vs reported labelled, sources and extraction artifacts kept; no new training; direct comparison with Farebrother et al. 2024 "Stop Regressing" (owner 2026-11-30, checklist 0.20): C51 and HL-Gauss at 200M frames on the 4 games, released numbers or explicitly labelled digitized estimates, metric/window/checkpoint rule verified, protocol-difference table, ordering and absolute level per architecture, no reward-processing attribution without a matched control, Dopamine baselines kept separate from the paper; preliminary interim version with all known results (completed runs incl. upper-tail) due 14:00 EST Tuesday 1 December, rewritten as a research synthesis under `report_writing_instructions.md` with repeated sub-agent critique; it does not start phase 2 (owner 2026-11-30 20:31, checklist 0.21); learning-curve grid subsection under §3.3 (rows games; columns plain/mean, LayerNorm/mean, plain/upper-tail, LayerNorm/upper-tail; C51, HL-Gauss, PDC overlaid with fixed colors, HL-Gauss n/a in upper-tail; shared y per row, shared x; thin seeds, thick mean only for complete seed sets; incomplete conditions labelled, no extrapolation; separate sticky 0.25 and 0 grids; regenerated as runs finish; owner 2026-12-01 11:30, checklist 0.22) |
| independent review | audit subagents (no job control) review algorithm, fidelity, recovery, diagnostics, analysis; findings and resolutions in `audits/`; every material claim cites code, configs, tests, logs, checkpoints or outputs (D-X16) |

### 0.2 What changed relative to §2–§17
- §2–§3: study identity `arx` (ARS extension); new report directory
  `reports/2026-11-28-single-task-atari-50m-extension/`; code stays in `src/atari_rescale/` (PDC and LayerNorm added
  there); `src/pdc_mta` remains forbidden.
- §6–§9: every scientific setting is unchanged for plain C51/HL-Gauss (verified: the 16 continuation configurations
  differ from the completed study's resolved configurations only in `total_env_steps`, `eval_points` and
  `final_eval_points`; tests/ars/test_continuation.py). PDC and LayerNorm are defined exactly in `original_prompt.md`
  (extension §4; amendment §5–§7).
- §10: evaluation points = the 19 original points through 10M, then every 1M from 11M to 45M, then every 250K from
  45.25M to 50M (74 points). 100 episodes per sticky mode at 10M (seed list `final`, the completed study's list) and
  at 50M (fresh list `final50m`); 10 otherwise. PDC: at 50M each level head also acts for 10 episodes per mode
  (diagnostic, list `aux50m`). Final model = 50M.
- §11: plus the PDC per-head and trunk-gradient diagnostics (extension §7) and the LayerNorm diagnostics (amendment
  §11).
- §13: continuations restore the complete 10M state through an explicit migration (src/atari_rescale/migration.py;
  CONTINUATION.json per run). Model-file retention D-X3 (evaluations, probes, checkpoints are kept in full).
- §15: hourly and two-hourly reviews re-established 2026-11-28 (state.md "Review schedule"), active until the
  extension's final report and audit.
- §16–§17: completion requires all 160 runs at 50M (upper-tail amendment), all scheduled evaluations and diagnostics, verified artifacts, a
  final four-pass audit, report and handover. Analysis: 3 methods × 2 architectures per game, both seeds and their
  mean, architecture interactions, matched training budgets, no pooling of raw scores across games, two-seed
  evidence stated as limited; contextual paper comparison after the main results; no new clipped-reward control.


### 0.3 Upper-tail behavior amendment (dated 2026-11-28; received before 13:08; recorded 16:47)
Text: original_prompt.md, last part. Summary of what it changes (the text governs):
- Scope: + 64 fresh upper-tail runs (c51, pdc × 2 archs × seeds 1–2 × 8 games) → 160; phase 1 = 80, phase 2 = 80.
- Intervention: only NON-RANDOM TRAINING actions change: ε-greedy on S (C51: S = U_0.5(Z); PDC: S = Q0 + U_0.5(Z4) −
  μ(Z4), Z4 on C51 atoms); β = 1, ρ = 0.5, k = 4 fixed. Targets (mean-greedy bootstrap), losses, schedules,
  evaluation (mean policy, same seed lists) unchanged. APIs: `Learner.behavior_scores` vs `Learner.q_values`.
- Pairing of an upper-tail run with its control (same game, method, architecture, seed): SHARED — initial network
  parameters (init key depends only on game and seed), training environment seed, the per-game probe, evaluation seed
  lists and evaluation ε draws. NOT SHARED — act, replay and diagnostic RNG streams (keyed by run id), and hardware:
  plain controls run 3 per GPU on general L40S; upper-tail runs 2 per GPU on preempt GPUs (any ≥ 48 GB type). Kernels
  are non-deterministic in production (D9), so hardware affects speed, not the experiment definition.
- Diagnostics (§11): behavior counters; upper-tail quantities on training batches (upper-tail runs) and probes (both
  arms); coverage proxy (pre-registered P3.3, revised pre-results D-X20) with a history-independent per-window measure
  for the plain arm (audit UT-F F1); first-reward events.
- Analysis: analysis_plan.md (written before any comparative result).
- Audits: UT-M (math), UT-I (implementation), UT-F (fidelity) with resolutions (audits/); external certification
  requested at the end and PENDING until real external reviews are received.

## 1. Binding scope

Implement, validate, optimize, and complete a fresh single-task Atari study.

Use the single-task classification-agent recipe from "Stop Regressing:
Training Value Functions via Classification for Scalable Deep RL", with
unclipped rewards dynamically rescaled using Study 2's normalization method.

The complete production matrix is:

| Game | Methods | Training seeds | Agent steps per run |
|---|---|---|---|
| Breakout | C51, HL-Gauss | 1, 2 | 10,000,000 |
| Qbert | C51, HL-Gauss | 1, 2 | 10,000,000 |
| Seaquest | C51, HL-Gauss | 1, 2 | 10,000,000 |
| Asterix | C51, HL-Gauss | 1, 2 | 10,000,000 |

There are exactly 16 production runs and 160 million training agent steps.

An agent step is one action decision and its resulting transition. Action
repeat is four emulator frames, so each run corresponds to approximately
40 million emulator frames. Record actual emulator frames separately.

All runs use dynamically rescaled raw rewards. Do not rerun clipped-reward
baselines.

Do not add PDC, IMPALA, BRC, DrQ, multi-task training, extra heads, additional
seeds, support sweeps, or other scientific conditions.

Short correctness tests and performance benchmarks are authorized. Keep them
separate from production results. They are not additional study conditions.

The 10M-step horizon includes replay warm-up. Evaluation interactions do not
count toward this horizon.

## 2. Authorization, cleanup, and study identity

The original_prompt.md accompanying this document authorizes this new study
to start after its validation gates pass. It supersedes the previous hold
only for the work specified here.

The user previously instructed cancellation of the stopped Study 3 and
deletion of its logs, state, results, and remote checkpoints.

At startup:

- Verify that jobs belonging to the stopped study are no longer running or
  pending.
- Complete any remaining cleanup only where ownership by the stopped study
  is unambiguous.
- Do not repeat broad deletion commands.
- Do not cancel unrelated jobs or delete earlier studies' reports or files.
- Create a new study identifier, run namespace, and remote output directory.
- Ensure old cleanup scripts cannot match the new study's files or jobs.
- Start all production runs from fresh initialization. Do not resume an old
  checkpoint, optimizer, replay buffer, or normalizer.

Rebuild state and checklists from this specification and current evidence.
Do not restore assumptions from deleted state.

## 3. Fresh implementation and artifact locations

Write a new implementation from scratch in a separate package, such as
src/atari_rescale/.

Do not import, copy, adapt, execute, or depend on src/pdc_mta. Do not reuse
its training loop, agents, replay implementation, environment wrappers,
normalizer implementation, configuration defaults, or checkpoints.

Read prior reports as research references. Reimplement the documented
normalization algorithm independently.

Standard dependencies, the existing compute harness, and upstream Dopamine
source as a behavioral reference are allowed. Preserve attribution where
required. Do not modify the compute harness's submission or allocation
semantics to conduct this study.

Keep the study code and dated research artifacts in pdc-study. Use the
current dated report directory containing this project.md. Do not move
research reports or project state into slurm-agentic-engineering.

Create and maintain:

- original_prompt.md
- project.md
- state.md
- checklist.md
- decisions.md
- source_audit.md
- validation.md
- optimization_log.md
- run_manifest.json
- reviews/
- handovers/
- report.md and figure/table source data

Use the existing research-artifacts layout where applicable.

Every run must identify its code commit, resolved configuration hash,
dependency versions, run ID, seed, game, method, and remote artifact paths.

## 4. Motivation and limits

Motivation: determine how C51 and HL-Gauss perform when reward magnitudes
are preserved and dynamically rescaled under a common single-task recipe.

Reward processing can change:
- The reward objective compared with clipping.
- Occupancy of the fixed categorical interval.
- The rate at which value units change during training.

These are motivations and interpretation limits, not permission to expand
the experiment.

We are not running a new matched clipped-reward control. Comparisons with
the paper and earlier reports are contextual. They cannot establish that
reward processing alone caused a performance difference.

This study also does not isolate network capacity or explain the entire
single-task versus multi-task performance reversal.

## 5. Sources and source audit

Primary references:

- Paper:
  https://arxiv.org/abs/2403.03950
- Paper implementation and methodology appendices:
  https://arxiv.org/html/2403.03950v1
- Historical Dopamine reference:
  https://github.com/google/dopamine/tree/485ea995655ebdf58a725dff5ec954b8847cae5f
- Prior single-task report:
  reports/2026-11-17-pdc-atari/report.md
- Study 2 report:
  reports/2026-11-19-1d-understanding-and-multi-task-atari/01 — multi-task-atari.md
- Supporting Study 2 research artifacts and recorded configurations.

The historical Dopamine commit is a reconstruction reference. Do not claim
that it is the authors' experiment commit without evidence.

Before production, write a source audit covering architecture, initialization,
optimizer, preprocessing, terminals, replay, exploration, targets, HL-Gauss
boundary handling, reward normalization, and evaluation.

For each entry, record:
- The selected behavior.
- Its source and version.
- Whether it is directly documented, inferred from code, or a study choice.
- Any uncertainty or difference from earlier experiments.

Explicit settings in this document control the study. Do not silently replace
them when a reference differs. Resolve material conflicts before affected
production runs begin.

Routine implementation choices and documented fallbacks below do not require
another permission request.

## 6. Fixed learning configuration

Use identical settings for both methods except their target construction and
value decoding.

| Setting | Value |
|---|---|
| Discount | 0.99 |
| TD horizon | 1 |
| Replay capacity | 1,000,000 transitions |
| Replay sampling | Uniform |
| Minimum replay history | 20,000 agent steps |
| Batch size | 32 |
| Learning frequency | One optimizer update every 4 agent steps |
| Target update | Hard copy every 8,000 agent steps |
| Optimizer | Adam |
| Learning rate | 0.00025 |
| Adam epsilon | 0.0003125 |
| Adam beta1 / beta2 | 0.9 / 0.999 |
| Weight decay | None |
| Gradient clipping | None |
| Training epsilon | 1.0 during warm-up, then linear decay to 0.01 |
| Epsilon decay duration | 250,000 agent steps after warm-up |
| Evaluation epsilon | 0.001 |
| Numerical precision | FP32 |
| Categorical interval | [-10, +10] |
| Outputs per action | 51 |

Use the paper's classification-specific optimizer values explicitly. Do not
inherit the different DQN regression defaults from upstream configuration.

Preserve and test the upstream schedule boundary conventions. Record the
first optimizer update, first target copy, and epsilon schedule endpoints.

Track actual transitions, scheduler counters, optimizer updates, target
copies, and sampled transitions separately.

After warm-up, the intended replay exposure is approximately eight sampled
transitions per agent step: batch size 32 divided by update period four.
Assert that measured counts follow the intended schedule.

Do not introduce Double DQN, prioritized replay, multi-step targets, dueling
heads, noisy layers, augmentation, AdamW, Polyak averaging, mixed precision,
TF32 reduced-mantissa arithmetic, or gradient accumulation.

## 7. Network and environment

Implement the historical Dopamine classification network with explicit
padding and initialization.

| Layer | Specification |
|---|---|
| Input | Four stacked 84 × 84 grayscale frames |
| Conv 1 | 32 channels, 8 × 8 kernel, stride 4, SAME padding, ReLU |
| Conv 2 | 64 channels, 4 × 4 kernel, stride 2, SAME padding, ReLU |
| Conv 3 | 64 channels, 3 × 3 kernel, stride 1, SAME padding, ReLU |
| Flatten | 11 × 11 × 64 = 7,744 features |
| Hidden | 512 units, ReLU |
| Output | number_of_actions × 51 logits |
| Probabilities | Softmax over the 51 outputs for each action |

Match the reference input scaling and initialization. The historical
classification network specifies variance_scaling with scale 1/sqrt(3),
mode fan_in, and uniform distribution. Resolve bias initialization explicitly.

Do not substitute a generic Nature implementation with VALID padding.
If porting frameworks, reproduce asymmetric SAME padding where required.

Use the same initialized parameter tensors for C51 and HL-Gauss within each
game/seed pair where shapes match. Keep subsequent training independent.

Environment requirements:

- Training sticky-action probability: 0.25.
- Action repeat: four emulator frames.
- Grayscale, last-two-frame max pooling, and 84 × 84 resizing according to
  the pinned Dopamine preprocessing.
- Frame stack: four.
- Minimal action set, with exact action meanings and counts recorded.
- Episode limit: 27,000 agent decisions.
- Preserve reference reset, stack-boundary, and replay-boundary behavior.
- Do not silently add random no-op starts, FIRE-reset wrappers, life-loss
  termination, or other preprocessing from a different DQN implementation.

The historical Atari wrapper defaults to terminal_on_life_loss=False.
Use that behavior unless directly applicable author configuration establishes
a different setting. Report such a material conflict before changing it.

Trace time-limit truncation through the runner, agent, and replay. Distinguish
true termination, truncation, episode boundaries, and bootstrap masks.
Do not equate all reset causes with terminal=True.

Record ALE/Gym versions, ROM identifiers or checksums, preprocessing versions,
action meanings, observation layout, layer shapes, and parameter counts.

## 8. Raw rewards and dynamic normalization

No training reward clipping is permitted.

Define raw reward r_t as the sum of emulator rewards over one action-repeat
interval. Keep raw game scores and these accumulated rewards available.

Independently implement Study 2's documented normalizer. First verify the
following intended contract against its reports and research artifacts:

1. Compute discounted raw return-to-go for every suffix of each completed
   normalization segment, using gamma=0.99.
2. Maintain the historical maximum absolute suffix return M.
3. Use denominator D=max(1, M).
4. Transform rewards using alpha=8/D and r_scaled=alpha*r_raw.
5. Store raw rewards in replay and apply the current scale when sampling.
6. Use one scale snapshot throughout each minibatch.
7. Do not compensate online or target network outputs when the scale changes.
8. Do not add clipping after rescaling.

For a segment r_0,...,r_(T-1), compute backward:

G_T = 0
G_i = r_i + 0.99 * G_(i+1)
M_new = max(M_old, max_i abs(G_i))

Verify these particularly important details from Study 2:
- Initialization and the pre-first-segment fallback.
- Whether segments end at life loss, game over, and time-limit truncation.
- Whether truncation uses a zero return tail.
- Whether all suffix returns enter the maximum.
- The exact order of scale updates relative to insertion and learning.
- Whether a scale decrease/increase is possible at the initialization
  transition even though the later historical maximum is monotone.

The expected pre-first-segment fallback is a denominator of
max(1, largest absolute raw accumulated reward observed so far).
Confirm this from the available artifacts.

Do not claim exact Study 2 fidelity without this verification. If the
available description conflicts with the contract or leaves a material
choice unresolved, report the specific conflict and proposed resolution.
Continue independent preparation while the affected launch is blocked.

Normalization segmentation and TD termination are separate concepts.
Detect life loss for normalization if required without changing the reference
TD bootstrap mask or environment reset behavior.

Operational rules:

- Update normalization from training experience, including warm-up.
- Maintain independent normalization state for every run.
- Update segment statistics only once per completed segment.
- Complete any scale update before the next learner update that uses it.
- Evaluation and diagnostic probes must never update normalization.
- Preserve pending segment rewards and normalization state in checkpoints.
- A checkpoint, preemption, or logging boundary must not end a segment.
- A training-budget cutoff must not invent a terminal or completed segment.
- Record every scale change with its cause and training counter.

The scale numerator 8 and categorical interval [-10,10] have distinct roles.
Keep both fixed. Normalization does not guarantee that all future returns,
scalar targets, or C51 target atoms remain inside the interval.

## 9. Target construction

For both methods, select the next action from the target network's expected
values and evaluate it using the target network. Stop gradients through
targets.

Let m be the reference bootstrap mask, equal to zero for a true terminal.

### C51

- Use 51 atoms z_j=-10+0.4*j, j=0,...,50.
- Compute the selected next-action probabilities p_j.
- Form preprojection locations u_j=r_scaled+0.99*m*z_j.
- Apply the standard categorical projection onto the fixed atom support.
- Train with batch-mean cross-entropy for the sampled action.

Handle exact atom locations correctly, including coincident lower/upper
projection indices. Preserve mass and nonnegativity.

### HL-Gauss

- Use 51 bins and 52 evenly spaced edges over [-10,10].
- Decode expected values using bin centers.
- Bin width is 20/51.
- Sigma is 0.75*(20/51), approximately 0.2941176471.
- Form y=r_scaled+0.99*m*max_a Q_target(next_state,a).
- Encode the scalar using Gaussian probability mass integrated over each
  bin and normalized over the finite interval.
- Train with batch-mean cross-entropy for the sampled action.

The published transform does not itself clamp y before encoding.

Audit any available author training caller. If no authoritative caller is
available, use the published mathematical transform without an added scalar
clamp, and explicitly label this as the reconstruction choice.

If authoritative source evidence contradicts that choice, report the conflict
before production. Do not silently inherit target clipping from our old code.

Use a numerically stable implementation of the finite-interval Gaussian
probabilities. Compare it with a high-precision reference for central,
boundary, and far-outside targets.

Do not "fix" numerical failures by silently adding target clipping, arbitrary
denominator epsilons, one-hot fallback labels, NaN replacement, or loss skips.
A mathematical limiting implementation requires documented equivalence tests.

## 10. Evaluation

Train only with sticky probability 0.25.

Evaluate every scheduled checkpoint in two separate modes:

- Primary: sticky probability 0.25.
- Secondary: sticky probability 0.

Use epsilon=0.001 and the same 27,000-agent-step episode cap.

Evaluate at:
- 0, 250K, and 500K training agent steps.
- Every 1M steps from 1M through 8M.
- Every 250K steps from 8.25M through 10M.

Use 10 complete episodes per mode at intermediate checkpoints.
At 10M, use 100 fresh episodes per mode, replacing the usual 10-episode
evaluation at that checkpoint.

The 10M checkpoint is the final model. Do not select the best checkpoint
using evaluation performance.

Freeze evaluation seeds before inspecting results. Use the same seed list
across methods and training seeds within each game/mode. Use a disjoint list
for final evaluation. Preserve per-episode results.

Evaluation must use independent environment and RNG state and must not
change training replay, RNG streams, optimizer, normalizer, or counters.

Report:
- Raw undiscounted game score as the primary metric.
- Sum of per-decision clipped rewards as a secondary diagnostic metric.
- Episode length, termination cause, and sticky mode.
- Training-game returns separately from held-out evaluation.

The clipped-score diagnostic does not authorize clipped-reward training.
The held-out evaluation schedule is our study choice, not a claim about the
paper's evaluation procedure.

## 11. Diagnostics

Define metric units, denominators, aggregation windows, and sampling rules
in a metric dictionary. Keep missing values distinct from zeros.

### Continuous counters and event records

Track every training interaction, optimizer update, target copy, episode,
normalization segment, scale change, checkpoint, restart, and failure.

Track raw reward statistics separately at emulator-frame level where
available and at accumulated agent-step level:
- Count, nonzero frequency, positive/negative frequency.
- Mean, standard deviation, min/max, and magnitude quantiles.
- Statistics conditional on nonzero reward.
- Fraction that hypothetical [-1,1] clipping would alter.

Use a deterministic diagnostic sampling stream for approximate quantiles.
Never use the training RNG for diagnostics.

### Every 1,000 optimizer updates

On the actual training minibatch, record:
- Loss.
- Raw and scaled reward distributions.
- Scalar expected Bellman-target distributions.
- Normalization scale and denominator.
- Predicted Q-value distribution and action gaps.
- Prediction and target entropy.
- Predicted and target mass in the first and last categories, separately.
- Global and per-layer gradient L2 norm and RMS.
- Parameter norms, optimizer-update norms, and update-to-parameter ratios.
- Nonfinite values and numerical failure counts.

C51-specific:
- Probability-weighted target mass below and above support before projection.
- Target means before and after projection.
- Signed and absolute projection-induced mean changes.
- Distribution of per-transition projection mean error.

HL-Gauss-specific:
- Fraction of scalar targets below and above the interval.
- Excess magnitude on each side.
- Encoded target mean minus the original scalar target, signed and absolute.
- Gaussian normalization failures or underflow events.
- Explicit scalar-target clipping count, expected to remain zero under the
  published-transform reconstruction.

Do not equate an HL-Gauss output distribution with an estimated return
distribution when interpreting entropy or spread.

### Every 10,000 optimizer updates

Add global and per-layer:
- Absolute gradient quantiles, maximum, zero fraction, and nonfinite fraction.
- Logit spread.
- Actual optimizer-update spread.

Capture gradients before any optimizer transformation. Measure parameter
updates after Adam. Avoid dividing by zero parameter norms; record the
denominator convention.

### Every 250K training agent steps

Evaluate a fixed diagnostic observation/transition probe for:
- Activation mean, standard deviation, zero fraction, and feature spread.
- Feature covariance spectrum or effective rank at the penultimate layer.
- Logit and action-value spread.
- Support and target diagnostics under each run's current normalizer.

Build and freeze the probe from recorded training data using a separate RNG.
Record provenance. Use a common per-game probe across runs where possible.
Do not collect new training experience solely to construct it.

The probe must not update the network, optimizer, replay, or normalization.

### System metrics

Report throughput separately for:
- Training agent steps/s.
- Emulator frames/s.
- Optimizer updates/s.
- Evaluation.
- Compilation/startup and checkpoint overhead.

Record GPU utilization and memory, CPU utilization, host memory, replay
memory, I/O, job placement, and wall-clock/GPU time.

Keep lightweight progress and liveness records at least once per minute.

Instrument scale-change events so plots can relate them to subsequent loss,
projection error, gradients, and policy performance. Do not infer causality
from temporal coincidence alone.

Diagnostic coverage is part of the protocol. Do not silently remove metrics
to improve throughput. Optimize their implementation and measure overhead.

## 12. Aggressive performance optimization

The user explicitly authorizes extensive optimization work.

Do not stop after one obvious improvement. Profile the complete pipeline,
maintain a prioritized bottleneck list, and test a broad set of relevant
optimizations. Record rejected candidates and reasons as well as successes.

Investigate, where appropriate:
- Compilation/JIT and fusion.
- Python dispatch and device synchronization.
- Replay layout, frame deduplication, indexing, and sampling.
- Host/device transfers and pinned memory.
- Memory allocation and buffer reuse.
- Environment stepping and observation preprocessing.
- CPU thread count, affinity, and process placement.
- Logging and diagnostic overhead.
- Checkpoint serialization and durable I/O.
- Packing multiple independent runs on a GPU.
- Scheduling independent evaluation and training workloads.
- Preemption recovery overhead.

Optimize independent runs together only if their parameters, optimizer state,
replay, RNG streams, counters, and normalizers remain independent.

Do not accelerate by changing:
- Batch size or replay sampling.
- Update-to-data ratio or target-copy cadence.
- Actor/learner ordering or policy staleness.
- Number of environments contributing to one run.
- Precision, optimizer, architecture, or reward processing.
- Evaluation coverage or training horizon.

No asynchronous actors or extra environment vectorization within a run if
they alter the reference interaction/learning sequence. Prefetching must
not sample from the wrong replay state or apply a stale normalization scale.

For each candidate, record:
- Hypothesis and affected bottleneck.
- Code/configuration version.
- Hardware and representative workload.
- Warm-up/compilation time.
- At least three comparable steady-state measurements.
- End-to-end throughput, memory, and diagnostic overhead.
- Correctness evidence and adoption/rejection decision.

Establish a validated reference path first. Compare optimized target values,
losses, gradients, and updates on fixed inputs with predefined numerical
tolerances. Document permissible floating-point differences.

Never present omitted work, delayed metrics, or altered learning semantics
as a speedup.

Benchmark both methods and account for game/environment differences.
Do not estimate this study's duration using the stopped study's speeds.

Continue optimization while validated production runs progress when this
can be done independently. Do not switch a production run to an unvalidated
implementation. Record any equivalent implementation change in its manifest.

There is no arbitrary quota of optimization attempts. Continue while evidence
shows meaningful opportunities. Document diminishing returns rather than
claiming completion after superficial tuning.

## 13. Compute and preemption

Use the full available general and preemptible allocation under the user's
budget, within scheduler rules and current quotas.

Discover actual limits and availability. Do not assume old GPU counts or
request capacity outside the user's allocation.

Authorization covers:
- Correctness and performance test jobs.
- The 16 production runs.
- Required evaluations and diagnostics.
- Recovery and reruns needed to replace demonstrably invalid runs.

It does not authorize additional scientific conditions.

Use capacity efficiently. GPU packing is allowed when measured beneficial
and correctness-preserving. Do not occupy GPUs solely to appear fully booked.

Balance progress across games, methods, and seeds. Do not finish only the
fastest or best-performing cells while leaving others behind.

Design for preemption:
- Write atomic, versioned checkpoints with completion markers/checksums.
- Keep at least two verified resumable generations.
- Checkpoint at least every 250K agent steps or 30 minutes, whichever comes
  first, and on a usable preemption signal.
- Preserve online/target parameters, optimizer, replay and indices, all RNGs,
  counters, environment/wrapper state where supported, pending normalization
  segments, scale history/state, and metric aggregation state.
- Resume from durable storage.
- Prevent duplicate writers and concurrent attempts for one logical run.
- Preserve attempt/job lineage and avoid double-counting resumed steps.

Save lightweight model checkpoints needed for every evaluation. Do not delete
a model before its required evaluation and diagnostics are complete.

Retain final model checkpoints and sufficient final resumable state for audit.
Storage-efficient checkpointing is allowed if recovery remains verified.

Test a forced interruption and resume before preemptible production.
If exact mid-episode restoration is unavailable, resolve and document a
correct alternative before launch. Do not silently reset the environment,
discard a partial segment, or describe an approximate restart as exact.

## 14. Validation and four-pass preflight

Complete four separate passes and record concrete evidence for each.

### Pass 1: Scope and instruction fidelity

Verify:
- Exactly 16 production cells.
- Only dynamically rescaled raw rewards.
- Exactly 10M agent steps per run.
- No baseline reruns or unauthorized additions.
- Fresh implementation with no src/pdc_mta dependency.
- Correct study namespace and cleanup isolation.
- General/preemptible allocation access within the user's budget.

### Pass 2: Algorithm and implementation

Verify:
- Architecture shapes, padding, initialization, action meanings.
- Reward accumulation and absence of hidden clipping.
- Normalizer on hand-computed sequences, initialization, segment boundaries,
  scale changes, and current-scale replay sampling.
- Separate normalization segmentation and TD terminal semantics.
- C51 mass conservation and projection at interior/exact/boundary/outside
  locations.
- HL-Gauss against a high-precision reference over representative and extreme
  targets.
- Bootstrap action selection, terminal masking, and target stop-gradients.
- Replay validity across wraparound, episode boundaries, and frame stacks.
- Schedule boundary counts and Adam settings.

### Pass 3: Measurement and recovery

Verify:
- Required metrics are emitted with correct units and denominators.
- Evaluations use both sticky modes and cannot mutate training state.
- Evaluation seed lists and final checkpoint rule are frozen.
- Fixed probes do not mutate training state.
- Forced interruption/resume preserves required state and counters.
- Results can be traced to code, configuration, checkpoint, and job attempt.

### Pass 4: Performance and launch readiness

Verify:
- Profiling and a substantive initial optimization sweep are complete.
- Reported speeds include the actual required work.
- Adopted optimizations pass equivalence checks.
- Resource requests, memory, storage, and GPU packing are measured.
- Review cycles are installed and tested.
- The run manifest has no unresolved material configuration ambiguity.

Do not run a full baseline as validation. Use unit tests, synthetic inputs,
fixed recorded batches, and short labeled smoke tests.

Freeze the production configuration after preflight. Ordinary fixes and
equivalent optimizations may proceed autonomously with recorded validation.
Material experimental changes require user direction.

## 15. Review cycles and regression handling

Start review cycles during preparation, before production launch.
Use the existing harness's durable scheduling mechanism.

Do not rely on remembering to review or on an unmonitored sleep loop.
Record review task IDs, scheduling mechanism, last successful execution,
and next due time. Reuse or replace existing tasks without creating duplicate
review loops.

### Every hour: operational and instruction-fidelity review

Check actual scheduler state and artifacts, not just state.md.

Report:
- Progress of all 16 cells and outstanding preparation.
- Active, pending, failed, preempted, and resumed jobs.
- Allocation usage, throughput, ETA, and current bottleneck.
- Checkpoint freshness and recovery health.
- Evaluation and diagnostic coverage.
- Configuration/code drift and numerical failures.
- Optimization work and next action.
- Every deviation from the user's instructions, including none if verified.

### Every two hours: deeper scientific and engineering review

Step back from immediate debugging and reread this project and original prompt.

Then:
- Compare actual resolved configurations with the frozen manifest.
- Trace at least one sampled run through environment reward, normalization,
  replay, target construction, loss, optimizer update, and evaluation.
- Rotate coverage across methods, games, seeds, and resumed jobs.
- Review scale histories, support errors, gradient/activation behavior, and
  whether the current interpretation is supported.
- Audit update counts and replay exposure.
- Reassess bottlenecks and whether optimization work remains substantive.
- Look for missing metrics, silent fallbacks, stale state, or misleading
  completion claims.
- Check whether report comparisons remain scientifically defensible.
- Record findings, evidence, fixes, and unresolved issues.

The two-hour review must contain this deeper audit. A heartbeat or job table
alone is insufficient.

### Non-negotiable regression policy

Silent degradation is prohibited.

Do not silently reduce runs, steps, diagnostics, evaluations, source checks,
checkpoint coverage, or review frequency. Do not rewrite requirements to
match an accidental implementation.

When a discrepancy is found:
1. Record it immediately.
2. Identify affected runs and the first affected checkpoint/step.
3. Pause affected work if scientific validity or state integrity is uncertain.
4. Preserve evidence and mark invalid results clearly.
5. Fix and validate before resuming.
6. Restart invalid runs when necessary, without selectively retaining favorable
   results.
7. Explain the incident and its resolution in the next review and report.

Unaffected work should continue when safe.

Fix routine implementation problems autonomously. Escalate decisions that
would change the experiment. Do not repeatedly ask permission for work already
authorized here.

Review failures or missed cycles are themselves incidents. Restore scheduling
and disclose the gap.

Continue reviews until the runs, evaluations, report, and final audit are
complete, or until the user stops them. Close review tasks explicitly at
completion.

## 16. Analysis and reporting

Write the main results first:
- Per-game learning curves for both methods, showing both seeds.
- Mean curves without hiding seed-level behavior.
- Separate sticky-on and sticky-off panels.
- Final raw-score tables and per-episode evaluation distributions.
- Learning-curve area over a fixed common 0–10M interval.
- Normalization, support-error, and optimization diagnostics.
- Compute cost, throughput, preemptions, and recovery outcomes.

Use agent steps as the primary x-axis. Label frame-based and wall-clock
plots explicitly.

Do not average raw scores across games. If using normalized cross-game
summaries, cite fixed reference scores and show the per-game results too.

Training seed is the independent training replicate. Evaluation episodes
are nested within a trained model. Do not treat them as additional training
seeds or make strong significance claims from two seeds.

Do not compare the numerical cross-entropy losses of C51 and HL-Gauss as if
they were directly comparable measures of learning quality.

After the main results, add contextual comparisons with:
1. Stop Regressing.
2. reports/2026-11-17-pdc-atari/report.md.

Include a comparison table of reward processing, support/bins, architecture,
training budget and units, replay exposure, environment settings, evaluation
protocol, and seed count.

Compare at approximately 40M frames where suitable paper data exist.
Label extracted plot values as approximate. Do not present paper endpoints
at 200M frames as budget-matched comparisons.

Use existing reports and available artifacts only. Do not recreate deleted
baseline runs. If required historical data are unavailable, state that.

Explain findings in terms of evidence:
- Whether C51 and HL-Gauss differ under the new reward processing.
- Whether support errors or scale changes accompany that difference.
- What remains uncertain without new matched controls.

End with bounded follow-up suggestions, not extra launched experiments.

## 17. Completion criteria

The study is complete only when:

- All 16 valid runs reach 10M agent steps.
- Both sticky-mode evaluations are complete at every required checkpoint.
- Final 100-episode evaluations are complete in both modes.
- Required diagnostics and optimization evidence are present.
- Source assumptions, implementation choices, and incidents are documented.
- Final checkpoints and manifests are verified.
- The report contains the main results and contextual comparisons.
- Figures and tables can be regenerated from preserved data.
- State, checklist, and handover agree with actual artifacts.
- A final four-pass audit is complete.
- Review schedules are closed with a recorded final status.

Partial completion must be labeled partial. Do not claim success while
required work is missing.