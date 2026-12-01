# Original owner prompt — ARS 50M extension

Received 2026-11-28 (after 08:54 EST) in the Claude Code session that completed study `ars`. Recorded verbatim below.
It extends the completed study `ars` (10M milestone: commit e072643,
`reports/2026-11-26-debugging-multi-and-single-task-atari/`). The owner's earlier prompt for `ars` is in
`../../2026-11-26-debugging-multi-and-single-task-atari/research-artifacts/original_prompt.md`; where the two conflict,
this prompt governs.

---

Extend the completed study to eight games, three seeds per method/game,
three methods, and 50M total training agent steps per run.

The methods are C51, HL-Gauss, and PDC with an HL-Gauss base and eight
C51 level heads.

Proceed autonomously after validating continuation, implementing and testing
PDC, and updating the project. This document supersedes the previous
extension proposal.

## 1. Updated scope

Games:

- Breakout
- Qbert
- Seaquest
- Asterix
- Pong
- SpaceInvaders
- MsPacman
- Frostbite

Methods:

- C51.
- HL-Gauss.
- PDC-HLG-C51-L8: one HL-Gauss base plus eight C51 auxiliary levels,
  with the base head controlling the agent.

Training seeds: 1, 2, 3 for every method/game.

Horizon: 50,000,000 total training agent steps per run, including warm-up.
This is approximately 200M emulator frames per run.

Total: 8 games × 3 methods × 3 seeds = 72 production runs.

Work breakdown:

| Work | Runs | Training required per run |
|---|---:|---:|
| Continue existing C51/HL-Gauss runs, original four games, seeds 1–2 | 16 | 10M → 50M |
| Add C51/HL-Gauss seed 3, original four games | 8 | 0 → 50M |
| Add C51/HL-Gauss seeds 1–3, four new games | 24 | 0 → 50M |
| Add PDC seeds 1–3, all eight games | 24 | 0 → 50M |

There are 56 fresh runs and 16 continuations.

Do not train seed 4. Do not interpret the new horizon as 50M additional
steps for existing runs. Do not select seeds based on performance.

## 2. Preserve the completed study

Preserve commit e072643, the completed 10M report, evaluations, checkpoints,
diagnostics, and handover as an immutable milestone.

Create a new dated extension report directory under pdc-study, with links
to the original study and its artifacts. Keep research artifacts outside
the compute harness repository.

Do not delete or overwrite the completed results. Protect their checkpoint
files and shared replay chunks from retention or cleanup performed by
continuation jobs.

Do not rerun completed evaluations unless a specific correctness issue
requires it.

Update project.md, original_prompt.md, state, checklist, run manifest,
decision log, and handover for this specification. Replace obsolete
completion limits and the memory instruction that prevents review schedules
from restarting.

Retain traceability from every continuation to its original run and exact
10M checkpoint.

## 3. Preserve the existing experiment

Reuse the validated src/atari_rescale implementation. Extend it with a fresh
PDC implementation.

Do not import, copy, adapt, execute, or depend on src/pdc_mta. Prior reports
and mathematical specifications are references; they do not authorize
reusing the old implementation.

For C51 and HL-Gauss, preserve all scientific settings from the completed
study:

- Unclipped rewards with the existing dynamic normalization.
- Network, initialization, optimizer, precision, batch size, and replay.
- Exploration schedule, learning frequency, and target-copy cadence.
- Support, category count, HL-Gauss smoothing, and boundary handling.
- Environment preprocessing and terminal semantics.
- Sticky-action training and both evaluation modes.

PDC uses these same settings, with only the additional heads and losses
specified below.

In particular, retain:

- Gamma: 0.99.
- One-step TD updates.
- Batch size: 32.
- Uniform replay, capacity 1,000,000.
- Replay warm-up: 20,000 agent steps.
- One optimizer update every four agent steps.
- Hard target copy every 8,000 agent steps.
- Adam learning rate 0.00025 and epsilon 0.0003125.
- Existing Adam betas, FP32 behavior, and absence of gradient clipping.
- Categorical interval [-10,+10].
- 51 categories per head.
- Existing normalization numerator 8 and its complete update semantics.

Do not import the earlier multi-task study's three-step base targets,
101 categories, Double DQN action selection, dueling heads, IMPALA encoder,
augmentation, or optimizer settings.

Do not add clipped-reward baselines, QR levels, random-head acting, further
architecture changes, support sweeps, or other scientific conditions.

For new games, verify ROM/version, minimal action meanings and counts,
preprocessing, reward collection, and normalization before launch.
Do not silently substitute a different environment version.

## 4. Exact PDC definition

### 4.1 Meaning of the eight levels

PDC here means a pseudo-distributional critic with:

- One ordinary HL-Gauss base head, indexed 0.
- Eight categorical C51 level heads, indexed 1 through 8.
- One shared feature network.

There are nine heads in total.

The base estimates expected return and controls the agent.

Level 1 learns the distribution of one reward followed by the base's
expected value. Level k learns one reward followed by level k−1 at the next
state. In the idealized fixed-policy, exact-backup interpretation, level k
represents k stochastic reward steps followed by the base value.

This is a ladder of different targets. It is not:
- Eight copies of the same scalar-target classifier.
- Eight independent agents.
- Eight ordinary C51 heads that each bootstrap from themselves.
- Eight HL-Gauss auxiliary heads.
- An eight-step replay target.
- An ensemble used for action averaging or uncertainty-driven exploration.

Categorical projection and approximation error can distort the idealized
interpretation. Do not assume that increasing level necessarily improves
accuracy or that its spread measures epistemic uncertainty.

### 4.2 Architecture

Use the completed study's shared Nature/Dopamine trunk through its
512-dimensional ReLU feature vector.

Attach nine separate linear output heads to that shared feature vector:

- Base: action_count × 51 HL-Gauss logits.
- Each of levels 1–8: action_count × 51 C51 logits.

An equivalent fused implementation is allowed if it preserves independent
head parameters and outputs. Document the tensor layout explicitly, such as
[batch, action, head, category].

Apply softmax independently over categories for each action and head.
Never normalize across heads or actions.

Use the existing initialization rule for every added linear head.
Initialize the auxiliary heads independently.

Where reproducibly possible, initialize the PDC trunk and base identically
to a fresh standalone HL-Gauss run of the same game/seed. Adding auxiliary
heads must not consume or alter the base's initialization or training RNG
streams. Verify parameter equality directly.

All PDC runs start from fresh initialization. Do not initialize them from
trained 10M HL-Gauss checkpoints.

Record total and shared-trunk parameter counts. PDC intentionally has more
head parameters than the standalone methods.

### 4.3 Supports and value decoding

Base HL-Gauss:
- 51 bins with 52 edges spanning [-10,+10].
- Bin width: 20/51.
- Bin centers c_i=(edge_i+edge_(i+1))/2.
- Sigma: 0.75*(20/51).
- Base value Q_0(s,a)=sum_i p_0(i|s,a)*c_i.

Each C51 level:
- 51 atoms z_j=-10+0.4*j, j=0,...,50.
- Level mean Q_k(s,a)=sum_j p_k(j|s,a)*z_j.

The base bin centers and level atom locations differ. Do not accidentally
decode every head using the same value vector.

Use the existing numerically stable HL-Gauss encoder without adding a scalar
target clamp. Use the existing validated categorical projection for levels.

### 4.4 Actions and bootstrap policy

Training behavior uses epsilon-greedy actions from the ONLINE BASE mean:

a = argmax_a Q_0_online(s,a), except for the existing epsilon exploration.

Primary evaluation also acts using the base mean.

For every sampled transition, choose one common bootstrap action using
the TARGET BASE:

a_star = argmax_a Q_0_target(s_next,a).

Use this same a_star in the base target and all eight level targets.

This retains the completed single-task study's target-network selection and
evaluation convention. Do not copy the multi-task study's online-network
bootstrap action selection.

No level selects its own bootstrap action. No level controls training.
Do not average heads, choose a random head, or act on an upper-tail statistic.

### 4.5 Targets

For a sampled transition (s,a,r_raw,s_next), let:

- r = alpha*r_raw, using the run's current normalization scale.
- m be the existing bootstrap mask.
- gamma=0.99.
- Barred/target quantities come from one frozen target-network snapshot.
- H(y) be the existing HL-Gauss scalar encoder.
- Pi_C be the existing categorical projection onto the 51 C51 atoms.

Compute the shared scalar target:

y = r + gamma*m*Q_0_target(s_next,a_star).

Base target:

t_0 = H(y).

Level 1 target:

t_1 = Pi_C(delta_y).

Thus level 1 uses the sharp two-hot projection of the scalar y. It does not
use H(y), the base histogram, or the base histogram's smoothing as its target.

For each level k=2,...,8:

t_k = Pi_C(
        sum_j p_(k-1)_target(j|s_next,a_star)
              * delta_[r + gamma*m*z_j]
      ).

Every higher level bootstraps from the PREVIOUS target level, never itself.

On a true terminal, m=0:
- The base target is H(r).
- Every level target is Pi_C(delta_r).

Preserve the completed study's distinction between true termination and
time-limit truncation.

Construct all nine targets from the same sampled transition, same scale
snapshot, same bootstrap action, and same pre-update target network.

Stop gradients through all target construction, target probabilities,
target values, and action selection.

These are one-step updates throughout. Do not introduce gamma^k into an
individual recursive update or require k-step replay samples.

### 4.6 Loss and gradient flow

For the sampled action a:

L_base = mean_batch CE(t_0, p_0_online(s,a))
L_k    = mean_batch CE(t_k, p_k_online(s,a))

The training objective is:

L_total = L_base + sum_(k=1..8) L_k.

Every head has coefficient 1. This is the summed-loss convention in the
prior PDC specification.

Do not divide by eight or nine, average the auxiliary losses, introduce
adaptive weights, or compensate by changing the learning rate.

Use one optimizer and one joint optimizer step per scheduled learner update.
All nine online head losses backpropagate through the shared trunk.
Do not detach shared features.

The level losses do not directly update the base output-head parameters.
They can affect base behavior through changes to the shared trunk.

Do not take eight extra optimizer steps or sample eight extra minibatches.
The environment-step budget, replay exposure, and optimizer-update cadence
remain those of the standalone methods.

Hard-copy the entire online network, including all nine heads and the trunk,
to the target network on the existing target-update schedule.

Use one normalizer and one replay buffer per PDC run, not one per head.

## 5. PDC implementation gates

Before PDC production, test and document:

- Exactly nine heads, correct output dimensions, and per-head softmax.
- Correct separate decoding for HL-Gauss centers and C51 atoms.
- Base-only acting and common target-base bootstrap action.
- Level 1 equals categorical projection of the scalar target.
- Level k uses target level k−1 at the next state.
- Terminal targets reduce to the specified reward-only targets.
- Mass conservation, nonnegativity, and boundary behavior.
- No gradients enter targets.
- Auxiliary losses reach the shared trunk and their own heads, but not
  the base output layer.
- Total loss equals the sum of nine batch-mean losses.
- One optimizer step and one replay minibatch per scheduled update.
- Hard target copying includes every head.
- A zero-auxiliary-weight TEST configuration reproduces standalone HL-Gauss
  base/trunk updates from identical parameters and batches, within documented
  numerical tolerances. Do not run this as an extra production condition.
- A small synthetic fixed-policy chain verifies the intended level recursion
  against directly computed projected targets.
- Optimized and reference PDC paths agree on targets, losses, gradients,
  and updates.
- Checkpoint/resume preserves all nine heads and optimizer state.

Ensure evaluation, fast paths, checkpoint schemas, and diagnostic code
explicitly support the PDC method. Do not let an existing generic "else"
branch silently treat the entire PDC model as standalone HL-Gauss.

The existing C51/HL-Gauss work may proceed once its own continuation and
regression checks pass; it need not wait for unrelated PDC implementation.

## 6. Validate continuation

Restore complete training state for the existing 16 runs:

- Online and target networks.
- Optimizer.
- Replay and replay indices.
- RNG streams.
- Training and scheduling counters.
- Normalizer and unfinished normalization segment.
- Environment and wrapper state required for faithful continuation.

Do not reset exploration, restart warm-up, clear replay, reset normalization,
or stretch schedules when increasing the horizon.

Verify that the 10M stopping boundary did not artificially terminate an
episode or flush an unfinished normalization segment.

Implement an explicit configuration migration for the authorized horizon,
evaluation schedule, and extension metadata. Record old and new hashes.
Do not disable checkpoint compatibility checks globally.

If faithful continuation is impossible, report the exact missing state
and proposed remedy. Do not silently warm-start from weights or present
a restarted run as continuous. Continue independent preparation and eligible
fresh runs while resolving the issue.

Fix the informational wall-time counter and retain the corrected HL-Gauss
analysis key. Verify that these fixes do not alter learning behavior.

## 7. Evaluation and diagnostics

Retain every existing diagnostic and its cadence for all applicable heads.

For fresh runs, follow the original evaluation schedule through 10M,
including 100-episode evaluations per sticky mode at 10M.

For all runs after 10M:

- Evaluate every 1M steps from 11M through 45M.
- Evaluate every 250K steps from 45.25M through 50M.
- Use 10 episodes per sticky mode at intermediate checkpoints.
- At 50M, use 100 fresh episodes per sticky mode instead.

Primary sticky probability: 0.25.
Secondary sticky probability: 0.
Evaluation epsilon: 0.001.

Freeze seed lists before viewing results. Use a separate final-evaluation
list, shared across comparable conditions. Evaluation must not mutate
training state.

Use the 50M checkpoint as the final model. Do not select each run's best
checkpoint retrospectively.

PDC's main score is always its base-acting score, using the same evaluation
budget as standalone C51 and HL-Gauss.

### Additional PDC diagnostics

At the existing lightweight diagnostic cadence, record separately for
the base and every level:

- Loss, expected value, target mean, entropy, and predicted spread.
- First/last-category probability mass.
- Gradient and parameter norms for each output head.
- For every C51 level: preprojection mass outside support and signed/absolute
  projection-induced mean changes.
- For the base: existing HL-Gauss target and encoding diagnostics.
- Level mean minus base mean on identical state-action inputs.
- Greedy-action agreement with the base on the fixed probe states.

Record base loss, summed auxiliary loss, and total loss separately.
Do not compare PDC's summed loss numerically with a standalone single-head
loss as if their scales were equivalent.

Every 10,000 optimizer updates, on the same diagnostic batch, compute:
- Shared-trunk gradient from base loss alone.
- Shared-trunk gradient from each auxiliary loss.
- Shared-trunk gradient from the summed auxiliary loss.
- Auxiliary/base gradient norm ratios.
- Cosine similarity between base and auxiliary gradients.

Record zero-norm cases as undefined rather than manufacturing a cosine.
These measurements must not perform an extra optimizer update or modify
training RNG streams.

At 50M, additionally evaluate each auxiliary head as an acting policy for
10 episodes per sticky mode. Keep these results explicitly labeled as
diagnostic readouts of a base-policy-trained critic. They do not replace
the base score or authorize level-acting training.

Do not interpret head disagreement or spread as calibrated uncertainty
without evidence.

## 8. Compute and optimization

Use the full available general and preemptible allocation under my user
budget, within scheduler rules. PDC is eligible for both resource pools.

Continue extensive, measured optimization of code and resource use without
regression in behavior. Retain the optimization log and correctness checks.

For PDC, investigate fused/vectorized head computation and projection,
shared feature computation, and efficient diagnostic collection. Do not
change loss reduction, gradient flow, update order, precision, or targets
to gain speed.

Measure end-to-end throughput separately for all three methods. Do not
assume PDC has the same cost as a single-head critic or nine times its cost.

Test interruption/resume before preemptible production. Maintain atomic,
durable checkpoints, verified retained generations, and protection against
duplicate writers.

Balance progress across games, methods, and seeds. Estimate remaining time
from measured throughput on the expanded workload. Do not quietly deprioritize
PDC because it is slower.

Performance benchmarks and validation runs must be labeled separately from
production results.

## 9. Restart review cycles now

Re-establish and verify:

- Hourly operational and instruction-fidelity reviews.
- Two-hourly deeper scientific and engineering reviews.

Record scheduling IDs, last execution, next due time, and failures.
These reviews remain active through the extension's final report and audit.

Repeat the four-pass preflight:

1. Scope and instruction fidelity.
2. Implementation, PDC targets/gradients, and continuation correctness.
3. Diagnostics, evaluation, and recovery.
4. Performance and launch readiness.

The two-hour review must inspect actual code, configurations, counters, and
artifacts. Rotate coverage across all three methods, all games, fresh runs,
and continuations.

For PDC, repeatedly verify the base-only policy, previous-level target
recursion, summed loss, and all-head target synchronization.

Silent degradation remains prohibited. Disclose configuration drift, missing
metrics, failed resumes, skipped evaluations, and review gaps.

Pause affected work when validity is uncertain; continue unaffected work.
Do not rewrite requirements to excuse accidental behavior.

## 10. Report and completion

Report all three seeds individually and their aggregate for each game/method.
Preserve the original 10M milestone and compare learning through 50M,
including learning-curve area and late-training stability.

Show these comparisons explicitly:
- C51 versus HL-Gauss.
- PDC base versus standalone HL-Gauss.
- PDC base versus C51.

Include PDC level diagnostics and final auxiliary-head policy scores in
separate sections. Show all eight levels, rather than selecting the best.

PDC versus HL-Gauss tests the complete auxiliary-level construction.
It does not separately identify the effects of additional parameters,
additional supervision, or the magnitude/direction of shared-trunk gradients.
The summed loss and increased parameter count must be disclosed.

Distinguish the original four games from the four newly added games.
Do not present the expanded selection as an original preregistered set.
Use seeds 1–3 irrespective of intermediate performance.

Compare against the paper at matched frame budgets where data are available.
Retain the limitation that there is no newly matched clipped-reward control.
Support-error correlations alone do not establish or exclude a mechanism.

Motivation for interpretation, not authorization for additional experiments:
- Does the eight-level auxiliary ladder improve the HL-Gauss base under
  this single-task recipe?
- Do gains or failures accompany changes in shared-trunk gradients,
  level projection errors, or divergence between level and base predictions?
- Does the relative ordering persist across games and training duration?

Complete only after all 72 valid runs reach 50M, required evaluations and
diagnostics are finished, artifacts are verified, and the final four-pass
audit and report are complete.

Preserve reproducible data, final checkpoints, configurations, source
references, optimization evidence, incident records, and the final handover.
Close review schedules only after completion or an explicit stop instruction.

This authorizes the extension and its jobs. Start now.

---

# Scope amendment (received 2026-11-28 before 09:32 EST; first acted on at 09:32 EST)

Recorded verbatim below. It supersedes the three-seed specification above where they conflict (seeds 1–2 only;
96 runs = 8 games × 3 methods × 2 architectures × 2 seeds).

# Scope amendment: two seeds and a LayerNorm architecture comparison

Apply this amendment immediately to the study currently executing.

It supersedes the previous three-seed specification. Preserve all other
requirements unless explicitly changed below.

This authorizes the additional normalized runs and cancellation of this
study's seed-3 work. Proceed autonomously after the applicable validation
checks.

## 1. Final production matrix

Games:
- Breakout
- Qbert
- Seaquest
- Asterix
- Pong
- SpaceInvaders
- MsPacman
- Frostbite

Methods:
- C51.
- HL-Gauss.
- PDC-HLG-C51-L8: one HL-Gauss base plus eight C51 auxiliary levels,
  with base-only acting.

Architecture conditions:
- `plain`: the existing validated network.
- `layernorm`: the precisely specified network below.

Training seeds:
- 1 and 2 only, for every game/method/architecture combination.

Training horizon:
- 50,000,000 total training agent steps per run, including warm-up.
- Approximately 200M emulator frames per run.
- Evaluation steps do not count toward training.

Final matrix:
8 games × 3 methods × 2 architectures × 2 seeds = 96 production runs.

| Architecture | C51 | HL-Gauss | PDC | Total |
|---|---:|---:|---:|---:|
| plain | 16 | 16 | 16 | 48 |
| layernorm | 16 | 16 | 16 | 48 |
| Total | 32 | 32 | 32 | 96 |

There are no seed-3 or seed-4 production runs in the amended study.

## 2. Cancel seed-3 work immediately and safely

First reconcile the run manifest against actual scheduler state.

Identify this study's seed-3 training, evaluation, diagnostic, pending,
held, and automatically requeued work using its manifest and job ownership.
Do not use an account-wide cancellation or a broad name match.

Then:

1. Remove seed 3 from configuration generators, launch queues, automatic
   resubmission rules, recovery queues, and completion requirements.
2. Cancel pending seed-3 jobs and prevent them from being resubmitted.
3. Stop running seed-3 training and associated evaluation jobs promptly.
   Use the existing graceful shutdown mechanism where available; do not
   continue training to another scientific milestone.
4. If a job or process contains both wanted and seed-3 runs, stop only the
   seed-3 workload if supported. Otherwise checkpoint the wanted workloads
   before restarting the job without seed 3.
5. Verify that no seed-3 workload remains active, pending, or eligible for
   automatic restart.
6. Record cancelled job IDs, affected run IDs, last available training
   counters, and the reason: user-directed scope reduction.

Preserve existing seed-3 artifacts. Do not delete them or overwrite their
status as if they had never run.

Mark them `cancelled_by_scope_amendment` and exclude them from the amended
study's primary analyses and completion matrix, irrespective of performance.
Account for their consumed compute separately.

Do not cancel unrelated projects or valid seed-1/seed-2 work. Do not replace
a difficult or failed seed with seed 3.

## 3. Preserve and continue valid existing work

All valid plain-architecture seed-1/seed-2 runs remain in scope.

Continue them from their current verified checkpoints. Do not restart them
merely to reorganize directories or introduce the architecture condition.

Relative to the original completed 10M milestone, the final study contains:

- 16 existing plain C51/HL-Gauss runs on the original four games,
  continued to 50M.
- 16 plain C51/HL-Gauss runs on the four additional games.
- 16 plain PDC runs across all eight games.
- 48 new LayerNorm runs across all games and methods.

Thus the final matrix consists of 16 original continuations and 80 runs
that start from fresh initialization. Some of those 80 may already have
started under the extension; retain their valid progress.

Inventory current work before submitting anything. Do not create duplicate
runs for cells already active or complete.

Preserve the original report, commit e072643, 10M results, and their immutable
checkpoint dependencies. Preserve the extension's existing provenance too.

The horizon remains 50M total steps, not 50M additional steps.

## 4. Scientific purpose and boundaries

This amendment adds one architecture intervention: LayerNorm in the shared
hidden network.

It tests whether normalization changes the relative performance of:
- C51 versus HL-Gauss.
- PDC versus standalone HL-Gauss.
- PDC versus C51.

Treat the architecture comparison as a normalization intervention within
our existing recipe. Do not describe it as a reproduction of the complete
BRO algorithm.

Do not add RMSNorm, BatchNorm, GroupNorm, residual blocks, additional hidden
layers, increased width, weight decay, dropout, network resets, or optimizer
changes.

Do not add reward-clipped baselines or other scientific conditions.

All previous requirements for support, reward processing, targets,
evaluation, diagnostics, optimization, recovery, and reviews remain binding.

## 5. Exact LayerNorm network

The plain architecture remains unchanged.

The layernorm architecture uses the same input processing, convolutions,
padding, widths, flattening order, ReLUs, and linear output heads.

Its shared trunk is:

| Stage | Operation | Output shape per observation |
|---|---|---|
| Input | Four grayscale frames, existing uint8-to-FP32 scaling by 1/255 | 84×84×4 |
| Conv 1 | 32 filters, 8×8 kernel, stride 4, SAME padding → LayerNorm → ReLU | 21×21×32 |
| Conv 2 | 64 filters, 4×4 kernel, stride 2, SAME padding → LayerNorm → ReLU | 11×11×64 |
| Conv 3 | 64 filters, 3×3 kernel, stride 1, SAME padding → LayerNorm → ReLU | 11×11×64 |
| Flatten | Existing HWC flattening order | 7,744 |
| Dense | Linear 7,744→512 → LayerNorm → ReLU | 512 |
| Heads | Existing method-specific linear output heads | As specified below |

There are exactly four new LayerNorm modules.

Do not add normalization:
- Before the first convolution.
- As another operation after flattening.
- After ReLU.
- Inside or after the output heads.
- Across actions, categories, or PDC heads.

### Normalization axes

For each convolutional output, normalize only across its channels at each
individual spatial location, independently for each observation.

For an NHWC tensor, normalization is over axis C only. It is not over
H×W×C and is not over the batch.

For the dense output, normalize across its 512 features independently for
each observation.

Use population variance, with denominator equal to the number of normalized
features:

mu = mean(x)
variance = mean((x - mu)^2)
LN(x) = gain * (x - mu) / sqrt(variance + 1e-5) + bias

All statistics in this formula use only the specified normalization axis.

### Affine parameters and numerical behavior

- Learn gain and bias.
- Initialize every gain to 1 and every bias to 0.
- Convolutional gain/bias have shape [C] and are shared across spatial
  locations.
- Dense gain/bias have shape [512].
- Epsilon is exactly 1e-5, inside the square root.
- Use the existing FP32 numerical policy.
- Keep existing convolution and dense biases; do not remove them.
- There are no running averages or batch statistics.
- Training and evaluation use the same normalization computation.

The four modules add:
2 × (32 + 64 + 64 + 512) = 1,344 trainable parameters.

Verify that parameter-count difference. A larger difference may indicate
unintended spatial affine parameters or another architecture change.

Include normalization parameters in the target network and hard-copy them
on the existing target-update schedule.

## 6. Output heads and PDC behavior

Output heads remain linear and unnormalized.

For both architectures:

- C51 has one action_count×51 categorical head.
- HL-Gauss has one action_count×51 histogram head.
- PDC has nine heads: one HL-Gauss base and eight C51 levels.

In normalized PDC, all nine heads read the SAME shared 512-dimensional
post-LayerNorm, post-ReLU feature vector. Do not create separate normalized
trunks or an extra LayerNorm for each head.

Apply softmax over the 51 categories independently for every action/head.

Preserve PDC exactly as specified in the extension:

- Base-only epsilon-greedy acting.
- One common bootstrap action selected by the target base.
- Base trained on its scalar one-step TD target using HL-Gauss.
- Level 1 trained on the sharp categorical projection of that scalar target.
- Level k trained on the projected one-step backup of target level k−1.
- Stop-gradient through every target.
- All nine online losses backpropagate into the shared trunk.
- Total loss is the SUM of nine batch-mean cross-entropies, coefficient 1 each.
- One joint optimizer step per scheduled update.
- One replay minibatch and one normalization-scale snapshot for all heads.
- One reward normalizer per run.

Do not divide PDC's loss by eight or nine when adding LayerNorm.
Do not change the learning rate to compensate for its gradient magnitudes.

The new LayerNorm gain/bias parameters receive gradients from all nine losses
through the shared trunk.

## 7. Initialization and independence

Every LayerNorm production run starts from scratch.

Do not insert LayerNorm into a trained plain checkpoint. Do not initialize
normalized runs from the existing 10M networks.

Within each game/method/seed pair, match the initial convolution, dense,
and output-head parameter tensors between plain and layernorm conditions
where their shapes agree. The LayerNorm affine parameters are the additions.

Use explicit parameter-tree comparisons or a verified initialization mapping.
Do not assume that passing the same seed guarantees matching tensors after
module structure changes.

For plain runs already underway, preserve their existing initialization
and RNG history. Reconstruct their initial tensors from the recorded code
and initialization seed for matching; do not restart those runs.

Preserve paired base/trunk initialization between standalone HL-Gauss and
PDC where already specified and feasible.

Each production run has its own:
- Replay buffer.
- Optimizer and target state.
- Environment and RNG streams.
- Reward-normalization history.
- Counters, checkpoints, and outputs.

Paired initialization does not mean sharing mutable state or replay.

Adding the architecture condition must not alter the plain runs' RNG
streams. Keep diagnostic and evaluation RNGs independent of training.

## 8. Run identity and compatibility

Every run must be uniquely identified by:
- Study/extension identity.
- Game.
- Method.
- Architecture: plain or layernorm.
- Training seed.

Update the manifest, configuration validation, checkpoint metadata,
evaluation paths, plot grouping, and completion checks accordingly.

Preserve legacy run IDs and storage paths for existing runs through an
explicit mapping if necessary. Do not rename or move active artifacts
without a verified migration.

Checkpoint loading must reject architecture mismatches. Do not weaken
compatibility checks to make plain checkpoints load into normalized models.

Inspect every production entry point and optimized path. An architecture
flag must change the actual network, not just its run name or configuration.

## 9. Validation before normalized production

Keep valid plain work running while independent normalized validation occurs.

Required checks:

1. Matrix generation produces exactly 96 unique cells, all with seeds 1 or 2.
2. No seed-3 work can be submitted or automatically restarted.
3. Layer shapes and padding match the table.
4. Exactly four LayerNorm modules exist.
5. Each module uses the specified axes, affine shapes, epsilon, and placement.
6. Outputs match an independently computed LayerNorm reference on ordinary,
   constant, and near-constant inputs.
7. Changing other observations in a batch does not change the normalized
   output for a fixed observation.
8. Parameter counts differ by exactly 1,344 within each method/game.
9. Initial matching weights agree between paired architecture conditions.
10. Plain-network outputs, targets, losses, and updates remain equivalent
    to the pre-amendment validated implementation on fixed inputs.
11. Normalized reference and optimized paths agree within predefined
    numerical tolerances.
12. PDC target recursion, acting policy, summed loss, and gradient routing
    remain correct.
13. Normalization parameters train and synchronize into the target network.
14. Evaluation does not mutate training or normalization state.
15. Forced interruption/resume preserves the normalized model, optimizer,
    target, replay, environment state, and reward normalizer.

Use labeled tests and short smoke runs. Do not treat incomplete smoke runs
as production results or expand the scientific matrix.

## 10. Evaluation

Retain the current evaluation schedule for every method and architecture:

Through 10M:
- Follow the original schedule, including its finer checkpoints.
- Use 100 episodes per sticky mode at the 10M milestone for fresh runs.

After 10M:
- Every 1M steps from 11M through 45M.
- Every 250K steps from 45.25M through 50M.
- Ten episodes per sticky mode at intermediate checkpoints.
- At 50M, 100 fresh episodes per sticky mode instead.

Primary sticky probability: 0.25.
Secondary sticky probability: 0.
Evaluation epsilon: 0.001.

Use the existing frozen evaluation seed lists across comparable architecture
conditions. Do not change the lists for completed plain evaluations.

The 50M checkpoint is the final model. Do not select best checkpoints
retrospectively.

For PDC in both architectures, retain the planned additional final
10-episode evaluation of each auxiliary acting head in each sticky mode.
Keep these diagnostic scores separate from the primary base-acting score.

## 11. Diagnostics

Retain all existing reward, support, loss, gradient, activation, feature-rank,
action-gap, performance, and checkpoint diagnostics at their prescribed cadence.

Retain PDC's per-head measurements and base-versus-auxiliary shared-trunk
gradient decomposition.

For the normalized architecture, additionally record:

- Pre-LayerNorm activation mean, standard deviation, and magnitude spread.
- Post-LayerNorm, pre-ReLU activation statistics.
- Post-ReLU zero fraction and feature statistics.
- Gain and bias distributions for every LayerNorm module.
- Gradient norms and optimizer-update norms for those affine parameters.
- Near-zero input-variance frequency and all nonfinite events.

Use the existing fixed probes and heavy diagnostic cadence where applicable.
Do not add synchronization or expensive full-spectrum calculations to every
training update.

For PDC gradient comparisons:
- Include LayerNorm parameters in the full shared-trunk gradient.
- Also report affine-normalization parameters separately from the shared
  convolution/dense parameters.
- Preserve base-loss, per-level-loss, and summed-auxiliary gradient norms,
  ratios, and cosine similarities.

Do not assume LayerNorm guarantees balanced PDC gradients or prevents
representation collapse. Measure these outcomes.

Update metric schemas and analysis tests so missing normalized or per-head
metrics cannot silently appear as zeros.

## 12. Compute and optimization

Full available general and preemptible compute access under my user budget
remains authorized, within scheduler rules.

This authorization includes the 48 added normalized runs and their required
validation, evaluation, diagnostics, and recovery.

Continue extensive profiling and optimization. Benchmark each method and
architecture because normalization and multiple heads can change bottlenecks.

Optimize LayerNorm kernels, fusion, transfers, replay, diagnostics, packing,
and scheduling where useful. Preserve the exact normalization formula and
learning semantics.

Do not substitute RMSNorm or another normalization because it is faster.
Do not change precision, batch size, update cadence, reward processing,
evaluation coverage, or diagnostic coverage to claim a speedup.

Balance progress across methods, architectures, games, and seeds.
Do not starve normalized or PDC runs because they are slower.

Re-estimate compute and completion time using the reconciled manifest and
current valid progress. Include cancelled seed-3 compute in resource
accounting, separately from the final scientific matrix.

## 13. Reviews, documentation, and regression handling

Keep the existing hourly operational reviews and two-hourly deeper reviews
running. Verify their schedules and avoid creating duplicate review loops.

Update their scope checks to cover all 96 cells and the seed-3 cancellation.

Every hourly review must include:
- Counts and progress by method and architecture.
- Confirmation that only seeds 1 and 2 remain scheduled.
- Failures, preemptions, checkpoint freshness, and recovery.
- Diagnostic and evaluation coverage.
- Configuration drift and instruction-fidelity issues.
- Optimization progress, resource use, and revised ETA.

Every two-hour review must also inspect:
- Actual network construction and normalization axes.
- Plain-path regression evidence.
- PDC target recursion, acting policy, loss reduction, and gradient routing.
- Whether plots and summaries separate methods, architectures, and seeds.
- Whether claims are supported by the available diagnostics.

Repeat the four-pass audit for this amendment:
1. Scope and instruction fidelity.
2. Implementation and continuation correctness.
3. Measurement, evaluation, and recovery.
4. Performance and launch readiness.

Silent degradation remains prohibited. Disclose discrepancies immediately,
preserve evidence, pause affected work where necessary, and continue
unaffected valid work.

Do not change scientific settings to address poor normalized-run performance.
An unfavorable result is a valid study outcome.

## 14. Analysis and completion

The main design is a three-method by two-architecture comparison on eight
games, with two training seeds per cell.

For each game and sticky mode, show:
- Both seeds individually.
- Their mean.
- Plain versus LayerNorm curves for each method.
- Method comparisons within each architecture.
- Final scores, learning-curve area, and late-training behavior.

Report the architecture interaction explicitly. For example:

(C51 - HL-Gauss)_layernorm - (C51 - HL-Gauss)_plain

and

(PDC base - HL-Gauss)_layernorm - (PDC base - HL-Gauss)_plain.

Compute comparisons at matched training budgets. Preserve per-seed values.
Do not pool raw scores across games or treat evaluation episodes as
independent training seeds.

With two seeds, present findings as limited empirical evidence. Do not
interpret an interaction alone as proof of a particular mechanism.

Keep contextual paper and historical-report comparisons after the main
results. Preserve the limitation that no new matched reward-clipped control
is being run.

Do not include cancelled seed-3 results in primary aggregates. Document their
exclusion as a scope decision made before the amended comparison.

Completion requires:
- All 96 valid production runs at 50M total agent steps.
- All scheduled evaluations and required diagnostics.
- Verified final artifacts, manifests, and checkpoints.
- Reproducible figures and tables.
- A final four-pass audit, report, and handover.

This amendment authorizes the revised scope and its jobs.

Start by stopping seed-3 work, reconciling the manifest, updating the project
and reviews, and implementing the normalized variant while valid plain work
continues.

---

# Owner instruction: two sequential phases (received 2026-11-28 before 10:50 EST; acted on from 10:50 EST)

Recorded verbatim.

Change execution to two sequential phases. The full 96-run scope remains unchanged.

**Phase 1:** Complete Breakout, Qbert, Seaquest, and Asterix first: all three methods, both architectures, and seeds 1–2. This is 48 runs, each to 50M total training agent steps, with all required evaluations and diagnostics.

Prioritize all available general and preemptible capacity for Phase 1. Hold pending jobs for Pong, SpaceInvaders, MsPacman, and Frostbite. If those games are already running, checkpoint and pause them safely, preserving their progress. Reorganize mixed-game packed jobs without losing valid state.

After Phase 1, write and audit an **interim report** covering its results, seed-level variability, normalization effects, PDC diagnostics, incidents, and limitations. Clearly label it as the original-four-game subset; the full study remains incomplete.

**Phase 2:** Once the interim report is saved and pushed, automatically resume or launch the other four games and complete the remaining 48 runs. No further approval is needed.

Update the project, state, checklist, manifest, scheduling priorities, and ETA. Keep hourly and two-hourly reviews active throughout both phases. Preserve all other protocol requirements.

---

# Owner instruction: independent review and traceability (received 2026-11-28 between 10:50 and 10:51:57 EST)

Recorded verbatim.

Other experts will independently review this study’s implementation, execution, and conclusions. Make every material claim traceable to code, resolved configurations, tests, logs, checkpoints, or analysis outputs.

You may use independent audit subagents to review algorithm correctness, experimental fidelity, checkpoint/resume behavior, diagnostics, and result analysis. Give them access to the actual artifacts and ask them to actively look for errors. Audit subagents must not independently submit, cancel, or modify production jobs.

Record findings and their resolution. Fix and revalidate discrepancies before treating affected results as valid. An auditor’s approval is not a substitute for evidence, and unresolved disagreements must remain visible.

Keep the existing review cycles running. Correctness and faithful execution take priority over favorable results or premature completion claims.

---

# Owner instruction: maximum useful compute utilization (received 2026-11-28 after 12:35 EST)

Recorded verbatim.

Treat maximum useful compute utilization as an immediate execution priority. Having all eight general GPUs allocated is not sufficient while validated work waits and those GPUs have usable capacity.

- Run the production-commit resume test on available capacity inside a general allocation now. Do not leave the entire LayerNorm phase blocked solely by the preempt queue.
- Complete the proposed four-trainer benchmark promptly. Measure aggregate training throughput, slowdown per run, host/GPU memory peaks, and contention during probes, evaluation, and checkpointing. A short GPU-utilization sample alone does not establish spare compute or memory safety.
- If validated packing improves expected Phase 1 completion time, checkpoint and repack immediately without requesting further approval. Do not defer useful general-capacity changes because preempt GPUs might become available.
- Continue requesting and using available preempt capacity within my allocation. Rebalance eligible Phase 1 work as resources arrive.
- Continuously fill usable capacity with authorized Phase 1 training, evaluations, or validation. Preserve the requirement to finish and report Phase 1 before starting Phase 2.

Optimize completed useful work and Phase 1 completion time—not utilization percentages alone. Preserve learning semantics, required diagnostics, checkpoint integrity, and recovery gates. Benchmark contention can affect timing and reliability, so monitor it accordingly.

Report the measurements, actions taken, resulting placement, and any remaining idle capacity with its concrete blocker in the next hourly review. This optimization work is already authorized; proceed now.

---

# Amendment: upper-tail behavior policies for C51 and PDC (received 2026-11-28 before 13:08 EST)

Recorded verbatim.

Incorporate this exploration-versus-exploitation comparison into the main
study. This amendment authorizes its implementation, validation, training,
evaluation, and analysis.

Before editing or submitting jobs, review this amendment in three deliberate
passes:
1. Reconcile its scope with the current project and live run manifest.
2. Trace its mathematical definitions through training, targets, evaluation,
   optimized paths, and checkpoints.
3. Check validation coverage, diagnostics, scheduling, and audit requirements.

Record concrete findings and resolutions. Do not substitute a statement
that you have "thought carefully" for evidence.

Then add this as a dated amendment to project.md and update state.md,
checklist.md, decisions, run manifest, scheduling plans, and handover.
Preserve earlier instructions and artifacts unless explicitly superseded here.

## 1. Scope and run counts

Keep all 96 existing production conditions:

8 games × 3 methods × 2 architectures × 2 seeds.

These are the existing mean-based epsilon-greedy behavior controls:
- C51.
- HL-Gauss.
- PDC with an HL-Gauss base and eight C51 levels.

Add upper-tail behavior conditions for:
- C51.
- PDC, using level k=4 for its behavior bonus.

Include both plain and LayerNorm architectures and seeds 1 and 2.

Additional runs:
8 games × 2 methods × 2 architectures × 2 seeds = 64.

Updated total: 160 production runs.

| Condition | Total runs |
|---|---:|
| Existing mean-based C51 | 32 |
| Existing mean-based HL-Gauss | 32 |
| Existing mean-based PDC | 32 |
| New upper-tail C51 | 32 |
| New upper-tail PDC | 32 |
| Total | 160 |

Every run targets 50M total training agent steps, including warm-up.

All 64 added runs start from fresh initialization. Do not convert an ongoing
control into an exploration run or warm-start from its trained checkpoint,
replay, optimizer, or normalizer.

No additional standalone HL-Gauss exploration condition is authorized.
No beta, tail-fraction, or PDC-depth sweep is authorized.
Seeds remain 1 and 2 only.

## 2. Preserve the two-phase execution order

Phase 1:
Breakout, Qbert, Seaquest, Asterix.

Phase 2:
Pong, SpaceInvaders, MsPacman, Frostbite.

Each phase now contains:
- 48 existing mean-based conditions.
- 32 added upper-tail conditions.
- 80 runs total.

Continue valid ongoing Phase 1 work. Add the new Phase 1 conditions after
their validation gates pass.

Complete all Phase 1 training, required evaluations, diagnostics, and the
audited interim report before beginning or resuming Phase 2. The interim
report must now include the exploration comparison.

Phase 2 begins automatically after the interim report is saved and pushed.
No further approval is needed.

Keep all Phase 2 training held in the meantime. Preserve any prior progress.

## 3. Exact experimental intervention

Change only the rule for selecting NON-RANDOM TRAINING actions.

Keep:
- The existing epsilon schedule and uniform-random action branch.
- Networks, architecture conditions, initialization rules, and precision.
- Reward processing and normalizer algorithm.
- Replay, warm-up, batch size, optimizer, and update schedules.
- Critic targets, losses, target synchronization, and terminal semantics.
- Main evaluation policies and evaluation schedules.

The new behavior may naturally change visited states, collected rewards,
replay contents, normalizer history, and learned parameters. These are
consequences of the intervention, not reasons to force trajectories or
normalization scales to match.

Do not add a bonus to rewards or TD targets.

## 4. Fixed exploration parameters

Use:
- Bonus coefficient beta = 1.
- Upper-tail probability fraction rho = 0.5.
- PDC behavior level k = 4.

These remain fixed throughout training. Do not anneal them, tune them per
game, or change them in response to results.

All eight PDC auxiliary levels continue training exactly as before.
Selecting level 4 for behavior does not reduce PDC to four levels.

## 5. Upper-half statistic

For categorical probabilities p_j on ascending atoms z_j, define the upper
half by PROBABILITY MASS, not by the number of atoms.

For each atom, working from highest return downward:

w_j = min(p_j, max(0, rho - sum_(l>j) p_l))

Then:

U_rho(Z) = sum_j w_j*z_j / rho
mu(Z)    = sum_j p_j*z_j

Use rho=0.5. Include a fractional amount of the boundary atom when needed.

Do not:
- Average the top 25 or 26 atom locations.
- Average categories without probability weights.
- Use the maximum atom.
- Use a single quantile in place of the upper-half mean.
- Apply this calculation to logits instead of probabilities.

Compute the statistic from the existing FP32 online-network categorical
probabilities. Define numerical tolerances for accumulated mass and
nonnegativity checks. Do not conceal material errors through arbitrary
clipping or fallback values.

For PDC level 4, use C51 atom locations, not HL-Gauss bin centers.

## 6. Training behavior policies

Let Q_mean(s,a) denote the ordinary exploitation value:
- C51: its categorical mean.
- HL-Gauss: its histogram mean decoded using bin centers.
- PDC: the HL-Gauss base mean Q_0(s,a).

Existing controls retain:

With probability epsilon_t:
    choose uniformly among all legal actions.
Otherwise:
    choose argmax_a Q_mean_online(s,a).

New upper-tail C51 uses:

S_C51(s,a) = U_0.5(Z_online(s,a)).

New upper-tail PDC uses:

S_PDC(s,a) =
    Q_0_online(s,a)
    + U_0.5(Z_4_online(s,a))
    - mu(Z_4_online(s,a)).

For both new conditions:

With probability epsilon_t:
    choose uniformly among all legal actions.
Otherwise:
    choose argmax_a S(s,a).

Important details:

- Use the ONLINE network for behavior scores.
- Score every legal action. Do not sample a limited candidate-action set.
- Preserve the existing tie-breaking convention.
- Preserve epsilon's existing counter semantics and schedule.
- During the fully random warm-up, the upper-tail score does not affect actions.
- Once epsilon reaches 0.01, approximately 99% of training decisions use
  the upper-tail score and 1% use the random branch.
- There is no additional explorer/exploiter coin flip.
- The PDC score is not simply U_0.5(Z_4): retain its base mean and subtract
  the level's own mean exactly as shown.
- The score is an action-ranking quantity, not a predicted return target.
  Do not clip or project it onto [-10,+10].
- Use the same reward/value units already used by the critic. Do not apply
  another reward-normalization factor to the bonus.

The behavior remains potentially risk-seeking throughout training because
beta does not decay. That is an intentional feature of this experiment,
not evidence that the bonus estimates epistemic uncertainty.

## 7. Critic targets remain unchanged

Bootstrap selection must remain MEAN-GREEDY.

For C51:

a_star = argmax_a mu(Z_target(s_next,a)).

Construct the ordinary distributional target using Z_target at this
mean-selected action.

For PDC:

a_star = argmax_a Q_0_target(s_next,a).

Use this same target-base-selected action in all nine head targets:
- Base: existing HL-Gauss scalar TD target.
- Level 1: sharp categorical projection of the base scalar TD target.
- Level k>=2: categorical one-step backup of target level k−1.

Retain stop-gradient through every target, the sum of nine batch-mean
PDC losses, and one joint optimizer update per scheduled learner step.

Never use the upper-tail behavior score:
- To choose a bootstrap action.
- As a value inside a target.
- As a reward bonus.
- To change level targets or loss weights.

Keeping target construction unchanged does not imply identical numerical
targets across runs: the behavior changes the data and learned networks.

## 8. Separate behavior from value APIs

Maintain explicit, separate functions for:
1. Mean action values.
2. Training behavior scores.

Mean values remain the interface for bootstrap selection and main evaluation.
Training behavior scores select mean-based or upper-tail behavior according
to an explicit configuration field.

Do not globally replace q_values with upper-tail scores.

Inspect and update:
- The ordinary training loop.
- Every fused or optimized training/action-selection path.
- Batched inference and GPU packing paths.
- Checkpoint restoration and pending post-horizon action selection.
- Configuration serialization and run identity.

Preserve the existing order of learner updates, target copies, and action
selection. Adding the score calculation must not introduce actor staleness,
extra optimizer updates, or additional environment steps.

Use a deterministic score computation without consuming training RNG draws.
Preserve the epsilon branch's RNG behavior.

## 9. Run identity, pairing, and recovery

Add an explicit behavior-policy field, with distinct values for:
- Existing mean-based epsilon-greedy controls.
- New upper-half epsilon-greedy behavior.

Record beta, rho, and PDC behavior level in applicable configurations.

Every logical run must be uniquely identified by:
game, method, architecture, training seed, and behavior condition.

Preserve existing control IDs, paths, and checkpoint compatibility through
explicit schema/version handling. Do not rename active runs unnecessarily.

Match initial network parameter tensors between each new run and its
corresponding control where reproducibly possible. Use the same
initialization and RNG-stream definitions; do not assume equal seed numbers
alone guarantee matching initialization.

Each run remains independent: separate environment, replay, optimizer,
target network, normalizer history, counters, and RNG state.

Checkpoint loading must reject accidental cross-behavior restoration.
An exploration run must not silently resume a control checkpoint.

Preserve complete recovery and preemption guarantees, including the pending
action-selection state and behavior configuration.

## 10. Main evaluation

Keep the existing evaluation schedule and episode budgets unchanged.

Main evaluation ALWAYS uses ordinary expected-value action selection:
- C51: categorical mean.
- PDC: HL-Gauss base mean.

Use evaluation epsilon=0.001 and sticky probabilities 0.25 and 0.

Disable the upper-tail behavior score in main evaluation. Do not report
upper-tail policy performance as the main result.

Keep the existing frozen evaluation seed lists shared across comparable
conditions, including the separate final-evaluation list.

Retain the existing final PDC auxiliary-head evaluations as separately labeled
diagnostics. They do not replace the primary base-acting evaluation.

The question is whether collecting data with upper-tail behavior produces
a better mean-based policy.

Report training returns separately. Higher exploratory training returns
alone do not answer this question.

## 11. Diagnostics for behavior and learning

Retain all existing diagnostics and their cadence.

Add lightweight counters identifying:
- Random-branch decisions.
- Mean-selected and upper-tail-selected actions on diagnostic states.
- Fraction of diagnostic states where the two rules select different actions.
- Actual non-random decisions changed by the bonus, using a documented
  deterministic sampling schedule if continuous measurement is expensive.

On the existing fixed probes and diagnostic batches, record:
- Ordinary mean values.
- Upper-half means.
- Upper-half premiums: U_0.5(Z)-mu(Z).
- Resulting behavior scores.
- Mean-value gaps between actions.
- The mean-value sacrifice when the upper-tail rule chooses a different
  action: max_a Q_mean(s,a) - Q_mean(s,a_upper).
- For PDC, level-4 mean minus base mean.
- Relevant support-boundary mass and projection errors.

Compare bonus magnitudes with the C51 atom spacing, 0.4, and with action-value
gaps. Small bonuses can still change actions when value gaps are small;
do not dismiss them using atom spacing alone.

Record these quantities for controls on fixed probes where possible,
without changing their actions or RNG state.

To assess discovery:
- Preserve episode scores, best score so far, reward-event statistics,
  and time of first observed reward events.
- Specify one reproducible observation-based coverage proxy before reading
  comparative results, with identical preprocessing and sampling across runs.
- Label it explicitly as a proxy. Image diversity or raw state hashes do not
  by themselves establish useful exploration.
- Relate discovery/coverage measurements to subsequent mean-policy evaluation
  improvement at matched training budgets.

Do not claim that upper-tail mass or disagreement among PDC levels is a
calibrated epistemic uncertainty estimate.

## 12. Required validation gates

Before releasing the added conditions:

1. Verify the manifest contains exactly 160 production cells and only seeds
   1 and 2.

2. Test upper-tail integration against an independent reference:
   - Point masses.
   - Symmetric and asymmetric distributions.
   - Fractional boundary-atom inclusion.
   - Mass at support endpoints.
   - Near-zero category probabilities.

3. Include this hand-check:
   Probabilities 0.25 at -2, 0.50 at 0, and 0.25 at 4 give:
   - Mean = 0.5.
   - Upper-half mean = 2.
   - Upper-half premium = 1.5.
   - C51 behavior score = 2.
   - PDC behavior score = Q_0 + 1.5.

4. In TEST-ONLY configurations:
   - beta=0 recovers mean-based behavior.
   - rho=1 produces zero centered bonus and recovers mean-based behavior.
   These are not additional production conditions.

5. On identical parameters, replay batches, normalization state, and RNGs,
   verify that toggling behavior mode leaves critic targets, losses,
   gradients, and optimizer updates unchanged.

6. Construct a case where mean and upper-tail action rankings differ:
   - Training behavior must select the prescribed action.
   - Bootstrap selection must still use the mean.
   - Main evaluation must still use the mean.

7. Verify random warm-up and epsilon scheduling are unchanged.

8. Verify ordinary and optimized action-selection paths agree, including
   tie handling and PDC head indexing.

9. Verify the PDC behavior score uses level 4 while all eight levels train.

10. Verify existing controls retain their previous outputs and updates.

11. Verify evaluation cannot mutate training state.

12. Test forced interruption/resume of an added condition, including correct
    restoration of behavior mode and RNG state.

Maintain the validated reference implementation alongside optimized paths.
Do not weaken a gate because the new score appears simple.

## 13. Scheduling and resource use

Continue valid existing Phase 1 work while implementing and validating this
amendment.

Use full available general and preemptible capacity within my user budget
and scheduler rules. Preserve the existing instruction to optimize useful
throughput and Phase 1 completion time.

Profile the added behavior calculation and fuse it where equivalent.
Do not change precision, learning semantics, diagnostic coverage, or required
evaluations to obtain speed.

Do not assume additional behavior scoring has zero overhead, particularly
where existing PDC inference computes only the base.

Keep packing, peak-memory, probe, checkpoint, and recovery measurements
current. Avoid duplicate submissions and unsafe contention.

Update completion estimates for 80 Phase 1 runs and 80 Phase 2 runs.
Do not quietly leave the new conditions behind while declaring a phase
complete.

## 14. Reporting and interpretation

The interim and final reports must include matched comparisons:

- Upper-tail C51 versus mean-based C51.
- Upper-tail PDC versus mean-based PDC.
- Difference between those two behavior-policy effects.

Show each comparison separately by game, architecture, training seed,
sticky mode, and matched training budget.

The main outcomes are:
- Final mean-policy evaluation score.
- Mean-policy evaluation learning-curve area.
- Discovery followed by sustained improvement of the mean policy.

Show individual seeds and report the limits of having only two training
replicates. Evaluation episodes are not additional training seeds.

Distinguish:
- Better data collection.
- Risk-seeking behavior.
- Changes in approximation/projection error.
- Effects associated with different normalization histories.

Do not infer a mechanism from correlations alone.

Keep these research questions as motivation, not permission for new runs:
1. Does upper-tail-guided behavior discover experience that improves the
   mean policy beyond simply preferring variable outcomes?
2. Does PDC's finite distributional horizon produce a different exploration
   benefit from C51's recursively distributional target, and how much of
   that difference accompanies estimation or projection error?

The PDC comparison uses k=4 only. Do not claim this identifies the best depth
or establishes a monotonic effect of depth.

## 15. Mandatory audits and external certification

Other experts will review this work. Make every material implementation and
result claim traceable to versioned code, configurations, tests, logs,
checkpoints, or analysis outputs.

Keep the hourly operational reviews and two-hourly deeper reviews running.
Add this amendment's counts, behavior/target separation, diagnostics, and
evaluation rules to their checklists.

Use independent audit subagents to examine, at minimum:

- Mathematical correctness: weighted upper-tail calculation, centering,
  PDC level selection, and fixed beta/rho.
- Implementation correctness: both training paths, unchanged targets and
  evaluation, RNG behavior, checkpoint identity, and resume.
- Experimental and analysis fidelity: matched controls, run coverage,
  episode/seed accounting, diagnostic completeness, and supported claims.

Auditors must inspect actual artifacts and attempt to find counterexamples.
They must not independently submit, cancel, or modify production jobs.

Record each finding, severity, affected versions/runs, evidence, corrective
action, and verification. Preserve unresolved disagreements. Pause affected
production work when validity is uncertain; continue unaffected work.

Before declaring the amended study complete, prepare an external-review
package containing:
- The frozen protocol and amendment history.
- Exact code commits and resolved configuration manifest.
- Algorithm equations and API separation.
- Test and equivalence evidence.
- Resume/recovery evidence.
- Run/evaluation coverage and incident records.
- Reproducible analysis and representative raw artifacts.

Request independent external expert review and written certification of
the specific implementation and result versions. Each review should identify
the reviewer, reviewed artifacts, checks performed, limitations, unresolved
issues, and verdict: pass, qualified pass, or fail.

Do not fabricate an external review, treat audit subagents as external human
experts, or self-certify on their behalf. If external reviewers or their
responses are unavailable, explicitly mark external certification as pending
and provide the review package to me.

Passing internal gates authorizes production; waiting for external review
does not require idling otherwise valid work. However, never describe the
study as externally certified until that certification has actually been
received for the reported version.

---

# Owner instruction — 2026-11-29 16:09 EST (report location; preliminary report)

> Do not write an interim-report.md. Instead treat report.md as interim and update it in place once phase 2 completes.
>
> Can you write report.md preliminarily ASAP with apt visualizations for the already completed phase 1 runs?

Orchestrator reading (recorded, not part of the instruction): one file, `report.md` in the study directory, serves as
the preliminary, interim and final report, updated in place. The preliminary version covers only completed phase-1
runs and is labelled so. It is not the audited interim report: phase 2 still starts only after the audited interim
report (all 80 phase-1 runs) is pushed, per the two-phase instruction.

---

# Owner instruction — 2026-11-30 12:47 EST (LayerNorm amendment to report.md)

> You are tasked with amending the report with layer norm results once all layer norm results are done. Please also briefly state what we know from layer norm results presently.

Orchestrator reading (recorded, not part of the instruction): when the 24 phase-1 LayerNorm mean-behavior controls are
complete (the last job, layernorm seaquest-s2 11313924, is forecast ≈ Tuesday 00:45), amend report.md in place with a
LayerNorm section (plain vs LayerNorm per method, game and seed; still labelled preliminary and not audited). The
LayerNorm upper-tail runs are added when they finish, with the interim report. The owner may correct this reading.

---

# Owner instruction — 2026-11-30 (received during deep review 25; recorded 12:56 EST from `date`): human-normalized scores and IQM

> Please add human-normalized scores (HNS) and interquartile mean (IQM) to the report using the final 50M-step evaluations.
>
> - For each run, compute:
>   HNS = (agent mean raw score − random score) / (human score − random score).
>   Report HNS as a ratio: 0 = random performance; 1 = human performance. Do not clip negative values or values above 1.
> - Use one fixed, cited Atari human/random reference table for every method and architecture. Save the reference values and game-name mapping with the analysis artifacts. Disclose differences between its evaluation protocol and ours.
> - Report per-game HNS for each training seed and the mean across the two seeds, alongside the existing raw scores.
> - For each method × architecture × behavior condition, report the IQM of HNS across the balanced set of game–training-seed scores, trimming the lowest and highest 25%. Compute this from individual run scores, not from per-game seed means or pooled evaluation episodes. State the aggregation convention and number of games/seeds.
> - Keep sticky-0.25 and sticky-0 evaluations separate; sticky-0.25 remains primary. Keep mean-behavior controls and upper-tail-behavior runs separate.
> - Use the final 50M checkpoint, not each run's best checkpoint. Reuse completed evaluations; this amendment requires analysis only.
>
> Once all 24 phase-1 LayerNorm controls finish, update the report's plain and LayerNorm results together, covering C51, HL-Gauss and PDC on the same four original games. Include a compact comparison table of their IQMs. Do not aggregate incomplete or mismatched game/seed sets.
>
> In the final report, provide these metrics for every completed condition over all eight games, while retaining the original-four-game summary separately. Clearly distinguish four-game from eight-game aggregates.
>
> Verify the normalization and IQM calculations independently, retain reproducible tables/scripts, and note that two training seeds limit uncertainty estimates. Update project.md, state and checklist to track this reporting requirement.

Orchestrator reading (recorded, not part of the instruction): this refines the 12:47 instruction. The LayerNorm
amendment of report.md (checklist 0.17) is made together with this plain + LayerNorm HNS/IQM update when the 24 phase-1
LayerNorm controls are complete. Reference table: DQN Zoo `dqn_zoo/atari_data.py` (commit 359945d). Analysis only; no new
evaluation and no new run.

---

# Owner instruction — 2026-11-30 (recorded 13:34 EST from `date`): comparison with published and earlier multi-task results

> Also compare our final per-game HNS and aggregate IQM with:
> 1. Strong published single-task Atari methods, including relevant state-of-the-art results.
> 2. Our earlier multi-task Atari runs in pdc-study.
>
> Prefer matched frame budgets, game sets and evaluation protocols. State each comparator's training budget, sticky-action setting, evaluation protocol, and whether it trains one policy per game or one shared policy. For multi-task runs, distinguish total training frames from frames per game.
>
> Recompute HNS using the same human/random references wherever raw scores are available. Compute comparison IQMs only over the same games; never directly compare our four-/eight-game IQM with a published full-suite IQM. Label unmatched comparisons as context, not evidence of superiority, and distinguish digitized curve estimates from reported values.
>
> Cite sources, retain extraction/calculation artifacts, and update project.md, state and checklist. This is a reporting amendment; it does not authorize new training runs.

---

# Owner instruction — 2026-11-30 (recorded 13:54 EST from `date`): direct comparison with "Stop Regressing"

> Extend §3.9 to compare our results directly with **Stop Regressing: Training Value Functions via Classification for Scalable Deep RL** (https://arxiv.org/abs/2403.03950), alongside the Dopamine comparison.
>
> - Include the paper's C51 and HL-Gauss results for the same four games at 200M emulator frames, matching our 50M agent steps. Use released numerical data where available. If only curves are available, label digitized estimates explicitly; do not present them as reported exact values.
> - Show per-game raw scores and HNS beside ours. Use the same human/random references. Compute a comparable four-game IQM only when the available data support the same aggregation convention; distinguish IQM over per-game means from IQM over individual game–seed scores.
> - Verify whether the paper's curves measure training returns or separate evaluation returns, including their averaging window and checkpoint-selection rule. Match our metric where possible; clearly label remaining differences.
> - Add a concise protocol-difference table covering reward clipping versus our dynamic rescaling, support/bin definitions, HL-Gauss smoothing, network and LayerNorm, optimizer, replay/update settings, environment/terminal handling, exploration, sticky actions, training budget and seed count. Verify these from the paper and available implementation; mark unresolved details rather than assume equivalence.
> - Explain whether our method ordering and absolute performance agree with the paper, separately for plain and LayerNorm networks. Do not attribute discrepancies to reward processing without a matched control. Do not treat Dopamine's released baseline scores as the paper's own experimental results.
>
> Add the plain results now and LayerNorm results when phase-1 controls finish. Retain sources, extraction artifacts and reproducible calculations; update project.md, state and checklist. This is analysis and reporting only, with no new training runs.

---

# Owner instruction — 2026-11-30 (recorded 20:31 EST from `date`): interim report by 14:00 Tuesday, with repeated critique

> Please start a timer to write an interim report with all known results by 2PM EST tomorrow — this should include evaluations on all completed runs (including upper tail as well).
>
> Crucially, write it well by asking a sub-agent to critique it per the following instructions repeartedly (make a note of these instructions somewhere)
>
> ```
> Rewrite the report substantially, not merely through superficial edits. The current report is overly dense, poorly organized, and often difficult to understand. It reads like compressed experimental notes rather than a coherent research report.
> Use clear, precise, professional academic writing. Develop a logical narrative that explains the research questions, experimental methods, findings, and their significance. Explain what each experiment establishes and why it matters, rather than listing statistics without context. Replace unnecessary tables with well-structured prose. Avoid cryptic shorthand, excessively compressed sentences, and long sequences of numerical results. Retain important quantitative evidence, methodological details, limitations, and scientific rigor, but present them selectively and intelligibly.
> Remove unnecessary references to internal notes (such as "note 09 §8.7"), revision dates (such as "new, 16 November"), administrative details, and redundant cross-references. The report should be self-contained and readable without constantly consulting other documents.
> Preserve all substantive findings, including negative results and uncertainty. Prioritize clarity, logical flow, and meaningful interpretation over exhaustiveness. Rewrite the report as a polished research synthesis, not an experiment log.
> ```

Interpretation recorded with the instruction (agent, 20:31): this is the **preliminary** version of report.md (completed
runs only; phase 1 is not complete by then). It is not the audited phase-1 interim report, so its push does **not** start
phase 2. The critique instructions are kept verbatim in `report_writing_instructions.md`.

---

# Owner instruction — 2026-12-01 (recorded 11:30 EST from `date`): learning-curve grid in §3.3

> Add a subsection under §3.3 with a learning-curve grid:
>
> - Rows: games.
> - Columns: plain / mean behavior; LayerNorm / mean behavior; plain / upper-tail behavior; LayerNorm / upper-tail behavior.
> - Overlay C51, HL-Gauss and PDC within each panel, using consistent method colors. Upper-tail panels contain only C51 and PDC; HL-Gauss is not applicable.
> - X-axis: training agent steps. Y-axis: raw mean-policy evaluation return. Use identical y-axis limits across each game's row and identical x-axis limits throughout.
> - Show individual seeds as thin lines and their mean as a thick line. Label incomplete conditions; do not extrapolate or average incomplete seed sets.
> - Provide separate grids for sticky 0.25 (primary) and sticky 0. Upper-tail denotes training behavior; evaluations remain mean-based.
>
> Update the figures as runs finish, and track this in project.md, state and checklist. Reporting only; no new training runs.

Orchestrator reading (recorded, not part of the instruction): implemented by `scripts/ars/curve_grid.py` (analysis only,
compute node, read-only). Runs still training are drawn as thin partial seed lines up to their last finished
evaluation, labelled "in progress" with their progress, and never averaged; the mean is drawn only when both seeds of a
method × condition have finished. Regenerated whenever runs finish (with each report update) until the final report.

---

# Owner instruction — 2026-12-01 (recorded 12:47 EST from `date`): cancel phase 2; storage fix after phase 1

> Cancel phase 2 entirely: remove its 80 runs from scope and cancel any queued or running phase-2 jobs. Update project.md, state, checklist and manifests accordingly; preserve existing artifacts.
>
> Complete phase 1 and its report/audit first. Then implement and validate the proposed storage fix without launching new study runs, and commit it. Do not apply the fix to ongoing phase-1 runs.

Orchestrator reading (recorded, not part of the instruction): the study scope becomes the 80 phase-1 runs (original
four games). This supersedes the phase-2 parts of the extension (eight games), the scope amendment and the upper-tail
amendment, the two-phase instruction (D-X14) and the eight-game aggregate requirement of the HNS/IQM instruction. At
12:47 no phase-2 job was queued or running (9 early ledger rows from 2026-11-28 are FAILED/CANCELLED); existing
phase-2 artifacts (4 early C51 run directories, recipes, manifest entries) are preserved and marked cancelled. The
"proposed storage fix" is the bounded write retry described to the owner at 12:45 (log append, log flush and atomic
write helpers); it is implemented and validated only after the phase-1 report and audit, applies to future code only,
and launches no study run.
