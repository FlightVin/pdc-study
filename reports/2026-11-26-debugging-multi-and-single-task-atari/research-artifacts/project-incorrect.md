# Project — debugging multi-task and single-task Atari

## 1. Purpose and authority

This file defines the experiments, execution requirements, reporting schedule, and completion criteria for this study.

Read it together with `original_prompt.md` in this directory. Later explicit user instructions take precedence. Record each amendment with its date, source, affected requirements, and implementation status.

Compliance with the user's instructions is non-negotiable. Silent reductions in scope, training, evaluation, monitoring, validation, or reporting are prohibited.

Resolve routine implementation and infrastructure issues autonomously. Changes to the prescribed scientific protocol require explicit user authorization. Continue unaffected work while a material decision is pending.

All user-facing times use `America/New_York`. The initial report is due Friday, November 27, 2026, at 21:00 EST, equivalent to November 28 at 02:00 UTC.

Training continues after the initial report until the prescribed experiments are complete.

## 2. Required reading and source records

Before implementation, read the following files.

From `reports/2026-11-17-pdc-atari/`:

- `report.md`
- `addendum-2026-11-18.md`
- `research-artifacts/HANDOVER.md`
- The configurations and network implementation used for the reported single-task experiments.

From `reports/2026-11-19-1d-understanding-and-multi-task-atari/`:

- `00 — 1d-understanding.md`
- `01 — multi-task-atari.md`, including its 500k-step addendum.
- `research-artifacts/HANDOVER.md`
- `research-artifacts/mta-spec.md`
- The relevant configurations, implementation, amendments, and audit corrections.

Follow the repository's `CLAUDE.md` and harness `agent.md` for execution.

Locate the actual code and configurations associated with the earlier results. Record their commit IDs and artifact locations. Resolve discrepancies between descriptive documents and the executed implementation before using either as a reference.

Historical prompts provide context. Their deadlines, resource restrictions, deletion permissions, scope-reduction rules, and unrelated experiments do not transfer to this study.

Reuse tested implementations where appropriate. Validate adaptations with targeted checks.

## 3. Research motivation and execution scope

The earlier four-game single-task study favored HL-Gauss. The later 26-game multi-task study favored C51. Architecture, reward processing, categorical resolution, and the training procedure changed between those studies.

This study asks whether C51's advantage persists in independent single-game agents using the newer training procedure, and whether replacing the newer network with the earlier DQN network changes that advantage.

The required work consists of:

1. Group A and Group B training and evaluation.
2. The specified PDC experiments.
3. Support, normalization, optimization, and execution diagnostics.
4. Hourly monitoring and instruction-fidelity reviews.
5. Initial and final reports, reproducible analysis, and an audit.

Both A and B use the newer reward processing. Their comparison directly tests the declared network designs under a common training procedure. Comparisons with the historical studies can motivate explanations involving reward processing, but do not isolate its causal effect.

The architecture comparison includes capacity, normalization, residual connections, embeddings, and output-head structure wherever these differ. Describe it as a comparison of network designs.

Broader questions about reward-processing causality, representations useful for future policies, and accurate distributional targets provide motivation for later studies. Record relevant observations as possible follow-ups. Additional experiments require the user's authorization.

## 4. Experiment matrix

Use these four games:

- Breakout
- Qbert
- Seaquest
- Asterix

Every run trains an independent agent on exactly one game.

Use seeds 1 and 2 for every game and critic. These seeds are fixed before results are observed. Retain all valid runs.

### 4.1 Main experiments

| Group | Network | Critic | Games | Seeds | Runs |
|---|---|---|---:|---:|---:|
| A | Newer IMPALA-based network | HL-Gauss | 4 | 2 | 8 |
| A | Newer IMPALA-based network | C51 | 4 | 2 | 8 |
| B | Earlier single-task DQN network | HL-Gauss | 4 | 2 | 8 |
| B | Earlier single-task DQN network | C51 | 4 | 2 | 8 |

The main comparison contains 32 runs.

### 4.2 PDC experiments

| Priority | Network | Critic | Games | Seeds | Runs |
|---|---|---|---:|---:|---:|
| First | Group A | HL-Gauss base with eight C51 level heads | 4 | 2 | 8 |
| Second | Group B | HL-Gauss base with eight C51 level heads | 4 | 2 | 8 |

The PDC plan contains 16 runs. The complete experiment matrix contains 48 runs.

Give Group A PDC runs first access to preemptible resources. Schedule Group B PDC runs as additional capacity becomes available. Once all Group A PDC runs are progressing, additional resources may run Group B concurrently.

### 4.3 Training budget

Every run targets 1,250,000 agent steps.

One agent step is one decision followed by four emulator frames. The target therefore corresponds to 5,000,000 emulator frames per run.

The step budget includes the initial collection period. Evaluation steps are excluded from training counters and replay.

Each run has independent model parameters, target-network parameters, optimizer state, replay, normalization state, random generators, and counters.

Train from scratch. Earlier learned weights are historical evidence and are not initialization for these experiments.

## 5. Network definitions

### 5.1 Group A

Reuse the multi-task study's network:

- IMPALA encoder with channels 128, 256, and 256.
- The reference residual-block structure.
- A learned 32-dimensional task embedding normalized in L2.
- Concatenation of encoder features and the embedding.
- LayerNorm, a dense layer with 512 outputs, LayerNorm, and ReLU.
- Dueling output heads.

Adapt the embedding table to a single active game identity while preserving its dimension and normalization.

Use the same architecture for HL-Gauss and C51 except for the required interpretation of their categorical outputs.

### 5.2 Group B

Reuse the earlier single-task DQN network:

- Its three-layer convolutional trunk.
- Its 512-feature dense layer.
- Its original activations, normalization choices, and output-head structure.

Adapt the output dimensions to the common 18-action interface and 101 atoms or bins.

Retain Group A's environment, optimizer, targets, replay, exploration, augmentation, reward processing, and evaluation.

### 5.3 Architecture verification

Before launch, record:

- Source implementation and commit.
- Layer structure.
- Parameter count.
- Activation and normalization choices.
- Presence of residual connections and task embeddings.
- Output-head structure.
- Initialization procedure.
- Every difference between A and B.

Verify that unintended training differences have not entered through separate code paths.

The PDC implementation for each group uses that group's backbone and head structure. Adding auxiliary heads must preserve the definition of its HL-Gauss base.

## 6. Common training configuration

The settings below apply to A, B, and PDC unless a critic-specific target is explicitly described.

| Setting | Value |
|---|---|
| Learning rate | 1e-4 |
| Optimizer | AdamW |
| Weight decay | 1e-4 |
| Adam epsilon | 1.5e-4 |
| Batch size | 256 |
| Updates | Two optimizer updates after each training step following warm-up |
| Initial collection period | 1,600 agent steps |
| Replay capacity | 100,000 transitions |
| Replay sampling | Uniform over valid windows in that run's replay |
| Discount | 0.99 |
| Main-head target horizon | Three steps |
| Target-network update | Polyak rate 0.005 after each optimizer update |
| Bootstrap action selection | Double Q |
| Gradient clipping | Disabled |
| Training reward clipping | Disabled |
| Categorical support | [-10, 10] |
| C51 atoms | 101 |
| HL-Gauss bins | 101 |
| HL-Gauss smoothing | 0.75 bin widths |

Pin optimizer parameters, numerical precision, initialization, and other inherited settings in the resolved configuration. Use the same choices across groups unless the architecture requires a documented difference.

This is a comparison at a shared learning rate. Claims about each method's optimally tuned performance require additional evidence.

### 6.1 Step and update accounting

The first 1,600 agent steps collect experience without optimizer updates. After each subsequent training transition, perform two optimizer updates.

At 1,250,000 steps, this schedule gives 2,496,800 optimizer updates.

Log training transitions, optimizer updates, and replay samples separately. Verify counters at evaluation and recovery boundaries.

Packing several learners on one GPU must preserve each learner's update schedule.

### 6.2 Difference from multi-task replay exposure

In the earlier multi-task study, each joint step generated 26 transitions, one per game. Two updates of batch size 256 sampled across those games.

Here, each step generates one transition in one game. Retaining two updates of batch size 256 gives approximately 26 times the sampled replay transitions per game step.

This convention applies equally to A and B. Document it in the report because it affects historical comparisons with the multi-task study.

Changing this convention requires an explicit protocol amendment. Throughput constraints do not authorize reducing updates or batch size.

### 6.3 Exploration and augmentation

Use epsilon 1.0 for the first 1,600 steps, then decay linearly to 0.01 over the next 5,000 steps. Keep epsilon at 0.01 afterward.

Use the multi-task implementation's random-shift augmentation with padding four. Apply independent shifts to observations and bootstrap observations as in the reference implementation.

Evaluation uses epsilon 0.001 and the reference evaluation preprocessing.

## 7. Environment and terminal handling

Reuse the multi-task environment settings:

- Four stacked 84×84 grayscale frames.
- Frame skip four.
- Pixel-wise maximum over the last two emulator frames.
- Sticky-action probability 0.25.
- Full action space with 18 actions.
- Maximum episode length 27,000 agent steps.
- Zero-padded frame stacks after game resets.
- Reference no-op and fire-reset settings.

Preserve the reference distinction between life loss, game over, and time-limit truncation.

- A life loss ends bootstrapping for that transition. The game continues and the frame stack remains intact.
- Game over ends bootstrapping and resets the environment.
- A time limit is a truncation. Reproduce the reference replay-window exclusions so training does not cross resets or use invalid bootstrap observations.

Record these rules in the resolved configuration and test them explicitly.

Use complete game scores for evaluation. A life loss does not finish an evaluation episode.

## 8. Reward processing and categorical support

### 8.1 Reward normalization

Store raw rewards in replay.

Apply the multi-task study's dynamic normalization at sampling time:

`scaled_reward = raw_reward * 8 / max(running_return_scale, 1)`.

Reuse the reference estimator exactly.

- The running scale tracks the largest absolute discounted return-to-go over completed segments.
- Compute return-to-go from raw rewards with discount 0.99.
- A segment ends at a training terminal or truncation, following the reference implementation.
- Reproduce its startup fallback before the first completed segment.
- Reproduce its treatment of truncated segments.
- Apply the current scale when drawing a replay sample.
- Save and restore normalization state with the learner.

Evaluation must not update the training reward scale.

### 8.2 Why the support is wider than the intended return scale

Normalization targets observed return magnitudes of approximately eight. The categorical support spans [-10, 10].

The extra range provides room for later returns and bootstrapped targets that exceed the running estimate. It reduces boundary projection without guaranteeing that every target fits.

Keep the support at [-10, 10]. Changing it to [-8, 8] would remove the margin and alter categorical resolution and HL-Gauss smoothing in return units.

Measure actual support coverage.

### 8.3 C51

Use 101 equally spaced atoms including both endpoints of [-10, 10]. Atom spacing is 0.2.

Build the three-step distributional target using the target network's distribution and the action selected by the online network's expected values.

Project shifted and discounted probability mass onto the fixed atoms using the reference categorical projection.

### 8.4 HL-Gauss

Use 101 equal bins spanning [-10, 10], with bin centers used to compute expected values.

The bin width is 20/101. Gaussian smoothing has standard deviation `0.75 * 20/101`.

Form the scalar three-step target. Reproduce the reference target clipping and normalization of the Gaussian histogram over the support.

The distinction between C51 atoms and HL-Gauss bins must remain explicit in code and documentation.

## 9. PDC definition

Use one HL-Gauss base and eight C51 level heads.

The base selects actions during training and all required policy evaluations. Bootstrap actions for the auxiliary heads also come from the online base.

- The base uses the same three-step HL-Gauss target as its plain baseline.
- Level 1 uses the one-step scalar target ending in the target base's expected value, encoded with categorical projection onto the C51 atoms.
- Level k, for k greater than one, backs up the target distribution from level k−1 at the next state.
- Every auxiliary head uses 101 atoms on [-10, 10].
- Targets are detached from gradient computation.
- Average each head's cross-entropy over the batch.
- Sum the base loss and eight level losses with weight one each.
- Use one optimizer over the shared network.

Preserve this weighting. Averaging the total over nine heads would change the update magnitude.

Record base loss, each auxiliary loss, and diagnostic gradient norms. Compute diagnostic gradients without introducing extra optimizer updates or changing training randomness.

The required PDC comparison is base-policy performance against plain HL-Gauss using the same network, game, seed, and training horizon.

## 10. Validation and release

Before production runs, write the complete manifest and resolved configurations.

Use targeted tests and short canaries to verify:

1. Correct network and output dimensions.
2. Correct atoms, bins, target encodings, and normalization.
3. Correct terminal and replay-window behavior.
4. Correct three-step targets and PDC recursions.
5. Correct acting head and Double-Q selection.
6. Correct loss reduction and weighting.
7. Correct step, update, and evaluation counters.
8. Independent learner state under packing.
9. Evaluation isolation from training state and randomness.
10. Checkpoint save, restore, and continued training.

For each run family, inspect finite losses, valid categorical probabilities, gradients, actual optimizer updates, evaluation files, memory use, throughput, and recovery.

Canaries establish implementation validity. Their scores must not determine which production seeds are retained.

Launch production runs from the declared initial state after validation. Record any permitted reuse of a canary as production before examining its performance, with evidence that its complete protocol matches.

A material training bug requires identifying affected runs, correcting the implementation, and rerunning the affected experiments. Preserve the invalidated attempt and its explanation in the manifest.

## 11. Compute authorization and scheduling

Use all available compute within the user's current authorized allocation on `general` and `preempt` for this study.

- The planned general allocation is eight GPUs.
- The previous study recorded a preemptible limit of 24 GPUs. Verify the current limit.
- Check account-wide allocations before submitting.
- Respect current GPU, CPU, memory, storage, and QOS limits, including standby allocations.
- Operate this study's jobs and directories. Preserve unrelated work.

Prioritize the 32 main runs on general GPUs. Use preemptible GPUs for PDC.

Schedule both A and B early so comparable checkpoints become available. Keep game–critic comparisons progressing together where practical.

Benchmark one or more learners per GPU and choose packing from measured aggregate throughput, memory use, and host constraints. Sixteen runs require a measured scheduling plan on eight GPUs.

Available compute should remain productive while authorized work is runnable. Record reasons for idle capacity and act on recoverable scheduling or infrastructure problems.

After main training completes, general GPUs may finish PDC, evaluations, and analysis. Release resources when their authorized work is complete.

You may autonomously resubmit this study's jobs, recover from preemption, exclude a demonstrably faulty node, repair dependencies, and use offline logging during service outages.

Use measured throughput to forecast progress. Update forecasts when hardware, packing, or failure rates change.

## 12. Checkpointing and recovery

Write checkpoints atomically to persistent storage.

A recovery checkpoint must include:

- Online and target-network parameters.
- Optimizer state.
- Replay contents and indices.
- Reward-normalization state.
- Random-generator states.
- Training and optimizer counters.
- Exploration state.
- Pending target-construction state where applicable.
- Evaluation completion records.
- Source commit and resolved configuration.

Save at evaluation boundaries and at a measured wall-clock cadence between them that limits preemption loss. Retain at least two validated recovery checkpoints per active run.

Restore emulator and collector state where supported. If the environment cannot be serialized, document the reset on recovery, discard incomplete collector windows safely, and preserve all completed learner state and counters. Record the discontinuity rather than claiming exact trajectory continuation.

Verify recovery using an interrupted canary.

Retain lightweight model checkpoints for evaluation milestones. Rotate redundant full-replay checkpoints belonging to this study after validating their replacements. Preserve prior studies' checkpoints and results.

Checkpoint recovery must not reset completed steps, restart learning-rate or exploration schedules, erase normalization history, or duplicate evaluation records.

A fresh initialization is a new attempt. Label it accordingly and retain the failed attempt's history.

## 13. Evaluation protocol

Evaluate at these training steps:

- 25k, 50k, and every subsequent 25k through 500k.
- 550k, 600k, and every subsequent 50k through 1.25M.

This gives 35 scheduled checkpoints per run.

Use ten complete evaluation episodes per checkpoint, giving 350 required episodes per completed run.

At each checkpoint:

- Finish the updates associated with that training step.
- Evaluate the corresponding frozen model.
- Use epsilon 0.001.
- Use the reference sticky-action, reset, and time-limit settings.
- Keep evaluation environments and random generators separate.
- Exclude evaluation data from replay and training counters.
- Leave training normalization and optimizer state untouched.

Use a predetermined evaluation-seed schedule. Record it and preserve it on retries.

Save each episode's raw score, length, termination reason, evaluation seed, model checkpoint, and configuration identity.

A failed evaluation remains incomplete until retried. Preserve both the failed attempt and its successful replacement. Prevent duplicate episodes from entering summaries.

The principal comparison checkpoints are 100k, 500k, and 1.25M.

## 14. Diagnostics

At scheduled checkpoints, compute reproducible diagnostics from sampled replay windows. Fix and record the sampling procedure and sample count before production analysis.

Use a separate random generator so diagnostics do not alter training samples.

Record the following at each diagnostic checkpoint. Report distributions across sampled states, including the median, 10th and 90th percentiles, and maximum where useful.

### Reward scaling and support

- Reward-normalization scale and its history.
- C51 target mass below and above the support before projection.
- C51 target mean before and after projection.
- Signed and absolute projection-induced mean changes.
- HL-Gauss scalar-target clipping frequency and magnitude.
- Predicted probability mass at the support boundaries.

### Gradients and parameter updates

- Loss for each head.
- Gradient L2 norm for the encoder, torso, and each output head, measured before the optimizer update.
- Gradient RMS within each module to account for differences in parameter count.
- Parameter L2 norm and actual optimizer-update norm per module.
- Update-to-parameter norm ratio per module, with the denominator convention recorded.
- Frequency of nonfinite losses, activations, gradients, parameters, and updates.
- For PDC, separate base-loss and auxiliary-loss gradient norms on shared parameters.
- For PDC, cosine similarity between base and auxiliary gradients, both per level and for their sum. Record zero-norm cases separately.

### Features and activations

- Per-module activation mean, standard deviation, RMS, and fraction of zero activations.
- Per-state L2 norm of the 512-dimensional feature vector.
- Dormant-unit fraction in the final feature layer, using the earlier study's threshold and recording its exact definition.
- Feature effective rank on centered probe features. Define it as the exponential entropy of normalized singular values and record the probe sample count.
- For Group A, activation statistics before and after LayerNorm, and task-embedding norm.

### Predicted values and distributional spread

- Predicted expected values across states and actions.
- Difference between the largest and second-largest predicted action values.
- Predictive standard deviation, interquartile range, and categorical entropy for each head.
- These spread statistics for the acting policy's chosen action and averaged across actions.
- Predicted and target spread on the same replay samples.
- For PDC, each level's mean-value difference from the base, greedy-action disagreement rate, and spread as a function of level.
- Label each head's target semantics when interpreting spread, including HL-Gauss smoothing and PDC horizon.

### Runtime and measurement controls

- Environment steps per second, optimizer updates per second, GPU memory, host memory, and diagnostic runtime.
- Compute training diagnostics on each run's replay. Also compare feature and output statistics on a fixed, shared observation set with documented provenance.
- Use separate diagnostic randomness. Extra gradient measurements must leave optimizer state and training gradients intact.
- Preserve the training normalization state during diagnostics.
- Freeze metric definitions and sampling procedures before comparing results.

Compute C51 coverage from shifted, discounted target atoms before projection. Endpoint occupancy alone is insufficient evidence of truncation.

PDC diagnostics must identify the base and each level separately.

Use each run's own replay to describe its training regime. If comparing diagnostics on a common observation set, report how that set was obtained and distinguish those results from on-replay measurements.

Preserve compact raw diagnostic outputs needed to reproduce report summaries.

## 15. Monitoring and hourly instruction-fidelity review

Establish persistent hourly monitoring at startup. Verify the mechanism, its next execution time, and its ability to resume after session or context resets.

Every hour, inspect actual scheduler state, logs, configurations, checkpoints, and evaluation outputs.

Also perform a review after a restart, material failure, or protocol amendment.

Maintain a timestamped log under `research-artifacts/log/`. Update STATE, CHECKLIST, DECISIONS, HANDOVER, and the current report as appropriate. Commit and push substantive changes.

If monitoring or publication fails, record the gap, restore the mechanism, preserve local updates, and reconcile publication. Keep original timestamps. Mark any unverified interval explicitly.

### 15.1 Required hourly report

Include:

1. Run coverage by group, game, critic, and seed.
2. Completed training steps and evaluation checkpoints.
3. GPU allocation, utilization, packing, queued work, and idle-capacity explanations.
4. Throughput and forecasts against the initial-report deadline and full completion.
5. Failures, preemptions, lost work, checkpoint freshness, and recovery actions.
6. New matched-step results and qualified interpretations.
7. The instruction-fidelity audit below.
8. Concrete actions for the next hour.

### 15.2 Evidence-based audit

| Requirement | Evidence | Status | Impact and recovery |
|---|---|---|---|
| Complete run matrix and fixed seeds | Manifest and job inventory | | |
| Correct architecture and critic | Resolved config and model record | | |
| Correct rewards, normalization, support, and bin count | Config and diagnostic outputs | | |
| Correct learning rate, batch size, and update count | Config and counters | | |
| Preserved 1.25M-step target | Manifest and scheduler plan | | |
| Required evaluations and ten episodes each | Evaluation records | | |
| Eight PDC levels and base-head acting | Config and implementation check | | |
| Productive compute use within quota | Scheduler and utilization | | |
| Valid checkpoints and active recovery | Recovery records | | |
| Hourly monitoring and report deadlines | Timestamps and monitor state | | |
| Claims supported by executed work | Raw results and analysis outputs | | |
| Deviations disclosed and corrected | Decisions and audit trail | | |

Use statuses such as passed, failed, blocked, or unverified. Provide concrete evidence paths or job IDs.

A repeated compliance statement without inspection does not satisfy this requirement.

### 15.3 Handling regressions

Any regression from the user's instructions is a defect.

Examples include dropping a seed, shortening training, reducing evaluation episodes, changing update frequency, weakening validation, abandoning recovery, skipping hourly reviews, or treating preliminary work as complete.

Record:

- The violated requirement.
- When the issue began and was detected.
- Affected runs and artifacts.
- Scientific and operational impact.
- Corrective action and verification.
- Any remaining blocker.

Restore the prescribed behavior autonomously where possible. Disclosure alone does not authorize a changed protocol.

If correction requires a material scope change, request authorization and continue unaffected work. Keep the requirement marked incomplete until it is fulfilled or explicitly amended by the user.

## 16. Initial report and continued execution

Publish the initial report by Friday, November 27, 2026, at 21:00 EST.

The report lives at:

`reports/2026-11-26-debugging-multi-and-single-task-atari/report.md`

Preserve a dated snapshot of the initial report and continue updating the main report afterward.

Use the latest checkpoint completed by all 32 main runs for the complete main comparison. Show later results with their exact partial coverage.

If no common checkpoint exists, state that explicitly and report available evidence without fabricating a complete aggregate.

Include PDC results at matched checkpoints where available, with their coverage identified.

Prepare the report from saved evaluations while training continues. The reporting deadline does not authorize shortened runs, reduced evaluation, or stopped jobs.

The initial report must include current results, learning curves, completed/planned coverage, deviations, limitations, compute use, and a measured completion forecast.

## 17. Analysis and report structure

Organize the report around four concrete questions.

1. Does C51 outperform HL-Gauss in independent single-game agents under the newer training procedure?
2. How does that difference change when the earlier DQN network replaces the newer network?
3. Do support and normalization diagnostics support a plausible explanation for differences from the historical experiments?
4. Do eight C51 level heads improve an HL-Gauss base in single-task training?

Lead with the observed answers and their magnitude. Then explain the controls, evidence, and remaining uncertainty.

### 17.1 Scores and comparisons

Use evaluation scores as the primary outcome.

Compute human-normalized scores using the audited reference table. Verify the corrected Asterix human score of 8503.3.

Show individual seeds and all four games.

For each game, seed, and matched checkpoint, calculate:

- Group A C51 minus Group A HL-Gauss.
- Group B C51 minus Group B HL-Gauss.
- The Group A critic gap minus the Group B critic gap.
- PDC minus plain HL-Gauss within the same network group.

Report aggregate summaries alongside the per-game results. Describe precisely how any IQM or uncertainty interval is calculated.

Ten evaluation episodes measure performance within a trained run. They do not create ten independent training seeds. With two training seeds, qualify uncertain rankings and avoid strong significance claims.

Report throughput separately from score at matched training steps.

### 17.2 Historical comparisons

Where raw evaluation data are available, recompute the previous multi-task results on these same four games at 100k and 500k.

Keep training-return comparisons and evaluation-score comparisons distinct.

Document differences in architecture, reward transformation, atom count, optimization, replay exposure, exploration, target horizon, environment settings, and evaluation.

Historical evidence alone cannot assign the reversal to a single changed factor.

### 17.3 Required presentation

Include:

- Experiment and coverage tables.
- Four per-game learning-curve panels with both seeds visible.
- Matched-step critic-gap summaries at 100k, 500k, and 1.25M.
- PDC comparisons with matched plain HL-Gauss baselines.
- Relevant support and normalization diagnostics.
- A configuration-difference table.
- A deviation and unresolved-issue table.

Use short, direct prose. Explain what each figure establishes and what remains uncertain. State units, seed coverage, training horizon, and evaluation protocol in figure captions.

Keep broader research ideas in a short motivation or future-work paragraph. They are not additional deliverables for the executing agent.

## 18. Artifacts and reproducibility

Keep durable study records under this report directory.

Maintain:

- `research-artifacts/STATE.md`
- `research-artifacts/CHECKLIST.md`
- `research-artifacts/DECISIONS.md`
- `research-artifacts/HANDOVER.md`
- `research-artifacts/IMPLEMENTATION-LOG.md`
- `research-artifacts/log/`
- `research-artifacts/audits/`
- Run configurations and a machine-readable manifest.
- Analysis scripts and compact raw result tables.
- Report figures and reproduction commands.

The manifest must include group, game, critic, seed, attempt, source commit, configuration identity, job IDs, hardware, checkpoint locations, completed steps, evaluation coverage, and status.

Pin each run to an immutable code version. A changed implementation must receive a new recorded identity.

Keep large checkpoints and replay data on persistent compute storage. Commit and push code, configurations, analysis, compact results, figures, audits, and artifact locations.

Provide enough information to reproduce every reported table and figure without manually copying numbers.

## 19. Final audit and completion

The main experiments are complete only when all 32 runs have reached 1.25M steps and all 35 scheduled evaluations per run are valid.

Track the 16 PDC runs separately with the same training and evaluation requirements. You may move PDC experiments to general once the C51 and HL-gauss experiments are done.

A resource blockage is an explicit incomplete status. If main experiments finish while PDC work remains, label the main comparison complete and the supplementary work pending. Continue authorized work.

Before declaring the full study complete:

1. Reconcile the manifest with scheduler records, checkpoints, and evaluation files.
2. Verify the run matrix, seeds, horizons, and all evaluation counts.
3. Recompute report figures and tables from retained raw outputs.
4. Check reported numbers through an independent calculation or review.
5. Verify that all material deviations are visible in the report.
6. Verify that conclusions respect the controlled comparisons.
7. Publish the final report and complete handover.
8. Release study allocations and close monitoring after completion is recorded.

The handover must identify code versions, configurations, result locations, checkpoint locations, reproduction commands, known limitations, and any unresolved work.

Continue autonomously until these conditions are met or a specific hard blocker prevents further authorized progress.

## Amendments

### A1 — 2026-11-26 13:58 EST (owner, chat)
Verbatim: "You may increase the cap to 25MB." Context: the per-experiment harvest cap (`AE_HARVEST_MAX_KB`), raised
from 10 MB to 25 MB so per-state diagnostic files can come back to the laptop. Affects: harvest only. Status:
applied in `slurm-agentic-engineering/config.sh` (`AE_HARVEST_MAX_KB=25600`) at 13:58.

### A2 — 2026-11-26 14:49 EST recorded (owner, chat; received shortly before): evaluation under two sticky-action conditions
Verbatim:
> Keep training sticky actions enabled at probability 0.25 for all A, B, and PDC runs.
>
> At every scheduled evaluation checkpoint, evaluate the same frozen model under both conditions:
>
> - Sticky actions on, probability 0.25.
> - Sticky actions off, probability 0.
>
> Run ten complete episodes per condition. Keep all other evaluation settings identical, including epsilon 0.001.
> Record the condition and evaluation seeds in every result.
>
> Treat sticky-on evaluation as the primary comparison and sticky-off evaluation as a sensitivity test. Report both
> separately.
>
> Backfill missing conditions from saved checkpoints where available. Record any checkpoint that cannot be recovered
> and explain the gap. Preserve existing valid evaluations.
>
> Update the checklist to track both conditions for every run and checkpoint. Update state with completed coverage,
> pending backfills, and the revised evaluation-time forecast. Preserve the training budget and initial-report
> deadline, and verify this amendment in each hourly review.

Effect on §13: each of the 35 checkpoints now has two evaluations (sticky_on primary, sticky_off sensitivity), 10
episodes each: 70 evaluations and 700 episodes per run; 3,360 evaluations for 48 runs. Training is unchanged (sticky
0.25, 1.25M steps). Status at 14:49: no run has started, so no evaluation exists and nothing needs backfill;
dms-core was instructed to implement both conditions, per-condition seeds and bookkeeping, and a backfill entry point
from milestone parameter files. Verified in every hourly review.

### A3 — 2026-11-26 15:27 EST recorded (owner, chat): main runs may use spare preempt GPUs
Question asked: "can main-comparison runs use `preempt` GPUs that PDC leaves free?" Owner answer, verbatim: "Yes."
Effect on §11: PDC keeps first access to `preempt` (Group A PDC first, then Group B PDC). Preempt GPUs that PDC does
not use may run main-comparison runs (Groups A and B), besides the 8 `general` GPUs. Training, evaluation and the
budget are unchanged. Status: to apply in the launch plan (DECISIONS).


### A4 — 2026-11-26 17:22 EST recorded (owner, chat): revised training budgets
Supersedes the 1.25M-step target of §4.3, §6.1 (update count), §13 (schedule), §16, §19 and amendment A2's "35 checkpoints".
Verbatim:
> Amend `project.md`, `STATE.md`, `CHECKLIST.md`, run configurations, and the manifest with these revised training budgets.
>
> ## Training targets
>
> - Group A, including Group A PDC — 250,000 agent steps per run.
> - Group B, including Group B PDC — 10,000,000 agent steps per run.
>
> These replace the previous 1.25M-step targets. Preserve the games, seeds, critic definitions, optimizer settings, and update schedule.
>
> Resume existing runs from validated checkpoints. Preserve optimizer, replay, normalization, random-generator, and counter state. Continue exploration schedules from their current positions.
>
> For runs already beyond the new target, preserve their artifacts and record the overshoot. Use the target-step checkpoint where available.
>
> ## Evaluation
>
> - Group A — every 25k steps through 250k.
> - Group B — retain the existing schedule through 1.25M, then evaluate every 250k through 10M.
> - Evaluate every checkpoint with sticky actions both on and off, ten episodes per condition.
> - Keep training stickiness at 0.25 and evaluation epsilon at 0.001.
>
> Backfill required evaluations from saved checkpoints where possible. Record unavailable checkpoints explicitly.
>
> ## Comparisons and reporting
>
> Use matched checkpoints up to 250k for direct A-versus-B comparisons, emphasizing 100k and 250k.
>
> Report Group B's results beyond 250k as extended-training results. Keep its 10M endpoint separate from the matched-budget architecture comparison.
>
> Keep the initial report deadline at Friday, November 27, 2026, at 21:00 EST. Continue training afterward until the amended targets and evaluations are complete.
>
> ## Forecast and execution
>
> At the measured speeds, approximate training-only times per run are:
>
> | Run family | Target | Estimated time |
> |---|---:|---:|
> | Group B Nature | 10M | 14.5 hours |
> | Group A IMPALA | 250k | 25.3 hours |
> | Group A PDC | 250k | 33.5 hours |
>
> Measure Group B PDC separately. Update forecasts to include evaluations, diagnostics, checkpointing, packing, and preemption.
>
> Verify that every launcher, stopping condition, progress display, completion check, and report uses the amended target. Keep historical records intact and date this amendment.
>
> In the next hourly review, report completed steps, remaining steps, evaluation coverage, and revised finish estimates for every run family.

Resolved effect (orchestrator, 17:22):
| family | runs | target steps | evaluation points | evaluations (× 2 conditions) | episodes per run | optimiser updates at target |
|---|---:|---:|---:|---:|---:|---:|
| A main (hl, c51) | 16 | 250,000 | 10 (25k … 250k, every 25k) | 20 | 200 | 496,800 |
| A PDC | 8 | 250,000 | 10 | 20 | 200 | 496,800 |
| B main (hl, c51) | 16 | 10,000,000 | 70 (35 through 1.25M; every 250k 1.5M … 10M) | 140 | 1,400 | 19,996,800 |
| B PDC | 8 | 10,000,000 | 70 | 140 | 1,400 | 19,996,800 |
Total evaluations: 24 × 20 + 24 × 140 = 3,840 (each 10 episodes). Matched A-vs-B comparison: checkpoints ≤ 250k
(10 shared points), emphasis 100k and 250k; Group B beyond 250k is reported as extended training.
Status at 17:22: no run had started, so there is nothing to resume, no overshoot and nothing to backfill. Applied in
`src/pdc_mta/config.py` (`DMS_EVAL_POINTS`, 70 points; a run keeps the points ≤ its `--steps`), the tests, the recipe
generator `exp/make_dms.py` (`--steps 250000` / `--steps 10000000`) and the manifest `runs.csv`.

### A5 — 2026-11-27 08:22 EST recorded (owner, chat): run order on `general`
Owner's words (replying to my offer "I can give it priority over Group A seed 2 on the next free general GPUs"):
"Please do this — seed 1 for group B and then seed 2 for group A and then seed 2 for group B."
Applied 08:24–08:27 (D12): Group A seed 2 (8 jobs) and Group B seed 2 (8 jobs) moved from `preempt` to `general`
(QOS `normal`, time limit 2 days). Start order is enforced with Slurm `after:` dependencies: each Group A seed-2 job
starts only after all 8 Group B seed-1 jobs have started; each Group B seed-2 job only after all 8 Group A seed-2
jobs have started. PDC stays on `preempt` (original instruction; A first). Supersedes the seed-2 rows of D9/A3.

### A6 — 2026-11-27 08:22 EST recorded (owner, chat): section "Comparison with prior results"
Owner's words:
"Update `project.md`, `STATE.md`, and `CHECKLIST.md` to require a section titled “Comparison with prior results”
immediately after the main results section.

Compare the current A, B, and PDC results with:

- *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL* — https://arxiv.org/abs/2403.03950
- `reports/2026-11-17-pdc-atari/report.md`, incorporating any relevant corrections in its addendum.

Read the relevant paper sections and appendices before comparing. Focus on HL-Gauss versus C51, per-game
performance, learning curves, and available representation or optimization diagnostics. Include PDC comparisons where
corresponding baselines exist.

Provide a compact comparison table covering network, games, training budget, reward processing, categorical support,
update frequency, and evaluation conditions. Distinguish agent steps from emulator frames, training returns from
evaluation scores, and sticky-on from sticky-off evaluation.

Use matched games and training horizons where data permit. Identify agreements, reversals, and plausible
explanations, while stating which differences prevent a causal conclusion. Cite the source figure, table, or artifact
for each numerical comparison and label values estimated from plots.

Use existing results for this analysis. Record missing evidence and uncertainty explicitly, and track this section
through completion in the checklist."
Applies to the initial report and the final report. The section sits directly after "Results" and before
"Historical comparison" (§17.3 presentation list gains this item). No new training runs are implied ("Use existing
results").

### A6a — 2026-11-27 08:41 EST recorded (owner, chat): addition to A6
Owner's words: "In your report, please also state all values / scores from Stop Regressing and Study 1 in comparison to
current results."
Applied: `scripts/prior_compare.py` writes `results/prior_comparison.{md,csv}`: per game, every available paper value
(Fig. C.1 plot estimates as ranges, labelled "est."; aggregate IQM estimates from Fig. 4 / C.2), every study-1 value for
HL-Gauss, C51, MSE and HL-Gauss-base PDC with C51 levels (training return with seed range, and the evaluation read),
study-2 values, and study-3 A and B values at 100k, 250k, 1.25M (study-1 horizon), 10M and the latest point, sticky on
and off separately. The report's "Comparison with prior results" section states these values next to the current
results.

### A7 (2026-11-27 21:03 EST, owner): state the early-lead limitation in the report

Owner's words: "Let's specifically state this in the report", quoting:

> - Early leads don't settle the paper's claim. In the paper's own curves, C51 rises fastest early, and HL-Gauss passes it only after about 40 iterations on Breakout and 90–100 on Asterix.
>   - So "C51 leads at 1M frames" doesn't contradict the paper.
>   - It doesn't test the paper either. The paper's claim concerns late training, which Group A never reaches.

Context: owner concern that Group A's HNS is far below the paper's. Applied in `report.md` "Comparison with prior results" → "What the values show so far" (replaces the earlier "Agreement on early curves" bullet; the study-1 contradiction is kept as its own bullet). Keep this text in every later report version.

### A8 (2026-11-27 21:13 EST, owner): stop all studies; mark this file incorrect

Owner's words: "Please stop al studies for this project and mark project.md as project-incorrect.md. Await my further instructions to start further jobs but keep your hourly reviews running."

Applied 21:13–21:16: all 41 project jobs held (33 pending jobs `ae slurm hold`; 8 running jobs `ae slurm requeuehold`, so they stop now, keep their checkpoints, and start again only on release). ae-watch stopped. This file renamed from `project.md` (git mv). No job may be released or submitted until the owner instructs. Hourly reviews continue.
