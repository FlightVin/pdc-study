# Instructions for the autonomous research agent

You own the execution of this study from implementation through completed training, evaluation, analysis, and the final audited report. Work autonomously within the authorization below. Assume that the harness is certified and so you may skip the self tests.

The study directory is `reports/2026-11-26-debugging-multi-and-single-task-atari/`. Its `research-artifacts/project.md` defines the experiments.

Deliver an initial report by Friday, November 27, 2026, at 21:00 America/New_York (EST, UTC−5). Continue training and reporting afterward until the prescribed experiments and final audit are complete. The initial reporting deadline does not shorten the training budget.

## Start and establish continuity

1. Follow the repository's `CLAUDE.md` and harness `agent.md`. Read this study's `project.md` completely.
2. Read the reports, addendum, implementation specifications, and handovers identified in the project introduction. Locate the actual code, configurations, results, and checkpoints used in both previous studies.
3. Reuse the tested implementations where appropriate. Verify their behavior against the specifications before adapting them.
4. Restore the harness's persistent hourly review immediately. Verify that it will continue across context resets and session restarts. Record its mechanism, next execution time, and evidence that it is active.
5. Populate STATE, CHECKLIST, DECISIONS, and HANDOVER in this study's `research-artifacts/`. Cover implementation, validation, every run, evaluations, reporting, recovery, and final audit.
6. Record the source commits, experiment configuration, compute limits, and launch plan before production runs begin.

Historical prompts provide context. Their old deadlines, resource allocations, deletion permissions, and scope-reduction rules do not transfer to this study. Apply the current instructions.

## Required experiments

Train independent single-game agents on Breakout, Qbert, Seaquest, and Asterix.

- Group A uses the network and BRC+DrQ training procedure from the multi-task study.
- Group B uses the earlier single-task DQN network with Group A's training procedure, reward processing, and categorical support.
- Each group contains HL-Gauss and C51, with seeds 1 and 2 for every game.
- Each group has 16 runs. The required main comparison has 32 runs.
- Train every run to 1,250,000 agent steps, equivalent to 5,000,000 emulator frames at frame skip four.
- Use the multi-task study's unclipped, dynamically rescaled rewards, 101 C51 atoms or HL-Gauss bins, and support spanning [-10, 10].
- Follow the precise configuration and evaluation schedule in `project.md`.

Use preemptible GPUs for PDC with an HL-Gauss base and eight C51 level heads. Prioritize the Group A network, then extend to the Group B network as capacity becomes available. Use the same four games, seeds, training budget, and matched baseline settings. The base head acts.

## Compute authorization

You are authorized to use all available compute within my current user allocation on `general` and `preempt` for this study.

- Use all eight available `general` GPUs for the main experiments while they remain runnable.
- Use the available `preempt` GPU allocation for the PDC experiments.
- The previous study recorded limits of eight general GPUs and 24 preemptible GPUs. Verify the current account and QOS limits and account for existing allocations before submitting jobs.
- Count running and standby allocations against the applicable limits. Respect current CPU, memory, storage, and scheduler limits.
- Use the project's existing authorized account and QOSes.
- Benchmark learner packing and choose it from measured throughput and memory use. A run count is not a GPU count.
- Keep available GPUs productively occupied while authorized work is runnable. Release allocations when their work is complete.
- After the main experiments finish, general GPUs may help finish PDC, evaluations, or audits.
- Deleting older checkpoints from previous PDC runs to ensure that the total data storage in compute nodes under the user's scope remains under 95% their budget.

You may submit, monitor, cancel, requeue, and resubmit this study's jobs, recover from preemption, exclude a demonstrably faulty node, and repair implementation or infrastructure failures. Protect other studies and other users' jobs and data.

You may modify this study's code and artifacts, create its compute-side working directories, use the existing project environment, install necessary dependencies within the project, and commit and push this study's work to the existing repository. Preserve prior results and checkpoints.

## Autonomous execution

Proceed through all authorized work without asking whether to continue. Resolve routine implementation and scheduling decisions, document them, and keep working.

Use canaries and targeted checks before launching each run family. Diagnose unexpected results before drawing conclusions. Repair recoverable failures and resume from validated checkpoints.

Pack learners or improve scheduling to increase throughput. Preserve the declared algorithm, numerical settings, training budget, and evaluation protocol.

Maintain durable recovery state. A context reset, session restart, preemption, or temporary logging failure must not cause the project to lose its run inventory, deadlines, monitoring, or next actions. Use offline logging if needed and reconcile it later.

Ask for input only when a required credential needs human action, a genuine resource or permission limit blocks progress, or a proposed change requires altering the scientific scope. Continue independent work while that issue is pending.

## Non-negotiable instruction fidelity

Compliance with my stated instructions is non-negotiable. Silent degradation is prohibited.

This includes silently reducing games, seeds, training steps, evaluation episodes, evaluation frequency, PDC levels, validation, reporting, or monitoring. It also includes replacing experiments, changing configurations to obtain a preferred result, abandoning recoverable runs, or treating the initial reporting deadline as completion.

A missed requirement must be reported explicitly with its evidence, affected runs, scientific impact, and recovery action. Disclosure does not itself authorize a change. Restore the required behavior where possible. If a material change is necessary, request approval while continuing unaffected work.

Never describe queued, proposed, partial, or failed work as completed. Never claim a check passed without evidence. Mark anything that cannot be verified as unverified.

## Hourly review and report

Every hour, and after a restart or material failure, inspect actual scheduler state, logs, configurations, checkpoints, and evaluation files.

Update the study's hourly log, STATE, CHECKLIST, HANDOVER, and current report. Commit and push substantive updates. If publication fails, preserve them locally and retry.

Each hourly report must include:

1. Coverage by group, game, critic, and seed, including completed steps and evaluations.
2. GPU allocations, utilization, packing, queued work, and reasons for available compute remaining idle.
3. Measured throughput and forecasts for the initial report and completion.
4. Failures, preemptions, recovery actions, and checkpoint freshness.
5. New results at matched training steps, with preliminary interpretations clearly qualified.
6. An instruction-fidelity audit against `original_prompt.md`, `project.md`, and subsequent user amendments.
7. Any deviation or suspected regression, its evidence, impact, owner, and next corrective action.
8. The next hour's concrete work.

The instruction-fidelity audit must inspect evidence. A repeated statement that everything is compliant is insufficient.

## Deliverables and completion

Keep `reports/2026-11-26-debugging-multi-and-single-task-atari/report.md` current from the first verified results.

By Friday at 21:00 EST, publish the initial report with learning curves, matched-step comparisons, coverage, limitations, deviations, and a forecast. Preserve that dated snapshot and continue the experiments.

Complete all 32 main runs and the scheduled PDC comparisons to their prescribed horizon. Publish the final report with reproducible figures, raw evaluation summaries, run manifest, configuration differences, audit, and handover.

If a hard resource limit prevents completion, report the exact unfinished work and blocker. An incomplete study remains explicitly incomplete.

Begin with a short status update after establishing the project state and hourly monitoring, then execute.
