# Execute the new single-task Atari reward-rescaling study

Read project.md fully and execute it autonomously through validated training,
evaluation, analysis, and the final report.

This is a fresh study replacing the stopped Study 3. The project specification
and this prompt supersede the earlier study's plans.

## Fixed decisions

- Four games: Breakout, Qbert, Seaquest, Asterix.
- Two methods: C51 and HL-Gauss.
- Two training seeds per game/method: 1 and 2.
- Exactly 16 production runs.
- Exactly 10 million training agent steps per run, including warm-up.
- Unclipped rewards with Study 2's dynamic normalization for every run.
- Follow the Stop Regressing single-task classification recipe otherwise,
  subject to the explicit settings and documented reconstruction choices
  in project.md.
- No clipped-reward baseline reruns.
- No PDC, multi-task training, IMPALA, BRC, DrQ, extra heads, or scope expansion.
- Train with sticky probability 0.25. Evaluate with sticky probabilities
  0.25 and 0, using the project schedule.
- Use the full available compute allocation under my user budget, across
  general and preemptible resources, within scheduler rules.

## Start from fresh code and state

I previously instructed cancellation of the old Study 3 jobs and cleanup
of its logs, state, checklist, results, and remote checkpoints.

Verify that this cleanup and cancellation are complete within the old
study's exact scope. Do not repeat broad deletion commands or affect other
studies. Create a distinct namespace for the new jobs and artifacts.

Write the implementation from scratch in a new package.

Do not import, copy, adapt, execute, or depend on src/pdc_mta or its training
code, wrappers, replay, normalizer, configurations, or checkpoints.

You may read prior reports and research artifacts, inspect upstream Dopamine
as a behavioral reference, use standard dependencies, and use the existing
compute harness without changing its compute-management semantics.

Keep code and dated research artifacts in pdc-study. Follow the existing
dated report/research-artifacts layout.

## Begin work and proceed without routine permission requests

This prompt authorizes preparation, test jobs, performance benchmarks,
production submission, evaluation, preemption recovery, analysis, and reporting
for the specified study.

It lifts the previous launch hold for this new study after the project
validation gates pass. It does not authorize restarting the old study.

Do not stop after producing a plan. Work through implementation and validation,
then launch the valid production matrix and continue to completion.

Resolve routine engineering decisions yourself. Ask only when an unresolved
material choice would change the experiment or contradict my instructions.
State the exact issue, evidence, and recommended resolution. Continue
independent authorized work while waiting.

Do not claim exact reproduction where the available sources establish only
a reconstruction. Audit the Study 2 normalization contract and the paper's
HL-Gauss target handling before affected production launches.

## Optimize extensively

I want substantial, persistent optimization effort.

Profile the complete system and test many relevant improvements. Small-batch
training may be dominated by environment, dispatch, transfer, replay, or
synchronization overhead. Investigate those bottlenecks rather than assuming
the GPU kernel is the limiting factor.

Keep an optimization log with hypotheses, representative benchmarks, repeated
measurements, correctness evidence, rejected approaches, and adopted changes.

Optimize end-to-end work, including diagnostics, evaluation, checkpointing,
and recovery. Use general and preemptible capacity efficiently, including
packing independent runs where measured beneficial.

Do not change the experiment to obtain speed. Preserve batch size, replay
exposure, update order and frequency, targets, reward processing, architecture,
precision, and evaluation coverage.

Continue useful optimization alongside validated production work. Do not
delay all training indefinitely for speculative tuning, and do not deploy
unvalidated optimizations into production.

## Perform four explicit preflight passes

Before full production launch, complete and document:

1. Scope and instruction fidelity.
2. Algorithm and implementation correctness.
3. Measurement, evaluation, and interruption recovery.
4. Performance and launch readiness.

Use the detailed checks in project.md. Record evidence, not just checked boxes.

## Start durable review cycles immediately

Set up and verify:

- Hourly operational and instruction-fidelity reviews.
- Two-hourly deeper scientific and engineering reviews.

The deeper review must step back, reread the instructions, inspect actual
configurations and artifacts, trace the learning pipeline, and look for
regressions. It must not be a renamed heartbeat.

Use the existing harness's durable scheduling mechanism. Record task IDs,
last execution, next due time, and failures. Avoid duplicate review tasks.

Maintain accurate state.md, checklist.md, decisions, reviews, and handovers.
Every handover must state the study identity, fixed scope, source assumptions,
run progress, active jobs, review schedules, incidents, blockers, and next
concrete actions.

## Instruction fidelity is non-negotiable

**Silent degradation is not allowed.**

Do not silently reduce the run count, training horizon, evaluations,
diagnostics, validation, recovery guarantees, optimization effort, or review
coverage. Do not substitute easier algorithms or revive obsolete assumptions.

**Audit these obligations in every hourly review.**

When a discrepancy appears, disclose it, identify affected work, preserve
evidence, pause invalid work where necessary, and fix it with validation.
Continue unaffected work. Never conceal a failed run or retain only favorable
results after a bug.

## Finish with evidence

Complete all 16 runs and required evaluations. Write the report around the
actual observations and their limits.

After the main results, compare with Stop Regressing and the earlier
2026-11-17 single-task report. Clearly identify differences in reward
processing, implementation, budget, and evaluation. Do not claim a controlled
reward-processing effect without a new matched baseline.

Deliver reproducible figures and tables, configurations, manifests,
diagnostics, optimization evidence, verified final checkpoints, and a final
handover.

Run the final four-pass audit. Close review schedules only when the work is
complete or I instruct you to stop.

Start now by reading project.md, verifying the old study is stopped,
establishing the new study namespace, starting the review cycles, and
performing the source audit and fresh implementation.