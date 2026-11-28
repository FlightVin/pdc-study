updated 2026-11-27 21:16 EST. Stage: STOPPED by owner (A8, 21:13); all 41 jobs held, none running. Await owner instructions before releasing or submitting any job. All 48 runs submitted 18:21–18:48 Thu (manifest.csv); 8 running (A seed 1, general); 40 pending. Amendments A1–A4 in project.md.

## Objective (project.md §3, amended by A4)
Does C51 beat HL-Gauss in independent single-game agents under the multi-task (BRC + DrQ) procedure with the
study-2 IMPALA network (Group A), and does the gap change with the study-1 Nature-DQN network (Group B)? Does an
HL-Gauss base with eight C51 level heads (PDC) beat plain HL-Gauss in each group? 4 games × 2 seeds; 48 runs.
Targets (A4): Group A and A PDC 250k steps (10 evaluation points); Group B and B PDC 10M steps (70 points). Every
point evaluated with sticky 0.25 (primary) and sticky 0 (sensitivity), 10 episodes each (A2). A-vs-B comparison only
at matched checkpoints ≤ 250k (emphasis 100k, 250k); Group B beyond 250k = extended training.

## Owner amendments since A4
- A5 (Fri 08:22): general order B seed 1 → A seed 2 → B seed 2 (D12, applied 08:27). PDC stays on preempt.
- A6 (Fri 08:22): report needs "Comparison with prior results" after Results (paper 2403.03950 + study 1 report and
  addendum); CHECKLIST 4.6.

## Deadlines
- Initial report: done Fri 20:33 EST (`report.md`, `report-initial-2026-11-27.md`). Not a stop point.
- Completion: all 48 runs at their A4 targets, all evaluations valid, final audit.

## Coverage (A4 units)
| family | runs | steps done / target per run | evaluations done / required |
|---|---:|---|---|
| A main | 16 | seed 1: 7 done at 250k, c51-seaquest 236k (21:08 Fri); seed 2: 0 | 158 / 320 (79 per condition) |
| A PDC | 8 | 0 / 250k | 0 / 160 |
| B main | 16 | seed 1: 7 running, 166k–834k (21:08, 162–195 steps/s), 1 pending; seed 2: 0 | 280 / 2,240 |
| B PDC | 8 | 0 / 10M | 0 / 1,120 |
Backfills: none (438/438 pass `scripts/check_evals.py`, 21:08; D13: episodes truncated at the 27,000-step cap are valid). Unrecoverable checkpoints: none.

## Established
- Code: production commits 84fc80c (Breakout A canaries, A PDC Breakout s1) and e2dafb6 (all others). Tests:
  test_dms_core.py 18 passed; test_dms_diag.py 17 + npz test passed. Group B dev canary passed mechanically (D10).
- Bench (L40S, one learner): Nature 191 steps/s; IMPALA 2.75; IMPALA PDC 2.07. Production A: 2.48–2.80 steps/s.
- RTX A6000 runs IMPALA at half speed; Group A excludes it (D11). Checkpoint resume verified (11289775).
- Limits: 8 general, 24 preempt GPUs. Storage 310 G / 500 G (62 %, Fri 17:08).
- Preliminary, A seed 1 only (`results/gap_trajectory.md`, 21:08): C51 > HL-Gauss at 38/39 points sticky on,
  26/39 sticky off (25k–225k). Qbert gap +3,182.5 at 175k → +15.0 at 225k (sticky on). Not a conclusion: one seed; sticky-off sign flips between points.
- B seed 1, matched ≤ 250k (Breakout, Qbert, Seaquest; 21:08): C51 > HL-Gauss at 27/30 points sticky on, 21/30 off: same sign as A.
- Diagnostics: targets inside the support for both critics (HL clip 0); saturation does not explain the C51 lead.
- Study 2 at 500k: C51 ahead on all 4 games (`results/historical.md`). Prior sources favour HL-Gauss (report §Comparison).
- Analysis pipeline: HANDOVER "Analysis" (pull → analyze → diag → prior_compare → gap_table → refresh_report).

## Forecast (measured speeds; no queue delays)
A seed 1: 7 runs ~19:40–20:50 Fri; c51-seaquest ~22:45. 225k complete for all 8 by ~20:00. Then on general (A5/D12):
B seed 1 (~Fri 21:00 → ~Sat 18:00) → A seed 2 (~27 h → ~Sun 21:00) → B seed 2 (~21 h → ~Mon 18:00).
PDC: preempt only, 0 of 16 started since Thu 18:48; A PDC ~35 h per run, B PDC speed unmeasured.

## Decisions (DECISIONS.md)
D1 code base; D2 Group B definition; D3 milestones; D4 diagnostics every point; D6 one learner per process; D8 canary
policy; D9 pool plan after A4; D10 one learner per GPU; D11 no A6000 for Group A; D12 general order (A5).

## Blockers
Owner stop (A8, 21:13): no job may be released or submitted until the owner instructs. `project.md` renamed `project-incorrect.md`.

## Next actions
1. Await owner instructions. Do not release, requeue or submit any job (A8).
2. Hourly reviews continue: verify 0 running and all 41 held; storage; no new evaluations expected.
3. Allowed without new jobs: analysis of existing data, report upkeep, `ae harvest` of the 7 finished A seed-1 runs.
