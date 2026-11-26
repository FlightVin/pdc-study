updated 2026-11-26 17:25 EST. Stage: validation and launch. No production run submitted. Amendments A1–A4 in project.md.

## Objective (project.md §3, amended by A4)
Does C51 beat HL-Gauss in independent single-game agents under the multi-task (BRC + DrQ) procedure with the
study-2 IMPALA network (Group A), and does the gap change with the study-1 Nature-DQN network (Group B)? Does an
HL-Gauss base with eight C51 level heads (PDC) beat plain HL-Gauss in each group? 4 games × 2 seeds; 48 runs.
Targets (A4): Group A and A PDC 250k steps (10 evaluation points); Group B and B PDC 10M steps (70 points). Every
point evaluated with sticky 0.25 (primary) and sticky 0 (sensitivity), 10 episodes each (A2). A-vs-B comparison only
at matched checkpoints ≤ 250k (emphasis 100k, 250k); Group B beyond 250k = extended training.

## Deadlines
- Initial report: Fri 2026-11-27 21:00 EST (`report.md` + dated snapshot). Not a stop point.
- Completion: all 48 runs at their A4 targets, all evaluations valid, final audit.

## Coverage (A4 units)
| family | runs | steps done / target per run | evaluations done / required |
|---|---:|---|---|
| A main | 16 | 0 / 250k | 0 / 320 |
| A PDC | 8 | 0 / 250k | 0 / 160 |
| B main | 16 | 0 / 10M | 0 / 2,240 |
| B PDC | 8 | 0 / 10M | 0 / 1,120 |
Pending backfills: none (no run started). Unrecoverable checkpoints: none.

## Established
- Code: dms-core + dms-diag done (CHECKLIST 1.1–1.2); A4 schedule change applied 17:22 (config + tests), its test
  re-run pending. Bench (L40S, K=1): Nature 191 steps/s; IMPALA 2.75; IMPALA PDC 2.07. vmap packing lowers
  throughput → one learner per process (D6).
- Limits unchanged (8 general, 24 preempt GPUs). Storage 298 G / 500 G (~13:00).
- Hourly review: session cron, minute 7 (HANDOVER "Monitoring").

## Forecast (training + evaluation, before preemption losses; revised for A4)
| family | training (bench) | evaluation (2 conditions) | total per run |
|---|---|---|---|
| A main | 25.3 h | 10 points × ≤ 330 s ≈ ≤ 1 h | ~26–27 h |
| A PDC | 33.5 h | ≤ 1 h | ~35 h |
| B main | 14.5 h at K=1; 4 processes per GPU unmeasured | 70 points × ≤ 330 s ≈ ≤ 6.4 h | ~15–21 h if sharing does not slow it |
| B PDC | unmeasured (measure on its first job) | ≤ 6.4 h | unknown |
Launch ~18:00 Thu → A main seed 1 (general) ready ~Fri 20:00–21:00, at the report deadline edge. A seed 2, PDC and
B on preempt depend on queue starts (unmeasured).

## Decisions (DECISIONS.md)
D1 code base; D2 Group B definition; D3 milestones; D4 diagnostics at every point; D6 one learner per process;
D7 pool plan (superseded by D9 after A4); D8 canary policy; D9 pool plan after A4.

## Blockers
None.

## Next actions
1. Re-run `tests/pmt/test_dms_core.py` with the A4 schedule; commit and push; record the production commit.
2. Submit canaries (A hl/c51/pdc Breakout s1, B main Breakout); check; release the rest in D9 order.
3. Hourly review: per family completed/remaining steps, evaluation coverage, revised finish (A4 request).
