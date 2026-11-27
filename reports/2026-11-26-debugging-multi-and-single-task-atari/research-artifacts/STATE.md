updated 2026-11-27 16:08 EST. Stage: production. All 48 runs submitted 18:21–18:48 Thu (manifest.csv); 8 running (A seed 1, general); 40 pending. Amendments A1–A4 in project.md.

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
- Initial report: Fri 2026-11-27 21:00 EST (`report.md` + dated snapshot). Not a stop point.
- Completion: all 48 runs at their A4 targets, all evaluations valid, final audit.

## Coverage (A4 units)
| family | runs | steps done / target per run | evaluations done / required |
|---|---:|---|---|
| A main | 16 | seed 1: 191k–215k / 250k (16:08 Fri); seed 2: 0 | 126 / 320 (63 per condition) |
| A PDC | 8 | 0 / 250k | 0 / 160 |
| B main | 16 | 0 / 10M | 0 / 2,240 |
| B PDC | 8 | 0 / 10M | 0 / 1,120 |
Pending backfills: none (92/92 evaluations pass `scripts/check_evals.py`, 10:08). Unrecoverable checkpoints: none.

## Established
- Code: production commits 84fc80c (Breakout A canaries + A PDC Breakout s1) and e2dafb6 (all others; adds the
  diag .npz redirect). Tests: test_dms_core.py 18 passed (18:20, A4 code); test_dms_diag.py 17 passed (15:36) + new
  npz test passed (18:41). Group B dev canary (4 learners, interrupt + resume) passed mechanically (D10).
- Group A canaries (11289630/1): finite losses; updates 2,800 at step 3,000 = 2·(3,000−1,600); c51 2.71 steps/s;
  resolved evaluation points 25k…250k (10). Bench (L40S, K=1): Nature 191 steps/s; IMPALA 2.75; IMPALA PDC 2.07. vmap packing lowers
  throughput → one learner per process (D6).
- Limits unchanged (8 general, 24 preempt GPUs). Storage 308 G / 500 G (62 %, Fri 08:08).
- RTX A6000 runs IMPALA at 1.43 steps/s (half of L40S); Group A excludes it (D11). Recovery resume verified on a
  production run (11289775, 20:27: step 9,154, updates 15,108).
- Hourly review: session cron, minute 7 (HANDOVER "Monitoring").
- Analysis tools (laptop, on pulled distillates): `scripts/pull_results.sh`, `analyze.py` (coverage, scores, gaps,
  figures), `diag_summary.py`, `historical.py`; `check_evals.py` runs on Babel. Draft `report.md` skeleton exists.
- Preliminary A seed 1 at 100k, C51 − HL-Gauss (sticky on / off): Breakout +3.4 / +2.9; Qbert +57.5 / −2.5;
  Seaquest +116 / −38; Asterix +430 / +70 (`results/gaps.md`). One seed; not a conclusion.
  Trajectory 25k–200k (`results/gap_trajectory.md`, 16:08): C51 > HL-Gauss at 30/31 points sticky on, 21/31 sticky off.
  Diagnostics: targets inside the support for both critics (HL clip 0); saturation does not explain the C51 lead. Study 2 at 500k: C51 ahead on all 4 games (`results/historical.md`).

## Forecast (training + evaluation, before preemption losses; revised for A4)
| family | training (bench) | evaluation (2 conditions) | total per run |
|---|---|---|---|
| A main | 25.3 h | 10 points × ≤ 330 s ≈ ≤ 1 h | ~26–27 h |
| A PDC | 33.5 h | ≤ 1 h | ~35 h |
| B main | 14.5 h (one learner per GPU, D10) | 70 points × ≤ 330 s ≈ ≤ 6.4 h | ~15–21 h after start |
| B PDC | unmeasured (measure on its first job) | ≤ 6.4 h | unknown |
A seed 1 (2.50–2.79 steps/s) → ready ~Fri 20:00–22:00; c51-seaquest ~23:30. At the 21:00 deadline some 250k evaluations may be missing. B seed 1 then runs
on general (~15–21 h → ~Sat evening). Order on general (A5/D12): B seed 1 (~Fri 21:00 → ~Sat 18:00) → A seed 2 (~27 h → ~Sun 21:00) → B seed 2
(~21 h → ~Mon 18:00); estimates from measured speeds, no queue delays assumed. PDC: preempt only (0 started).

## Decisions (DECISIONS.md)
D11 no A6000 for Group A. D10 one learner per GPU for every family (4 Nature processes per GPU gave no aggregate gain). D1 code base; D2 Group B definition; D3 milestones; D4 diagnostics at every point; D6 one learner per process;
D7 pool plan (superseded by D9 after A4); D8 canary policy; D9 pool plan after A4.

## Blockers
None.

## Next actions
1. Verify each new evaluation point (125k due ~08:30–10:00); re-pull and re-run analysis each review.
2. Watch preempt starts (32 pending at 18:48); A PDC Breakout s1 is the PDC-A canary; B PDC first job measures
   B PDC speed. B seed 1 takes general when A seed 1 ends (~Fri 20:30–Sat 00:30). Preempt: 0 of 32 started (Fri 05:09).
3. Initial report Fri 21:00: fill report.md from results/, snapshot report-initial-2026-11-27.md.
4. Hourly review: per family completed/remaining steps, evaluation coverage, revised finish (A4 request).
