updated 2026-11-26 13:05 EST (study start; stamp corrected 13:30 from file mtime). Stage: implementation (I1–I3). No production run submitted.

## Objective (project.md §3)
Does C51 beat HL-Gauss in independent single-game agents under the multi-task (BRC + DrQ) procedure (Group A,
study-2 IMPALA network), and does the gap change with the study-1 Nature-DQN network (Group B)? Does an HL-Gauss
base with eight C51 level heads (PDC) beat plain HL-Gauss in each group? 4 games × 2 critics × 2 seeds × 2 groups =
32 main runs; 16 PDC runs; 1.25M agent steps each; 35 checkpoints, each evaluated with sticky 0.25 (primary) and
sticky 0 (sensitivity), 10 episodes per condition (amendment A2).

## Deadlines
- Initial report: Fri 2026-11-27 21:00 EST (`report.md` + dated snapshot). Not a stop point.
- Completion: all 32 main runs + 16 PDC runs at 1.25M, all 35 evaluations valid, final audit.

## Established
- Limits re-measured 2026-11-26 13:05 (`sacctmgr`): general `normal` 8 GPU / 10 running / 50 submitted;
  `preempt_qos` 24 GPU / 24 / 100; `preempt_cpu_qos` 64 CPU. Unchanged from study 2.
- Storage 2026-11-26 ~13:00: `/data/user_data/$USER` 298 G of 500 G (60 %); study-2 checkpoints 136 G.
  95 % ceiling = 475 G.
- Reuse plan: study-2 trainer `src/pdc_mta` (production commit 224a26c, last code change db4a9b9) for Group A and
  PDC; study-1 Nature-DQN network (`src/pdc_initial/nets.py`, moved at e046b0f) re-implemented for Group B.
- Hourly review: session cron `7 * * * *` (job a9b77d76), created before 13:05 (exact time unrecorded); first fire 13:27. See HANDOVER "Monitoring".

## Evaluation coverage (A2)
- Completed: 0 of 3,360 evaluations (48 runs × 35 checkpoints × 2 conditions). Pending backfills: none (no run has
  started; no single-condition evaluation exists). Unrecoverable: none.
- Evaluation-time forecast (revised for A2): evaluation cost doubles per checkpoint. Study 2 measured 10–33 min per
  26-game evaluation (lockstep to the longest episode); single-game cost per condition is unmeasured. Provisional:
  ≤ 2 × ~5–15 min per checkpoint × 35 = ~6–18 h of evaluation per run on top of training. The dms-core bench will
  replace this.

## Uncertain
- Throughput. Study 2 measured ~7 updates/s for the IMPALA network on an A100 (100k joint steps, 26 games, in
  8.2 h). If that holds single-game, one Group A run needs ~2.5M updates / 7 ≈ 100 GPU-h (≈ 4 days). Group B
  (Nature CNN) should be much faster. The bench (dms-core item 8) replaces these estimates.
- Whether packing helps Group A (likely compute-bound) — measure.

## Decisions (DECISIONS.md)
- D1 implementation in `src/pdc_mta` behind new flags; study-2 defaults unchanged.
- D2 Group B keeps study-1 xavier-uniform init and plain linear heads (its "output-head structure").
- D3 milestone files hold online parameters only (storage).

## Blockers
None.

## Next actions
1. Receive dms-core and dms-diag reports; review diffs; run all tests myself; wire `diag3`.
2. Run the packing bench; fix the packing and pool plan (DECISIONS); write the manifest and exp recipes.
3. Canary per family (A-hl, A-c51, B-hl, B-c51, A-PDC, B-PDC) incl. interrupted-resume canary; then release.
