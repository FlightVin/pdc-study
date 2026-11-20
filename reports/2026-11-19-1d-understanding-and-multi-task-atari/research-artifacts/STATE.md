# STATE — pdc-study, study 2 (updated 2026-11-20 03:00 EST)

## Objective
Two programs, both answers by **Mon 2026-11-23 11:00 EST** (H1, project.md §0.1):
- Phase 1 (1-D sketch): does each critic head learn its state-wise return law (exact W1/W2)? Does the "explorer"
  reading of the professor's note do anything (tasks B, B2)? Due Sun 12:00 (G1).
- Phase 2 (Atari sketch, H1 scope): 26-game DrQ-ε+BRC agent, 6 anchors; lr grid (18 runs); finals 6 × 3 seeds at
  100k; horizon check; value bias; per-state W1/W2 diagnostic on the 6 grid networks. Due Mon 11:00.

## Established (code and infrastructure; no research result yet)
- All code committed and tested: `pdc_wdist`, `pdc_toy1d` (chain, exact GT, 9 learners, Part B explorer),
  `pdc_mta` (anchors vs slow reference, loop 26 tests, net 11), `pdc_mta.diag` (54 tests incl. `load_run`, 3fff4cf).
- Audits 1 and 3: 0 high; 4 + 8 medium resolved (one Dense-512 block; Ḡ before first segment = max(1, max|r|);
  game over at the step cap; Gbar floor 1). Audit 2 (tests): 0 high, 1 medium (generated-config test) fixed 36ba683.
- Canaries (6 anchors, 6,000 steps, L40S): anchors 1–4 2.7 joint steps/s (100k ≈ 10.4 h + evaluations), PDC 2.0
  (≈ 13.7 h); GPU peak 25–32 GB, so one run per GPU. Diagnostic 7,400 agent steps/s with the real network.
- Part A pilot (variant C, 20k/40k updates): GT exact (MC W1 ≤ 0.0018); 7 of 9 learners still falling 7–37 % at
  40k → tabular budget raised to 200k (DECISIONS 02:17). The 40k result is kept as a budget-sensitivity check.

## Uncertain
- GPU budget: grid 100k ≈ 250 GPU-h + finals ≈ 250 + diagnostic ≈ 30 against ≈ 600 general GPU-h (8 GPUs,
  Fri 02:30 – Mon 06:00); needs near-continuous packing unless preempt starts (estimate Sat 11:12).
- Horizon check at high levels: few on-policy windows early in training (share 0.005 at levels ≥ 4 at 6k steps).
- Part A MLP stage: end-point selection metric is noisy (non-monotone curves); investigate before report 00.
- Part B: B4 may fail for a mechanical reason (Q⁰ lock-in), mitigated by the 200-episode warm-up (R15).

## Decisions (and why) — DECISIONS.md
- Grid at 100k (released early); the 50k selection stays available from the same runs (no schedule depends on the
  total steps). PDC grid on general (critical path); anchors 1–4 on preempt, moved to general as slots free.
- Part A on general under E3 (CPU queue gave no start); Part B on the CPU queue (cheap), E3 at 04:29 if no start.

## Blockers
None. Grid released (M2 reached): 6 PDC on general, c51-lr1e-4 on general, 11 on preempt (pending).

## Next actions
1. Move pending preempt grid runs to general as slots free; harvest each grid run at 25k (first evaluation) checks.
2. Harvest p1d-a-tab200 and p1d-a-mlp-C; check convergence and edges; draft report 00 Part A (M3 Fri 24:00).
3. Hourly reviews; E3 check for Part B at 04:29; move pending preempt grid runs to general as slots free.
