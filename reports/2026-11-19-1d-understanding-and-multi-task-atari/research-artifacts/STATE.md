updated 2026-11-26 12:35 EST: STUDY CLOSED (owner). Handover: research-artifacts/HANDOVER.md; next study: reports/2026-11-26-debugging-multi-and-single-task-atari/. H7 complete (8 runs at 500k, owner deadline Thu 09:00 met). Pooled IQM at 500k: C51 (lr 1e-4) 0.859, PDC 0.649, HL-Gauss 0.515. (a) C51 lead grows (+0.161 → +0.344); (b) PDC gain over HL holds (+0.125 → +0.134), with selection bias; (c) sticky off: C51 still leads (+0.394, 1 seed). Report 01 §9 written and audited (audit 6). No jobs running.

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
- Part A tabular at 200k (p1d-a-tab200; report 00 §6): GT MC passes for all variants (T on the [−10, 10] clipped
  rule added after the unclipped check, 20/20). D is learned exactly. A4 holds (MSE W1 = MAD within 0.0015); A2 holds for C51 and κ 0.01 QR levels,
  not κ 1 QR levels; κ 1 leaves a large QR floor (0.22–0.75), κ 0.01 removes most of it. A6 (control, 10 seeds): QR beats MSE in mean error in S, G, T; C51 only in T; both categorical heads worse in S.
- Rollout check (P1.7): at K = 100 the rollout W1 (0.024–0.50) ≥ learned-head errors in G, T: the Atari diagnostic
  at K = 100 resolves only large shape errors.
- Part B — SUPERSEDED FOR NOW (owner H3, 19:10; report 00 marked, text kept). Certified readings: Q⁰ lock-in to the first reward; commitment only at N 10 (oracle
  k 8; learned k 2 at T 0.2); learned levels carry spread the exact law lacks: 0.6–4.6 atom spacings below one spacing, and +18–86 % over the
  exact gap at p = 0.7 (B1 not supported; G1 audit).
- Report 01 analysis package (fbe7b88, 10 tests pass on Babel). Logging fix for fresh restarts (b362505).

## Uncertain
- GPU budget: finals ≈ 250 GPU-h + diagnostic ≈ 30 from Fri evening on 8 general GPUs; all 18 grid runs run (10 on preempt)
  after 3 early preemptions in 10 starts (one by our own general move: IMPLEMENTATION-LOG 06:26).
- Evaluation 10–33 min (lockstep to the longest episode; FINDINGS 06:11, 12:28); PDC finals wall raised to 30 h.
  Horizon check at 25k: 21–26 of 26 games have ≥ 20 kept windows at every level.
- Phase 1 closed: report 00 audited (97 rows), fixes re-verified, G1 certified 09:10 (two days early).
- MLP stage: selection noise; the bimodal setting (PDC MSE+QR L4, κ 0.01) is a step-size effect (15/40 seeds fail at
  R5, 0/40 at the lower step; report 00 §6.7).
- Part A deep check (H3) DONE and audited; report 00 complete (§6.7; §6.2/§9 "upper bound" statement corrected, FINDINGS 23:20): V1–V3 pass; V4 corrected 2 statements; MSE errs by
  representation, HL-Gauss and QR κ 1 at their fixed points, C51 by optimisation noise; MLP bimodality = step size.

## Decisions (and why) — DECISIONS.md
- Grid at 100k (released early); the 50k selection stays available from the same runs (no schedule depends on the
  total steps). PDC grid on general (critical path); anchors 1–4 on preempt, moved to general as slots free.
- Phase 1 CPU work on general under E3 (CPU queue gave no start): Part A (done), Part B m2 running, m13 and the
  MLP κ 0.01 control held in the same slot; then the slot goes to the grid (DECISIONS 04:28).

## Owner H6 (2026-11-22 20:00): explain why recipes win or lose, by Mon 11:00
- Q1 (does C51's distributional target give a richer training signal?): lr-1e-4 ladder hl | twohot (anchor 7: C51 head,
  scalar target) | c51, seeds 1–3, 100k (75k fallback); readings fixed in DECISIONS 20:05. Plus torso srank/dormant.
- Q2 (why do pdc-hl-c51 level heads act poorly?): run_qa, true Q(s, a) for 18 actions vs every head (all heads
  estimate Q of the base's greedy policy). Extra seeds cancelled 20:03 (owner); 15 final-network diagnostics held.
- Q2 so far (2 seeds, FINDINGS 22:46, 23:19): at base states, level heads' one-step choices are as good as the base's;
  no head beats a random action clearly (heads do not rank actions; noise check rules out a measurement artefact).
  Head-follow s1 (FINDINGS 00:09): yes, the gap builds up over several steps (L1 −0.23, 22/26 games; lives lost sooner).
  Three seeds: L1 worst in each; head-follow loss tracks the evaluation gap (Spearman 0.76, 24 heads; FINDINGS 01:03).
  Switch rate: dithering explains part of L1/L2 only (FINDINGS 01:50). Report 01 §12 written.
- Q1 (FINDINGS 02:26–08:10): twohot = hl < c51 at 50k, 75k, 100k (twohot 100k 2/3 seeds). At 100k c51(1e-4) − hl +0.166
  [+0.113, +0.216]; lr adds +0.052 [−0.018, +0.125]: the distributional backup gives ~3/4 of c51's lead.
- Torso: C51 recipe → lower srank (432–456 vs 496–497), dormant 6–16 % vs 0 %; halved norm only at lr 3e-4. Twohot torso pending.
- Report 01 §12 written; audit 5 (§12) done 08:10, bootstrap-independence defect fixed, no conclusion changed.
- Existing finals: pdc-hl-c51 − hl is +0.019 [−0.006, +0.048] at 50k and +0.101 at 100k: the PDC gain comes late.

## Blockers
None.

## Next actions
1. All planned work is done: M1–M9 met; H6 done; H7 done (report 01 §9, audit 6). No jobs run. Earlier next-action
   details (grid, finals, diagnostics) are in FINDINGS and log/2026-11.md.
2. Wait for the owner. Open questions from report 01 §8 and §9: does representation compression cause C51's gain;
   do QR levels harm a squared-error base; why do level heads drift; does the PDC gain hold with unselected seeds.
