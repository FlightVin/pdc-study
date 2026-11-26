updated 2026-11-25 22:38 EST, c51 s1, s2 and hl s1, s2 done at 500k (0.877, 0.847; 0.591, 0.454); reading (a) at 500k applied (PDC s3 ends ≈ 06:45–07:00) (PDC s3 critical: ends ≈ 06:15–06:30): H7 extended to 500k (owner, deadline Thu 09:00); all 8 runs training from 400k checkpoints since 11:00–11:24 (sticky-off c51 from 369k); 400k: c51 0.852, 0.883; hl 0.524, 0.463; sticky-off hl 0.504; finish Thu ≈ 06:30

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
1. Grid done (18 + c51 edge run at 1e-3). Selected: c51 lr 3e-4; pdc-hl-c51, pdc-mse-qr, hl, qr, c51-precond lr 1e-4
   (report 01 §7). Finals: 18 of 18 done (M7 met 11:28) (pdc-hl-c51 base 0.3746/0.3439/0.4458,
   pdc-mse-qr 0.2688/0.2012/0.2187; 47 of 48 level-head scores below base), hl s1–s3 0.2625/0.3020/0.2903, qr s1–s3 0.2740/0.2794/0.2849, c51-precond s1–s3 0.3222/0.3741/0.3474, c51 s1–s3 0.4520/0.5223/0.5242; FINDINGS 10:16–06:23.
   §8.1 analysed (11:32): IQM evaluation HNS c51 (lr 3e-4) 0.493 [0.439, 0.554] above all others; pdc-hl-c51 0.377,
   c51-precond 0.334, hl 0.276, qr 0.270, pdc-mse-qr 0.217. c51's lead may partly be its lr (only anchor at 3e-4). §8.2–8.4 (11:35): bias positive, not growing,
   uneven, unlinked to score; pdc-mse-qr QR levels give 33–40× the base's shared gradient and are miscalibrated (KS 3–6× noise);
   C51 levels closer to calibrated than QR levels, neither within noise. §10 written (13:27: C51 strongest, lr caveat; C51 levels help an HL-Gauss base, +0.101 over hl; QR levels dominate pdc-mse-qr's gradient; pessimism condition met, owner's call). Audit 4 done 17:50 (74 rows; 3 high, 9 medium fixed; §11 partial certification); seed 4: hl done 16:35 (0.3194/0.3236), c51-precond done 17:18 (0.3059/0.3349), qr done 17:26 (0.3079/0.3102), c51 done 17:33 (0.6172/0.5855), pdc-mse-qr since 03:42, pdc-hl-c51 since 04:38 (all six; ends ≈ 16:15–23:45); all 6 diagnostics done (M6 met 05:20). Next general slots (DECISIONS 2026-11-21 06:02):
   seed 4 of all six anchors (upside item 3, DECISIONS 03:27), then seed 5 where it ends before Mon 06:00 (diagnostics: 6 of 6 done 05:20). Last final (c51 s3) Sun ≈ 11:30–12:00; seed 5: pdc-mse-qr (11245243) running on general since 09:17 (ends Mon ≈ 03:15–05:20); hl (11245553) done 19:44 (0.2749/0.2343); qr (11246542) running on general since 16:40 (hl s4 slot); c51-precond (11246543) running on general since 17:18 (c51-precond s4 slot); c51 (11247282) running on general since 17:31 (qr s4 slot); canary (11247288) running on general since 17:40 (c51 s4 slot); c51 (11247282) for the c51-precond s4 slot;
   (review 54). A moved job may be
   recorded PREEMPTED at completion (IMPLEMENTATION-LOG 19:21): verify DONE, cancel, harvest. New watcher label at each re-arm.
2. Part A deep check (H3): done; audited, fixes re-checked; report 00 complete (23:53). M5 met.
3. Diagnostic: 6 of 6 done (M6 met 05:20); analysed in report 01 §9 (05:26): every network overestimates (W1 ≈ mean shift);
   PDC levels learn k-step targets, less well as k grows; C51 levels mostly by excess spread, QR levels mostly by shift (audit 4 A44). W2 / W1 1.03–1.20 (§9).
