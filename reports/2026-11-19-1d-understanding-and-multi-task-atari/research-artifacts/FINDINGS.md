# FINDINGS — append-only durable results

<!-- `ae harvest` appends one line per harvested experiment. Add a dated entry for every durable
     conclusion, with the evidence (result path, numbers, SE) and how it was verified. Correct an
     entry by appending a dated CORRECTION; never edit history silently. -->
- 2026-11-19 23:53 [verification, not a research result] Variant T GT vs 10⁶ Monte Carlo episodes per state, both
  clipped to [−10, 10]: W1 0.0017–0.0066 (all 20 states ≤ 0.005 + 3·SE, SE 0.0005–0.0022); MC-vs-MC baseline
  0.0023–0.0074. Script scripts/study2/t_mc_check.py at aa480ed+; run on standby 11219885 (devrun). Unit tests at
  aa480ed: C, S, G pass the unclipped rule at n = 2×10⁵ (max W1 0.0027 / 0.0026 / 0.0052).
- 2026-11-20  **pmt-canary-hl**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220966  results=slurm-agentic-engineering/results/pmt-canary-hl/
- 2026-11-20  **pmt-canary-c51**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220967  results=slurm-agentic-engineering/results/pmt-canary-c51/
- 2026-11-20  **pmt-canary-qr**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220968  results=slurm-agentic-engineering/results/pmt-canary-qr/
- 2026-11-20  **pmt-canary-c51-precond**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220969  results=slurm-agentic-engineering/results/pmt-canary-c51-precond/
- 2026-11-20  **p1d-a-tabg-C**  COMPLETED  sha=91967f9d80f7d0337719b9ed4dbac0d182532c1b  job=11221390  results=slurm-agentic-engineering/results/p1d-a-tabg-C/
- 2026-11-20  **pmt-canary-pdc-hl-c51**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220971  results=slurm-agentic-engineering/results/pmt-canary-pdc-hl-c51/
- 2026-11-20  **pmt-canary-pdc-mse-qr**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220972  results=slurm-agentic-engineering/results/pmt-canary-pdc-mse-qr/
- 2026-11-20  **p1d-a-mlp-C**  COMPLETED  sha=8ff0f054732f738bbc8af5b5763280820a6ef074  job=11221653  results=slurm-agentic-engineering/results/p1d-a-mlp-C/
- 2026-11-20  **p1d-a-tab200**  COMPLETED  sha=7447e410a2c7840987a4eca076fcb46545052803  job=11221576  results=slurm-agentic-engineering/results/p1d-a-tab200/
- 2026-11-20 04:37 **p1d-a-tab200 (Part A tabular, 5 variants × 9 learners + κ 0.01 control for 3 QR learners;
  sweep 200k, R7 one extension to 400k; 10 reporting seeds).** Selection-metric level only; per-head and per-state
  analysis and the 0.9T→T convergence check at 400k are pending (they need the npz on compute).
  (1) GT MC check (10⁶ episodes): C, D, S, G pass 20/20 (max W1 0.0018, 0, 0.0014, 0.0029); T unclipped 18/20 as
  expected (DECISIONS 23:53; clipped check to rerun). (2) R7 extension to 400k triggered for C 6/12, S 7/12,
  G 10/12, T 0/12 runs; D triggers only at numerical zero (metric ≤ 3e-5 for all learners: D is learned exactly).
  (3) Step size still at the grid edge after the extension: MSE on G and T (low edge, 9.8e-4); D only at numerical
  zero. (4) Quantile Huber κ: κ 0.01 lowers the QR metric from 0.247 → 0.019 (C), 0.223 → 0.018 (S),
  0.461 → 0.038 (G), 0.753 → 0.302 (T); same direction for pdc_mseqr L4/L8 (C 0.069 → 0.011, 0.122 → 0.017).
- 2026-11-20  **p1d-b-m2**  COMPLETED  sha=8ff0f054732f738bbc8af5b5763280820a6ef074  job=11221702  results=slurm-agentic-engineering/results/p1d-b-m2/
- 2026-11-20  **p1d-b-m13**  COMPLETED  sha=8ff0f054732f738bbc8af5b5763280820a6ef074  job=11221703  results=slurm-agentic-engineering/results/p1d-b-m13/
- 2026-11-20  **p1d-ab-analyze**  FAILED  sha=7b21caa85922a160f4e97cfa1aded369128f9cc9  job=11222806  results=slurm-agentic-engineering/results/p1d-ab-analyze/
- 2026-11-20  **p1d-a-mlp-C-k001g**  COMPLETED  sha=31c30f0e9a9243655f1c84860904536b949176c4  job=11222923  results=slurm-agentic-engineering/results/p1d-a-mlp-C-k001g/
- 2026-11-20  **p1d-a-mlp-C-k001**  CANCELLED by 6010497  sha=99a05e2374659d37360c094de941fa1eff5f9353  job=11222002  results=slurm-agentic-engineering/results/p1d-a-mlp-C-k001/
- 2026-11-20  **p1d-a-rollout**  COMPLETED  sha=eba7ed5f46f61854bf6b53b312c7f26675ac3025  job=11222985  results=slurm-agentic-engineering/results/p1d-a-rollout/
- 2026-11-20 05:32 **Part A rollout check (p1d-a-rollout, job 11222985, commit eba7ed5; final).** W1 (state mean, 10
  seeds) of a K-rollout empirical law to the exact GT at K = 25 / 100 / 400: C 0.062 / 0.027 / 0.013; S 0.057 / 0.024 /
  0.014; G 0.281 / 0.141 / 0.073; T 0.837 / 0.504 / 0.291; D 0. 1/√K scaling for C, S, G (ratios 1.7–2.3), slower for
  T (1.7). At K = 100 the rollout error matches the learned C51 errors in C, S and exceeds them in G, T: a K = 100
  diagnostic resolves only large shape errors.
- 2026-11-20 05:32 **MLP κ 0.01 control (p1d-a-mlp-C-k001g, job 11222923; final).** Selection metric (10 seeds): QR
  0.0089 (κ 1: ≈ 0.27), PDC MSE+QR L8 0.0076, L4 0.065 with bimodal seeds (4/10 ≈ 0.15; 6/10 0.003–0.008) at a step
  size next to an unstable one.
- 2026-11-20 05:33 **Part B (p1d-ab-analyze partB_summary.md; final for the registered runs).** m1 reproduces §4.5
  exactly (N 10, 20); learned gap follows the exact gap above one atom spacing, floors at 0.006–0.020 below it. m2:
  commitment only at N 10 (oracle k 8 all T, success 0.20–0.40; learned k 2 at T 0.2, 0.23); none at N 20, 40. m3:
  lock-in to the safe path (exploiter coin share 0.03 B2a); oracle k 4 0.37 [0.30, 0.44] B2a, 0.18 B2b; learned
  falls with k (0.39, 0.19, 0.07); actions-only = exploiter. Readings in report 00 §7–§8 (provisional).
- 2026-11-20  **p1d-a-reading**  COMPLETED  sha=170c08f4ea17a5b233503682b31801faee715bcf  job=11223049  results=slurm-agentic-engineering/results/p1d-a-reading/
- 2026-11-20 05:58 **Part A reading checks and MLP step-size robustness (p1d-a-reading, job 11223049, commit 170c08f;
  final).** A4: MSE W1 = MAD within 0.0015 in all variants. A2 (C): learned levels match γ^(10−s) / 0 within 0.099
  (C51 levels; worst at the coin state) and 0.044 (κ 0.01 QR levels); κ 1 QR levels miss by up to 0.62. A6: at each
  method's own best step size for the mean (3 seeds, many at the grid's low edge) QR beats MSE in C, S, T; MLP: away
  from a stability edge the neighbouring step sizes change results by about ±30 % and keep the learner order; PDC
  MSE+QR L4 κ 0.01 is stable at the lower neighbour (0.0058) and bimodal at the R5 choice (0.065). Report 00 §6.3–6.5.
- 2026-11-20 06:11 [verification, not a result] **Grid evaluation cost and horizon-check coverage at 25k (from the
  cluster files of two running grid runs).** c51-lr1e-4: evaluation 1,737 s, 1 episode truncated at 27,000 steps.
  pdc-hl-c51-lr1e-4: evaluation 1,833 s + horizon check 120 s (5 truncated). Horizon check (pdc-hl-c51-lr1e-4,
  2,000 probe windows per game): games with ≥ 20 kept windows at levels L1–L8: 26, 26, 26, 26, 25, 24, 21, 21 of 26;
  median kept windows 2000, 251, 137, 95, 62, 52, 44, 36; median KS 0.034 → 0.195 (rising with the level). The early
  worry (share 0.005 at levels ≥ 4 at 6k steps) does not hold at 25k.
- 2026-11-20  **p1d-a-a6**  COMPLETED  sha=bf4433a02a28c04ec87ab669421b08b83c7a5429  job=11223696  results=slurm-agentic-engineering/results/p1d-a-a6/
- 2026-11-20 07:48 **A6 control (p1d-a-a6, 11223696, bf4433a; final).** Step size chosen by mean error on seeds 0–2
  (8 values in a lower range, none at an edge), 10 reporting seeds, 200,000 updates. Mean error vs MSE (ratio; 95 %
  bootstrap intervals, per method): QR better in S, G, T at κ 1 (0.54, 0.42, 0.18) and κ 0.01 (0.60, 0.47, 0.19);
  C51 worse in S (1.81), within noise in G (0.89), better in T (0.64); preconditioned C51 worse in S (1.54), within
  noise in G (0.93) and T (0.83). Literature (each vs TD): S QR better, C51/PC51 about equal; G all better; T all
  better. A6: supported for QR; not for C51/PC51 in S; undecided for both in G and PC51 in T. Mean-optimal step size
  ≈ 4× (C51), 13–70× (PC51), 370–1,900× (QR κ 1) below R5's W1 choice; at it PC51's W1 exceeds MSE's in C and T.
  Table: report 00 §6.3; data research-artifacts/results/a6_control_cells.json.
- 2026-11-20  **pmt-diag-canary**  COMPLETED  sha=0a5d3cf90a1b89fe7ad0245b9b34978e3daf3c30  job=11224087  results=slurm-agentic-engineering/results/pmt-diag-canary/
- 2026-11-20 08:38 **Diagnostic canary (pmt-diag-canary, 11224087, 0a5d3cf; pipeline check, not a result).** Full H1 size
  on one game per network, live grid checkpoints, L40S, 16 workers: anchor 5 (pdc-hl-c51-lr1e-4 at 40k, Breakout)
  985,691 agent steps in 108.6 s (9,074/s), state collection 4.5 s; anchor 3 (qr-lr3e-4 at 30k, Seaquest) 1,339,860
  in 142.8 s (9,385/s). Rollouts end at the first d = 1 (life loss or game over, as the training targets), so they
  average 99 and 134 steps, not 500. Units cross-check: QR's Seaquest mean error in the diagnostic (+4.41, every
  state > 0) equals the training run's own evaluation value bias at 25k (+4.39: Q 6.41 vs realised G 2.02) from a
  separate code path. PDC level-k W1 to its own level-k GT rises with k (0.24 at L1 → 0.63 at L8; Breakout, 40k).
  Forecast: 26 games × 2–9 min ≈ 1–4 h per network; 6 networks in parallel on preempt.
- 2026-11-20  **p1d-figs**  COMPLETED  sha=82dffa42b62e323fcf0df15eb2f27f2ffca51fda  job=11224403  results=slurm-agentic-engineering/results/p1d-figs/
- 2026-11-20 09:03 **CORRECTION to 05:58 (A6 reading on 3 selection seeds).** Superseded by the A6 control (07:48, 10
  reporting seeds): QR beats MSE in mean error in S, G and T at both κ (05:58 said C, S, T on the selection-seed
  table); C51 beats MSE in T only. Report 00 §6.3 carries the control. (G1 audit row R96.)
- 2026-11-20 09:03 **CORRECTION (G1 audit of report 00, high findings, each re-computed by me).** B1: the learned gap
  matches the exact gap only at p = 0.5 (ratio 0.99–1.20); at p = 0.7 it overshoots (1.18–1.86) → B1 not supported.
  At the R5 step sizes MSE is not lowest in mean error in C and S (κ 0.01 QR 0.0040 vs 0.0058; 0.0025 vs 0.0050).
  HL-Gauss W1 is 0.86–0.87 × MSE's in C, S but 0.51–0.56 × in G, T. Exploiter steps per episode 2.04–2.27 (not
  1.9–4.0). MLP QR κ 0.01 higher neighbour: 2 seeds at 0.39 (not 1).
- 2026-11-20 12:28 [verification, not a result; CORRECTION of the 06:11 cost estimate] **Grid evaluation wall time
  varies 10–33 min, not ≈ 30 min each.** Wall gap across each evaluation point in curve.jsonl, 18 grid runs, 39
  evaluations at 25k/50k/75k: 9.7–33.0 min; 24 of 39 take 26 min or more, 12 take under 20 min (no episode reached
  the 27k-step cap). Forecasts keep 30 min per evaluation, so they are upper bounds by up to ≈ 20 min per evaluation.
- 2026-11-20  **pmt-grid-hl-lr3e-4**  COMPLETED  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221963  results=slurm-agentic-engineering/results/pmt-grid-hl-lr3e-4/
- 2026-11-20  **pmt-grid-c51-lr3e-5**  COMPLETED  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221966  results=slurm-agentic-engineering/results/pmt-grid-c51-lr3e-5/
- 2026-11-20  **pmt-grid-c51-lr1e-4**  COMPLETED  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221964  results=slurm-agentic-engineering/results/pmt-grid-c51-lr1e-4/
- 2026-11-20  **pmt-grid-hl-lr1e-4**  CANCELLED by 6010497  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221958  results=slurm-agentic-engineering/results/pmt-grid-hl-lr1e-4/
- 2026-11-20  **pmt-grid-pdc-mse-qr-lr1e-4**  COMPLETED  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221954  results=slurm-agentic-engineering/results/pmt-grid-pdc-mse-qr-lr1e-4/
- 2026-11-20  **p1d-env**  CANCELLED by 6010497  sha=faec574b8b9b25cfbe0143a3bd36a56072409800  job=11219851  results=slurm-agentic-engineering/results/p1d-env/
- 2026-11-20  **p1d-a-tab-C**  CANCELLED by 6010497  sha=01d39806a2d5df18385f2c931206508474d4673f  job=11220754  results=slurm-agentic-engineering/results/p1d-a-tab-C/
- 2026-11-20  **pmt-grid-pdc-hl-c51-lr1e-4**  COMPLETED  sha=db0015b71c870437b90f5bf9298fa6cd9806eb91  job=11221633  results=slurm-agentic-engineering/results/pmt-grid-pdc-hl-c51-lr1e-4/
- 2026-11-20  **pmt-grid-pdc-hl-c51-lr3e-5**  COMPLETED  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221947  results=slurm-agentic-engineering/results/pmt-grid-pdc-hl-c51-lr3e-5/
- 2026-11-20  **pmt-grid-c51-lr3e-4**  COMPLETED  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221969  results=slurm-agentic-engineering/results/pmt-grid-c51-lr3e-4/
- 2026-11-20  **pmt-grid-qr-lr3e-5**  COMPLETED  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221989  results=slurm-agentic-engineering/results/pmt-grid-qr-lr3e-5/
- 2026-11-20  **pmt-grid-c51-precond-lr3e-4**  COMPLETED  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221994  results=slurm-agentic-engineering/results/pmt-grid-c51-precond-lr3e-4/
- 2026-11-20  **pmt-grid-pdc-hl-c51-lr3e-4**  COMPLETED  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221948  results=slurm-agentic-engineering/results/pmt-grid-pdc-hl-c51-lr3e-4/
- 2026-11-20  **pmt-grid-pdc-mse-qr-lr3e-5**  COMPLETED  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221952  results=slurm-agentic-engineering/results/pmt-grid-pdc-mse-qr-lr3e-5/
- 2026-11-20  **pmt-grid-pdc-mse-qr-lr3e-4**  COMPLETED  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221956  results=slurm-agentic-engineering/results/pmt-grid-pdc-mse-qr-lr3e-4/
- 2026-11-21  **pmt-grid-hl-lr3e-5**  CANCELLED by 6010497  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221960  results=slurm-agentic-engineering/results/pmt-grid-hl-lr3e-5/
- 2026-11-21  **pmt-grid-qr-lr1e-4**  CANCELLED by 6010497  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221987  results=slurm-agentic-engineering/results/pmt-grid-qr-lr1e-4/
- 2026-11-21  **pmt-grid-qr-lr3e-4**  CANCELLED by 6010497  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221990  results=slurm-agentic-engineering/results/pmt-grid-qr-lr3e-4/
- 2026-11-21  **pmt-grid-c51-precond-lr3e-5**  CANCELLED by 6010497  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221993  results=slurm-agentic-engineering/results/pmt-grid-c51-precond-lr3e-5/
- 2026-11-21  **pmt-grid-c51-precond-lr1e-4**  CANCELLED by 6010497  sha=36ba683afb19ff81157bc353b987ce7daea881d1  job=11221992  results=slurm-agentic-engineering/results/pmt-grid-c51-precond-lr1e-4/
- 2026-11-21  **p1d-a-deep**  COMPLETED  sha=fe774d1c9e35bcc52f69e669ce3e4a3feb6ca4aa  job=11229404  results=slurm-agentic-engineering/results/p1d-a-deep/
- 2026-11-20 23:20 EST  **H3 Part A deep check (p1d-a-deep, 11229404, fe774d1; report 00 §6.7; RA/results/deepA/).**
  Verification: V1 48,000 stored W1 values recomputed by independent code, max |Δ| 2.9e-7; V2 127 tests pass; V3 two
  report-phase reruns bit-identical; V4 refuted: 2 of 18 per-state statements of §6.4 off (0.329 → 0.328; "about 0.04"
  → 0.04–0.06), corrected. Decomposition (exact fixed points): MSE = representation; HL-Gauss and QR κ 1 err at their
  fixed points (e_fp/e_tot 0.99–1.10); HL-Gauss insensitive to σ (0.2932–0.2934, C), QR κ 1 driven by κ (C: 0.271,
  0.084, 0.0084 at κ 1, 0.1, 0.01; M effect 0.001); C51 FP near GT (C 0.010; halves with 2× atoms), error mostly
  optimisation noise (e_sgd 0.030 of 0.039), α/4 → ×1.79 less; pc51 same FP, 2× noise in C, S, less in T (P-D3
  undecided); C51 levels' coin-state error is noise (own FP 0.013, learned 0.099, α/4 → ×1.70). QR κ 1: R5 picks
  large steps whose noise lowers W1 below the FP's (C 0.247 vs 0.271); post hoc (existing sweep) moderate steps land
  on the FP (C 0.2714 vs 0.2711). MLP bimodality: 15/40 seeds fail at R5, 0/40 at the lower step. Verdicts: 11
  supported, P-D3 undecided, V4 refuted.
- 2026-11-20 23:54 EST  **Correction to report 00 (certified §6.2, §9; audit H53).** The distances of Part A runs still drifting at their budget are not upper bounds of the fixed point's: 5 of the 14 flagged runs have e_tot wholly below e_fp (T HL-Gauss 1.058 vs 1.139; S PDC levels up to 0.0054); cause (constant-step spread or drift) not tested. Report 00 complete (G1 + H3 §6.7 audited).
- 2026-11-21  **pmt-grid-c51-lr1e-3**  COMPLETED  sha=5a65ee9ee25b9a9c41460a35beb4ee9f8e602496  job=11228612  results=slurm-agentic-engineering/results/pmt-grid-c51-lr1e-3/
- 2026-11-21 06:02 EST  **c51 edge run and selection (report 01 §7).** pmt-grid-c51-lr1e-3 (seed 0, 100k): IQM HNS of the training
  return (last 10 %) 0.3181, below 0.5402 at 3e-4. c51 selected lr 3e-4; the other five anchors 1e-4. All 19 grid
  runs done; hl is flat over the grid (0.3337–0.3370). Selection values only (one seed); not the reported comparison.
- 2026-11-21  **pmt-final-hl-s1**  COMPLETED  sha=ad4d17f15b3dd7daa3eba08c246f0fb9fa271f7a  job=11229008  results=slurm-agentic-engineering/results/pmt-final-hl-s1/
- 2026-11-21 10:16 **First final run done: hl seed 1** (job 11229008, COMPLETED 10:14:22 on general; 100,000 steps;
  4 evaluation rows; harvest 283 KB). Evaluation HNS IQM at 100k 0.2625; training return (last 10 %) 0.2603. The
  selection run of the same setting (hl lr 1e-4, seed 0) has 0.3819 and 0.3337. Configurations differ only in seed and
  commit; the code changes between 36ba683 and ad4d17f do not touch hl training (restart log truncation, PDC all-heads
  gate). Seed 1 is lower in 16 of 26 games (median −0.023 HNS); largest drops DemonAttack 0.77 → 0.13, Kangaroo
  1.51 → 0.90, Breakout 0.87 → 0.38, CrazyClimber 0.48 → 0.01. Read as seed spread; partial (1 of 3 hl seeds; report
  01 §8). Its evaluation points took 490, 1,888, 334 and 412 s.
- 2026-11-21  **pmt-final-pdc-hl-c51-s1**  COMPLETED  sha=16c5763b9083c34c9912789e1d31fa830b94a80d  job=11228734  results=slurm-agentic-engineering/results/pmt-final-pdc-hl-c51-s1/
- 2026-11-21 12:52 **pdc-hl-c51 seed 1 done** (job 11228734, COMPLETED 12:49:13 on general; 100,000 steps; 4 evaluation
  rows; harvest 557 KB; wall 64,893 s). Base-head evaluation HNS IQM at 100k 0.3746; training return (last 10 %)
  0.3345 (selection run, seed 0: 0.3930 and 0.4221). Per-head evaluation at 100k (each head acts greedily, 10 games per
  task): L1 0.1700, L2 0.2228, L3 0.1996, L4 0.2025, L5 0.2066, L6 0.1705, L7 0.2236, L8 0.2120; every C51 level head
  is below the base head, with no order by level. One seed; partial (report 01 §8.2). The final evaluation took
  12,870 s (base 699 s; ≈ 25 min per level head), inside the 1.2–5 h bound of review 31.
- 2026-11-21  **pmt-final-pdc-hl-c51-s3**  COMPLETED  sha=16c5763b9083c34c9912789e1d31fa830b94a80d  job=11228736  results=slurm-agentic-engineering/results/pmt-final-pdc-hl-c51-s3/
- 2026-11-21 13:12 **pdc-hl-c51 seed 3 done** (job 11228736, COMPLETED 13:11:57 on general; 100,000 steps; harvest
  556 KB; wall 65,054 s). Base-head evaluation HNS IQM at 100k 0.4458; training return (last 10 %) 0.4174. Level heads
  at 100k: L1 0.2077, L2 0.2903, L3 0.2741, L4 0.2887, L5 0.2679, L6 0.3215, L7 0.3097, L8 0.2830; again every level
  head is below the base head (2 of 2 seeds); the order by level differs from seed 1. Final evaluation 13,510 s.
  Partial (report 01 §8, §8.2).
- 2026-11-21  **pmt-final-pdc-hl-c51-s2**  COMPLETED  sha=16c5763b9083c34c9912789e1d31fa830b94a80d  job=11228735  results=slurm-agentic-engineering/results/pmt-final-pdc-hl-c51-s2/
- 2026-11-21 13:26 **pdc-hl-c51 seed 2 done; pdc-hl-c51 finals complete (3 of 3 seeds)** (job 11228735, COMPLETED
  13:21:18; harvest 557 KB; wall 66,136 s). Base head 0.3439, training return 0.3685. Level heads: L1 0.1970, L2 0.2560,
  L3 0.2758, L4 0.3114, L5 0.3185, L6 0.3061, L7 0.3080, L8 0.3306. Over seeds 1–3, 24 of 24 level-head scores are below
  the base head of the same run, and L1 is the lowest level head in each seed (count only; no interval analysis yet).
  Base head over seeds 1–3: 0.3746, 0.3439, 0.4458. Partial for the comparison (report 01 §8, §8.2).
- 2026-11-21  **pmt-diag-pdc-mse-qr**  COMPLETED  sha=eab48d9176546a0aa855b773f3497af50b0b1bdd  job=11228945  results=slurm-agentic-engineering/results/pmt-diag-pdc-mse-qr/
- 2026-11-21 13:30 **First diagnostic done: pdc-mse-qr** (job 11228945, preempt, 11:34:01–13:29:56, COMPLETED, no
  preemption; harvest 594 KB). `diag/table.csv`: 442 rows (26 games × 17: base, and L1–L8 against the `full` and `level`
  references), n_states 100 in every row, no NaN or inf, no negative W1. 2.5–5.5 min per game (9,000–11,000 agent
  steps/s). Not analysed (report 01 §9).
- 2026-11-21  **pmt-final-pdc-mse-qr-s1**  COMPLETED  sha=eab48d9176546a0aa855b773f3497af50b0b1bdd  job=11228941  results=slurm-agentic-engineering/results/pmt-final-pdc-mse-qr-s1/
- 2026-11-21 14:55 **pdc-mse-qr seed 1 done** (job 11228941, COMPLETED 14:54:32; harvest 565 KB; wall 70,363 s). Base
  head 0.2688, training return 0.2534 (selection run, seed 0: 0.3171 and 0.2623). QR level heads at 100k: L1 0.2504,
  L2 0.2436, L3 0.2349, L4 0.2274, L5 0.2408, L6 0.2490, L7 0.2621, L8 0.2690 (stored 0.26896 against base 0.26882):
  close to the base head, unlike pdc-hl-c51 (level heads 0.013–0.238 below base; corrected 14:56, it said
  "0.10–0.20"). Final evaluation 16,270 s (base 1,707 s).
  Partial (report 01 §8, §8.2).
- 2026-11-21  **pmt-final-pdc-mse-qr-s2**  COMPLETED  sha=eab48d9176546a0aa855b773f3497af50b0b1bdd  job=11228943  results=slurm-agentic-engineering/results/pmt-final-pdc-mse-qr-s2/
- 2026-11-21 16:30 **pdc-mse-qr seed 2 done** (job 11228943, COMPLETED 16:27:36; harvest 568 KB; wall 71,977 s). Base
  head 0.2012, training return 0.2469. QR level heads: L1 0.1593, L2 0.1446, L3 0.1146, L4 0.1255, L5 0.1188, L6 0.1462,
  L7 0.1820, L8 0.1814; all 8 below the base head (by 0.019–0.087). Over seeds 1–2, 15 of 16 pdc-mse-qr level-head
  scores are below the base head (exception: seed 1 L8, +0.0001). Final evaluation 17,690 s. Partial (report 01 §8.2).
- 2026-11-21  **pmt-final-pdc-mse-qr-s3**  COMPLETED  sha=eab48d9176546a0aa855b773f3497af50b0b1bdd  job=11228944  results=slurm-agentic-engineering/results/pmt-final-pdc-mse-qr-s3/
- 2026-11-21  **pmt-final-hl-s2**  COMPLETED  sha=ad4d17f15b3dd7daa3eba08c246f0fb9fa271f7a  job=11229010  results=slurm-agentic-engineering/results/pmt-final-hl-s2/
- 2026-11-21 18:23 **pdc-mse-qr seed 3 done; pdc-mse-qr finals complete (3 of 3)** (job 11228944, COMPLETED 17:11:52;
  harvest 565 KB). Base head 0.2187, training return 0.2756. QR level heads: L1 0.1704, L2 0.1551, L3 0.1561, L4 0.1637,
  L5 0.1777, L6 0.1682, L7 0.1652, L8 0.1241; all 8 below base. pdc-mse-qr: 23 of 24 level-head scores below base (the
  exception, seed 1 L8, is +0.0001); with pdc-hl-c51, 47 of 48. Count only; no interval analysis yet (report 01 §8.2).
- 2026-11-21 18:23 **hl seed 2 done** (job 11229010, COMPLETED 17:26:32; harvest 281 KB). Evaluation HNS IQM at 100k
  0.3020, training return 0.2935 (seed 1: 0.2625, 0.2603; selection seed 0: 0.3819, 0.3337). Partial (report 01 §8).
- 2026-11-22  **pmt-final-qr-s1**  COMPLETED  sha=6c11bc614517bf135bc4169890a4a3496a1eb419  job=11229539  results=slurm-agentic-engineering/results/pmt-final-qr-s1/
- 2026-11-21 21:57 **qr seed 1 done** (job 11229539, COMPLETED 21:54:53; harvest 281 KB; wall 41,965 s). Evaluation HNS IQM
  at 100k 0.2740; training return 0.2661 (selection seed 0: 0.2918, 0.3807). Partial (report 01 §8).
- 2026-11-22  **pmt-final-qr-s2**  COMPLETED  sha=6c11bc614517bf135bc4169890a4a3496a1eb419  job=11229540  results=slurm-agentic-engineering/results/pmt-final-qr-s2/
- 2026-11-22 00:45 **qr seed 2 done** (job 11229540, COMPLETED 00:44:00; harvest 278 KB; wall 42,739 s). Evaluation HNS IQM
  at 100k 0.2794 (75k: 0.3258); training return 0.3760 (seed 1: 0.2740, 0.2661; selection seed 0: 0.2918, 0.3807). Partial (report 01 §8).
- 2026-11-22  **pmt-final-c51-precond-s1**  COMPLETED  sha=bc6b485410c6bc5a43195ad64f0dbd2119a3ed43  job=11230716  results=slurm-agentic-engineering/results/pmt-final-c51-precond-s1/
- 2026-11-22 01:01 **c51-precond seed 1 done** (job 11230716, COMPLETED 00:59:53; harvest 284 KB; wall 41,834 s). Evaluation
  HNS IQM at 100k 0.3222 (25k–75k: 0.1021, 0.2241, 0.3026); training return 0.3544. Partial (report 01 §8).
- 2026-11-22  **pmt-final-c51-precond-s2**  COMPLETED  sha=bc6b485410c6bc5a43195ad64f0dbd2119a3ed43  job=11230717  results=slurm-agentic-engineering/results/pmt-final-c51-precond-s2/
- 2026-11-22 01:08 **c51-precond seed 2 done** (job 11230717, COMPLETED 01:05:34; harvest 285 KB; wall 41,947 s). Evaluation
  HNS IQM at 100k 0.3741 (25k–75k: 0.0934, 0.2565, 0.3428); training return 0.3512 (seed 1: 0.3222, 0.3544). Partial (report 01 §8).
- 2026-11-22  **pmt-final-c51-s1**  COMPLETED  sha=ae47eb503b2831d562d566328dd1ec7241ec91ee  job=11234009  results=slurm-agentic-engineering/results/pmt-final-c51-s1/
- 2026-11-22 02:29 **c51 seed 1 done** (job 11234009, lr 3e-4, COMPLETED 02:27:11; harvest 275 KB; wall 41,442 s). Evaluation
  HNS IQM at 100k 0.4520 (25k–75k: 0.1632, 0.3170, 0.3933); training return 0.4981. Highest final score so far. Partial (report 01 §8).
- 2026-11-22  **pmt-diag-pdc-hl-c51**  CANCELLED by 6010497  sha=16c5763b9083c34c9912789e1d31fa830b94a80d  job=11228737  results=slurm-agentic-engineering/results/pmt-diag-pdc-hl-c51/
- 2026-11-22 03:04 **Diagnostic pdc-hl-c51 done** (job 11228737, general, 01:02–03:03, exit 0 and DONE marker; Slurm recorded
  PREEMPTED at completion and requeued it; the requeued copy was cancelled). table.csv: 442 rows (26 games × 17), 100
  states per row, same columns as pdc-mse-qr, 0 non-finite, 0 negative W1. Not analysed (report 01 §9).
- 2026-11-22  **pmt-diag-hl**  COMPLETED  sha=ad4d17f15b3dd7daa3eba08c246f0fb9fa271f7a  job=11229013  results=slurm-agentic-engineering/results/pmt-diag-hl/
- 2026-11-22 03:12 **Diagnostic hl done** (job 11229013, general, 01:10–03:11, COMPLETED; harvest 45 KB). table.csv: 26 rows
  (one head "main", reference full, 26 games), 100 states per row, same columns as the PDC tables, 0 non-finite, 0 negative
  W1. Not analysed (report 01 §9).
- 2026-11-22  **pmt-final-c51-s2**  COMPLETED  sha=ae47eb503b2831d562d566328dd1ec7241ec91ee  job=11234010  results=slurm-agentic-engineering/results/pmt-final-c51-s2/
- 2026-11-22 03:42 **c51 seed 2 done** (job 11234010, lr 3e-4, COMPLETED 03:41:08; harvest 278 KB; wall 40,132 s). Evaluation
  HNS IQM at 100k 0.5223 (25k–75k: 0.1572, 0.2268, 0.4227); training return 0.4928 (seed 1: 0.4520, 0.4981). Partial (report 01 §8).
- 2026-11-22  **pmt-diag-qr**  COMPLETED  sha=6c11bc614517bf135bc4169890a4a3496a1eb419  job=11229542  results=slurm-agentic-engineering/results/pmt-diag-qr/
- 2026-11-22 04:37 **Diagnostic qr done** (job 11229542, general, 02:29–04:36, COMPLETED; harvest 45 KB). table.csv: 26 rows (one
  quantile head "main", reference full), 100 states per row, same columns, 0 non-finite, 0 negative W1. Not analysed (report 01 §9).
- 2026-11-22  **pmt-diag-c51-precond**  COMPLETED  sha=bc6b485410c6bc5a43195ad64f0dbd2119a3ed43  job=11230722  results=slurm-agentic-engineering/results/pmt-diag-c51-precond/
- 2026-11-22 05:12 **Diagnostic c51-precond done** (job 11230722, general, 03:04–05:11, COMPLETED; harvest 45 KB). table.csv: 26
  rows (one categorical head, reference full), 100 states, same columns, 0 non-finite, 0 negative W1. Not analysed (report 01 §9).
- 2026-11-22  **pmt-final-qr-s3**  COMPLETED  sha=6c11bc614517bf135bc4169890a4a3496a1eb419  job=11229541  results=slurm-agentic-engineering/results/pmt-final-qr-s3/
- 2026-11-22 05:14 **qr seed 3 done; qr anchor complete** (job 11229541, COMPLETED 05:13:04; harvest 276 KB; wall 38,772 s).
  Evaluation HNS IQM at 100k 0.2849 (25k–75k: 0.1235, 0.1689, 0.3113); training return 0.3573. qr seeds 1–3 evaluation
  0.2740, 0.2794, 0.2849. Partial (report 01 §8; comparison after all anchors).
- 2026-11-22  **pmt-diag-c51**  COMPLETED  sha=ae47eb503b2831d562d566328dd1ec7241ec91ee  job=11234015  results=slurm-agentic-engineering/results/pmt-diag-c51/
- 2026-11-22 05:22 **Diagnostic c51 done; all 6 diagnostics done (M6 met 05:20).** pmt-diag-c51 (job 11234015, general, 03:12–05:20,
  COMPLETED; 45 KB): 26 rows (one categorical head), 100 states, same columns, 0 non-finite, 0 negative W1. Tables: two PDC
  networks 442 rows each, four single-head networks 26 rows each. Not analysed yet (report 01 §9).
- 2026-11-22 05:26 **Diagnostic analysed (report 01 §9; descriptive, one seed-0 grid network per anchor, 100k).** (1) Every
  network overestimates: acting-head mean error > 0 in 25–26 of 26 games; |mean error| is 91–99 % of W1 (median of
  per-game ratios); W1 = 2.5–4.1 GT sds (medians), far above the K = 100 GT noise (GT sd/10 = 0.03–0.06). The seed-1
  finals' evaluation value bias agrees (positive in 25–26/26; medians 0.56–1.99, largest c51-precond). (2) C51 networks
  predict too much spread (sd error +0.64, +0.74); HL-Gauss, QR slightly too little. (3) PDC levels: 2.2–9.7× closer to
  their own k-step GT than to the full return; W1(Lk, own)/W1(L1, own) rises 1.3 (L2) → 2.4 / 2.6 (L8); > 1.2 in every
  game from L4 (but 1 game for pdc-mse-qr at L4–L6); mostly excess spread (C51 levels sd error +0.17 → +0.40), as in Phase 1.
  Script: research-artifacts/scripts/diag_summary.py (harvested CSVs only).
- 2026-11-22  **pmt-final-hl-s3**  COMPLETED  sha=ad4d17f15b3dd7daa3eba08c246f0fb9fa271f7a  job=11229012  results=slurm-agentic-engineering/results/pmt-final-hl-s3/

### 2026-11-22 06:23 — final hl seed 3 (job 11229012); hl anchor complete
- COMPLETED 06:22 (wall 11.96 h). Evaluation HNS IQM at 100k 0.2903; training return HNS IQM (last 10 %) 0.2542.
- hl seeds 1–3: 0.2625 / 0.3020 / 0.2903 (evaluation). Selection run (seed 0) 0.3819 is selection data only.
- 4 of 6 anchors now have seeds 1–3; comparison waits for c51-precond s3 and c51 s3 (project.md §6.6).
- 2026-11-22  **pmt-final-c51-precond-s3**  COMPLETED  sha=bc6b485410c6bc5a43195ad64f0dbd2119a3ed43  job=11230719  results=slurm-agentic-engineering/results/pmt-final-c51-precond-s3/

### 2026-11-22 09:16 — final c51-precond seed 3 (job 11230719); c51-precond anchor complete
- COMPLETED 09:15 (wall 11.27 h). Evaluation HNS IQM at 100k 0.3474; training return HNS IQM (last 10 %) 0.3366.
- c51-precond seeds 1–3: 0.3222 / 0.3741 / 0.3474 (evaluation). 5 of 6 anchors now have seeds 1–3; c51 s3 remains.
- 2026-11-22  **pmt-final-c51-s3**  COMPLETED  sha=ae47eb503b2831d562d566328dd1ec7241ec91ee  job=11234014  results=slurm-agentic-engineering/results/pmt-final-c51-s3/

### 2026-11-22 11:30 — final c51 seed 3 (job 11234014); c51 complete; all 18 finals done (M7 met 11:28)
- COMPLETED 11:28 (wall 10.67 h). Evaluation HNS IQM at 100k 0.5242; training return HNS IQM (last 10 %) 0.4774.
- c51 (lr 3e-4) seeds 1–3: 0.4520 / 0.5223 / 0.5242 (evaluation). All six anchors have seeds 1–3; §8.1 analysis next.

### 2026-11-22 11:32 — report 01 §8.1: final comparison, seeds 1–3, 100k (pdc_mta.report01; RA/results/report01-final/)
- IQM evaluation HNS [95 % CI]: c51 (lr 3e-4) 0.493 [0.439, 0.554]; pdc-hl-c51 0.377 [0.337, 0.420]; c51-precond 0.334
  [0.303, 0.370]; hl 0.276 [0.244, 0.306]; qr 0.270 [0.226, 0.323]; pdc-mse-qr 0.217 [0.174, 0.264]. Recomputed independently: agree.
- c51 above all 5 others (Δ +0.116 to +0.276, all CIs > 0; 17–21/26 wins). pdc-hl-c51 above hl (+0.101 [0.055, 0.150]) and qr.
  pdc-mse-qr below c51, pdc-hl-c51, c51-precond; vs hl and qr CIs include 0. hl = qr.
- Caveat: c51 alone at lr 3e-4; at lr 1e-4 (grid, seed 0) c51 0.458 vs c51-precond 0.408, pdc-hl-c51 0.393, hl 0.382.
- Seed 0 (selection) is above the 3-seed IQM for all 6 anchors: selection effect; seed 0 stays out.

### 2026-11-22 11:35 — report 01 §8.2–8.4 (seeds 1–3, 100k; generated tables §4–§8)
- §8.2: pdc-hl-c51 base 0.377 [0.337, 0.420] above every C51 level (best L7 0.272 [0.220, 0.324]); pdc-mse-qr levels overlap
  the base (0.217 [0.175, 0.265]) but all 8 are lower.
- §8.3 (Q-E3): median bias at 100k 0.53 (pdc-hl-c51) to 1.86 (c51-precond); positive in 24.7–26 of 26 games; falls or stays flat;
  sd over games 50–73 % of the median (31 % c51-precond); Spearman bias vs score −0.07 to +0.31 (p ≥ 0.13).
  pdc-mse-qr: each QR level's shared-parameter gradient 33–40× the MSE base's (pdc-hl-c51: 0.3–1.6×). Per-task loss
  max/min 5,837 (pdc-mse-qr), 191 (qr), 1.6–2.5 (others). Training return still rising at 100k for all anchors.
- §8.4 (Q-E2): KS of PIT at 100k, pdc-hl-c51 0.035 (L1) → 0.251 (L8), 1.3–1.9× the sampling-noise value; pdc-mse-qr
  0.108 → 0.726, 3.2–5.8×, level mean above y_k by up to +0.18. Kept share 1.0 (L1) → 0.01 (L8).
- 2026-11-22  **pmt-final-hl-s4**  COMPLETED  sha=81c42fcd8178b976d3d521f89e2a74677c430e6c  job=11244344  results=slurm-agentic-engineering/results/pmt-final-hl-s4/
- 2026-11-22 16:36 **pmt-final-hl-s4 (11244344, upside item 3) COMPLETED 16:35** on general: 100,000 steps, evaluation HNS IQM 0.3194, training 0.3236, wall 11.39 h (summary.json). Above hl s1–s3 (0.2625–0.3020); seed spread, not in the 3-seed comparison (report 01 §8 extension).
- 2026-11-22  **pmt-final-c51-precond-s4**  COMPLETED  sha=81c42fcd8178b976d3d521f89e2a74677c430e6c  job=11244349  results=slurm-agentic-engineering/results/pmt-final-c51-precond-s4/
- 2026-11-22 17:19 **pmt-final-c51-precond-s4 (11244349, upside item 3) COMPLETED 17:18** on general: 100,000 steps, evaluation HNS IQM 0.3059, training 0.3349, wall 11.87 h (summary.json). Below c51-precond s1–s3 (0.3222–0.3741); seed spread; report 01 §8 extension.
- 2026-11-22  **pmt-final-qr-s4**  COMPLETED  sha=81c42fcd8178b976d3d521f89e2a74677c430e6c  job=11244345  results=slurm-agentic-engineering/results/pmt-final-qr-s4/
- 2026-11-22 17:29 **pmt-final-qr-s4 (11244345, upside item 3) COMPLETED 17:26** on general: 100,000 steps, evaluation HNS IQM 0.3079, training 0.3102, wall 12.20 h (summary.json; longest non-PDC wall so far, was 11.96 h). Above qr s1–s3 (0.2740–0.2849); seed spread; report 01 §8 extension.
- 2026-11-22  **pmt-final-c51-s4**  COMPLETED  sha=81c42fcd8178b976d3d521f89e2a74677c430e6c  job=11244351  results=slurm-agentic-engineering/results/pmt-final-c51-s4/
- 2026-11-22 17:35 **pmt-final-c51-s4 (11244351, upside item 3) COMPLETED 17:33** on general: 100,000 steps, evaluation HNS IQM 0.6172, training 0.5855, wall 11.18 h (summary.json). Highest final score so far (c51 s1–s3 0.4520–0.5242; seed-0 selection run 0.595). Seed spread; report 01 §8 extension.
- 2026-11-22 17:50 **Audit 4 of report 01 (sub-agent; RA/audits/2026-11-22-audit-4-report01.md): 74 rows; 67 verified; 3 high, 9 medium, 19 low.** Core numbers hold (every IQM matches; bootstrap bounds within 0.003; all IDs match ledger and sacct). Corrections to earlier entries: (1) "level error mostly excess spread" holds for the C51 levels of pdc-hl-c51 only; the QR levels of pdc-mse-qr err mostly by mean shift (70–92 % of W1). (2) The per-task loss spread 5,837 is pdc-mse-qr's MSE base head; its QR levels give 296–1,740. (3) Value bias positive in 24–26 of 26 games per run (24.7–26 as seed means), not 25–26 per run. (4) C51 levels are closer to calibrated than QR levels but not within noise (KS 1.2–1.9×). New: BRC check (R-P14): c51 finals mean HNS 0.749/0.869/0.802 (mean 0.807) vs BRC Table 5 "Ours (MT)" 0.849, DrQ 0.465. W2/W1 1.03–1.20 for the acting heads; per-state W1 CV 0.42–0.68.
- 2026-11-23  **pmt-diag-pdc-hl-c51-s1**  COMPLETED  sha=17abb33d4a42864f6a7fce3b6231cae2179e2277  job=11247288  results=slurm-agentic-engineering/results/pmt-diag-pdc-hl-c51-s1/
- 2026-11-22 19:43 — pmt-diag-pdc-hl-c51-s1 (11247288, COMPLETED 19:41, 2:00:50; canary of upside item 4): pdc-hl-c51 seed 1 final network, 26 games. Base head vs full GT: median W1 0.930, mean error > 0 in 25 / 26 games, median W1 / GT sd 2.51 (seed-0 grid network: 0.823, 25 / 26, 2.65). Level heads vs own GT: L1 0.166, L4 0.300, L8 0.433; median ratio to L1 1.75 (L4) and 2.46 (L8) (seed 0: 1.70, 2.40). Same pattern as §9; one more network, descriptive.
- 2026-11-23  **pmt-final-hl-s5**  COMPLETED  sha=aa783fabf8bc914a24497aa718c099c2423571b9  job=11245553  results=slurm-agentic-engineering/results/pmt-final-hl-s5/
- 2026-11-22 19:45 — pmt-final-hl-s5 (11245553, COMPLETED 19:44, A100 80GB, wall 8.18 h): evaluation IQM HNS 0.2749 (26 games), training 0.2343. Inside hl seeds 1–4 (0.263–0.319). Extension (upside item 3), not in the 3-seed comparison.
- 2026-11-23  **pmt-diag-pdc-hl-c51-s2**  COMPLETED  sha=faca39ae8a14490503dd7e6dd718f9ac84e9575f  job=11249728  results=slurm-agentic-engineering/results/pmt-diag-pdc-hl-c51-s2/
- 2026-11-22 21:42 — pmt-diag-pdc-hl-c51-s2 (11249728, COMPLETED 21:41, general): pdc-hl-c51 seed 2 final network, 26 games. Base head vs full GT: median W1 0.817 [IQR 0.624, 1.046], mean error > 0 in 25 / 26 games, median W1 / GT sd 2.23. Level heads vs own GT: L1 0.174, L4 0.294, L8 0.404; median ratio to L1 1.73 (L4), 2.33 (L8). Matches seed 1 (0.930, 25/26, 2.51; 1.75, 2.46) and seed 0. Descriptive.
- 2026-11-23  **pmt-diag-pdc-hl-c51-s3**  COMPLETED  sha=faca39ae8a14490503dd7e6dd718f9ac84e9575f  job=11249746  results=slurm-agentic-engineering/results/pmt-diag-pdc-hl-c51-s3/
- 2026-11-22 21:56 — pmt-diag-pdc-hl-c51-s3 (11249746, COMPLETED 21:55, general): pdc-hl-c51 seed 3 final network, 26 games. Base head vs full GT: median W1 0.917, mean error > 0 in 25 / 26 games, median W1 / GT sd 2.15. Level heads vs own GT: L1 0.167, L4 0.290, L8 0.413; median ratio to L1 1.76 (L4), 2.35 (L8). Seeds 0–3 agree: the base overestimates in 25 / 26 games; level error grows with k (L8 ≈ 2.3–2.5 × L1). Descriptive.
- 2026-11-23  **pmt-qa-pdc-hl-c51-s1**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250818  results=slurm-agentic-engineering/results/pmt-qa-pdc-hl-c51-s1/
- 2026-11-22 22:39 — pmt-qa-pdc-hl-c51-s1 (11250818, COMPLETED 22:36, general, 39 min): action-value check, 26 games × 30 states × 18 actions × K 6. Medians over games: every head, base included, has rank correlation ≈ 0.01–0.03 with the rollout Q over actions; action-dependent error ≈ the measured spread over actions (ratio 1.01–1.03); predicted spread over actions small (top-2 gap 0.017 base, 0.009 levels); level argmax agrees with the base in 27–40 % of states; regret vs the base's choice ≈ 0 (−0.014 to +0.005; measured action spread 0.25); offset +0.48 (base) to +0.55 (L8), rising with k. NOT YET INTERPRETABLE: rollout noise at K 6 may make up most of the measured spread; pmt-qa-noise (11251994) measures that before any reading.
- 2026-11-23  **pmt-qa-noise**  COMPLETED  sha=d91798e8be0473fee832a598d5027a4d6e5a118a  job=11251994  results=slurm-agentic-engineering/results/pmt-qa-noise/
- 2026-11-22 22:46 — pmt-qa-noise (11251994, COMPLETED 22:42, CPU): rollout-noise check of pmt-qa-pdc-hl-c51-s1 (qa_noise.py; average ranks for ties). Medians over 26 games: 69 % of the measured spread of Q over actions is signal (signal variance 0.109 of 0.177; noise of a 6-rollout mean 0.056); split-half GT rank correlation 0.27; 13 % of states have all 18 action values equal. Head rank correlation with the GT 0.01–0.03 for every head (base 0.03), ~10× below the split-half value: the heads do not rank actions that the rollouts can rank. Advantage of the chosen action over a random action (unbiased by rollout noise; random-to-best gap 0.47): base +0.006 (14 / 26 games > 0), L1–L8 +0.016 to +0.048 (15–18 / 26). Regret of each level vs the base's choice: −0.014 to +0.005, s.e. 0.04–0.06. Per-state one-step choices of the levels are not worse than the base's; they do not explain the level heads' lower evaluation scores (§8.2). Largest game: BankHeist (split-half 0.70): base −0.16, L1 +0.85. Code checks: forced and policy actions go through the same env.step; result order j = i·K + a·K₀ + k; task id set before head_means. One network; seeds 2–3 pending.
- 2026-11-23  **pmt-qa-pdc-hl-c51-s2**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250819  results=slurm-agentic-engineering/results/pmt-qa-pdc-hl-c51-s2/
- 2026-11-22 23:19 — pmt-qa-pdc-hl-c51-s2 (11250819, COMPLETED 23:16, general): action-value check, seed 2. Advantage of the chosen action over a random action, median over 26 games: base −0.001 (10 / 26 > 0), L1–L8 −0.010 to +0.006 (8–14 / 26); regret of each level vs the base's choice −0.014 to +0.004. Same reading as seed 1: no head's one-step choice is clearly better than a random action under the base policy's Q, and the levels' choices are not worse than the base's.
- 2026-11-23  **pmt-final-pdc-hl-c51-s4**  COMPLETED  sha=81c42fcd8178b976d3d521f89e2a74677c430e6c  job=11244343  results=slurm-agentic-engineering/results/pmt-final-pdc-hl-c51-s4/
- 2026-11-22 23:23 — pmt-final-pdc-hl-c51-s4 (11244343, COMPLETED 23:20, general, wall 18.7 h): evaluation IQM HNS 0.3551 at 100k (25k 0.1223, 50k 0.2330, 75k 0.3216), training 0.3437. Level heads at 100k: L1 0.2070, L2 0.1705, L3 0.1944, L4 0.1933, L5 0.2056, L6 0.1995, L7 0.1953, L8 0.1968: 8 of 8 below the base (now 32 of 32 for pdc-hl-c51). Base inside seeds 1–3 (0.344–0.446). Extension (upside item 3), not in the 3-seed comparison.
- 2026-11-23  **pmt-qa-pdc-hl-c51-s3**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250821  results=slurm-agentic-engineering/results/pmt-qa-pdc-hl-c51-s3/
- 2026-11-23 00:07 — pmt-qa-pdc-hl-c51-s3 (11250821, COMPLETED 00:04, general): action-value check, seed 3. Advantage over a random action, median over games: base +0.032 (19 / 26), L1–L8 +0.027 to +0.055 (16–22 / 26); regret vs the base's choice −0.003 to +0.017. Three seeds (h6_qa.py, mean over seeds of game medians): level argmax agrees with the base in 28–39 % of states; regret vs the base −0.006 to +0.001; rank correlation with the GT 0.019–0.037 (base 0.037); predicted top-2 gap 0.016 (base) vs 0.009–0.010 (levels); value offset +0.44 (base) rising to +0.52 (L8); torso srank 489–490 of 512, dormant 0.2–0.4 %. Reading (fixed 20:07): level heads disagree with the base on the action in ~2/3 of states but their single choices are not worse; their predicted action gaps are about 60 % of the base's. The low act scores of the levels are not caused by worse one-step choices at base states.
- 2026-11-23  **pmt-follow-pdc-hl-c51-s1**  COMPLETED  sha=1194057f9aed2732194600cc488cdff6c1df94d5  job=11252040  results=slurm-agentic-engineering/results/pmt-follow-pdc-hl-c51-s1/
- 2026-11-23 00:09 — pmt-follow-pdc-hl-c51-s1 (11252040, COMPLETED 00:06, general, 46 min; canary of run_follow): each head acts for the whole rollout from the same 30 base states per game (K 8, horizon 500 or first life loss). Return paired with the base, median over 26 games: L1 −0.227 (22 / 26 games below the base; 12 below by > 2 s.e., 1 above), L2 −0.185 (19; 10), L3 −0.153 (18; 7), L4 −0.058 (18; 8), L5 −0.153 (18; 7), L6 −0.150 (18; 6), L7 −0.144 (17; 6), L8 −0.016 (14; 7). Base median return 1.378. Rollouts end sooner under the levels (median length 183–224 vs 234; ended before the horizon 0.90–0.95 vs 0.87): they lose a life sooner. Reading (fixed 22:46): the weakness builds up within 500 steps from base states, although each single choice is as good as the base's (pmt-qa); L1 is the worst, as in the evaluation (§8.2). One seed; s2, s3 running.
- 2026-11-23  **pmt-follow-pdc-hl-c51-s3**  COMPLETED  sha=1194057f9aed2732194600cc488cdff6c1df94d5  job=11252043  results=slurm-agentic-engineering/results/pmt-follow-pdc-hl-c51-s3/
- 2026-11-23 00:58 — pmt-follow-pdc-hl-c51-s3 (11252043, COMPLETED 00:54, general): head-follow, seed 3. Return paired with the base (median / mean over 26 games; games below; below / above by > 2 s.e.): L1 −0.254 / −0.308 (22; 11 / 1); L2 −0.072 / −0.156 (17; 7 / 0); L3–L8 medians −0.028 to +0.010, means −0.078 to −0.121 (13–15; 6–8 / 2–5). Base median return 1.546. L1 is clearly worse, as in seed 1; the other levels lose less than in seed 1 (seed 3's levels also score closer to the base in the evaluation: 0.27–0.32 vs L1 0.21, base 0.45). Every level's mean difference is negative.
- 2026-11-23  **pmt-follow-pdc-hl-c51-s2**  COMPLETED  sha=1194057f9aed2732194600cc488cdff6c1df94d5  job=11252042  results=slurm-agentic-engineering/results/pmt-follow-pdc-hl-c51-s2/
- 2026-11-23 01:03 — pmt-follow-pdc-hl-c51-s2 (11252042, COMPLETED 00:58, general): head-follow, seed 2. Median / mean paired difference vs the base: L1 −0.234 / −0.282 (21 / 26 below; 10 below by > 2 s.e.), L2 −0.094 / −0.096 (18), L3–L8 −0.047 to −0.005 / −0.057 to −0.006 (13–16). Base median return 1.034. Three seeds: L1 is clearly the worst in each (−0.23 to −0.25, 21–22 / 26 games below); rollouts under L1 are shortest (174–207 vs 222–234 steps). Across the 24 level heads (3 seeds × 8), the mean head-follow loss tracks the evaluation gap to the base: Spearman 0.76, Pearson 0.78 (median loss: 0.47 / 0.54); within seeds 0.33, 0.90, 0.48. The 500-step head-follow check from base states reproduces the ordering of the full evaluation.
- 2026-11-23  **pmt-qa-c51-s1**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250823  results=slurm-agentic-engineering/results/pmt-qa-c51-s1/
- 2026-11-23 01:48 — pmt-qa-c51-s1 (11250823, COMPLETED 01:44, general): action-value check of c51 (lr 3e-4) seed 1 (states collected fresh with its own greedy policy). Medians over 26 games: advantage of the chosen action over a random action +0.005 (15 / 26 > 0); rank correlation with the GT 0.012; predicted top-2 gap 0.021; value offset +0.80. Torso features (pooled): srank 456 of 512, dormant 6.1 %, feature norm 7.0 (pdc-hl-c51 s1–s3: 489–490, 0.2–0.4 %, 13.0). Like pdc-hl-c51, the best-scoring network does not rank single actions better than a random choice. hl s1 pending for the comparison.
- 2026-11-23  **pmt-followsw-pdc-hl-c51-s1**  COMPLETED  sha=2e0c86918155282193d663a727d075124580a1b6  job=11252663  results=slurm-agentic-engineering/results/pmt-followsw-pdc-hl-c51-s1/
- 2026-11-23 01:50 — pmt-followsw-pdc-hl-c51-s1 (11252663, COMPLETED 01:45, general; tests 7 passed): head-follow seed 1 with action-switch counts. Returns reproduce pmt-follow-pdc-hl-c51-s1 (L1 median −0.226 vs −0.227; same game counts). Switch rate (action changes per step; base 0.317): L1 0.363 (median +0.032 over the base; higher in 21 / 26 games), L2 +0.015 (21 / 26), L3 +0.014 (16), L4 +0.011 (16), L5 +0.007 (15), L6–L8 −0.004 to −0.002 (11–12). Reading (fixed 00:09): dithering is supported for L1 and L2 only, and is small (L1 switches ~15 % more often than the base); L5–L8 lose return (medians −0.016 to −0.152) without switching more. Dithering is part of L1's weakness, not the general cause; the rest of the level heads' multi-step loss is not explained by this test.
- 2026-11-23 02:26 — Q1 at 50k (partial: eval.jsonl read from the running c51 lr 1e-4 and twohot runs; twohot 2 of 3 seeds; h6_scores.py, stratified bootstrap): IQM HNS c51 lr 1e-4 0.251 [0.220, 0.285] (0.238, 0.247, 0.289); twohot 0.151 [0.140, 0.164] (0.147, 0.161); hl 0.174 [0.157, 0.191]; c51 lr 3e-4 0.265 [0.232, 0.306]; pdc-hl-c51 0.193. Differences: c51(3e-4) − c51(1e-4) +0.013 [−0.028, +0.061] (12 / 26 games); c51(1e-4) − hl +0.078 [+0.041, +0.116] (19 / 26); c51(1e-4) − twohot +0.101 [+0.066, +0.135] (18 / 26); twohot − hl −0.023 [−0.043, −0.001] (11 / 26). Reading (fixed 20:07): twohot ≈ hl < c51 → the distributional backup, not the learning rate and not the sharper C51 encoding, gives c51 its lead at 50k. 100k pending (≈ 06:30–07:15).
- 2026-11-23  **pmt-qa-hl-s1**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250824  results=slurm-agentic-engineering/results/pmt-qa-hl-s1/
- 2026-11-23 02:32 — pmt-qa-hl-s1 (11250824, COMPLETED 02:29, general): action-value check of hl seed 1 (states collected fresh). Advantage over a random action +0.002 (16 / 26 > 0); rank correlation 0.013; predicted top-2 gap 0.021; offset +0.80. Torso (pooled): srank 497 of 512, dormant 0.0 %, feature norm 14.2. Seed 1 of each: c51 456 / 6.1 % / 7.0; hl 497 / 0.0 % / 14.2; pdc-hl-c51 490 / 0.2 % / 13.0. The C51 (distributional) torso is lower-rank with more dormant units and half the feature norm; hl and pdc-hl-c51 (HL-Gauss base) are alike. Single-action ranking: hl ≈ c51 ≈ random.
- 2026-11-23  **pmt-qa-c51-s2**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250825  results=slurm-agentic-engineering/results/pmt-qa-c51-s2/
- 2026-11-23 02:40 — pmt-qa-c51-s2 (11250825, COMPLETED 02:37, general): c51 seed 2. Advantage over a random action +0.018 (18 / 26 > 0); rank correlation 0.048; top-2 gap 0.025; offset +0.71. Torso: srank 454, dormant 6.6 %, norm 7.0 — replicates seed 1 (456, 6.1 %, 7.0).
- 2026-11-23  **pmt-qa-hl-s2**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250836  results=slurm-agentic-engineering/results/pmt-qa-hl-s2/
- 2026-11-23 03:13 — pmt-qa-hl-s2 (11250836, COMPLETED 03:10, general): hl seed 2. Advantage over a random action −0.000 (13 / 26 > 0); rank correlation 0.009; top-2 gap 0.023; offset +0.79. Torso: srank 496, dormant 0.0 %, norm 14.3 — replicates seed 1 (497, 0.0 %, 14.2). Two seeds each: c51 torso 454–456 / 6.1–6.6 % / 7.0 vs hl 496–497 / 0.0 % / 14.2–14.3.
- 2026-11-23  **pmt-qa-c51-s3**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250840  results=slurm-agentic-engineering/results/pmt-qa-c51-s3/
- 2026-11-23 03:22 — pmt-qa-c51-s3 (11250840, COMPLETED 03:20, general): c51 seed 3. Advantage over a random action +0.008 (17 / 26); rank correlation 0.031; top-2 gap 0.023; offset +0.68. Torso: srank 451, dormant 7.0 %, norm 7.1. c51 s1–s3: srank 451–456, dormant 6.1–7.0 %, norm 7.0–7.1.
- 2026-11-23 03:28 — Q1 at 50k, all three twohot seeds (partial; twohot s3 50k 0.186): twohot 0.161 [0.148, 0.178] (0.147, 0.161, 0.186); c51 lr 1e-4 − twohot +0.091 [+0.051, +0.128] (19 / 26 games); twohot − hl −0.013 [−0.033, +0.008] (13 / 26). Same reading as 02:26: twohot ≈ hl < c51.
- 2026-11-23  **pmt-qa-hl-s3**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250841  results=slurm-agentic-engineering/results/pmt-qa-hl-s3/
- 2026-11-23 03:53 — pmt-qa-hl-s3 (11250841, COMPLETED 03:50, general): hl seed 3. Advantage over a random action +0.014 (16 / 26); rank correlation 0.037; top-2 gap 0.017; offset +0.81. Torso: srank 496, dormant 0.0 %, norm 14.6. Three seeds each: hl srank 496–497, dormant 0.0 %, norm 14.2–14.6; c51 451–456, 6.1–7.0 %, 7.0–7.1; pdc-hl-c51 489–490, 0.2–0.4 %, 12.9–13.0. Advantage over random (seed medians): hl −0.000 to +0.014, c51 +0.005 to +0.018, pdc-hl-c51 base −0.001 to +0.032.
- 2026-11-23 04:30 — Q1 at 75k (partial, 2 of 3 c51 lr 1e-4 seeds): c51 lr 1e-4 s2 0.323, s3 0.329; c51 lr 3e-4 s1–s3 0.393, 0.423, 0.462; hl s1–s3 0.231, 0.238, 0.204. At 75k c51 at lr 1e-4 sits between hl and c51 at lr 3e-4: the distributional target still leads hl, and the higher learning rate adds to it (at 50k the two c51 learning rates were equal). To be checked at 100k with intervals.
- 2026-11-23  **pmt-diag-c51-s1**  COMPLETED  sha=7a0a09cae63134165aca058a083c605d157db398  job=11249766  results=slurm-agentic-engineering/results/pmt-diag-c51-s1/
- 2026-11-23 05:19 — pmt-diag-c51-s1 (11249766, COMPLETED 05:16, general): c51 (lr 3e-4) seed 1 final network, per-state W1 diagnostic, 26 games. Acting head vs full GT: median W1 1.097, mean error > 0 in 26 / 26 games, median W1 / GT sd 2.98 (seed-0 grid network: 1.003, W1 / GT sd 2.53). Same over-estimation pattern as §9. Descriptive.
- 2026-11-23 05:28 — Q1 at 75k (partial; c51 lr 1e-4 3 seeds, twohot 2 seeds; h6_scores.py): IQM c51 lr 3e-4 0.421 [0.369, 0.482]; c51 lr 1e-4 0.349 [0.314, 0.389] (0.422, 0.323, 0.329); pdc-hl-c51 0.288 [0.258, 0.324]; twohot 0.217 [0.192, 0.246]; hl 0.216 [0.190, 0.245]. Differences: c51(3e-4) − c51(1e-4) +0.072 [+0.006, +0.141] (16 / 26); c51(1e-4) − hl +0.133 [+0.086, +0.180] (19 / 26); c51(1e-4) − twohot +0.132 [+0.087, +0.180] (21 / 26); twohot − hl +0.001 [−0.039, +0.040] (14 / 26); c51(3e-4) − hl +0.205. Reading: at the shared lr the distributional backup keeps about two thirds of c51's lead over hl (0.133 of 0.205); the higher lr adds the rest. Two-hot = hl again.
- 2026-11-23  **pmt-diag-hl-s1**  COMPLETED  sha=faca39ae8a14490503dd7e6dd718f9ac84e9575f  job=11249751  results=slurm-agentic-engineering/results/pmt-diag-hl-s1/
- 2026-11-23 05:58 — pmt-diag-hl-s1 (11249751, COMPLETED 05:55, general): hl seed 1 final network, per-state W1 diagnostic. Acting head vs full GT: median W1 1.066, mean error > 0 in 26 / 26 games, median W1 / GT sd 2.78 (seed-0 grid network: W1 1.046). Same over-estimation as §9 and as c51 s1 (1.097, 26 / 26). Descriptive.
- 2026-11-23 06:28 — Q1 at 75k, all three twohot seeds (twohot s3 0.242): twohot 0.225 [0.200, 0.255]; c51 lr 1e-4 − twohot +0.124 [+0.078, +0.175] (22 / 26); twohot − hl +0.009 [−0.034, +0.051] (15 / 26). Reading unchanged: twohot = hl < c51.
- 2026-11-23  **pmt-final-c51-lr1e-4-s3**  COMPLETED  sha=d8112c5e038326ef4f218b512b09df0d0c41c386  job=11250629  results=slurm-agentic-engineering/results/pmt-final-c51-lr1e-4-s3/
- 2026-11-23 06:51 — pmt-final-c51-lr1e-4-s3 (11250629, COMPLETED 06:50, general, wall 10.7 h; owner H5/H6): c51 at lr 1e-4, seed 3. Evaluation IQM HNS 0.1146 / 0.2894 / 0.3289 / 0.4607 at 25k / 50k / 75k / 100k; training 0.4289. At 100k it is just above c51 lr 3e-4 seed 1 (0.4520) and below seeds 2–3 (0.5223, 0.5242); above hl s1–s3 (0.263–0.302). Torso check pmt-qa-c51-lr1e-4-s3 (11255759) submitted to its slot.
- 2026-11-23  **pmt-final-c51-lr1e-4-s2**  COMPLETED  sha=d8112c5e038326ef4f218b512b09df0d0c41c386  job=11250628  results=slurm-agentic-engineering/results/pmt-final-c51-lr1e-4-s2/
- 2026-11-23 06:56 — pmt-final-c51-lr1e-4-s2 (11250628, COMPLETED 06:55, general, wall 10.8 h): c51 at lr 1e-4, seed 2. Evaluation IQM HNS 0.0906 / 0.2471 / 0.3230 / 0.4023 at 25k / 50k / 75k / 100k; training 0.4230. Below c51 lr 3e-4 s1–s3 (0.452–0.524), above hl s1–s3 (0.263–0.302). Torso check 11254662 released.
- 2026-11-23  **pmt-diag-c51-s2**  COMPLETED  sha=7a0a09cae63134165aca058a083c605d157db398  job=11249767  results=slurm-agentic-engineering/results/pmt-diag-c51-s2/
- 2026-11-23 07:17 — pmt-diag-c51-s2 (11249767, COMPLETED 07:16, general): c51 seed 2, per-state W1 diagnostic. Acting head vs full GT: median W1 1.046, mean error > 0 in 25 / 26 games, W1 / GT sd 2.77 (seed 1: 1.097, 26 / 26, 2.98). Descriptive. Slot to pmt-diag-pdc-mse-qr-s1 (11249747; observation (b)).
- 2026-11-23  **pmt-qa-c51-lr1e-4-s3**  COMPLETED  sha=2bcb71e55b24cf92d23b0e96659a7e112f2c06a3  job=11255759  results=slurm-agentic-engineering/results/pmt-qa-c51-lr1e-4-s3/
- 2026-11-23 07:39 — pmt-qa-c51-lr1e-4-s3 (11255759, COMPLETED 07:37, general): torso / action check on c51 lr 1e-4 seed 3. Torso: srank 438, dormant 15.8 %, norm 12.9 (c51 lr 3e-4 s1–s3: 451–456, 6.1–7.0 %, 7.0–7.1; hl s1–s3: 496–497, 0.0 %, 14.2–14.6). Advantage over a random action +0.010 (16 / 26); rank correlation 0.032. Reading (fixed 03:13): the lower rank and dormant units stay at lr 1e-4 (stronger here), so they are not a learning-rate effect; the halved feature norm of c51 lr 3e-4 is (at lr 1e-4 the norm is near hl's). One seed; s2 pending.
- 2026-11-23  **pmt-qa-c51-lr1e-4-s2**  COMPLETED  sha=6fd7fb7dd93a63364350371b02982819e09ebc0e  job=11254662  results=slurm-agentic-engineering/results/pmt-qa-c51-lr1e-4-s2/
- 2026-11-23 07:42 — pmt-qa-c51-lr1e-4-s2 (11254662, COMPLETED 07:41, general): c51 lr 1e-4 seed 2. Torso: srank 432, dormant 15.6 %, norm 12.7 (s3: 438, 15.8 %, 12.9). Advantage over a random action +0.006 (13 / 26); rank correlation −0.006. Two seeds: the C51 torso at lr 1e-4 is more compressed than at 3e-4 (rank 432–438, dormant 16 %) with a norm near hl's (12.7–12.9 vs 14.2–14.6): rank / dormancy go with the C51 recipe, the halved norm with the higher lr.
- 2026-11-23  **pmt-final-c51-lr1e-4-s1**  COMPLETED  sha=d8112c5e038326ef4f218b512b09df0d0c41c386  job=11250627  results=slurm-agentic-engineering/results/pmt-final-c51-lr1e-4-s1/
- 2026-11-23  **pmt-diag-hl-s2**  COMPLETED  sha=faca39ae8a14490503dd7e6dd718f9ac84e9575f  job=11249755  results=slurm-agentic-engineering/results/pmt-diag-hl-s2/
- 2026-11-23 07:48 — pmt-final-c51-lr1e-4-s1 (11250627, COMPLETED 07:47, general, wall 11.7 h): c51 lr 1e-4 seed 1. Evaluation IQM HNS 0.1020 / 0.2381 / 0.4222 / 0.4752 at 25k / 50k / 75k / 100k; training 0.4959.
- 2026-11-23 07:48 — Q1 at 100k without twohot (h6_scores.py; 3 seeds each): c51 lr 3e-4 0.493 [0.436, 0.554]; c51 lr 1e-4 0.441 [0.400, 0.479] (0.475, 0.402, 0.461); pdc-hl-c51 0.377 [0.336, 0.423]; hl 0.276 [0.244, 0.307]. c51(3e-4) − c51(1e-4) +0.052 [−0.005, +0.115] (13 / 26); c51(1e-4) − hl +0.166 [+0.125, +0.206] (20 / 26); c51(1e-4) − pdc-hl-c51 +0.064 [+0.014, +0.115]; c51(3e-4) − hl +0.217. At the shared lr c51 keeps 0.166 of its 0.217 lead over hl (≈ 77 %); the lr difference is not significant at 100k. twohot 100k pending.
- 2026-11-23 07:48 — pmt-diag-hl-s2 (11249755, COMPLETED 07:47, general): hl seed 2 W1 diagnostic: median W1 1.094, mean error > 0 in 26 / 26, W1 / GT sd 2.81. Descriptive.
- 2026-11-23  **pmt-final-twohot-s1**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250810  results=slurm-agentic-engineering/results/pmt-final-twohot-s1/
- 2026-11-23 08:05 — pmt-final-twohot-s1 (11250810, COMPLETED 08:04, general, wall 11.7 h): twohot (anchor 7) seed 1. Evaluation IQM HNS 0.0824 / 0.1471 / 0.2194 / 0.2598 at 25k / 50k / 75k / 100k; training 0.2927. At 100k inside hl s1–s3 (0.263–0.302 → just below), far below c51 lr 1e-4 (0.402–0.475). Torso check 11254656 running; twohot s3 check 11256187 chained to its run.
- 2026-11-23  **pmt-final-twohot-s2**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250813  results=slurm-agentic-engineering/results/pmt-final-twohot-s2/
- 2026-11-23 08:06 — pmt-final-twohot-s2 (11250813, COMPLETED 08:05, general, wall 11.7 h): twohot seed 2. Evaluation IQM HNS 0.1137 / 0.1614 / 0.2357 / 0.2752; training 0.2801. Q1 at 100k with twohot s1–s2: twohot 0.258 [0.229, 0.288]; c51 lr 1e-4 − twohot +0.184 [+0.133, +0.233] (22 / 26); twohot − hl −0.018 [−0.060, +0.027] (12 / 26). twohot = hl < c51 at 100k too. s3 ≈ 09:00.
- 2026-11-23 08:10 — Audit of report 01 §12 (independent recomputation by a separate agent; 37 rows counted by script: 29 verified, 5 mismatch, 2 stale, 1 not checkable). Defect: h6_scores.py used the same random generator for every recipe, so a difference A − B resampled both with the same seed choices (intervals too narrow). Fixed (one generator per recipe) and every Δ interval regenerated; no conclusion changes (e.g. 100k c51(1e-4) − hl +0.166 [+0.113, +0.216], was [+0.125, +0.206]; c51(3e-4) − c51(1e-4) +0.052 [−0.018, +0.125]). Text fixes: dithering L6–L8 (not L5–L8); regret s.e. is seed 1; random-to-best gap 0.45 (0.42–0.47); L1 shortest in seeds 1–2, ties L2 in seed 3; stale status lines updated. §12.5 gradient numbers come from §8.3 (not rechecked here; audited in audit 4).
- 2026-11-23  **pmt-qa-c51-lr1e-4-s1**  COMPLETED  sha=6fd7fb7dd93a63364350371b02982819e09ebc0e  job=11254659  results=slurm-agentic-engineering/results/pmt-qa-c51-lr1e-4-s1/
- 2026-11-23 08:43 — pmt-qa-c51-lr1e-4-s1 (11254659, COMPLETED 08:43, general): c51 lr 1e-4 seed 1 torso: srank 435, dormant 14.8 %, norm 12.8; advantage over random +0.010 (16 / 26); rank correlation 0.007. Three seeds: srank 432–438, dormant 14.8–15.8 %, norm 12.7–12.9.
- 2026-11-23  **pmt-qa-twohot-s1**  COMPLETED  sha=6fd7fb7dd93a63364350371b02982819e09ebc0e  job=11254656  results=slurm-agentic-engineering/results/pmt-qa-twohot-s1/
- 2026-11-23 08:44 — pmt-qa-twohot-s1 (11254656, COMPLETED 08:44, general): twohot seed 1 torso: srank 496, dormant 0.0 %, norm 14.5 — the same as hl (496–497, 0.0 %, 14.2–14.6), unlike c51 at the same lr (432–438, 14.8–15.8 %, 12.7–12.9). Advantage over random −0.001 (13 / 26); rank correlation 0.015. Reading (fixed 03:13): the torso compression comes with the distributional backup, not with the C51 head and loss. It goes with the score: the two recipes with the distributional backup (c51 at both lrs) score highest and have the compressed torso; twohot and hl score alike and have alike torsos. One seed; s2, s3 pending.
- 2026-11-23  **pmt-qa-twohot-s2**  COMPLETED  sha=6fd7fb7dd93a63364350371b02982819e09ebc0e  job=11254658  results=slurm-agentic-engineering/results/pmt-qa-twohot-s2/
- 2026-11-23 08:50 — pmt-qa-twohot-s2 (11254658, COMPLETED 08:49, general): twohot seed 2 torso: srank 496, dormant 0.0 %, norm 14.4 (s1: 496, 0.0 %, 14.5) — replicates: twohot torso = hl's. Advantage over random −0.018 (10 / 26); rank correlation 0.008.
- 2026-11-23  **pmt-final-twohot-s3**  COMPLETED  sha=9967524304393a23004d92895cae86d277c73887  job=11250817  results=slurm-agentic-engineering/results/pmt-final-twohot-s3/
- 2026-11-23 09:01 — pmt-final-twohot-s3 (11250817, COMPLETED 09:01, general, wall 11.3 h): twohot seed 3. Evaluation IQM HNS 0.1132 / 0.1861 / 0.2424 / 0.3594; training 0.3092. Q1 final at 100k (3 seeds each; corrected h6_scores.py): twohot 0.291 [0.255, 0.331]; twohot − hl +0.015 [−0.032, +0.065] (12 / 26); c51 lr 1e-4 − twohot +0.150 [+0.094, +0.202] (21 / 26); c51 lr 1e-4 − hl +0.166 [+0.113, +0.216]; c51 lr 3e-4 − c51 lr 1e-4 +0.052 [−0.018, +0.125]. Reading (fixed 20:07): twohot ≈ hl < c51 → the distributional backup gives c51's lead. Q1 closed.
- 2026-11-23  **pmt-diag-pdc-mse-qr-s1**  COMPLETED  sha=faca39ae8a14490503dd7e6dd718f9ac84e9575f  job=11249747  results=slurm-agentic-engineering/results/pmt-diag-pdc-mse-qr-s1/
- 2026-11-23 09:16 — pmt-diag-pdc-mse-qr-s1 (11249747, COMPLETED 09:15, general): pdc-mse-qr seed 1 final network. Base (MSE) head vs full GT: median W1 1.410, mean error > 0 in 25 / 26, W1 / GT sd 4.15 (seed-0 grid network: 1.282). Level heads vs own GT: L1 0.120, L4 0.230, L8 0.372 (L4 / L1 1.83, L8 / L1 2.78). The MSE base errs most of all networks measured (pdc-hl-c51 base s0–s3 0.82–0.93, W1 / sd 2.2–2.5; hl, c51 1.05–1.10, 2.8–3.0), while its QR levels err less than pdc-hl-c51's C51 levels (L1 0.120 vs 0.17). Descriptive; fits observation (b).
- 2026-11-23 09:16 — Correction to the preceding entry: raw W1 is in each run's own return units (Ḡ), so only W1 / GT sd compares across networks. Kept: MSE base W1 / GT sd 4.15 vs pdc-hl-c51 base 2.2–2.5, hl / c51 2.8–3.0. Withdrawn: the raw-W1 comparisons across networks (base 1.41 vs 0.82–1.10; QR L1 0.120 vs C51 L1 0.17).
- 2026-11-23  **pmt-qa-twohot-s3**  COMPLETED  sha=2ccff85d59f669e6297a17c065df0d1ed161ba6b  job=11256187  results=slurm-agentic-engineering/results/pmt-qa-twohot-s3/
- 2026-11-23 09:43 — pmt-qa-twohot-s3 (11256187, COMPLETED 09:42, general): twohot seed 3 torso: srank 496, dormant 0.0 %, norm 14.6. Three seeds: twohot srank 496, dormant 0.0 %, norm 14.4–14.6 = hl. Advantage over random +0.031 (18 / 26); rank correlation 0.038.
- 2026-11-23  **pmt-diag-pdc-mse-qr-s2**  COMPLETED  sha=faca39ae8a14490503dd7e6dd718f9ac84e9575f  job=11249748  results=slurm-agentic-engineering/results/pmt-diag-pdc-mse-qr-s2/
- 2026-11-23 10:03 — pmt-diag-pdc-mse-qr-s2 (11249748, COMPLETED 10:02, general): pdc-mse-qr seed 2. Base head vs full GT: W1 / GT sd 3.79 (median over games), mean error > 0 in 26 / 26. Seeds 1–2: 4.15, 3.79 — above pdc-hl-c51 base (2.2–2.5) and hl, c51 (2.8–3.0). s3 ≈ 10:25.
- 2026-11-23  **pmt-diag-pdc-mse-qr-s3**  COMPLETED  sha=faca39ae8a14490503dd7e6dd718f9ac84e9575f  job=11249749  results=slurm-agentic-engineering/results/pmt-diag-pdc-mse-qr-s3/
- 2026-11-23 10:51 — pmt-diag-pdc-mse-qr-s3 (11249749, COMPLETED 10:17, general): pdc-mse-qr seed 3 base: W1 / GT sd 4.60, mean error > 0 in 26 / 26. Seeds 1–3: 4.15, 3.79, 4.60.
- 2026-11-23 11:54 — Correction (found while rewriting report 01): the claim that the pdc-mse-qr base has "the largest error of every network measured" (W1 / GT sd 3.8–4.6, final seeds 1–3) holds only against the final-network hl, c51 and pdc-hl-c51 heads (2.2–3.0). The seed-0 grid networks of qr (4.08) and c51-precond (3.78) lie in the same range, and pdc-mse-qr's own seed-0 network was 2.64. The rewritten report states the restricted comparison.
- 2026-11-23  **pmt-h7-check**  COMPLETED  sha=cdf399c4aad78e870787ef7a2472a7102ae853ae  job=11258187  results=slurm-agentic-engineering/results/pmt-h7-check/
- 2026-11-23 13:02 — pmt-h7-check (11258187, COMPLETED): the six 100k checkpoints to resume (c51 lr 1e-4, hl, pdc-hl-c51; seeds 1–2) exist with LATEST = ckpt-000100000, has_replay True, replay count 100,000, 2.5–2.6 GB each (10 frame chunks). /data/user_data 275 G used, 226 G free.
- 2026-11-23  **pmt-h7-tests-gpu**  COMPLETED  sha=f489dcd597ac0e39a6614f18296a2df1cec26e8e  job=11258211  results=slurm-agentic-engineering/results/pmt-h7-tests-gpu/
- 2026-11-23  **pmt-h7-check2**  COMPLETED  sha=db4a9b938c6494cf30b6933de9cdbabcc38b4aea  job=11258493  results=slurm-agentic-engineering/results/pmt-h7-check2/
- 2026-11-24  **pmt-h7-ext-hl-s2**  COMPLETED  sha=9437aaef7adb0483f88da5580cf296f9cbb0446d  job=11261051  results=slurm-agentic-engineering/results/pmt-h7-ext-hl-s2/
- 2026-11-24 15:55 — pmt-h7-ext-hl-s2 (11261051, COMPLETED 15:50, general, babel-v5-20): hl seed 2, resumed at 141,850, status done at 400,000 / 400,000. Evaluation IQM HNS 0.398 / 0.400 / 0.392 / 0.424 / 0.444 / **0.463** at 150k–400k (26 games at 400k; 100k = 0.302 in pmt-final-hl-s2); training 0.509. First H7 run at 400k; the readings wait for the other seven.
- 2026-11-25  **pmt-h7-ext-hl-s1**  COMPLETED  sha=9437aaef7adb0483f88da5580cf296f9cbb0446d  job=11261050  results=slurm-agentic-engineering/results/pmt-h7-ext-hl-s1/
- 2026-11-24 23:26 — pmt-h7-ext-hl-s1 (11261050, COMPLETED ≈ 23:20, general, babel-p9-20): hl seed 1, resumed at 142,129, status done at 400,000 / 400,000. Evaluation IQM HNS 0.408 / 0.386 / 0.462 / 0.444 / 0.550 / **0.524** at 150k–400k (26 games each; 100k = 0.263 in pmt-final-hl-s1); training 0.505. Both hl seeds now done at 400k: 0.524 and 0.463.
- 2026-11-25  **pmt-h7-ext-c51-s2**  COMPLETED  sha=9437aaef7adb0483f88da5580cf296f9cbb0446d  job=11261046  results=slurm-agentic-engineering/results/pmt-h7-ext-c51-s2/
- 2026-11-24 23:36 — pmt-h7-ext-c51-s2 (11261046, COMPLETED ≈ 23:32, general, babel-q9-32): c51 lr 1e-4 seed 2, resumed at 142,692, status done at 400,000 / 400,000. Evaluation IQM HNS 0.545 / 0.563 / 0.669 / 0.738 / 0.793 / **0.883** at 150k–400k (26 games each; 100k = 0.402 in pmt-final-c51-lr1e-4-s2); training 0.845. Rises at every evaluation from 150k. Paired with hl s2 (0.463): gap +0.420 at 400k (100k: +0.100).
- 2026-11-25  **pmt-h7-ext-c51-s1**  COMPLETED  sha=9437aaef7adb0483f88da5580cf296f9cbb0446d  job=11261044  results=slurm-agentic-engineering/results/pmt-h7-ext-c51-s1/
- 2026-11-25 00:36 — pmt-h7-ext-c51-s1 (11261044, COMPLETED ≈ 00:31, general, babel-q9-24): c51 lr 1e-4 seed 1, resumed at 134,464, status done at 400,000 / 400,000. Evaluation IQM HNS 0.593 / 0.642 / 0.629 / 0.619 / 0.769 / **0.852** at 150k–400k (26 games each; 100k = 0.475 in pmt-final-c51-lr1e-4-s1); training 0.774.
- 2026-11-25 00:36 — H7 reading (a) (DECISIONS 2026-11-23 13:00), all four runs done. c51 − hl per seed:

  | seed | 100k | 300k (fixed step) | 400k | mean of 350k and 400k |
  |---|---|---|---|---|
  | 1 | +0.212 | +0.175 | +0.328 | +0.273 |
  | 2 | +0.100 | +0.314 | +0.420 | +0.385 |

  The gap is not smaller in both seeds at 300k (seed 1 −0.037, below the interpretable size; seed 2 +0.214), and it is larger in both at 400k. Reading: C51's lead over HL-Gauss persists, and grows, with 4× the data; it is not a data-scarcity effect. Descriptive (2 seeds; single evaluations swing ±0.1–0.15). Final values: c51 0.852, 0.883; hl 0.524, 0.463.
- 2026-11-25  **pmt-h7-nosticky-hl-s1**  COMPLETED  sha=9437aaef7adb0483f88da5580cf296f9cbb0446d  job=11261055  results=slurm-agentic-engineering/results/pmt-h7-nosticky-hl-s1/
- 2026-11-25 11:04 **pmt-h7-nosticky-hl-s1 at 400k**: HNS IQM 0.504 (26 games; 350k 0.505, 300k 0.536). Run extended to 500k (owner); reading (c) moves to the final common step.
- 2026-11-25 12:25 **PDC 400k base evaluation** (catch-up at resume; per-head skipped by owner option 2): pmt-h7-ext-pdc-hl-c51-s1 0.619, -s3 0.694 (350k: 0.549, 0.806). Means at 400k: PDC 0.657, hl 0.493 (+0.163; at 100k +0.128). Descriptive; reading (b) at 500k.
- 2026-11-25 15:25 **pmt-h7-nosticky-c51-s1 at 400k**: HNS IQM 0.929 (350k 0.869). Sticky-off gap c51 − hl at 400k: +0.425 (hl 0.504). One seed; reading (c) at 500k.
- 2026-11-25 17:25 **H7 450k evaluations**: c51 s1 0.952, s2 0.914; hl s1 0.558, s2 0.508; pdc s1 0.698; sticky-off hl 0.508. c51 − hl at 450k: +0.394 (s1), +0.405 (s2). Descriptive; final readings at 500k.
- 2026-11-25 19:25 **pmt-h7-ext-pdc-hl-c51-s3 at 450k**: 0.715 (400k 0.694). PDC mean at 450k 0.707 vs hl 0.533 (+0.174; 400k +0.163; 100k +0.128). Descriptive; reading (b) at 500k.
- 2026-11-25 21:25 **pmt-h7-nosticky-c51-s1 at 450k**: 0.857 (400k 0.929). Sticky-off gap c51 − hl at 450k: +0.350 (400k +0.425). One seed; reading (c) at 500k.
- 2026-11-26  **pmt-h7-ext-hl-s1**  COMPLETED  sha=224a26cadc7a306706e700db03cda75b8b2fa6d3  job=11276550  results=slurm-agentic-engineering/results/pmt-h7-ext-hl-s1/  previous=slurm-agentic-engineering/results/pmt-h7-ext-hl-s1/.prev-11261050-20261126T030359Z/
- 2026-11-25 22:04 **pmt-h7-ext-hl-s1 at 500k** (job 11276550, DONE): HNS IQM 0.591 (450k 0.558; 400k 0.524). eval.jsonl continuous 150k–500k, 26 games each; summary done 500000/500000. Mean of 450k and 500k: 0.575.
- 2026-11-26  **pmt-h7-ext-c51-s1**  COMPLETED  sha=224a26cadc7a306706e700db03cda75b8b2fa6d3  job=11276548  results=slurm-agentic-engineering/results/pmt-h7-ext-c51-s1/  previous=slurm-agentic-engineering/results/pmt-h7-ext-c51-s1/.prev-11261044-20261126T031633Z/
- 2026-11-25 22:16 **pmt-h7-ext-c51-s1 at 500k** (job 11276548, DONE): HNS IQM 0.877 (450k 0.952; 400k 0.852). eval.jsonl continuous 150k–500k, 26 games each; summary done 500000/500000. Mean of 450k and 500k: 0.915. Seed 1, c51 − hl: 500k +0.286; mean of 450k/500k +0.340 (hl 0.575).
- 2026-11-26  **pmt-h7-ext-c51-s2**  COMPLETED  sha=224a26cadc7a306706e700db03cda75b8b2fa6d3  job=11276549  results=slurm-agentic-engineering/results/pmt-h7-ext-c51-s2/  previous=slurm-agentic-engineering/results/pmt-h7-ext-c51-s2/.prev-11261046-20261126T033509Z/
- 2026-11-25 22:35 **pmt-h7-ext-c51-s2 at 500k** (job 11276549, DONE): HNS IQM 0.847 (450k 0.914; 400k 0.883). eval.jsonl continuous 150k–500k, 26 games each; summary done 500000/500000. Mean of 450k and 500k: 0.880.
- 2026-11-26  **pmt-h7-ext-hl-s2**  COMPLETED  sha=224a26cadc7a306706e700db03cda75b8b2fa6d3  job=11276551  results=slurm-agentic-engineering/results/pmt-h7-ext-hl-s2/  previous=slurm-agentic-engineering/results/pmt-h7-ext-hl-s2/.prev-11261051-20261126T033736Z/
- 2026-11-25 22:37 **pmt-h7-ext-hl-s2 at 500k** (job 11276551, DONE): HNS IQM 0.454 (450k 0.508; 400k 0.463). eval.jsonl continuous 150k–500k, 26 games each; summary done 500000/500000. Mean of 450k and 500k: 0.481.
- 2026-11-25 22:37 **Reading (a) at 500k (all 4 sticky-on c51/hl runs done).** c51 − hl per seed:

  | seed | 100k | 300k | 400k | 500k | mean of 450k and 500k |
  |---|---|---|---|---|---|
  | 1 | +0.212 | +0.175 | +0.328 | +0.286 | +0.340 |
  | 2 | +0.100 | +0.314 | +0.420 | +0.393 | +0.399 |

  The lead is larger at 500k than at 100k in both seeds, on the single 500k evaluation and on the 450k/500k mean. Reading unchanged from 400k: C51's lead over HL-Gauss persists with 5× the data; it is not a data-scarcity effect. Descriptive (2 seeds).
- 2026-11-26  **pmt-h7-nosticky-hl-s1**  COMPLETED  sha=224a26cadc7a306706e700db03cda75b8b2fa6d3  job=11276556  results=slurm-agentic-engineering/results/pmt-h7-nosticky-hl-s1/  previous=slurm-agentic-engineering/results/pmt-h7-nosticky-hl-s1/.prev-11261055-20261126T034409Z/
- 2026-11-25 22:44 **pmt-h7-nosticky-hl-s1 at 500k** (job 11276556, DONE): HNS IQM 0.566 (450k 0.508; 400k 0.504). eval.jsonl continuous 50k–500k, 26 games each; summary done 500000/500000. Mean of 450k and 500k: 0.537. Reading (c) waits for sticky-off c51 at 500k.
- 2026-11-26  **pmt-h7-nosticky-c51-s1**  COMPLETED  sha=224a26cadc7a306706e700db03cda75b8b2fa6d3  job=11276555  results=slurm-agentic-engineering/results/pmt-h7-nosticky-c51-s1/

### 2026-11-26 02:25 EST — sticky-off c51 s1 done at 500k; reading (c) applied
- `pmt-h7-nosticky-c51-s1` (job 11276555): 500k HNS IQM 0.961 (450k 0.857; noise mean of 450k and 500k 0.909). 26 games, done 500000/500000, logs carried from 9437aae.
- Gap c51 − hl, sticky actions off, seed 1: 100k +0.086, 200k +0.218, 300k +0.294, 400k +0.425, 450k +0.350, 500k +0.394; noise mean +0.372 (c51 0.909, hl 0.537).
- Reading (c) (DECISIONS 2026-11-23 13:00/18:08): c51 is clearly above hl (≥ ~0.1) at the common step, so the c51 lead does not depend on sticky actions. One seed: descriptive only.
- 2026-11-26  **pmt-h7-ext-pdc-hl-c51-s1**  COMPLETED  sha=224a26cadc7a306706e700db03cda75b8b2fa6d3  job=11276554  results=slurm-agentic-engineering/results/pmt-h7-ext-pdc-hl-c51-s1/

### 2026-11-26 02:50 EST — PDC s1 done at 500k, with the per-head evaluation
- `pmt-h7-ext-pdc-hl-c51-s1` (job 11276554): 500k base HNS IQM 0.571 (450k 0.698; noise mean 0.634). 26 games, done 500000/500000, logs carried from 9437aae. Per-head evaluation took 16,020 s in total (base part 1,777 s).
- Curve 150k–500k: 0.400, 0.463, 0.548, 0.596, 0.549, 0.619, 0.698, 0.571. The 500k drop (−0.127) is of the same kind as the 350k dip (−0.047) and the c51 sticky-off 450k dip (−0.072); use the noise mean.
- Per-head HNS IQM at 500k (each head acting alone): L1 0.281, L2 0.445, L3 0.483, L4 0.487, L5 0.524, L6 0.522, L7 0.493, L8 0.539. Heads rise with level; every single head is below the base policy (0.571). Descriptive, 1 seed; PDC s3 pending.
- 2026-11-26  **pmt-h7-ext-pdc-hl-c51-s3**  COMPLETED  sha=224a26cadc7a306706e700db03cda75b8b2fa6d3  job=11276536  results=slurm-agentic-engineering/results/pmt-h7-ext-pdc-hl-c51-s3/

### 2026-11-26 05:20 EST — H7 complete: all 8 runs at 500k; readings (a), (b), (c); report 01 §9
- `pmt-h7-ext-pdc-hl-c51-s3` (job 11276536, done ≈ 04:43): 500k base 0.835 (450k 0.715; noise mean 0.775). Per-head L1 0.318 … L8 0.585, max L6 0.628; all below base. 26 games, done 500000/500000, logs carried.
- Pooled IQM (26 games × 2 seeds) at 500k: C51 (lr 1e-4) 0.859, PDC HL-Gauss + C51 0.649, HL-Gauss 0.515; noise means 0.883, 0.665, 0.516.
- (a) c51 − hl pooled: 100k +0.161 → 500k +0.344 (mean 450k/500k +0.367); larger in both seeds → the lead persists and grows; not a data-scarcity effect up to 5× data.
- (b) pdc − hl pooled: +0.125 → +0.134 (mean +0.149); seed-IQM mean +0.128 → +0.181 → holds, does not grow. Selection bias: PDC s1, s3 were the top 2 of 4 at 100k; all-seed gap at 100k +0.090. C51 − PDC grows +0.036 → +0.210.
- (c) sticky off, seed 1: c51 − hl +0.394 at 500k (mean +0.372) → C51's lead does not depend on sticky actions.
- PDC per-head pooled at 500k: L1 0.293 … best L6 0.563, base 0.649; 16/16 heads below base; L1 weakest in both seeds (as §5.4 at 100k).
- All 80 evaluations and 16 head scores recomputed from raw returns (scripts/h7_addendum.py): max diff 5e-06. Report 01 §9 + abstract note + Figure 4; audit 6 (10/10 verified).
