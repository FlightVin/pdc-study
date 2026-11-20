# 00 — 1-D understanding: do critic heads learn the distributions they are meant to learn?

**Status: open — runs of Part A (tabular, 5 variants; MLP on C) and Part B (measurements 1–3) are done and harvested;
the MLP κ 0.01 control and the rollout check (P1.7) are done; the Part A reading checks and the MLP step-size
robustness runs are done; the A6 control is done; not done: the audit.** Updated 2026-11-20 07:48 EST. Phase 1 of 2
of study 2. **Deadline (Amendment H1): complete by Sunday 2026-11-22 12:00 EST (milestone M5); both reports by
Monday 2026-11-23 11:00 EST.** Definition of the work:
[`research-artifacts/project.md`](research-artifacts/project.md) §5. Source sketch (read-only):
[`../2026-11-17-pdc-atari/next_1d_task_pdc_sketch.md`](../2026-11-17-pdc-atari/next_1d_task_pdc_sketch.md).

> **How this report is kept (project.md §8.2 step 6, §9).** Update it at every hourly review that brings new
> evidence. Add results only from harvested files, each with its source path and the mark *final* or *partial*.
> Keep predictions marked as predictions until tested. Report negative results with the same weight as positive
> ones. Add every research decision to §10 with its date and reason. Do not mark the report complete while any
> Phase 1 job runs. At gate G1, add the audit summary and the certification statement (§11).

## 1. Questions

- **A (sketch §1–§7).** State by state, does each critic head learn the return distribution it is supposed to
  learn? In particular, does PDC level k learn "k random steps, then the mean value", so that the levels move from
  the mean towards the full return distribution?
- **B (sketch §8).** Does the "explorer" reading of the professor's note do anything? The note: "Explorer and
  exploitative (dist vs mean) – uses argmax of distribution (top-N); IQL style." Reading 1 keeps the PDC critic
  unchanged and adds a second action rule that scores candidate actions by the top half of a PDC level.

**Why a toy task.** In Atari the true return distribution can only be estimated by rollouts, which are costly and
noisy. In a small task whose rules we write, it can be computed exactly. Every distance then compares a head with
the truth, not with another estimate. The professor suggested measuring W1 and W2, state-conditioned, between the
ground truth (GT) and the predictions.

## 2. Verified context

| fact | source |
|---|---|
| A PDC is a base head (the mean critic Q⁰) plus levels: level k = Law(r + γ·level k − 1 at (s′, a′)); a level-k sample is r₀ + … + γ^(k−1) r_(k−1) + γᵏ·Q⁰(s_k, a_k) | PDC draft, Definition 2.1 and Lemma 2.1 (vault, read-only) |
| W1 = ∫\|F − G\| dx; W2 = (∫₀¹(F⁻¹ − G⁻¹)² du)^½; \|Δmean\| ≤ W1 ≤ W2; W2² = Δmean² + W2²(centred) ≥ Δmean² + Δsd²; W2 is infinite for t₂ rewards | 1-D sketch §1 |
| First study: on an MSE base, C51 levels lowered the score in 24/24 pairs (2 acting heads × 4 games × 3 seeds) and inflated value; QR levels raised it in 21/24; the harm acted through the shared trunk (Breakout) | `../2026-11-17-pdc-atari/research-artifacts/HANDOVER.md`; addendum A2 |
| Earlier small tasks: "the policy-made spread of the one-step target is at most a third of an atom spacing after the first few thousand steps"; "Eight copies of level 1 do as well as eight levels"; the actor always read the mean of one head | vault note 09 (read-only) |
| Tabular regimes (each method against TD, at its own best step size): deterministic — TD best; random transitions — QR better, C51 and preconditioned C51 about equal; Gaussian reward noise — QR better, C51 lowest error; t₂ noise — QR much better, preconditioned C51 lowest on one transition type | [`../2026-11-17-pdc-atari/distributional_td_regimes.md`](../2026-11-17-pdc-atari/distributional_td_regimes.md) |
| With deterministic transitions and true values, every level has mean Q⁰(s, a), and its variance is Σ_(j=1..k) γ^(2j)·E[A²]: the spread is the policy's indecision | [`../2026-11-17-pdc-atari/initial-pondering-on-exploration.md`](../2026-11-17-pdc-atari/initial-pondering-on-exploration.md) §3.2 |

**Exact spread of task B** (arithmetic, not a run; `research-artifacts/scripts/toyB_exact_spread.py`, run
2026-11-19 22:30; matches the sketch §8.6). Fixed policy "right with probability p", γ = 0.99; median over all
(state, action) pairs of gap = top-half mean − mean of level k. One atom spacing at 101 atoms on [0, 1] is 0.01.

| p | N = 10: k = 1 | 2 | 4 | 8 | N = 20: k = 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.089 | 0.089 | 0.132 | 0.181 | 0.033 | 0.033 | 0.049 | 0.070 |
| 0.7 | 0.018 | 0.033 | 0.038 | 0.051 | 0.013 | 0.024 | 0.028 | 0.041 |
| 0.9 | 0.002 | 0.005 | 0.009 | 0.009 | 0.002 | 0.004 | 0.009 | 0.014 |
| 0.99 | 0.000 | 0.000 | 0.001 | 0.001 | 0.000 | 0.000 | 0.001 | 0.001 |

So the explorer can differ from the exploiter only while the policy is still undecided (p ≤ 0.7) or under a high
softmax temperature.

## 3. Design (full specification: project.md §5)

### 3.1 Part A — the chain

- 20 states in a line; one action (move right); leaving state 19 ends the episode; γ = 0.9.
- The delayed coin: on the move 10 → 11 the reward is +1 or −1 with probability ½. All other rewards are 0. From
  state s ≤ 10 the return's randomness lies exactly 10 − s steps ahead.

| variant | change | regime |
|---|---|---|
| D | no coin; everything fixed | deterministic |
| C | the coin | randomness at a known distance |
| S | C, plus each move fails with probability 0.25 (stays, reward 0) | random transitions |
| G | C, plus Gaussian noise (sd 0.5) on every reward | reward noise |
| T | C, plus t₂ noise (scale 0.5) on every reward | heavy-tailed noise (W1 only) |

- **Ground truth:** the distributional Bellman equation on a grid of spacing 0.001 (adds at most 0.005 to W1),
  checked against 10⁶ Monte Carlo episodes per state. Level-k targets with the true value and with the learned base
  value.
- **Learners (9 per variant):** MSE, HL-Gauss, C51, preconditioned C51, QR; PDC (HL-Gauss base + C51 levels) and PDC
  (MSE base + QR levels), each with L = 4 and L = 8. One-step targets. Defaults: 101 atoms or bins, 200 quantiles,
  HL-Gauss σ = 0.75 bin widths.
- **Stages:** tabular with plain SGD on all five variants; an MLP (2 hidden layers of width 64, LayerNorm, Adam) on
  variant C only (H1 C7).
- **Protocol:** about 20,000 updates; about 8 log-spaced step sizes per head, chosen on seeds 0–2; results on
  seeds 100–109.
- **Measurements per state and head:** W1 and W2 to the full-return GT; for PDC levels also to their own level-k
  targets; mean error, standard-deviation error, 10/50/90 % quantiles; at the end and at 10 points during training.
- **Rollout check:** W1 and W2 of a 100-rollout estimate against the exact GT, per state (the estimation error
  that the Atari diagnostic will carry).

### 3.2 Part B — the explorer

- **Task B (deceptive line):** N ∈ {10, 20, 40} states; start at state 2; the near end pays 0.1, the far end 1;
  γ = 0.99. A random walk reaches the far end first with probability 2/(N − 1): 0.22, 0.11, 0.05.
- **Task B2 (choice or luck):** a fork with two forced 3-step paths; safe path pays 1; coin path pays 2 or 0 (B2a,
  equal means) or 1.8 or 0 (B2b, mean 0.9).
- **Critic:** base Q⁰ by mean regression over N = 4 next actions from π = softmax(Q⁰ / T); levels 1–8 categorical
  (101 atoms); T ∈ {0.02, 0.05, 0.2}.
- **Arms:** exploiter (best of 4 on Q⁰); explorer with learned levels, with exact (oracle) levels, and with the
  actions-only statistic U_k, each at k ∈ {1, 2, 4, 8}; ε-greedy (ε = 0.1); count bonus (β ∈ {0.01, 0.1}).
- **Measurements:** 1, spread check (exact vs learned gap at fixed p ∈ {0.5, 0.7, 0.9, 0.99}); 2, discovery time,
  commitment time and final return (30 seeds, 2,000 episodes); 3, the share of episodes on the coin path in B2a and
  B2b, and the return lost in B2b.

## 4. Hypotheses (registered predictions; status from harvested runs)

Results that support or contradict a prediction are in §6–§7 with their sources. "Provisional" means the reading
is not yet audited.

| id | prediction | status |
|---|---|---|
| A1 | Each PDC level matches its own level-k target at every state (small W1). | **supported for C51 levels and κ = 0.01 QR levels in C and S; weaker in G and T; not for κ = 1 QR levels**, whose error grows with k (provisional, §6.4) |
| A2 | Variant C, against the full return: level k is exact at states s ≥ 11 − k and a point mass at the mean farther left, where W1 = γ^(10 − s); the ladder heat map shows a diagonal edge; the distance falls as k grows. | **supported for C51 levels and κ = 0.01 QR levels; not for κ = 1 QR levels** (provisional, §6.4) |
| A3 | The HL-Gauss base is right in the mean everywhere; its shape has a floor set by σ. | **mean: supported** (error 0.005–0.044, close to MSE); **shape: the σ floor holds only in D**; in C–T its W1 (0.25–1.06) comes from the multi-step randomness it does not learn (provisional, §6.3) |
| A4 | MSE is right in the mean; its W1 to the GT equals the mean absolute deviation of the return. | **supported in all five variants** (W1 = MAD within 0.0015; §6.3) |
| A5 | Variant D: each head reaches its representation floor (W1 ≈ 0 for MSE and QR; of the order of the atom spacing for categorical heads; the σ floor for HL-Gauss). Reconciled from the sketch's "every head reaches W1 ≈ 0" (project.md §11 R4). | **supported, but weakly tested**: every return in D is 0, an atom of the support, so the categorical heads are exact (W1 0.000); HL-Gauss sits at its σ floor (W1 0.016) (§6.3) |
| A6 | Variants S, G, T: each of QR, C51 and preconditioned C51, compared with MSE (the TD baseline) in mean error, matches its cell of the tabular literature (§2) in the nearest row (S: random transitions; G: Gaussian noise; T: t₂ noise). No QR-vs-C51 order is predicted: the literature never compared them directly (project.md §11 R11). | **supported for QR; not supported for C51 and preconditioned C51 in S; undecided for both in G and for preconditioned C51 in T** (§6.3, A6 control, 10 seeds): at its own best step size for the mean, QR beats MSE in S, G and T at both κ; C51 beats MSE in T; both categorical heads are worse than MSE in S, where the literature reads about equal |
| B1 | The learned gap matches the exact gap where the exact gap exceeds one atom spacing, and collapses below it. | **first half supported, second half not** (provisional, §7.1): below one atom spacing the learned gap stays at 0.006–0.020 |
| B2 | Discovery time grows sharply with N for the exploiter, ε-greedy and every explorer; no explorer is faster than the exploiter (it may be slower); the count bonus is fastest and grows slowly with N. | **mixed** (provisional, §7.2): discovery falls sharply with N for every arm; the count bonus is fastest at N = 10 but also fails at N = 40; the learned explorer discovers more often than the exploiter at N = 20, T = 0.2 |
| B3 | The oracle explorer commits faster than the exploiter at high T, the advantage growing with k; the learned explorer matches the oracle only where the gap exceeds the atom spacing; at low T no arm differs. | **not supported as stated** (provisional, §7.2): commitment occurs only at N = 10: the oracle at k = 8 at every T (final success 0.20–0.40), and the learned explorer at k = 2 at T = 0.2 (0.23), where the oracle at k = 2 never commits |
| B4 | For k < 3 every rule splits about evenly in B2a and prefers the safe path in B2b; for k ≥ 3 the level explorer prefers the coin path in both and loses return in B2b; the actions-only explorer behaves like the exploiter. | **mixed** (provisional, §7.3): no even split (lock-in to the safe path); the oracle at k = 4 chooses the coin path more often but not in the majority; the learned explorer shows the opposite trend in k; actions-only = exploiter |

## 5. Plan and status

| step | work | status | evidence |
|---|---|---|---|
| P1.0 | start-up checks; `venv2`; `scripts/env_study2.sh` | done | IMPLEMENTATION-LOG 2026-11-19 23:40 |
| P1.1 | W1/W2 library (`pdc_wdist`) and tests | done | commit cc43347; 26 tests |
| P1.2 | environments, GT solver, level-k targets and tests; reproduce the task-B spread table | done | commit aa480ed; 32 tests; §7.1 reproduces the table |
| P1.3 | heads, learners and tests | done | commit befc076; 33 tests |
| P1.4 | canary (variant C, all heads, 20,000/40,000 updates) | done | p1d-a-tabg-C (job 11221390, commit 91967f9); led to the 200,000-update budget (§10) |
| P1.5 | Part A, tabular, 5 variants, 200,000 updates (one extension to 400,000) | runs done; reading in progress | p1d-a-tab200 (job 11221576, commit 7447e41) |
| P1.6 | Part A, MLP on variant C (H1 C7) | κ = 1, κ = 0.01 and step-size robustness done | p1d-a-mlp-C (job 11221653, commit 8ff0f05); p1d-a-mlp-C-k001g (job 11222923, commit 31c30f0); p1d-a-reading (job 11223049) |
| P1.7 | rollout check | done | p1d-a-rollout (job 11222985, commit eba7ed5); §6.6 |
| P1.8 | Part B, measurements 1, 2, 3 | done (registered sizes, no fallback) | p1d-b-m2 (job 11221702), p1d-b-m13 (job 11221703), commit 8ff0f05; analysis p1d-ab-analyze (job 11222806, commit 7b21caa) |
| P1.9 | Phase 1 audit; report complete; due Sun 12:00 (M5) | not started | — |

**Coverage (runs done / planned).**

| block | done / planned |
|---|---|
| Part A, κ = 1 (9 learners × (8 step sizes × 3 selection seeds + 10 reporting seeds); tabular × 5 variants + MLP × variant C) | 1,836 / 1,836, plus the edge-extension step sizes |
| Part A, κ = 0.01 control (QR, PDC MSE+QR L4 and L8) | tabular 510 / 510; MLP 102 / 102 |
| Part A, A6 control (variants C, S, G, T × 5 learners × (8 step sizes × 3 selection seeds + 10 reporting seeds)) | 680 / 680 (10 min 53 s on one 16-core allocation) |
| Part A rollout check (5 variants × K ∈ {25, 100, 400} × 10 seeds) | 150 / 150 |
| Part B measurement 1 (N ∈ {10, 20} × p ∈ {0.5, 0.7, 0.9, 0.99} × 10 seeds, 20,000 episodes; each run learns all k) | 80 / 80 |
| Part B measurement 2 (16 configurations × 3 lengths × 3 temperatures × 30 seeds) | 4,320 / 4,320 |
| Part B measurement 3 (B2a, B2b × 13 arm settings × 30 seeds) | 780 / 780 |

**Compute.** Part A tabular: 2 h 08 min on one 16-core allocation; Part B: 8 min 49 s (measurement 2) and 10 min 29 s
(measurements 1 and 3). All ran on `general` with the GPU unused (rule E3, project.md §5.6), because the CPU queue
gave no start.

## 6. Results — Part A

Sources (harvested): `slurm-agentic-engineering/results/p1d-a-tab200/` (selection and run summaries),
`…/results/p1d-ab-analyze/` (tables, convergence, figures; the per-learner arrays stay on the cluster in
`$S2/p1d/tab200_results/`). Mirror: `research-artifacts/` (to add at the gate). All numbers below are **final** for
these runs unless marked.

### 6.1 Ground truth and Monte Carlo check (final)

10⁶ episodes per state, 20 states, pass rule W1 ≤ 0.005 + 3 bootstrap SE (project.md §5.2).

| variant | states passed | max W1 (GT, MC) | note |
|---|---|---|---|
| C | 20 / 20 | 0.0018 | |
| D | 20 / 20 | 0.0000 | |
| S | 20 / 20 | 0.0014 | |
| G | 20 / 20 | 0.0029 | |
| T, unclipped | 18 / 20 | 0.0133 | expected: t₂ returns have infinite variance (DECISIONS 2026-11-19 23:53) |
| T, both laws clipped to [−10, 10] (registered rule) | 20 / 20 | 0.0066 | `p1d-ab-analyze/tclip/t_clip10_1e6.txt` |

### 6.2 Step-size selection and convergence (final)

Each learner's step size was chosen on seeds 0–2 at 200,000 updates; the R7 rule extended a run once to 400,000
updates when the selection metric still fell by more than 5 % over the last tenth (on the selection seeds).

- **Extensions.** R7 triggered for 23 of the 48 runs outside variant D (C 6/12, S 7/12, G 10/12, T 0/12). In D the
  metric is at numerical zero (≤ 3e-5 for every learner), so its relative drops and step-size edges mean nothing.
- **Edges.** After the edge extension, only MSE on G and T stays at the lowest step size (9.8e-4).
- **Convergence at the final budget (10 reporting seeds; `p1d-ab-analyze/convergence/convergence.md`).** The metric
  still falls by more than 5 % between 0.9 T and T for 10 of 45 κ = 1 tabular runs, 4 of 15 κ = 0.01 runs and 4 of 9
  MLP runs. For most of these the selection-seed curve over the last three checkpoints goes up and down (for example
  S HL-Gauss 0.0073, 0.0043, 0.0080): the metric is at its noise floor, and a single 0.9 T-to-T comparison catches
  noise. A downward trend remains for MSE on C (0.0091, 0.0063, 0.0049) and G (0.0266, 0.0131, 0.0107) and for PDC
  MSE+QR L4 at κ = 0.01 on G (0.036, 0.027, 0.022); their reported distances are upper bounds of the fixed point. All
  these values are small (0.005–0.03) next to the differences between learners (for example QR at κ = 1: 0.25).
- **Quantile Huber κ.** At κ = 1 (the Atari setting) QR stays far from the GT; κ = 0.01 removes most of the gap
  (selection metric, seed mean of 10):

| variant | QR, κ = 1 | QR, κ = 0.01 | PDC MSE+QR L4, κ = 1 → 0.01 | PDC MSE+QR L8, κ = 1 → 0.01 |
|---|---|---|---|---|
| C | 0.247 | 0.019 | 0.069 → 0.011 | 0.122 → 0.017 |
| S | 0.223 | 0.018 | 0.052 → 0.015 | 0.092 → 0.016 |
| G | 0.461 | 0.038 | 0.195 → 0.025 | 0.285 → 0.032 |
| T | 0.753 | 0.302 | 0.378 → 0.220 | 0.518 → 0.263 |

- **Budget sensitivity (variant C).** At the pilot's 20,000/40,000 updates the step sizes and distances differ from
  the 200,000-update result (pilot: `results/p1d-a-tabg-C/`). The comparison table goes into §6.3.

### 6.3 Per-state distances, tabular stage (variants D, C, S, G, T)
Tables per variant: `p1d-ab-analyze/partA/tab_k1/partA_tabular_<V>.md` (κ = 1) and `…/tab_k001/` (κ = 0.01);
figures `distance_vs_state_tabular_{w1,w2,abs_mean_err}.png`. Per-state checks:
`results/p1d-a-reading/reading/partA_reading.md` (job 11223049, commit 170c08f). Reading of A1, A3 and A5: in
progress.

**Base heads, state means at the final checkpoint (seed mean of 10):** mean error | W1 to the GT.

| variant | MSE | HL-Gauss | C51 | preconditioned C51 | QR κ = 1 | QR κ = 0.01 |
|---|---|---|---|---|---|---|
| D | 0.000 \| 0.000 | 0.000 \| 0.016 | 0.000 \| 0.000 | 0.000 \| 0.000 | 0.000 \| 0.000 | 0.000 \| 0.000 |
| C | 0.006 \| 0.343 | 0.006 \| 0.297 | 0.024 \| 0.039 | 0.057 \| 0.070 | 0.144 \| 0.247 | 0.004 \| 0.019 |
| S | 0.005 \| 0.293 | 0.005 \| 0.254 | 0.016 \| 0.025 | 0.039 \| 0.045 | 0.051 \| 0.224 | 0.003 \| 0.018 |
| G | 0.015 \| 0.884 | 0.025 \| 0.451 | 0.036 \| 0.063 | 0.044 \| 0.065 | 0.158 \| 0.461 | 0.029 \| 0.038 |
| T | 0.041 \| 1.897 | 0.044 \| 1.058 | 0.078 \| 0.259 | 0.075 \| 0.223 | 0.359 \| 0.753 | 0.088 \| 0.302 |

**A3 and A5.** HL-Gauss is right in the mean (error 0.005–0.044, close to MSE's). Its W1 to the GT is σ-limited only in
D (0.016). In C–T its W1 (0.25–1.06) is close to MSE's: with one-step targets it learns the spread of the next reward
only, so it misses randomness that lies several steps ahead. In D every return is 0 (no coin, zero move reward), and
0 is an atom of the support, so the categorical and quantile heads are exact; D therefore tests stability, not the
representation floor that A5 describes.

**A4.** MSE's W1 equals the GT's mean absolute deviation around the true value at every state: largest difference
0.0000 (C), 0.0008 (S), 0.0003 (G), 0.0015 (T).

**A6, at the R5 step sizes** (chosen on W1 for C51 and QR): MSE has the lowest mean error in every variant. A6 asks a
different question: the literature compares each method with TD at the method's own best step size **for the mean**.
The A6 control does that (*final*; p1d-a-a6, job 11223696, commit bf4433a; DECISIONS 2026-11-20 05:35 and 07:28).
Per variant and learner it sweeps 8 log-spaced step sizes in a lower range, chooses the one with the lowest mean error
on selection seeds 0–2 (200,000 updates), and reports seeds 100–109 at that step size. No chosen step size is at the
edge of its range. Mean error is the state mean of |learned mean − true value| at the last checkpoint.

| variant | MSE | C51 | preconditioned C51 | QR κ = 1 | QR κ = 0.01 |
|---|---|---|---|---|---|
| C | 0.0055 [0.0041, 0.0072] | 0.0093 [0.0071, 0.0121] | 0.0067 [0.0054, 0.0080] | 0.0023 [0.0018, 0.0029] | 0.0040 [0.0030, 0.0054] |
| S | 0.0043 [0.0036, 0.0050] | 0.0077 [0.0063, 0.0096] | 0.0066 [0.0057, 0.0076] | 0.0023 [0.0020, 0.0027] | 0.0026 [0.0019, 0.0033] |
| G | 0.0181 [0.0151, 0.0217] | 0.0161 [0.0146, 0.0178] | 0.0169 [0.0148, 0.0192] | 0.0076 [0.0069, 0.0085] | 0.0085 [0.0077, 0.0095] |
| T | 0.0548 [0.0457, 0.0665] | 0.0353 [0.0291, 0.0426] | 0.0455 [0.0398, 0.0514] | 0.0100 [0.0085, 0.0121] | 0.0105 [0.0088, 0.0130] |

Brackets: 95 % percentile bootstrap interval of the 10-seed mean, per method. Below, "better" or "worse" means the
two intervals do not overlap; "within noise" means they overlap. This is a conservative test (not a paired one).

| variant | method | literature, against TD (§2) | here, against MSE | matches? |
|---|---|---|---|---|
| S | QR (κ = 1; κ = 0.01) | better | better (0.54×; 0.60×) | yes |
| S | C51 | about equal (read from a small plot) | worse (1.81×) | no |
| S | preconditioned C51 | about equal (read from a small plot) | worse (1.54×) | no |
| G | QR (κ = 1; κ = 0.01) | better | better (0.42×; 0.47×) | yes |
| G | C51 | better (lowest error) | 0.89×, within noise | undecided |
| G | preconditioned C51 | better | 0.93×, within noise | undecided |
| T | QR (κ = 1; κ = 0.01) | better, by a lot | better, by a lot (0.18×; 0.19×) | yes |
| T | C51 | better | better (0.64×) | yes |
| T | preconditioned C51 | better (lowest on one transition type) | 0.83×, within noise | undecided |

So QR matches its cell in all three variants at both κ. C51 matches in T, is lower than MSE but within noise in G,
and is worse in S. Preconditioned C51 is worse in S and within noise in G and T. Following project.md §11 R11, the
table does not rank QR against C51. Three differences from the literature can explain a mismatch. The papers used
other discounts (0.9 and 0.7) and other chains. Kastner et al. spread their atoms over [−100, 100], which by their own
variance result may understate C51 in rows 2–3. The S cells for C51 come from a small plot.

**The step size for the mean is not the step size for the shape.** The mean-optimal step size is about 4 times smaller
than R5's for C51, 13–70 times for preconditioned C51, and 370–1,900 times for κ = 1 QR. At its mean-optimal step size,
preconditioned C51 has a larger W1 than MSE in C (0.376 against 0.343) and T (2.90 against 1.90): its shape is worse
than a point mass at the mean. The cause is not tested. Table and scripts: `research-artifacts/scripts/a6_table.py`,
`a6_extract.sh`; numbers: `research-artifacts/results/a6_control_cells.json`.

### 6.4 PDC ladders
Figures `ladder_tabular_<V>_<learner>.png` stay on the cluster (`$S2/p1d/analysis/partA/`). A2 is checked per state
instead (`partA_reading.md`): the learned level k's W1 to the full return against the prediction γ^(10 − s) for
s ≤ 10 − k and 0 beyond.

| PDC learner (variant C) | levels | W1 at s = 0 (prediction 0.3487) | largest deviation from the prediction (state) |
|---|---|---|---|
| HL-Gauss + C51 levels, L4 and L8 | L1–L8 | 0.345–0.346 | 0.098–0.099 (s = 10, the coin state) |
| MSE + QR levels, κ = 0.01, L4 | L1–L4 | 0.348 | 0.017–0.028 |
| MSE + QR levels, κ = 0.01, L8 | L1–L8 | 0.346–0.349 | 0.029–0.044 |
| MSE + QR levels, κ = 1, L4 and L8 | L1–L8 | 0.329–0.341 | 0.39–0.62 (s = 8–10) |

The full-return distance falls with k in every variant for C51 levels and κ = 0.01 QR levels (state means, C: 0.293
at L1, 0.180 at L4, 0.078 at L8), and barely for κ = 1 QR levels (0.305 to 0.281). The C51 levels' largest deviation
sits at the coin state, where the target is ±1 with probability ½; with a constant step size the learned
probabilities keep fluctuating there (a rough estimate of this noise floor at the chosen step size: about 0.1). A1 (each level against its own
target): state-mean W1 0.011–0.03 for C51 and κ = 0.01 QR levels in C and S, 0.02–0.09 in G, 0.19–0.29 in T; κ = 1 QR
levels grow with k (C: 0.037 at L1 to 0.126 at L4).

### 6.5 Per-state distances, MLP stage
Runs at κ = 1 (`p1d-ab-analyze/partA/mlpC200k/`) and κ = 0.01 (`results/p1d-a-mlp-C-k001g/`) are done. Selection
metric, seed mean of 10 (κ = 0.01): QR 0.0089, PDC MSE+QR L8 0.0076, PDC MSE+QR L4 0.065. The L4 value is bimodal:
4 of 10 seeds at about 0.15 and 6 at 0.003–0.008; its step size (1.55e-3) lies next to an unstable one (4.2e-3:
0.11 on the selection seeds). More generally, the end-point metric is noisy in the step size: several chosen step
sizes are one-point dips (for example MLP HL-Gauss 0.0013 between 0.0059 and 0.0069).

**Robustness to the step-size choice** (`results/p1d-a-reading/mlpnbr/`; selection metric, mean of 10 reporting
seeds, at the next lower step size | the R5 choice | the next higher step size):

| learner | lower | R5 | higher |
|---|---|---|---|
| MSE | 0.0047 | 0.0040 | 0.0054 |
| HL-Gauss | 0.0042 | 0.0057 | 0.0073 |
| C51 | 0.0165 | 0.0151 | 0.0141 |
| preconditioned C51 | 0.106 | 0.104 | 0.147 |
| QR, κ = 1 | 0.274 | 0.289 | 0.322 |
| PDC HL+C51 L4 / L8 | 0.0085 / 0.0194 | 0.0086 / 0.0127 | 0.042 (unstable seeds) / 0.0111 |
| PDC MSE+QR L4 / L8, κ = 1 | 0.060 / 0.113 | 0.057 / 0.112 | 0.056 / 0.111 |
| QR, κ = 0.01 | 0.0090 | 0.0089 | 0.085 (1 seed at 0.39) |
| PDC MSE+QR L4, κ = 0.01 | 0.0058 (all seeds ≤ 0.008) | 0.065 (4/10 seeds ≈ 0.15) | 0.143 |
| PDC MSE+QR L8, κ = 0.01 | 0.0068 | 0.0076 | 0.147 |

Away from a stability edge the result moves by about ±30 % between neighbouring step sizes, and the order between
learners does not change. The R5 choice for PDC MSE+QR L4 at κ = 0.01 sits on a stability edge; its stable value is
the lower neighbour's (0.0058). Both are reported.

### 6.6 Rollout check (estimation error at K = 100) (final)

W1 and W2 between the empirical law of K Monte Carlo rollouts and the exact GT, per state; state mean over 20
states, mean (SD) over 10 seeds. Source: `slurm-agentic-engineering/results/p1d-a-rollout/rollout/rollout_check.md`
(job 11222985, commit eba7ed5). T: W1 only, laws clipped to the GT grid range.

| variant | K = 25: W1 | K = 100: W1 (W2) | K = 400: W1 | learned C51 head, W1 (§6.3 tables) |
|---|---|---|---|---|
| D | 0.000 | 0.000 (0.000) | 0.000 | 0.000 |
| C | 0.062 | 0.027 (0.121) | 0.013 | 0.039 |
| S | 0.057 | 0.024 (0.077) | 0.014 | 0.025 |
| G | 0.281 | 0.141 (0.183) | 0.073 | 0.063 |
| T | 0.837 | 0.504 (–) | 0.291 | 0.259 |

- The error falls as 1/√K for C, S and G (ratios between successive K: 1.7–2.3; 2.0 expected) and more slowly for T
  (1.7), whose returns have heavy tails.
- At K = 100 the rollout error is of the same size as the learned heads' errors in C and S, and larger than the
  learned C51 head's error in G and T. A rollout-based diagnostic at K = 100 therefore cannot resolve head errors
  below about these values; it can detect large shape errors (for example QR at κ = 1, MSE, HL-Gauss: W1 0.22–1.9),
  not small ones. This bounds what the Atari diagnostic (project.md §6.7, K = 100) can show.

## 7. Results — Part B

Source: `slurm-agentic-engineering/results/p1d-ab-analyze/partB/partB_summary.md` and `partB_tables.json`
(analysis job 11222806, commit 7b21caa, from the compact files of p1d-b-m2 and p1d-b-m13, commit 8ff0f05). All
numbers are **final** for the registered runs. Intervals are 95 % bootstrap intervals over seeds.

### 7.1 Spread check (measurement 1)

The package's exact solver reproduces the §2 table to 3 decimals for N = 10 and N = 20 (all 32 cells). Learned
levels against the exact law, N = 10, medians over 10 seeds and all (s, a) pairs:

| p | k | exact gap | learned gap | W1(learned, exact) | W1(projection floor) |
|---|---|---|---|---|---|
| 0.5 | 1 / 8 | 0.089 / 0.181 | 0.087 / 0.197 | 0.017 / 0.020 | 0.003 / 0.007 |
| 0.7 | 1 / 8 | 0.019 / 0.051 | 0.023 / 0.083 | 0.009 / 0.035 | 0.004 / 0.004 |
| 0.9 | 1 / 8 | 0.002 / 0.0095 | 0.011 / 0.039 | 0.009 / 0.031 | 0.004 / 0.002 |
| 0.99 | 1 / 8 | 0.0002 / 0.0008 | 0.006 / 0.020 | 0.006 / 0.019 | 0.000 / 0.001 |

Where the exact gap is large (p = 0.5: 88 % of pairs above one atom spacing, 0.01), the learned gap follows it.
Where it is below one atom spacing (p = 0.99), the learned gap does not collapse: it stays at 0.006–0.020, about
0.6–2 atom spacings, and grows with k. The learned levels' error (W1 0.006–0.035) is 3 to 30 times the projection
floor; over the last three checkpoints it is flat for k = 1 at p = 0.5 and still falling slowly elsewhere.

### 7.2 Discovery and commitment (measurement 2)

Task B, 30 seeds, 2,000 episodes per run; KM = Kaplan–Meier median (episodes), ">2000" = censored.

| N, T | exploiter: discovered / KM | learned k = 8 | oracle k = 8: discovered / committed of discovered / final success / final return [CI] | count β = 0.1 |
|---|---|---|---|---|
| 10, 0.02 | 0.90 / 5 | 1.00 / 4 | 0.27 / 0.75 / 0.20 / 0.27 [0.16, 0.41] | 1.00 / 3 |
| 10, 0.05 | 0.93 / 5 | 1.00 / 4 | 0.27 / 0.88 / 0.23 / 0.30 [0.18, 0.44] | 1.00 / 3 |
| 10, 0.2 | 1.00 / 4 | 1.00 / 4 | 0.40 / 1.00 / 0.40 / 0.436 [0.295, 0.576] | 1.00 / 3 |
| 20, 0.02 | 0.30 / >2000 | 0.33 / >2000 | 0.17 / 0 / 0 / 0.099 | 0.30 / >2000 |
| 20, 0.2 | 0.43 / >2000 | 0.67 / 27 | 0.23 / 0 / 0 / 0.099 | 0.70 / 34 |
| 40, any T | 0.03 | 0.00–0.07 | 0.03 / 0 / 0 / 0.099 | 0.00 |

- Other commitments, all at N = 10, T = 0.2: the learned explorer at k = 2 (final success 0.23, final return 0.294
  [0.182, 0.433]) and at k = 1 (0.03), and the oracle at k = 4 (0.03). The oracle at k = 2 never commits. Every other
  arm and setting ends on the near reward (final return 0.099, success 0).
- The oracle explorers at k ≤ 4 discover the far end less often than the exploiter at N = 10 (0.27–0.60 against
  0.90–1.00): their level laws see the 0.1 reward two steps from the start before they see the far end.
- At T = 0.02 and 0.05 the learned explorer gives identical numbers at k = 2, 4 and 8. Provisional explanation, to
  confirm: episodes are short (state 0 is two steps from the start), so at the visited states the deeper levels
  equal level 2. At T = 0.2 they differ (commitment 0.23, 0, 0).
- Mechanism of the missing commitment: the exploiter averages 1.9–4.0 steps per episode (`partB_summary.md`,
  "Measured cost"): Q⁰ settles on the near reward, and the far end is not revisited after an early chance discovery.

### 7.3 Choice or luck (measurement 3)

B2a (equal means) and B2b (coin mean 0.9), T = 0.05, 30 seeds, 200-episode warm-up with a uniform fork choice, then
2,000 episodes. Coin share = share of post-warm-up episodes on the coin path.

| arm | B2a coin share [CI] | B2b coin share [CI] | B2b return lost [CI] |
|---|---|---|---|
| exploiter | 0.032 [0.016, 0.050] | 0.015 [0.006, 0.027] | 0.0009 [0.0002, 0.0017] |
| learned k = 1 / 2 / 4 | 0.39 / 0.19 / 0.07 | 0.16 / 0.05 / 0.01 | 0.016 / 0.004 / 0.001 |
| oracle k = 1 / 2 / 4 | 0.03 / 0.04 / 0.37 [0.30, 0.44] | 0.015 / 0.008 / 0.18 [0.13, 0.22] | 0.001 / 0.001 / 0.017 [0.014, 0.020] |
| actions-only k = 1, 2, 4 | 0.032 (= exploiter) | 0.015 (= exploiter) | 0.0009 (= exploiter) |

- After the warm-up the exploiter's coin share decays from 0.5 to 0 within about 800 episodes (blocks of 100
  episodes: 0.50, 0.29, 0.12, 0.09, 0.10, 0.02, 0.02, 0.00, …).
- The oracle with the true model gives the same numbers as the data-consistent oracle: after the warm-up every pair
  has been tried.
- The learned explorer's coin share falls with k, the oracle's rises.

## 8. Interpretation (provisional)

**Part A.** The answer to question A is "yes, with two exceptions that matter for Atari".
1. **PDC levels learn what they are defined to learn.** C51 levels and QR levels at κ = 0.01 match their own
   level-k targets closely in C and S, and their distance to the full return follows the predicted ladder: exact
   where the coin lies within k steps, a point mass at the mean beyond (A1, A2). So a level's spread shows how much
   randomness lies within k steps, and nothing beyond.
2. **QR with quantile Huber κ = 1 does not learn the distribution.** With errors of size about ±1, κ = 1 keeps most of
   the loss in the quadratic part of the Huber function, where its minimiser is an expectile, not a quantile; the
   heads are then expected to place their values between the possible returns instead of at them (an argument from
   the loss, not measured here). QR's W1 is 0.22–0.75, and QR levels miss their own targets by more at each level (A1, A2). κ = 0.01 removes most of the gap. The Atari anchors use κ = 1, so their QR
   heads (anchor 3 and the levels of anchor 6) cannot be read as return distributions on that scale.
3. **Mean-type heads lose the multi-step randomness.** MSE has W1 equal to the mean absolute deviation (A4). HL-Gauss
   with one-step targets learns only the next reward's spread, so it is close to MSE in distance (A3).
4. **Accuracy of the mean depends on the step size more than on the head.** At the R5 step sizes (chosen for shape)
   MSE has the lowest mean error; at each method's own best step size for the mean, QR is better than MSE under random
   transitions, Gaussian and heavy-tailed noise (A6 control, 10 seeds); C51 beats MSE only under heavy-tailed noise.
5. **A rollout estimate at K = 100 is as noisy as the heads.** Its W1 error (0.024–0.50) equals or exceeds the
   learned heads' errors, so a K = 100 diagnostic can tell a collapsed head (MSE, HL-Gauss, κ = 1 QR) from a
   distributional one, but cannot rank good distributional heads.

**Part B.** Three mechanisms explain most of the outcomes. Each is supported by the data below but not yet
confirmed by a targeted check.
1. **Lock-in of the mean critic.** With a near-greedy policy (T ≤ 0.2, best of 4 candidates), Q⁰ settles on the
   first good option it finds: the near reward in task B, the safe path in B2. On B2 the safe path absorbs every
   seed because its value is deterministic, while the coin path's running estimate (step 0.1) eventually dips below
   it and is then no longer updated (§7.3, exploiter decay). This removes the even split that B4 expected for
   k < 3, and it leaves most commitment times in task B censored at 2,000 episodes.
2. **The explorer re-ranks, it does not add options.** Every explorer scores 4 candidates drawn from π. When π
   rarely proposes the other action, no score can choose it. So an explorer helps only while π is undecided,
   which matches the exact spread table (§2).
3. **Learned levels carry spread that the exact law does not have.** Below one atom spacing the learned gap stays
   at 0.6–2 atom spacings (§7.1). This spread comes from learning noise, for example a moving Q⁰ target. It can act
   like an exploration bonus: the learned explorer at k = 1 keeps choosing the coin path in B2a (0.39) where the
   oracle at k = 1 locks in (0.03), and at N = 10, T = 0.2 the learned explorer at k = 2 commits (0.23) where the
   oracle at k = 2 does not. Deep learned levels lag on rarely visited paths (they start as a point mass at 0), which
   is the candidate explanation for the learned explorer's falling coin share with k.

**Reading against §5.3 "Reading the outcomes".** The oracle explorer commits faster than the exploiter only at
k = 8 and N = 10; the learned explorer does not reproduce that. The closest row of the outcome table is "oracle
faster, learned not", with two qualifications: the oracle's advantage is narrow (one depth, one length), and the
learned explorer's few successes come from spurious spread, not from the true spread. The next steps in that row
need the owner's go-ahead.

**For Phase 2.** Spurious spread in learned levels is a measurement hazard for the Atari diagnostic and the horizon
check: a learned level can show spread where the exact law has none. Quantile Huber κ = 1 biases QR heads strongly
(§6.2); the Atari anchors use κ = 1, so their QR heads cannot be judged on shape against a κ = 0 target.

## 9. Limitations (known before any run)

- The chain is one tiny, hand-made task with one action. Part A is policy evaluation, not control.
- Each variant uses one noise size and one slip probability. Results may change with other sizes.
- Step sizes are chosen on 3 seeds; results use 10 other seeds.
- Variant D has zero reward everywhere (sketch: "no coin; everything fixed"), so every return is 0, an atom of every
  categorical support. It cannot show the categorical heads' representation floor that A5 predicts.
- Under H1 the small-network stage covers variant C only, so generalisation between states is tested only where the
  randomness is the delayed coin.
- The GT grid adds at most 0.005 to W1. For variant T, the finite grid and the finite head supports cut the tails;
  the cut mass is reported.
- Several settings the sketch left open use defaults (project.md §11, R1–R9).
- Part B is tabular, with two actions and deterministic transitions (except the B2 coin). It tests reading 1 of the
  note only, not reading 2 (an optimistic training target).
- The step from these results to Atari is an argument, not a measurement.
- Part B uses the registered 2,000 episodes per run; most commitment times are censored at that budget, so
  "no commitment" means "none within 2,000 episodes".
- Several Part A runs are still drifting at their final budget (§6.2); their distances are upper bounds of the
  fixed point. The relative 0.9 T-to-T rule is noisy at the metric's floor.
- Part A was selected and reported on the registered metric (R5); the per-state reading may still change what the
  numbers mean.

## 10. Decisions and changes

| date (EST) | decision or change | reason |
|---|---|---|
| 2026-11-19 22:58 | Report initialised at the handoff; defaults R1–R13 of project.md §11 apply until changed here | owner instruction H0 |
| 2026-11-19 23:14 | Amendment H1: deadline Monday 11:00; this phase due Sunday 12:00; runs alongside the Phase 2 build; small-network stage on variant C only; Part B kept, with a reduced fallback | owner instruction H1 (project.md §0.1) |
| 2026-11-19 23:53 | Variant T ground truth checked on the bulk: both laws clipped to [−10, 10], then the §5.2 pass rule (20/20 states pass; W1 0.0017–0.0066). The unclipped rule tests far-tail sampling luck, because t₂ returns have infinite variance | DECISIONS 23:53; verification, not a result |
| 2026-11-20 00:22 | Part B oracle made data-consistent (it knows only what the agent has experienced; untried pairs bootstrap from Q⁰); the true-model oracle kept as a labelled extra arm (R14). Measurement 3 gets a 200-episode warm-up with a uniformly random fork choice (R15) | smoke runs showed the true-model oracle sees unvisited rewards, and seeds locked into the first path learned |
| 2026-11-20 02:17 | Tabular budget raised from 20,000/40,000 to 200,000 updates, one extension to 400,000 (R7 amended) | the 40,000-update pilot was still falling on the selection seeds (c51 −29 % between 36,000 and 40,000); A1–A6 are statements about fixed points. The 10 reporting seeds of the pilot fall less (3 of 12 runs by > 5 %) |
| 2026-11-20 02:07, 04:28 | Part A and Part B ran on `general` allocations with the GPU unused (rule E3) | the CPU queue gave no start after 2 hours |
| 2026-11-20 01:00, 03:00 | κ = 0.01 control added for the QR learners (tabular at 01:00, MLP at 03:00) | QR at κ = 1 sat at W1 ≈ 0.26 for every step size |
| 2026-11-20 04:29 | Per-learner arrays kept on the cluster (`$S2/p1d/tab200_results/`); JSON summaries harvested | 2 MB harvest cap |
| 2026-11-20 05:18 | MLP κ = 0.01 control rerun with JAX on the GPU (p1d-a-mlp-C-k001g), as the κ = 1 MLP runs | the CPU run was more than 30 times slower |
| 2026-11-20 05:35, 07:28 | A6 control added: each base learner's step size chosen by mean error in a lower range (seeds 0–2), reported on seeds 100–109; run on a `preempt` GPU allocation with the GPU unused | R5 chooses C51 and QR step sizes on W1, and their mean-error optimum sat at the low edge of the main grid; A6 is stated at each method's best step size for the mean |

## 11. Audit and certification

Not yet audited. At gate G1: write the audit (project.md §10), summarise it here, and end with the certification
statement: what the audit checked, what it did not, and the open items. The audit does not guarantee the absence of
all errors.
