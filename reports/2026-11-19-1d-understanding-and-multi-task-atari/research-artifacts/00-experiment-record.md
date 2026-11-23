> **Archived experiment record.** This is the working record of report 00 as it stood when the study closed,
> with run lists, decision history and audit trails. The research synthesis is `../00 — 1d-understanding.md`.
> The audits of Phase 1 refer to section numbers in this record. Figure paths below are relative to the report
> folder (`../figures-00/`).

# 00 — 1-D understanding: do critic heads learn the distributions they are meant to learn?

**Status: complete — certified at gate G1 (09:10 EST); the H3 addition (§6.7) is audited and its fixes re-checked
(2026-11-20 23:53); where its evidence contradicts certified text, the text is corrected with dated notes. Owner
amendment H3 (2026-11-20, ≈ 19:10): Part B is superseded for now, and its sections are marked so (text kept, not
deleted); the planned §7.4 (Part B mechanism checks, H2) is withdrawn and was not run. The deeper diagnosis and
verification of Part A (H3) ran on 2026-11-20 and is reported in §6.7: 13 checks, 11 supported, 1 undecided (P-D3), 1
refuted (V4: two per-state statements of §6.4 were off and are corrected there, dated); no hypothesis status changes.
§6.7 was audited (62 rows: 1 high, 2 medium, 17 low); every finding is fixed (2026-11-20 23:49 and 23:53, after the auditor's
re-check), and the high one corrects a certified statement of §6.2 and §9 ("upper bounds of the fixed point"). Certified content: runs of Part A (tabular, 5 variants; MLP on C) and Part B (measurements 1–3) are done and harvested;
the MLP κ 0.01 control and the rollout check (P1.7) are done; the Part A reading checks and the MLP step-size
robustness runs are done; the A6 control is done; the G1 audit found 5 wrong statements and 20 unsupported or
untraceable ones; all are corrected: an independent re-verification checked the first two rounds of fixes, and
I checked the last round (§11). Phase 1 is certified at gate G1
(§11).** Updated 2026-11-20 23:53 EST. Phase 1 of 2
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
- **B (sketch §8).** *Superseded for now (owner amendment H3, 2026-11-20).* Does the "explorer" reading of the professor's note do anything? The note: "Explorer and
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
  state s ≤ 10 the coin is the (11 − s)-th reward.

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

*Superseded for now (owner amendment H3, 2026-11-20).* The design below is kept as it was run.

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
- **Oracle and warm-up (§10, 2026-11-20 00:22):** the oracle is data-consistent (it knows only what the agent has
  experienced; untried pairs bootstrap from Q⁰), and measurement 3 starts with a 200-episode warm-up with a uniform
  fork choice.

## 4. Hypotheses (registered predictions; status from harvested runs)

Results that support or contradict a prediction are in §6–§7 with their sources. Every status was audited at gate G1 (§11).
"Provisional" (§8) marks an interpretation whose mechanism is not tested.

| id | prediction | status |
|---|---|---|
| A1 | Each PDC level matches its own level-k target at every state (small W1). | **supported for C51 levels and κ = 0.01 QR levels, per state up to a noise floor of 1–3 atom spacings near the coin (≈ 0.1 at the coin state)** (state-mean W1 to the own target about 0.4–1.0 atom spacings in C and S, 0.2–0.8 in G, 0.5–0.7 in T); **not supported for κ = 1 QR levels**, whose error grows with k (§6.4). Per state: variant C ladder figure (§6.4) |
| A2 | Variant C, against the full return: level k is exact at states s ≥ 11 − k and a point mass at the mean farther left, where W1 = γ^(10 − s); the ladder heat map shows a diagonal edge; the distance falls as k grows. | **supported for C51 levels and κ = 0.01 QR levels; not for κ = 1 QR levels** (§6.4) |
| A3 | The HL-Gauss base is right in the mean everywhere; its shape has a floor set by σ. | **mean: supported** (error 0.005–0.044; MSE 0.005–0.041); **shape: supported in D** (W1 0.016, the σ floor), **not supported in C–T**, where its W1 (0.25–1.06) comes from the multi-step randomness it does not learn (§6.3) |
| A4 | MSE is right in the mean; its W1 to the GT equals the mean absolute deviation of the return. | **supported in all five variants** (W1 = MAD within 0.0015; §6.3) |
| A5 | Variant D: each head reaches its representation floor (W1 ≈ 0 for MSE and QR; of the order of the atom spacing for categorical heads; the σ floor for HL-Gauss). Reconciled from the sketch's "every head reaches W1 ≈ 0" (project.md §11 R4). | **supported, in a weak test**: every return in D is 0, an atom of the support, so the categorical heads are exact (W1 0.000); HL-Gauss sits at its σ floor (W1 0.016) (§6.3) |
| A6 | Variants S, G, T: each of QR, C51 and preconditioned C51, compared with MSE (the TD baseline) in mean error, matches its cell of the tabular literature (§2) in the nearest row (S: random transitions; G: Gaussian noise; T: t₂ noise). No QR-vs-C51 order is predicted: the literature never compared them directly (project.md §11 R11). | **supported for QR; not supported for C51 and preconditioned C51 in S; undecided for both in G and for preconditioned C51 in T** (§6.3, A6 control, 10 seeds): at its own best step size for the mean, QR beats MSE in S, G and T at both κ; C51 beats MSE in T; both categorical heads are worse than MSE in S, where the literature reads about equal |
| B1 *(superseded for now, H3)* | The learned gap matches the exact gap where the exact gap exceeds one atom spacing, and collapses below it. | **not supported** (§7.1): the learned gap matches the exact gap only at p = 0.5 (median ratio 0.99–1.20 over pairs above one atom spacing); at p = 0.7 it exceeds it (1.18–1.86, highest at k = 8); below one atom spacing it does not collapse (0.006–0.020 at N = 10, 0.010–0.046 at N = 20) |
| B2 *(superseded for now, H3)* | Discovery time grows sharply with N for the exploiter, ε-greedy and every explorer; no explorer is faster than the exploiter (it may be slower); the count bonus is fastest and grows slowly with N. | **first part supported**: discovery falls sharply with N for every arm; **second part not supported**: at N = 20, T = 0.2 the learned explorer at k = 2 discovers more often than the exploiter (30/30 against 13/30 seeds, Fisher p = 6e-7; at k = 4 and 8: 20/30, p = 0.12); **third part not supported**: the count bonus is fastest at N = 10 but also fails at N = 40 (§7.2) |
| B3 *(superseded for now, H3)* | The oracle explorer commits faster than the exploiter at high T, the advantage growing with k; the learned explorer matches the oracle only where the gap exceeds the atom spacing; at low T no arm differs. | **not supported** (§7.2): commitment occurs only at N = 10: the oracle at k = 8 at every T (final success 0.20–0.40), and the learned explorer at k = 2 at T = 0.2 (0.23), where the oracle at k = 2 never commits |
| B4 *(superseded for now, H3)* | For k < 3 every rule splits about evenly in B2a and prefers the safe path in B2b; for k ≥ 3 the level explorer prefers the coin path in both and loses return in B2b; the actions-only explorer behaves like the exploiter. | **k < 3: not supported**: no even split in B2a (lock-in to the safe path), although the safe path is preferred in B2b as predicted; **k ≥ 3: not supported**: the oracle at k = 4 chooses the coin path more often (0.37 in B2a) but not in the majority, and the learned explorer's coin share falls with k; **actions-only = exploiter: undecided**: it holds, but by construction (each B2 path state has one action), so B2
 cannot test it (§7.3) |

## 5. Plan and status

**Commit IDs.** On 2026-11-20 at 13:25 EST the git history was rewritten to remove a username from three files; every
commit from 2026-11-18 07:28 on has a new ID. IDs in this report from before the rewrite are the old ones; they stay
valid on Babel and in the job ledger. `research-artifacts/commit-id-map.tsv` maps each old ID to its new ID. For 99
of the 103 commits the file tree is byte-identical; the other 4 differ only in the three edited files.

| step | work | status | evidence |
|---|---|---|---|
| P1.0 | start-up checks; `venv2`; `scripts/env_study2.sh` | done | IMPLEMENTATION-LOG 2026-11-19 23:40 |
| P1.1 | W1/W2 library (`pdc_wdist`) and tests | done | commit cc43347; 26 tests |
| P1.2 | environments, GT solver, level-k targets and tests; reproduce the task-B spread table | done | commit aa480ed; 32 tests; §7.1 reproduces the table |
| P1.3 | heads, learners and tests | done | commit befc076; 33 tests |
| P1.4 | canary (variant C, all heads, 20,000/40,000 updates) | done | p1d-a-tabg-C (job 11221390, commit 91967f9); led to the 200,000-update budget (§10) |
| P1.5 | Part A, tabular, 5 variants, 200,000 updates (one extension to 400,000) | done; read in §6.2–§6.4 | p1d-a-tab200 (job 11221576, commit 7447e41) |
| P1.6 | Part A, MLP on variant C (H1 C7) | κ = 1, κ = 0.01 and step-size robustness done | p1d-a-mlp-C (job 11221653, commit 8ff0f05); p1d-a-mlp-C-k001g (job 11222923, commit 31c30f0); p1d-a-reading (job 11223049) |
| P1.7 | rollout check | done | p1d-a-rollout (job 11222985, commit eba7ed5); §6.6 |
| P1.8 | Part B, measurements 1, 2, 3 | done (registered sizes, no fallback); superseded for now (H3) | p1d-b-m2 (job 11221702), p1d-b-m13 (job 11221703), commit 8ff0f05; analysis p1d-ab-analyze: Part A tables from job 11222749 (commit fcb5c58; it then failed in its convergence phase), convergence and Part B from job 11222806 (commit 7b21caa; it failed in its final collect phase, and the files were collected by hand: `NOT_COPIED.txt`) |
| P1.9 | Phase 1 audit; report complete; due Sun 12:00 (M5) | done: audited, fixes re-verified, certified (§11) | `research-artifacts/audits/2026-11-20-audit-G1-report00.md`; §11 |

**Coverage (runs done / planned).**

| block | done / planned |
|---|---|
| Part A, κ = 1 (9 learners × (8 step sizes × 3 selection seeds + 10 reporting seeds); tabular × 5 variants + MLP × variant C) | 1,836 / 1,836, plus the edge-extension step sizes |
| Part A, κ = 0.01 control (QR, PDC MSE+QR L4 and L8) | tabular 510 / 510; MLP 102 / 102 |
| Part A, A6 control (variants C, S, G, T × 5 learners × (8 step sizes × 3 selection seeds + 10 reporting seeds)) | 680 / 680 (10 min 53 s on one 16-core allocation) |
| Part A MLP step-size neighbours (12 learners × 2 neighbours × 10 seeds; §6.5) | 240 / 240 |
| Part A rollout check (5 variants × K ∈ {25, 100, 400} × 10 seeds) | 150 / 150 |
| Part B measurement 1 — superseded for now (H3) (N ∈ {10, 20} × p ∈ {0.5, 0.7, 0.9, 0.99} × 10 seeds, 20,000 episodes; each run learns all k) | 80 / 80 |
| Part B measurement 2 — superseded for now (H3) (16 configurations × 3 lengths × 3 temperatures × 30 seeds) | 4,320 / 4,320 |
| Part B measurement 3 — superseded for now (H3) (B2a, B2b × 13 arm settings × 30 seeds) | 780 / 780 |

**Compute.** Part A tabular: 2 h 08 min on one 16-core allocation; Part B: 8 min 49 s (measurement 2) and 10 min 29 s
(measurements 1 and 3). All ran on `general` with the GPU unused (rule E3, project.md §5.6), except the A6 control
(a `preempt` GPU allocation, GPU unused). The CPU queue gave no start: p1d-a-tab-C waited 65 min and was cancelled
(E3 applied early, DECISIONS 2026-11-20 02:07); later Part A jobs went to `general` directly; p1d-b-m2 and p1d-b-m13
waited about 2 h and the CPU run of the MLP κ = 0.01 control about 1.5 h before they moved (DECISIONS 2026-11-20
04:28).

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
| T, both laws clipped to [−10, 10] (rule added after the unclipped check; extends project.md R3; §10, 2026-11-19 23:53) | 20 / 20 | 0.0066 | `p1d-ab-analyze/tclip/t_clip10_1e6.txt`; tails checked by the exact mean (largest error 2.3e-13) and the GT grid's outside mass (≤ 1.25e-4) |

### 6.2 Step-size selection and convergence (final)

Each learner's step size was chosen on seeds 0–2 at 200,000 updates; the R7 rule extended a run once to 400,000
updates when the selection metric still fell by more than 5 % over the last tenth (on the selection seeds).

- **Extensions.** R7 triggered for 23 of the 48 runs outside variant D (C 6/12, S 7/12, G 10/12, T 0/12). In D the
  metric is at numerical zero (≤ 3.4e-5 for every learner), so its relative drops and step-size edges mean nothing.
- **Edges.** After the edge extension, only MSE on G and T stays at the lowest step size (9.8e-4).
- **Convergence at the final budget (10 reporting seeds; `p1d-ab-analyze/convergence/convergence.md`).** The metric
  still falls by more than 5 % between 0.9 T and T for 10 of 45 κ = 1 tabular runs, 4 of 15 κ = 0.01 runs and 4 of 9
  MLP runs. Over the last three selection-seed checkpoints of the final budget (74,290, 180,000 and 200,000 updates; 138,630,
  360,000 and 400,000 after an extension), 8 of the 14 flagged tabular runs still fall, or stay flat and then fall
  (for example MSE on C 0.0091, 0.0063, 0.0049; MSE on G 0.0266, 0.0131, 0.0107; T HL-Gauss 0.0724, 0.0476, 0.0459; C
  HL-Gauss 0.0079, 0.0079, 0.0046). 4 go up and down (for example S HL-Gauss 0.0073, 0.0043, 0.0079: the metric is at
  its noise floor), and 2 rise (S PDC MSE+QR L4 and L8 at κ = 0.01: 0.0128 to 0.0201 and 0.0140 to 0.0195). Source:
  `sweep_tabular_<V>_<L>.json` (`metric`, or `extension.metric_curve`). The reported distances of the falling runs
  were read as upper bounds of the fixed point; that is wrong (corrected 2026-11-20, §6.7, audit H53): the learned W1 can lie
  below the fixed point's, through the table's spread at a constant step size or through drift in a run that has not
  converged (5 of these 14 runs; the cause is not tested). The rising ones may have passed their best point. All
  these values are small (0.005–0.045) next to the differences between learners (for example QR at κ = 1: 0.25).
- **Quantile Huber κ.** At κ = 1 (the Atari setting) QR stays far from the GT; κ = 0.01 removes most of the gap
  (selection metric, seed mean of 10):

| variant | QR, κ = 1 | QR, κ = 0.01 | PDC MSE+QR L4, κ = 1 → 0.01 | PDC MSE+QR L8, κ = 1 → 0.01 |
|---|---|---|---|---|
| C | 0.247 | 0.019 | 0.069 → 0.011 | 0.122 → 0.017 |
| S | 0.223 | 0.018 | 0.052 → 0.015 | 0.092 → 0.016 |
| G | 0.461 | 0.038 | 0.195 → 0.025 | 0.285 → 0.032 |
| T | 0.753 | 0.302 | 0.378 → 0.220 | 0.518 → 0.263 |

- **Budget sensitivity (variant C).** The pilot (`slurm-agentic-engineering/results/p1d-a-tabg-C/`, 20,000 updates) and the 200,000-update
  sweep, both on the selection seeds 0–2 (selection metric at the chosen step size):

| learner | κ | pilot: updates, lr, metric | 200,000-update sweep: lr, metric (report budget) | metric ratio |
|---|---|---|---|---|
| c51 | 1.0 | 20,000, 0.829, 0.0578 | 0.158, 0.0368 (200,000) | 0.64 |
| hlgauss | 1.0 | 20,000, 0.158, 0.0124 | 0.03, 0.0070 (400,000) | 0.56 |
| mse | 1.0 | 20,000, 0.0171, 0.0159 | 0.002, 0.0064 (400,000) | 0.40 |
| pc51 | 1.0 | 20,000, 3.62, 0.1207 | 1.58, 0.0679 (200,000) | 0.56 |
| pdc_hlc51_L4 | 1.0 | 20,000, 0.362, 0.0415 | 0.0688, 0.0182 (400,000) | 0.44 |
| pdc_hlc51_L8 | 1.0 | 20,000, 0.829, 0.0528 | 0.0688, 0.0249 (400,000) | 0.47 |
| pdc_mseqr_L4 | 1.0 | 20,000, 0.103, 0.0847 | 0.0213, 0.0676 (200,000) | 0.80 |
| pdc_mseqr_L8 | 1.0 | 20,000, 0.227, 0.1344 | 0.0469, 0.1206 (200,000) | 0.90 |
| qr | 1.0 | 20,000, 1.33, 0.2575 | 3, 0.2341 (200,000) | 0.91 |
| pdc_mseqr_L4 | 0.01 | 20,000, 0.0469, 0.0332 | 0.00969, 0.0146 (400,000) | 0.44 |
| pdc_mseqr_L8 | 0.01 | 20,000, 0.0469, 0.0385 | 0.0213, 0.0160 (400,000) | 0.42 |
| qr | 0.01 | 20,000, 0.051, 0.0535 | 0.0226, 0.0187 (200,000) | 0.35 |

  With 10 times the updates every learner chooses a smaller step size (2–12 times smaller, except QR at κ = 1, which moves up), and
  the metric falls to 0.35–0.91 of the pilot's. QR at κ = 1 barely moves (0.91): its floor is not a budget effect.

### 6.3 Per-state distances, tabular stage (variants D, C, S, G, T)
Tables per variant: `p1d-ab-analyze/partA/tab_k1/partA_tabular_<V>.md` (κ = 1) and `…/tab_k001/` (κ = 0.01);
figures `distance_vs_state_tabular_{w1,w2,abs_mean_err}.png` (the κ = 0.01 mean-error figure stays on the cluster). Per-state checks:
`results/p1d-a-reading/reading/partA_reading.md` (job 11223049, commit 170c08f).

**Cut mass (project.md R3).** GT mass outside the heads' support, largest over states: T 3.4e-3, G 1.7e-6, C and S
0 (`p1d-a-tab200/log_<V>.txt`). GT grid mass outside the grid: T 1.25e-4, G 2e-15. Target mass clipped at the support
edge during training, largest over learners: 1.4e-3 (C), 1.3e-3 (S), 3.9e-4 (G), 8.4e-4 (T)
(`partA_tabular_<V>.md`, column "clipped mass").

**Base heads, state means at the final checkpoint (seed mean of 10):** mean error | W1 to the GT.

| variant | MSE | HL-Gauss | C51 | preconditioned C51 | QR κ = 1 | QR κ = 0.01 |
|---|---|---|---|---|---|---|
| D | 0.000 \| 0.000 | 0.000 \| 0.016 | 0.000 \| 0.000 | 0.000 \| 0.000 | 0.000 \| 0.000 | 0.000 \| 0.000 |
| C | 0.006 \| 0.343 | 0.006 \| 0.297 | 0.024 \| 0.039 | 0.057 \| 0.070 | 0.144 \| 0.247 | 0.004 \| 0.019 |
| S | 0.005 \| 0.293 | 0.005 \| 0.254 | 0.016 \| 0.025 | 0.039 \| 0.045 | 0.051 \| 0.223 | 0.003 \| 0.018 |
| G | 0.015 \| 0.884 | 0.024 \| 0.451 | 0.036 \| 0.062 (corrected 2026-11-20, §6.7; was 0.063) | 0.044 \| 0.065 | 0.158 \| 0.461 | 0.029 \| 0.038 |
| T | 0.041 \| 1.897 | 0.044 \| 1.058 | 0.078 \| 0.259 | 0.075 \| 0.223 | 0.359 \| 0.753 | 0.088 \| 0.302 |

**A3 and A5.** HL-Gauss is right in the mean (error 0.005–0.044 in C–T; MSE 0.005–0.041; in G 1.6 times MSE's). Its W1 to the GT is σ-limited only
in D (0.016). In C–T its W1 (0.25–1.06) comes from randomness it does not learn: with one-step targets it learns the
spread of the next reward only, so it misses randomness that lies several steps ahead. Its W1 is 0.86–0.87 times
MSE's in C and S, where only the coin move's reward is random, and 0.51–0.56 times in G and T, where every reward
carries noise. In D every return is 0 (no coin, zero move reward), and
0 is an atom of the support, so the categorical and quantile heads are exact; D therefore tests stability, not the
representation floor that A5 describes.

**A4.** MSE's W1 equals the GT's mean absolute deviation around the true value at every state: largest difference
0.0000 (C), 0.0008 (S), 0.0003 (G), 0.0015 (T). The W1 between a point mass at v and a law P is E|X − v|, so once
the mean is right the second half of A4 follows almost by identity: this check adds little beyond the mean.

**A6, at the R5 step sizes** (chosen on W1 for C51 and QR): among the main learners MSE has the lowest mean error in
C, G and T; in S HL-Gauss is marginally lower (0.0048 against 0.0050, within noise). κ = 0.01 QR is lower than both in
C (0.0040 against MSE's 0.0058) and S (0.0025 against 0.0050) (table above, before rounding: `partA_tabular_<V>.md`). A6 asks a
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

These verdicts hold at the fixed budget of 200,000 updates: the extension rule was off, and over the last tenth the
selection metric still fell for MSE by 19 % (C), 22 % (G) and 6.5 % (T) and for C51 by 10–13 % (C, S, G)
(`sweep_tabular_<V>_<L>.json`, field `extension`). A longer budget could move the "within noise" cells.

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
Variant C ladders (state on x, level k on y; left: W1 to the full GT; middle and right: W1 to the level's own target):

![PDC HL-Gauss + C51 levels, L8, variant C, tabular](../figures-00/partA_tab_k1_ladder_tabular_C_pdc_hlc51_L8.png)

![PDC MSE + QR levels, L8, κ = 1, variant C, tabular](../figures-00/partA_tab_k1_ladder_tabular_C_pdc_mseqr_L8.png)

![PDC MSE + QR levels, L8, κ = 0.01, variant C, tabular](../figures-00/partA_tab_k001_ladder_tabular_C_pdc_mseqr_L8.png)

Source: `slurm-agentic-engineering/results/p1d-figs/` (p1d-figs, job 11224403, copied from `$S2/p1d/analysis`). The ladders of the other variants and learners stay on the cluster (`$S2/p1d/analysis/partA/`). A2 is also
checked per state (`partA_reading.md`): the learned level k's W1 to the full return against the prediction γ^(10 − s) for
s ≤ 10 − k and 0 beyond.

| PDC learner (variant C) | levels | W1 at s = 0 (prediction 0.3487) | largest deviation from the prediction (state) |
|---|---|---|---|
| HL-Gauss + C51 levels, L4 and L8 | L1–L8 | 0.345–0.346 | 0.098–0.099 (s = 10, the coin state) |
| MSE + QR levels, κ = 0.01, L4 | L1–L4 | 0.348 | 0.017–0.028 |
| MSE + QR levels, κ = 0.01, L8 | L1–L8 | 0.346–0.349 | 0.029–0.044 |
| MSE + QR levels, κ = 1, L4 and L8 | L1–L8 | 0.328–0.341 (corrected 2026-11-20, §6.7 V4; was 0.329–0.341) | 0.39–0.62 (s = 8–10) |

The L4 and L8 learners share the base head and levels 1–4. Where their step sizes match (C and T HL-Gauss + C51;
S MSE + QR at κ = 0.01) these shared heads are identical, so the two learners are not independent replications in
those cells.

The full-return distance falls with k in every variant for C51 levels and κ = 0.01 QR levels (state means, C: 0.293
at L1, 0.180 at L4, 0.078 at L8), and for κ = 1 QR levels barely in C and S (C: 0.305 to 0.281) but by 21–33 % in G and T (L8 learner: G 0.584 to
0.462, T 1.289 to 0.860). The C51 levels' largest deviation
sits at the coin state, where the target is ±1 with probability ½; with a constant step size the learned
probabilities keep fluctuating there (an order-of-magnitude estimate of this noise floor at the chosen step size: about 0.1; the audit's own
simulation of logit SGD at this step size and visit rate gives 0.108, audit row R53). A2 therefore holds up to this
floor. A1 (each level against its own
target): state-mean W1 0.011–0.03 for C51 and κ = 0.01 QR levels in C and S, 0.02–0.09 in G, 0.19–0.29 in T; κ = 1 QR
levels grow with k (C, L4 learner: 0.037 at L1 to 0.126 at L4; the L8 learner at its own step size: 0.043 to 0.122,
added 2026-11-20 from the exact tables of §6.7). The supports widen with the variant (atom spacing 0.03 in C and
S, 0.12 in G, 0.4 in T), so in atom spacings the errors are about 0.4–1.0 (C, S), 0.2–0.8 (G) and 0.5–0.7 (T): G and T
are not worse on that scale. A1 is a per-state prediction. Per state (variant C, middle panel of the first ladder above; values read from the
colour scale), a C51 level's own-target W1 is below about 0.02 at states left of s = 10 − k (more precisely, added 2026-11-20 from the exact tables of §6.7:
below 0.02 except at the one or two states next to s = 10 − k, where it is 0.020–0.035), about 0.06 on that
diagonal, 0.04–0.06 between it and the coin (0.06 at s = 9; corrected 2026-11-20 from the exact tables, §6.7 V4:
was "about 0.04"), and about 0.1 at the coin state (about 3 atom spacings): the same
noise floor as in A2, largest where the target is the ±1 coin. So A1 holds per state only up to a floor of 1–3 atom
spacings near the coin. The per-state numbers stay on the
cluster (`$S2/p1d/tab200_results/`).

### 6.5 Per-state distances, MLP stage
The MLP starts each seed from random LeCun-normal weights and zero biases (`src/pdc_toy1d/mlp.py`, `init_params`);
the `init` field in `config_report_mlp_C.json` is the tabular stage's flag and is not used by the MLP
(`run_partA.train` passes it only to the tabular trainer). Runs at κ = 1
(`p1d-ab-analyze/partA/mlpC200k/`) and κ = 0.01 (`results/p1d-a-mlp-C-k001g/`) are done. Selection
metric, seed mean of 10 (κ = 0.01): QR 0.0089, PDC MSE+QR L8 0.0076, PDC MSE+QR L4 0.065. The L4 value is bimodal:
4 of 10 seeds at about 0.15 and 6 at 0.003–0.008; its step size (1.55e-3) lies next to an unstable one (4.2e-3:
0.11 on the selection seeds). More generally, the end-point metric is noisy in the step size: several chosen step
sizes are one-point dips (for example MLP HL-Gauss 0.0013 between 0.0059 and 0.0069).

![PDC HL-Gauss + C51 levels, L8, variant C, MLP](../figures-00/partA_mlpC200k_ladder_mlp_C_pdc_hlc51_L8.png)

**Per-head reading, κ = 1** (`p1d-ab-analyze/partA/mlpC200k/partA_mlp_C.md`; state means, 10 seeds; tabular values
in brackets). A4: MSE W1 0.345 (0.343; the mean absolute deviation is 0.343) with mean error 0.004. A3: HL-Gauss mean
error 0.006, W1 0.358 (0.297). C51 W1 0.015 (0.039), preconditioned C51 0.104 (0.070), QR 0.289 (0.247). A1: PDC
HL-Gauss + C51 levels against their own targets 0.007–0.009 (L1), 0.012–0.013 (L4), 0.018 (L8); PDC MSE + QR levels at
κ = 1 grow with k: 0.026 (L1), 0.114–0.116 (L4), 0.217 (L8). A2 direction: the C51 levels' full-return W1 falls
with k (0.293 at L1, 0.178 at L4, 0.073 at L8). So the MLP reproduces the tabular reading on variant C.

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
| QR, κ = 0.01 | 0.0090 | 0.0089 | 0.085 (2 of 10 seeds at 0.39) |
| PDC MSE+QR L4, κ = 0.01 | 0.0058 (all seeds ≤ 0.008) | 0.065 (4/10 seeds ≈ 0.15) | 0.143 |
| PDC MSE+QR L8, κ = 0.01 | 0.0068 | 0.0076 | 0.147 |

Away from a stability edge the result moves by −26 % to +53 % between neighbouring step sizes. The order between
learners changes for several pairs: MSE and HL-Gauss (lower neighbour 0.0047 against 0.0042; R5 0.0040 against
0.0057), C51 and PDC HL+C51 L8 (0.0165 against 0.0194; 0.0151 against 0.0127), preconditioned C51 and PDC MSE+QR L8 at
κ = 1 (R5 0.104 against 0.112; higher 0.147 against 0.111), and more pairs next to a stability edge. A ranking of
learners at one step size is therefore fragile at this resolution. The R5 choice for PDC MSE+QR L4 at κ = 0.01 sits on a stability edge; its stable value is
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
| G | 0.281 | 0.141 (0.183) | 0.073 | 0.062 (corrected 2026-11-20; was 0.063) |
| T | 0.837 | 0.504 (–) | 0.291 | 0.259 |

- The error falls as 1/√K for C, S and G (ratios between successive K: 1.7–2.3; 2.0 expected) and more slowly for T
  (1.7), whose returns have heavy tails.
- At K = 100 the rollout error is of the same size as the learned heads' errors in C and S, and larger than the
  learned C51 head's error in G and T. A rollout-based diagnostic at K = 100 therefore cannot resolve head errors
  below about these values; it can detect large shape errors (for example QR at κ = 1, MSE, HL-Gauss: W1 0.22–1.9),
  not small ones. This bounds what the Atari diagnostic (project.md §6.7, K = 100) can show.

### 6.7 Deep check of Part A: why each head errs, and verification (owner amendment H3)

**Purpose.** §6.3–§6.5 measure how far each learned head is from the exact return law. This section explains why
(H3: "diagnose and verify part A ... with finer details") and re-verifies the stored final-checkpoint W1 values and the per-state statements (not W2, own-target W1, the mean errors,
the A6 control or the MLP numbers). Design and
predictions were fixed before the run (DECISIONS 2026-11-20 19:19; coded readings 20:02). Job `p1d-a-deep`
(11229404, commit fe774d1, 2026-11-20 22:35–23:11 on `general`). Harvested outputs: `slurm-agentic-engineering/results/p1d-a-deep/deepA/`.
Analysis: `scripts/study2/analyze_deepA.py`; tables and verdicts: `research-artifacts/results/deepA/`
(`deepA_tables.md`, `deepA_verdicts.json`). Written 2026-11-20 23:19. Audited by a sub-agent that wrote neither the
code nor this section (`research-artifacts/audits/2026-11-20-audit-H3-report00-s6.7.md`: 62 rows; 1 high, 2 medium,
17 low); its findings are fixed here and in §6.2, §6.3, §6.4, §6.6, §8 and §9 (2026-11-20 23:49). The audit recomputed,
with its own code, the fixed points of every main-decomposition learner in D, C and S and of HL-Gauss, C51 and QR in
G; their per-state W1 values agree with the harvested ones to 6.3e-7. The T fixed points were not recomputed independently.

**Method.** For each tabular learner the code computes the exact fixed point (FP) of its expected update: the table
at which the update averaged over transitions and reward noise is zero at every state. Every FP is within its
tolerance: largest residual 2.2e-11 in D, C and S (tolerance 1e-8) and 5.0e-8 in G and T, where the reward noise is
integrated numerically (tolerance 1e-6). In S at κ = 0.01 (QR and the PDC MSE + QR levels) some quantile equations
have a flat zero set (up to 106 equations in one learner, up to 0.76 wide); the code takes the midpoint, and putting
every root at either end of its set moves a state mean by ≤ 0.0006. Each error then splits into three distances, all W1, state means at
the final checkpoint:
- e_rep: the best law the head can represent (nearest atom or bin centre; the W1-optimal M quantiles) to the GT;
- e_fp: the FP to the GT; this is the error the learner keeps with an exact expected update;
- e_sgd: the learned table to the FP; this is the optimisation error at the chosen step size and budget: noise,
  plus drift in the runs that §6.2 flags as still moving;
- e_tot: the learned table to the GT (the §6.3 number). W1 is a metric, so |e_fp − e_sgd| ≤ e_tot ≤ e_fp + e_sgd.

**Verification.**

| check | what | result | verdict |
|---|---|---|---|
| V1 | a separate W1 code (it imports neither `pdc_wdist` nor `run_partA`; it shares the supports, the head list and the stored GT with the run, so it checks the W1 code and the head-to-law mapping) recomputes every stored final-checkpoint W1: 5 variants × 12 runs, every head, 20 states, 10 seeds | 48,000 values; largest difference 2.9e-7; none above 1e-3 | supported |
| V2 | Phase 1 test suites plus the new FP tests, on Babel | 127 passed (88.6 s) | supported |
| V3 | report phase rerun from scratch (C: C51; G: PDC MSE + QR L8) | every stored array bit-identical | supported |
| V4 | exact per-state tables against the 18 per-state statements of §6.3–§6.4 | 16 hold; 2 are off by more than their stated precision | refuted; both corrected in §6.4 (dated notes) |

The two statements that were off: the lowest W1 at s = 0 of the κ = 1 QR levels is 0.32845 (0.328, not 0.329: a
rounding slip); a C51 level's own-target W1 between s = 10 − k and the coin is 0.04–0.06, not "about 0.04" (0.060–0.061
at s = 9; §6.4 read it from a colour scale). Neither changes a hypothesis status. V4's verdict rule (refuted if any
statement is off) is a coded reading; DECISIONS gives none. The statements and their precisions were committed
before the run (0973342, 19:59; the job's commit fe774d1 is 20:02).

**Decomposition (state means; each cell: e_fp / e_sgd / e_tot).**

| learner | C | S | G | T |
|---|---|---|---|---|
| MSE | 0.343 / 0.006 / 0.343 | 0.293 / 0.005 / 0.293 | 0.884 / 0.015 / 0.884 | 1.897 / 0.041 / 1.897 |
| HL-Gauss | 0.293 / 0.014 / 0.297 | 0.255 / 0.009 / 0.254 | 0.456 / 0.050 / 0.451 | 1.139 / 0.169 / 1.058 |
| C51 | 0.010 / 0.030 / 0.039 | 0.008 / 0.020 / 0.025 | 0.030 / 0.053 / 0.062 | 0.165 / 0.182 / 0.259 |
| preconditioned C51 | 0.010 / 0.062 / 0.070 | 0.008 / 0.041 / 0.045 | 0.030 / 0.057 / 0.065 | 0.165 / 0.120 / 0.223 |
| QR, κ = 1 | 0.271 / 0.182 / 0.247 | 0.234 / 0.055 / 0.223 | 0.459 / 0.177 / 0.461 | 0.798 / 0.521 / 0.753 |
| QR, κ = 0.01 | 0.008 / 0.011 / 0.019 | 0.008 / 0.011 / 0.018 | 0.015 / 0.032 / 0.038 | 0.179 / 0.142 / 0.302 |
| e_rep: C51 atoms / HL-Gauss bins / 200 quantiles | 0.003 / 0.004 / 0.000 | 0.004 / 0.004 / 0.001 | 0.030 / 0.030 / 0.009 | 0.145 / 0.145 / 0.101 |

In D every head reaches its FP (e_sgd ≤ 6.2e-5); the FP equals the GT except for the HL-Gauss heads, which keep
0.016 there (their smoothing cannot form a point mass).

**Predictions (DECISIONS 2026-11-20 19:19).**

| ID | prediction | result | verdict |
|---|---|---|---|
| P-D1 | QR κ = 1: e_fp ≥ 0.8 e_tot in C, S, G, T; κ = 0.01: e_fp ≤ 0.02 in C, S | e_fp / e_tot 1.10, 1.05, 1.00, 1.06; κ = 0.01: 0.008, 0.008 | supported |
| P-D2 | C51: e_fp ≤ 0.5 e_tot in C, S | 0.25, 0.31 | supported |
| P-D3 | preconditioned C51 has C51's FP, and more optimisation noise (higher e_sgd, disjoint intervals) in ≥ 3 of 4 variants | C51's FP is a zero of the pc51 expected update (residual ≤ 1e-16 in C, S; ≤ 1.8e-9 in G, T, within the noise-integration error); pc51's e_sgd higher and disjoint in C, S; overlapping in G; lower in T | undecided |
| P-D4 | HL-Gauss: e_fp between 0.8 and 1.2 times e_tot | 0.99, 1.00, 1.01, 1.08 | supported |
| P-D5 | C, coin state s = 10, C51 levels (L8): own-target e_fp ≤ 0.03 and e_sgd ≥ 0.06 | e_fp 0.013; e_sgd 0.086–0.087 | supported |
| P-D6 | κ = 1 QR levels: own-target e_fp grows L1 < L4 < L8 in all 4 variants | C 0.019 < 0.109 < 0.214; the same order in S, G, T | supported |
| P-N1 | step size ÷ 4 with 4 × the updates: e_sgd falls by a factor 1.5–2.7 (√4 = 2 for pure noise); levels at s = 10 by ≥ 1.5 | C51 1.79, PDC HL-Gauss + C51 L8 1.61, QR κ = 0.01 1.96; levels at s = 10 1.68–1.70 | supported |
| P-S1 | QR: κ changes e_fp more than M (32 against 200) in C, S, G | κ effect 0.26, 0.23, 0.42; M effect 0.001, 0.001, 0.040 | supported |
| P-M1 | MLP, PDC MSE + QR L4, κ = 0.01, C: ≥ 0.2 of seeds fail (metric > 0.05) at the R5 step size; ≤ 0.05 at the lower neighbour | 15 of 40 (0.375; 95 % interval 0.24–0.53); 0 of 40 (0–0.09) | supported |

**What this shows, head by head.**
1. **MSE** errs only through its representation, a point mass at the mean (every GT here is symmetric, so the mean
   is also the median and this point mass is the best one): e_tot = e_fp = e_rep within 0.001 (the
   A4 identity). Its optimisation noise (e_sgd ≤ 0.041) barely moves the distance.
2. **HL-Gauss** errs at its fixed point (e_fp / e_tot 0.99–1.08), not through its bins (e_rep ≤ 0.03 in C–G) or its
   smoothing width: in C its e_fp is 0.2934, 0.2933 and 0.2932 at σ/bin 0.5, 0.75 and 1.0. Its target uses the
   mean value of the next state, so its FP holds one step of randomness. This measures the reading of A3 in §6.3.
3. **C51** has an FP close to the GT (C: 0.010, about three times e_rep), and that gap halves when the atoms double (C:
   0.0196, 0.0097, 0.0048 at 51, 101, 201 atoms). Most of its error in C and S is optimisation noise at the chosen
   step size: e_sgd 0.030 and 0.020 against e_tot 0.039 and 0.025. With the step size ÷ 4 and 4 × the updates (800,000) its error in C falls from
   0.039 to 0.026. In G the FP error equals the representation floor (0.030); in T it is close to it (0.165 against
   0.145).
4. **Preconditioned C51** has exactly C51's FP. Its extra error in C and S is optimisation noise (e_sgd about twice
   C51's); in T it is less noisy than C51 (0.120 against 0.182). P-D3 stays undecided.
5. **QR at κ = 1** errs at its fixed point: the exact FP is 0.23 (S) to 0.80 (T) from the GT. κ drives it: in C the
   FP error is 0.271, 0.084 and 0.0084 at κ = 1, 0.1 and 0.01, and M (32 or 200 quantiles) changes it by 0.001 in
   C and S. This turns the argument of §8 item 2 into a measurement. A second effect: R5 chose large step sizes for this
   head (C 3.0, the largest before the error blows up at 6.78; S, T 1.33; G 0.59), and there the table stays
   0.055–0.52 away from its FP. At these step sizes the error is below the FP's in C, S and T (a step-size effect); in
   C and S it is lower at s = 0–9 and higher at the coin state. A check not registered in advance uses the existing
   step-size sweep (`slurm-agentic-engineering/results/p1d-a-tab200/<V>/partA/sweep_tabular_<V>_qr.json`; selection
   seeds 0–2, 200,000 updates). In C, S and G the learned error stays within 0.003 of the FP error over moderate step
   sizes (C 0.2714 at step 0.115 against 0.2711; S 0.2332 at 0.115 against 0.2338; G 0.4604 at 0.051 against
   0.4588). In T the sweep error falls steadily with the step size (1.073 at 0.01, 0.848 at 0.115, 0.799 at 0.26,
   0.761 at 0.59) and crosses the FP's 0.798 once without levelling at it. So R5, which picks the lowest W1, partly
   selects this step-size effect (in T too: 0.744 at its step 1.33 against 0.798; in G only on the selection seeds:
   0.4426 at 0.59 against 0.4588, while the reporting seeds give 0.4608).
6. **QR at κ = 0.01** has a small FP error in C, S and G (0.008–0.015). In T its FP is 0.18 from the GT (the 200
   quantiles alone leave 0.10 of heavy tail). Its e_sgd falls 1.96 times with the step size ÷ 4 and 4 × the
   updates.
7. **PDC levels.** The FP of C51 level k approaches the full return as k grows (C: 0.294, 0.174, 0.065 at L1, L4,
   L8), as A2 predicts, and each level's FP is close to its own target (state mean ≤ 0.007 in C). At the coin state
   the own-target FP error is 0.013 while the learned levels are 0.098–0.099 away: optimisation noise, and the step
   size ÷ 4 with 4 × the updates lowers it 1.68–1.70 times. This tests directly the noise floor that §6.4 estimated (about 0.1; audit simulation
   0.108). κ = 1 QR levels move further from their own targets at each level (P-D6): the κ = 1 bias compounds.
8. **MLP bimodality** (§6.5) is a step-size effect. At the R5 step size (1.55e-3) 15 of 40 seeds fail; in each,
   level L4 ends at a state-mean own-target W1 of 0.26 (0.85–0.86 at the coin state; final checkpoint only). At the lower neighbour
   (5.8e-4) none of 40 fails.

**Effect on the certified results.** No hypothesis status changes. Corrected, with dated notes where they apply:
- two per-state statements of §6.4 (V4), and one made more precise (audit H26);
- §6.2 and §9 called the distances of runs still drifting "upper bounds of the fixed point". That is wrong (audit
  H53). The learned W1 can lie below the FP's, through the table's spread at a constant step size or through drift in
  a run that has not converged (the cause is not tested): in 5 of the 14 runs that §6.2 flags, the 95 % interval of e_tot lies wholly below e_fp (T HL-Gauss 1.058 [1.052, 1.063]
  against 1.139; in S the PDC HL-Gauss + C51 levels L1–L3 and the L8 base head, and the PDC MSE + QR levels L1–L4 at
  κ = 0.01, by up to 0.0054). The QR κ = 1 errors in C, S and T are also below their FP's (item 5);
- §6.3 and §6.6 print 0.063 for C51's W1 in G; it is 0.06249, so 0.062.
The QR finding sharpens §8 item 2: the κ = 1 bias is now measured, and the reported κ = 1 QR errors differ from the
FP error by the step-size effect: −0.024 (C), −0.010 (S), +0.002 (G), −0.045 (T), state means.

## 7. Results — Part B — superseded for now

**Superseded for now (owner amendment H3, 2026-11-20, ≈ 19:10 EST).** The owner stopped Part B. The text of §7.1–§7.3
below is the text certified at gate G1, kept unchanged so that the work can resume; it is not a current answer to
question B. The mechanism checks of amendment H2 (planned as §7.4) were not run: their two jobs were cancelled at
19:13, before they started.

Source: `slurm-agentic-engineering/results/p1d-ab-analyze/partB/partB_summary.md` and `partB_tables.json`
(analysis job 11222806, commit 7b21caa, from the compact files of p1d-b-m2 and p1d-b-m13, commit 8ff0f05; the job
failed in its final collect phase and the files were collected by hand, `NOT_COPIED.txt`). All
numbers are **final** for the registered runs. Intervals are 95 % bootstrap intervals over seeds.

### 7.1 Spread check (measurement 1) — superseded for now

The package's exact solver reproduces the §2 table to 3 decimals for N = 10 and N = 20 (all 32 cells). Learned
levels against the exact law, N = 10, medians over 10 seeds and all (s, a) pairs:

| p | k | exact gap | learned gap | W1(learned, exact) | W1(projection floor) |
|---|---|---|---|---|---|
| 0.5 | 1 / 8 | 0.089 / 0.181 | 0.087 / 0.197 | 0.017 / 0.020 | 0.003 / 0.007 |
| 0.7 | 1 / 8 | 0.018 / 0.051 | 0.023 / 0.083 | 0.009 / 0.035 | 0.004 / 0.004 |
| 0.9 | 1 / 8 | 0.002 / 0.0095 | 0.011 / 0.039 | 0.009 / 0.031 | 0.004 / 0.002 |
| 0.99 | 1 / 8 | 0.0002 / 0.0008 | 0.006 / 0.020 | 0.006 / 0.019 | 0.000 / 0.001 |

Where the exact gap is large (p = 0.5: 86–92 % of pairs above one atom spacing, 0.01), the learned gap follows it
(ratio = median over those (state, action) pairs of the seed-median learned gap divided by the exact gap: 0.99–1.20,
N = 10 and 20). At p = 0.7 (88–94 % of pairs above one atom
spacing) it overshoots: ratio 1.18–1.59 at N = 10 and 1.23–1.86 at N = 20, rising from k = 2 to k = 8 (k = 1 is slightly above k = 2) (`m1_N<N>.npz`; audit G1
row R71, recomputed). Where the exact gap is below one atom spacing (p = 0.99), the learned gap does not collapse: it
stays at 0.006–0.020 at N = 10 and 0.010–0.046 at N = 20, about 0.6–4.6 atom spacings, and grows with k.

![Measurement 1, N = 10: learned against exact gap](../figures-00/partB_m1_gap_N10.png)

![Measurement 1, N = 20: learned against exact gap](../figures-00/partB_m1_gap_N20.png)

The learned levels' error (W1 0.006–0.035) is 2.4 to 30 times the projection
floor; over the last three checkpoints it is flat for k = 1 at p = 0.5 and still falling slowly elsewhere.

### 7.2 Discovery and commitment (measurement 2) — superseded for now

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
- The oracle explorers discover the far end less often than the exploiter at N = 10 (k ≤ 4: 0.27–0.60; k = 8:
  0.27–0.40; exploiter 0.90–1.00). A candidate explanation, not tested: their level laws see the 0.1 reward two
  steps from the start before they see the far end.
- At T = 0.02 and 0.05 the learned explorer gives identical numbers at k = 4 and 8 for every N, and at k = 2 as well
  for N = 10 and 40. At N = 20, k = 2 discovers more often (0.43 and 0.53 against 0.33 and 0.43). Candidate
  explanation, not tested: episodes are short (state 0 is two steps from the start), so at the visited states the
  deeper levels coincide. At T = 0.2 they differ (commitment at N = 10: 0.23, 0, 0).
- Mechanism of the missing commitment: the exploiter averages 2.04–2.27 steps per episode (`partB_summary.md`,
  "Measured cost": 122,511–136,017 environment steps per 30 seeds × 2,000 episodes; the shortest episode has 2
  steps). So Q⁰ settles on the near reward, and the far end is not revisited after an early chance discovery.
- The actions-only explorer's discovery shares equal the exploiter's in every task-B setting. At T = 0.02 and 0.05 it
  never disagrees with the exploiter; at T = 0.2 it disagrees on a mean share of 0.8–3.2e-5 of decisions, and its
  step totals differ slightly (for example 131,395 against 131,415 per configuration at N = 10) (`partB_tables.json`).

![Measurement 2: discovery](../figures-00/partB_m2_disc.png)

![Measurement 2: commitment](../figures-00/partB_m2_commit.png)

### 7.3 Choice or luck (measurement 3) — superseded for now

B2a (equal means) and B2b (coin mean 0.9), T = 0.05, 30 seeds, 200-episode warm-up with a uniform fork choice, then
2,000 episodes. Coin share = share of post-warm-up episodes on the coin path.

| arm | B2a coin share [CI] | B2b coin share [CI] | B2b return lost [CI] |
|---|---|---|---|
| exploiter | 0.032 [0.016, 0.050] | 0.015 [0.006, 0.027] | 0.0009 [0.0002, 0.0017] |
| learned k = 1 / 2 / 4 | 0.39 / 0.19 / 0.07 | 0.16 / 0.05 / 0.01 | 0.016 / 0.004 / 0.001 |
| oracle k = 1 / 2 / 4 | 0.03 / 0.04 / 0.37 [0.30, 0.44] | 0.015 / 0.008 / 0.18 [0.13, 0.22] | 0.001 / 0.001 / 0.017 [0.014, 0.020] |
| actions-only k = 1, 2, 4 | 0.032 (= exploiter) | 0.015 (= exploiter) | 0.0009 (= exploiter) |

- After the warm-up the exploiter's coin share decays from 0.5 to 0 within about 800 episodes (blocks of 100
  episodes: warm-up 0.48, 0.50; then 0.29, 0.12, 0.09, 0.10, 0.02, 0.02, 0.00, …).
- The oracle with the true model gives the same numbers as the data-consistent oracle: after the warm-up every pair
  has been tried.
- The learned explorer's coin share falls with k, the oracle's rises.

![Measurement 3: coin share](../figures-00/partB_m3_coin.png)

- Actions-only = exploiter holds by construction in B2: after the fork each state has one valid action, so the
  top half over π adds no spread, and the explorer ranks the fork exactly as Q⁰ does. It is not evidence about
  the actions-only rule.

## 8. Interpretation (provisional)

**Part A.** The answer to question A is "yes for categorical heads and κ = 0.01 quantile heads, with two
exceptions that matter for Atari": quantile heads at κ = 1 (item 2) and heads with point or one-step targets, which
miss multi-step randomness (item 3).
1. **PDC levels learn what they are defined to learn.** C51 levels and QR levels at κ = 0.01 match their own
   level-k targets closely in C and S, and their distance to the full return follows the predicted ladder: exact
   where the coin lies within k steps, a point mass at the mean beyond (A1, A2). So a level's spread shows how much
   randomness lies within k steps, and nothing beyond.
2. **QR with quantile Huber κ = 1 does not learn the distribution.** With errors of size about ±1, κ = 1 keeps most of
   the loss in the quadratic part of the Huber function, where its minimiser is an expectile, not a quantile; the
   heads are then expected to place their values between the possible returns instead of at them (an argument from
   the loss; §6.7 (2026-11-20) measured the resulting bias: the exact κ = 1 fixed point is 0.23–0.80 from the GT, and
   in C its error is 0.271, 0.084 and 0.0084 at κ = 1, 0.1 and 0.01. The minimiser is not exactly an expectile: at
   the coin state of C the TD errors reach 2 > κ, and the FP of the τ-quantile (τ > ½) is (2τ − 1)/τ, between the
   expectile 2τ − 1 and the quantile +1). QR's W1 is 0.22–0.75, and QR levels miss their own targets by more at each level (A1, A2). κ = 0.01 removes most of the gap. The Atari anchors use κ = 1. Whether their QR heads (anchor 3
   and the levels of anchor 6) carry the same bias depends on the size of their TD errors relative to κ, which
   Phase 1 did not measure; it is a hypothesis for the Phase 2 diagnostic.
3. **Mean-type heads lose the multi-step randomness.** MSE has W1 equal to the mean absolute deviation (A4). HL-Gauss
   with one-step targets learns only the next reward's spread: its W1 is close to MSE's where only the coin move's
   reward is random (C, S: 0.86–0.87 times) and about half of it where every reward carries noise (G, T: 0.51–0.56
   times) (A3).
4. **Accuracy of the mean depends on the step size more than on the head.** At the R5 step sizes (chosen for shape)
   MSE has the lowest mean error of the main learners in C, G and T and is within noise of HL-Gauss in S
   (κ = 0.01 QR is lower in C and S); at each method's own best step size for the mean, QR is better than MSE under random
   transitions, Gaussian and heavy-tailed noise (A6 control, 10 seeds); C51 beats MSE only under heavy-tailed noise.
5. **A rollout estimate at K = 100 is as noisy as the heads.** Its W1 error (0.024–0.50) is of the same size as the
   learned heads' errors (in C 0.027 against C51's 0.039), so a K = 100 diagnostic can tell a collapsed head (MSE, HL-Gauss, κ = 1 QR) from a
   distributional one, but cannot rank good distributional heads.

**Part B.** *Superseded for now (owner amendment H3, 2026-11-20).* Three mechanisms explain most of the outcomes. Each is supported by the data below but not yet
confirmed by a targeted check.
1. **Lock-in of the mean critic.** With a near-greedy policy (T ≤ 0.2, best of 4 candidates), Q⁰ settles on the
   first good option it finds: the near reward in task B, the safe path in B2. On B2 the safe path absorbs nearly every
   seed (in the last 500 episodes 9 of 30 B2a seeds still take the coin path now and then; mean share 0.001;
   audit row R87) because its value is deterministic, while the coin path's running estimate (step 0.1) eventually dips below
   it and is then no longer updated (§7.3, exploiter decay). This removes the even split that B4 expected for
   k < 3, and it leaves most commitment times in task B censored at 2,000 episodes.
2. **The explorer re-ranks, it does not add options.** Every explorer scores 4 candidates drawn from π. When π
   rarely proposes the other action, no score can choose it. So an explorer helps only while π is undecided,
   which matches the exact spread table (§2).
3. **Learned levels carry spread that the exact law does not have.** Below one atom spacing the learned gap stays
   at 0.6–2 atom spacings at N = 10 and up to 4.6 at N = 20, and at p = 0.7 it exceeds the exact gap by 18–86 % (§7.1). A candidate source, not tested: learning noise, for example a moving Q⁰ target. It can act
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
in the toy (§6.2), where TD errors are of size ±1; the Atari anchors use κ = 1, so their QR heads may carry the same
bias. The diagnostic measures it.

## 9. Limitations (known before any run)

- The chain is one tiny, hand-made task with one action. Part A is policy evaluation, not control.
- Each variant uses one noise size and one slip probability. Results may change with other sizes.
- Step sizes are chosen on 3 seeds; results use 10 other seeds.
- Variant D has zero reward everywhere (sketch: "no coin; everything fixed"), so every return is 0, an atom of every
  categorical support. It cannot show the categorical heads' representation floor that A5 predicts.
- Under H1 the small-network stage covers variant C only, so generalisation between states is tested only where the
  randomness is the delayed coin.
- The GT grid adds at most 0.005 to W1. For variant T, the finite grid and the finite head supports cut the tails;
  the cut mass is reported in §6.3.
- Several settings the sketch left open use defaults (project.md §11, R1–R9).
- *(Part B: superseded for now, H3.)* Part B is tabular, with two actions and deterministic transitions (except the B2 coin). It tests reading 1 of the
  note only, not reading 2 (an optimistic training target).
- The step from these results to Atari is an argument, not a measurement.
- *(Part B: superseded for now, H3.)* Part B uses the registered 2,000 episodes per run; most commitment times are censored at that budget, so
  "no commitment" means "none within 2,000 episodes".
- Several Part A runs are still drifting at their final budget (§6.2). Their distances are not necessarily upper bounds of the
  fixed point's (corrected 2026-11-20: 5 of the 14 are below it; §6.7). The relative 0.9 T-to-T rule is noisy at the metric's floor.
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
| 2026-11-20 02:07, 04:28 | Part A and Part B ran on `general` allocations with the GPU unused (rule E3) | the CPU queue gave no start: p1d-a-tab-C after 65 min (E3 applied early), p1d-b-m2 and p1d-b-m13 after about 2 h |
| 2026-11-20 01:00, 03:00 | κ = 0.01 control added for the QR learners (tabular at 01:00, MLP at 03:00) | tabular (01:00, before the first sweep): with targets inside ±1 the κ = 1 loss stays quadratic, so it learns expectiles, not quantiles (an argument from the loss); MLP (03:00): QR at κ = 1 sat at W1 ≈ 0.27 for 6 of 8 step sizes (0.32–0.34 at the two largest; 200,000-update sweep) |
| 2026-11-20 04:29 | Per-learner arrays kept on the cluster (`$S2/p1d/tab200_results/`); JSON summaries harvested | 2 MB harvest cap |
| 2026-11-20 05:18 | MLP κ = 0.01 control rerun with JAX on the GPU (p1d-a-mlp-C-k001g), as the κ = 1 MLP runs | the CPU run was more than 30 times slower |
| 2026-11-20 05:35, 07:28 | A6 control added: each base learner's step size chosen by mean error in a lower range (seeds 0–2), reported on seeds 100–109; run on a `preempt` GPU allocation with the GPU unused | R5 chooses C51 and QR step sizes on W1, and their mean-error optimum sat at the low edge of the main grid; A6 is stated at each method's best step size for the mean |
| 2026-11-20 19:10 | Amendment H3: Part B stopped; its sections marked "superseded for now" (text kept); the H2 mechanism checks (planned §7.4) withdrawn, their jobs cancelled before they started; Part A gets a deeper diagnosis and verification with the freed compute, in a new section with its own audit | owner instruction H3 |
| 2026-11-20 23:20 | H3 deep check run (job p1d-a-deep) and analysed; new §6.7; two per-state statements of §6.4 corrected, one clarified; §8 item 2 notes the measurement | predictions fixed in DECISIONS 19:19 before the run; V4 found the two statements off by more than their stated precision |
| 2026-11-20 23:49 | §6.7 audit fixes: §6.2 and §9 "upper bounds" statement corrected (H53); P-D3 evidence and the QR κ = 1 sweep check restated (H33, H48); rounding (C51 in G 0.062 in §6.3, §6.6, §6.7; 0.053, 0.223, 0.109 in §6.7); precision added in §6.4 and §8 | audit `2026-11-20-audit-H3-report00-s6.7.md` |
| 2026-11-20 23:53 | Re-check of the audit fixes: 4 partly fixed (H15, H48, H53, H60) and 2 new low issues (N1, N2) corrected as the auditor worded them | audit file, section "Re-check of fixes" |

## 11. Audit and certification

**G1 audit (2026-11-20; `research-artifacts/audits/2026-11-20-audit-G1-report00.md`).** An independent sub-agent
that did not write the analysis checked this report at commit 8cbc802 against the harvested files, the ledger,
`sacct` and git. It recomputed more than 300 numbers with its own code (no project analysis code) and wrote 97
rows: 91 verified, 4 claimed (cluster-only), 1 claimed, 1 unknown; 5 high, 20 medium, 24 low, 48 without a finding.

The orchestrator re-checked every high and medium finding against its source before changing the report. All 25
held (R33's run counts with one borderline case: C HL-Gauss is flat, then falls). All 25 are fixed in this version
(R04: nine figures added, `figures-00/`):
- wrong statements (high): B1's status (now not supported), "MSE has the lowest mean error at R5 in every variant",
  "HL-Gauss W1 close to MSE's in C–T", the exploiter's steps per episode (now 2.04–2.27), and "1 seed at 0.39"
  (2 seeds);
- unsupported or untraceable statements (medium): status words outside supported / not supported / undecided;
  the E3 history; the analysis job's failed collect phase; contradictory progress labels; the T clipping rule shown
  as registered; the convergence description; the missing budget-sensitivity table; the A6 control's fixed budget;
  A1 in atom spacings and on state means only; the MLP learner order and per-head reading; B1 at N = 20; untested
  causes stated as fact (§7.2); the learned explorer at N = 20; the B2 claim's dependence on k; actions-only by
  construction; the κ = 1 extrapolation to Atari; the cut mass.

Low findings (24): 22 are fixed in this report (rounding, ranges, wording, sources, the MLP initialisation, the
Part B design notes); R96 is fixed in FINDINGS (a dated correction line); R36 (a misleading printed line in the
convergence output, not in this report) is recorded, not fixed.

**Re-verification (same auditor, report text at 3a56078).** All 5 high findings fixed; 14 of 20 medium fixed and 6
partly fixed; 20 of 24 low fixed. The fixes introduced 6 new errors (1 high: the MLP initialisation, which came from
a wrong low finding, R66, that the auditor withdrew; 1 medium; 4 low). I checked each new error and each partial fix
against its source (code, tables, `sacct`, the figure) and fixed all 12 in this version (09:10). This last round
was checked by me, not again by the auditor.

**Certification (gate G1, 2026-11-20 09:10 EST).** This report is complete for Phase 1 of study 2: every planned
Part A and Part B run is done (§5 coverage), every registered prediction has a status with its evidence (§4), and
the W1/W2 library and the rollout-error result are in use by Phase 2. The audit checked the requirements, more than
300 numbers recomputed with independent code from the harvested files, the job IDs and commits against the ledger
and `sacct`, the labels, the links and the figures, and every interpretation against its numbers. It did not check:
the per-state arrays that stay on the cluster (A1, A2 and A4 per state; read here from figures and state means), the
test suites (not re-run), the vault facts of §2, and the learner code line by line. Open items: none blocking. The
Part B mechanisms of §8 remain candidate explanations; a targeted check needs the owner's go-ahead. The audit does
not guarantee the absence of all errors.

**Note after certification (owner amendment H3, 2026-11-20, ≈ 19:10 EST).** Part B is superseded for now; its
sections are marked and their certified text is unchanged. The certification above covers that text as written at
09:10. The planned Part A diagnosis and verification adds a new section, which gets its own audit before it is
called complete.

**H3 addition (§6.7), 2026-11-20.** A sub-agent that wrote neither the code nor §6.7 audited the section against the
harvested files (`research-artifacts/audits/2026-11-20-audit-H3-report00-s6.7.md`; brief
`research-artifacts/briefs/p1d-audit-h3.md`). It checked, line by line, that each fixed point is the zero of the
update the tabular learner performs, recomputed with its own code the fixed points of every main-decomposition
learner in D, C and S and of HL-Gauss, C51 and QR in G (per-state W1 values agree with the harvested ones to 6.3e-7), and re-coded all 13 verdict rules from DECISIONS (all reproduce). Findings: 1 high (the
§6.2/§9 "upper bounds" statement), 2 medium, 17 low; fixed at 23:49; the auditor re-checked the fixes (16 fixed, 4 partly, 2 new low issues) and the
remaining 6 corrections were applied at 23:53 as worded by the auditor. Not checked: the per-seed tables and bootstrap intervals (on the cluster) and the T fixed points.
The audit does not guarantee the absence of all errors.
