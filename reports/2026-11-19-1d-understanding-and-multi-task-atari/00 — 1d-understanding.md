# 00 — 1-D understanding: do critic heads learn the distributions they are meant to learn?

**Status: code in progress** (W1/W2 library, chain and exact ground truth, Part B package committed; Part A learners being written). No runs, no results. Initialised 2026-11-19 22:39 EST at the handoff; corrected 22:58. Phase 1 of 2
of study 2. **Deadline (Amendment H1): complete by Sunday 2026-11-22 12:00 EST (milestone M5); both reports by
Monday 2026-11-23 11:00 EST.** Under H1 this phase runs on the CPUs alongside the Phase 2 build. Definition of the work:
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

## 4. Hypotheses (registered predictions; none tested yet)

| id | prediction | status |
|---|---|---|
| A1 | Each PDC level matches its own level-k target at every state (small W1). | untested |
| A2 | Variant C, against the full return: level k is exact at states s ≥ 11 − k and a point mass at the mean farther left, where W1 = γ^(10 − s); the ladder heat map shows a diagonal edge; the distance falls as k grows. | untested |
| A3 | The HL-Gauss base is right in the mean everywhere; its shape has a floor set by σ. | untested |
| A4 | MSE is right in the mean; its W1 to the GT equals the mean absolute deviation of the return. | untested |
| A5 | Variant D: each head reaches its representation floor (W1 ≈ 0 for MSE and QR; of the order of the atom spacing for categorical heads; the σ floor for HL-Gauss). Reconciled from the sketch's "every head reaches W1 ≈ 0" (project.md §11 R4). | untested |
| A6 | Variants S, G, T: each of QR, C51 and preconditioned C51, compared with MSE (the TD baseline) in mean error, matches its cell of the tabular literature (§2) in the nearest row (S: random transitions; G: Gaussian noise; T: t₂ noise). No QR-vs-C51 order is predicted: the literature never compared them directly (project.md §11 R11). | untested |
| B1 | The learned gap matches the exact gap where the exact gap exceeds one atom spacing, and collapses below it. | untested |
| B2 | Discovery time grows sharply with N for the exploiter, ε-greedy and every explorer; no explorer is faster than the exploiter (it may be slower); the count bonus is fastest and grows slowly with N. | untested |
| B3 | The oracle explorer commits faster than the exploiter at high T, the advantage growing with k; the learned explorer matches the oracle only where the gap exceeds the atom spacing; at low T no arm differs. | untested |
| B4 | For k < 3 every rule splits about evenly in B2a and prefers the safe path in B2b; for k ≥ 3 the level explorer prefers the coin path in both and loses return in B2b; the actions-only explorer behaves like the exploiter. | untested |

## 5. Plan and status

| step | work | status | evidence |
|---|---|---|---|
| P1.0 | start-up checks; `venv2`; `scripts/env_study2.sh` | not started | — |
| P1.1 | W1/W2 library (`pdc_wdist`) and tests | not started | — |
| P1.2 | environments, GT solver, level-k targets and tests; reproduce the task-B spread table | not started | — |
| P1.3 | heads, learners and tests | not started | — |
| P1.4 | canary (one variant × all heads × 2 seeds) | not started | — |
| P1.5 | Part A, tabular (C, then D, S, G, T); due Fri 24:00 (M3) | not started | — |
| P1.6 | Part A, MLP on variant C (H1 C7) | not started | — |
| P1.7 | rollout check | not started | — |
| P1.8 | Part B, measurements 1, 2, 3; built and run Sat–Sun (H1 C4) | not started | — |
| P1.9 | Phase 1 audit; report complete; due Sun 12:00 (M5) | not started | — |

**Coverage (runs done / planned).**

| block | done / planned |
|---|---|
| Part A (9 learners × (8 step sizes × 3 selection seeds + 10 reporting seeds) per variant and stage; tabular × 5 variants + MLP × variant C, H1) | 0 / 1,836 |
| Part A rollout check (per variant, per state) | 0 / 5 variants |
| Part B measurement 1 (spread check) | 0 / count fixed in DECISIONS at P1.8 |
| Part B measurement 2 (16 configurations × 3 lengths × 3 temperatures × 30 seeds; H1 fallback if not started by Sun 00:00: N ∈ {10, 20}, 10 seeds = 960) | 0 / 4,320 |
| Part B measurement 3 (B2a and B2b) | 0 / count fixed in DECISIONS at P1.8 |

**Forecast.** Not yet measured. The sketch estimates minutes of CPU per configuration, so computing is small; the
H1 milestones (Part A tabular by Fri 24:00, the whole phase by Sun 12:00) are set by coding time and queue waits.
The canary (P1.4) gives the first measured rate.

## 6. Results — Part A

No results yet.

### 6.1 Ground truth and Monte Carlo check
No results yet.

### 6.2 Step-size selection
No results yet.

### 6.3 Per-state distances, tabular stage (variants D, C, S, G, T)
No results yet.

### 6.4 PDC ladders
No results yet.

### 6.5 Per-state distances, MLP stage
No results yet.

### 6.6 Rollout check (estimation error at K = 100)
No results yet.

## 7. Results — Part B

No results yet.

### 7.1 Spread check
No results yet.

### 7.2 Discovery and commitment
No results yet.

### 7.3 Choice or luck
No results yet.

## 8. Interpretation

None yet. Interpret each result against its prediction in §4, and say what it means for Phase 2: the Atari §7
diagnostic (rollout error, which heads can be judged on shape) and the PDC horizon check.

## 9. Limitations (known before any run)

- The chain is one tiny, hand-made task with one action. Part A is policy evaluation, not control.
- Each variant uses one noise size and one slip probability. Results may change with other sizes.
- Step sizes are chosen on 3 seeds; results use 10 other seeds.
- Under H1 the small-network stage covers variant C only, so generalisation between states is tested only where the
  randomness is the delayed coin.
- The GT grid adds at most 0.005 to W1. For variant T, the finite grid and the finite head supports cut the tails;
  the cut mass is reported.
- Several settings the sketch left open use defaults (project.md §11, R1–R9).
- Part B is tabular, with two actions and deterministic transitions (except the B2 coin). It tests reading 1 of the
  note only, not reading 2 (an optimistic training target).
- The step from these results to Atari is an argument, not a measurement.

## 10. Decisions and changes

| date (EST) | decision or change | reason |
|---|---|---|
| 2026-11-19 22:58 | Report initialised at the handoff; defaults R1–R13 of project.md §11 apply until changed here | owner instruction H0 |
| 2026-11-19 23:14 | Amendment H1: deadline Monday 11:00; this phase due Sunday 12:00; runs alongside the Phase 2 build; small-network stage on variant C only; Part B kept, with a reduced fallback | owner instruction H1 (project.md §0.1) |
| 2026-11-19 23:53 | Variant T ground truth checked on the bulk: both laws clipped to [−10, 10], then the §5.2 pass rule (20/20 states pass; W1 0.0017–0.0066). The unclipped rule tests far-tail sampling luck, because t₂ returns have infinite variance | DECISIONS 23:53; verification, not a result |
| 2026-11-20 00:22 | Part B oracle made data-consistent (it knows only what the agent has experienced; untried pairs bootstrap from Q⁰); the true-model oracle kept as a labelled extra arm (R14). Measurement 3 gets a 200-episode warm-up with a uniformly random fork choice (R15) | smoke runs showed the true-model oracle sees unvisited rewards, and seeds locked into the first path learned |

## 11. Audit and certification

Not yet audited. At gate G1: write the audit (project.md §10), summarise it here, and end with the certification
statement: what the audit checked, what it did not, and the open items. The audit does not guarantee the absence of
all errors.
