# Study 3: C51 vs HL-Gauss in single-game Atari agents, with two networks

**DRAFT — not the initial report.** Skeleton written Fri 2026-11-27 04:09 EST. Results sections are filled from the
generated tables at the initial-report time (Fri 21:00 EST). Every number below that is not a protocol value comes
from a file named next to it.

## Purpose

Study 2 trained one multi-task network on 26 Atari games and found that C51 beat HL-Gauss. Study 3 asks whether that
holds in independent single-game agents trained with the same procedure, and whether the result depends on the
network. It answers four questions (project.md §17):

1. Does C51 beat HL-Gauss in independent single-game agents under the study-2 training procedure (Group A)?
2. How does the gap change when the study-1 Nature-DQN network replaces the study-2 network (Group B)?
3. Do support and normalization diagnostics give a plausible explanation for differences from earlier studies?
4. Do eight C51 level heads improve an HL-Gauss base in single-task training (PDC)?

## Answers so far

[Filled at report time from `research-artifacts/results/gaps.md`, `scores.csv` and `coverage.md`. Each answer states
its magnitude, its seed coverage and its training horizon. Questions without data are marked "no data yet".]

## Experiment and coverage

| family | network | critics | games | seeds | target (A4) | evaluation points |
|---|---|---|---|---|---|---|
| A main | study-2 IMPALA (23.1 M parameters) | HL-Gauss, C51 | Breakout, Qbert, Seaquest, Asterix | 1, 2 | 250k steps | every 25k (10) |
| A PDC | same | HL-Gauss base + 8 C51 levels | same | 1, 2 | 250k | 10 |
| B main | study-1 Nature-DQN (5.0 M) | HL-Gauss, C51 | same | 1, 2 | 10M | 25k…500k every 25k, 550k…1.25M every 50k, 1.5M…10M every 250k (70) |
| B PDC | same | HL-Gauss base + 8 C51 levels | same | 1, 2 | 10M | 70 |

48 runs. Every evaluation point is evaluated twice on the same frozen network: sticky actions 0.25 (primary) and 0
(sensitivity), 10 complete episodes each, epsilon 0.001 (amendment A2). A-vs-B comparisons use matched points ≤ 250k
only, with emphasis on 100k and 250k; Group B beyond 250k is reported as extended training (amendment A4).

Coverage at report time: [`research-artifacts/results/coverage.md`].

## Protocol

Shared by all runs (project.md §6–§9): learning rate 1e-4, AdamW (weight decay 1e-4, epsilon 1.5e-4), batch 256,
two updates per agent step after 1,600 collection steps, replay 100,000 transitions, discount 0.99, 3-step targets,
Polyak 0.005, double-Q bootstrap, no gradient or reward clipping, random-shift augmentation (pad 4), epsilon 1.0 →
0.01 over 5,000 steps. Rewards are rescaled at sampling time by `8 / max(running_return_scale, 1)`. Support [-10, 10];
C51 101 atoms; HL-Gauss 101 bins, smoothing 0.75 bin widths. Environment: 84×84×4 grayscale, frame skip 4, sticky
0.25 in training, 18 actions, 27,000-step episode cap.

PDC: the HL-Gauss base acts and selects bootstrap actions. Level 1 targets the one-step scalar backup of the target
base's mean, projected onto 101 atoms; level k backs up level k−1. The nine losses are summed with weight one.

### Configuration differences

| item | study 2 (multi-task) | study 3 Group A | study 3 Group B |
|---|---|---|---|
| network | IMPALA 128/256/256 + task embedding, LayerNorm torso, dueling heads | same network, one game | Nature-DQN convs, Dense 512, linear heads, xavier init, no LayerNorm |
| games per network | 26 | 1 | 1 |
| transitions per agent step | 26 (one per game) | 1 | 1 |
| replay samples per game step | 2 × 256 spread over 26 games | 2 × 256 from one game (~26× more per game) | same as A |
| replay | 100,000 per game | 100,000 | 100,000 |
| reward transform | dynamic rescale, per game | same, one game | same |
| atoms / bins, support | 101, [-10, 10] | same | same |
| learning rate | C51 3e-4 (main) or 1e-4; HL-Gauss 1e-4 | 1e-4 | 1e-4 |
| horizon | 100k per game; extended runs to 500k | 250k | 10M |
| evaluation | sticky 0.25, 10 episodes, eps 0.001 | sticky 0.25 and 0, 10 each | same as A |

## Results

[Per-game learning curves: `figures/curves_sticky_on.svg` (primary), `figures/curves_sticky_off.svg` (sensitivity);
Group B extended: `figures/curves_b_extended_*.svg`. Matched-step gaps: `research-artifacts/results/gaps.md`.]

## Comparison with prior results

[Amendment A6. Compares study-3 Group A, Group B and PDC with Farebrother et al. 2024, *Stop Regressing*
(arXiv 2403.03950), and with study 1 (`reports/2026-11-17-pdc-atari/report.md` and its addendum). Compact setup table
(network, games, budget in agent steps and emulator frames, reward processing, support, update frequency, evaluation
conditions); matched games and horizons; agreements, reversals, explanations and blockers to causal claims. Sources:
`research-artifacts/results/prior_sources.md`.]

## Historical comparison

`research-artifacts/results/historical.md` (study-2 evaluation records, recomputed on these four games; evaluation
scores only). In study 2 at 500k steps per game, C51 (lr 1e-4) minus HL-Gauss (lr 1e-4) was positive on all four
games for both seeds: Breakout +16.5 / +9.4, Qbert +3,547.5 / +3,430.0, Seaquest +486.0 / +584.0, Asterix +860.0 /
+1,120.0. At 100k the gap was positive on Breakout, Seaquest and Asterix and mixed on Qbert. Historical evidence alone
cannot assign any reversal to one changed factor.

## Diagnostics

[`research-artifacts/results/diag_summary.md`: reward scale, target placement in the support, out-of-support mass,
predicted spread, feature rank, gradient norms.]

## Deviations and unresolved issues

| item | effect | status |
|---|---|---|
| D10: one learner per GPU (no packing) | throughput only | applied to all runs |
| D11: RTX A6000 excluded for Group A after a half-speed run; job 11289775 requeued from its checkpoint | ~1 min of training repeated; scheduling only | resolved 2026-11-26 20:27 |
| preempt pool: no job started for many hours | A seed 2, both PDC families and B seed 2 delayed | open |

## Compute and forecast

[Measured throughput (IMPALA ~2.7 steps/s per learner on L40S-class GPUs; Nature-DQN 191 steps/s bench), GPU use,
and the completion forecast at report time.]

## Limitations

Two training seeds per configuration. Ten evaluation episodes measure one trained run; they are not independent
seeds. The comparison uses one shared learning rate; it says nothing about each method's tuned performance.
