# Study 3: C51 vs HL-Gauss in single-game Atari agents, with two networks

**Initial report, Fri 2026-11-27 20:33 EST (data cut-off 20:33 EST). The study continues; this is not the final report.**
**Stopped by the owner at Fri 21:13 EST (A8): all 41 remaining jobs are held; no run is training.** This file is updated after the initial report; sections marked with a later "data as of" time use newer data (latest Fri 21:08 EST).
Dated snapshot: `report-initial-2026-11-27.md`. Every number that is not a protocol value comes from a file named next
to it.

Coverage at the cut-off (`research-artifacts/results/coverage.md`, `scripts/progress.py`):
- **Group A seed 1:** 6 of 8 runs complete at 250k (both critics on Breakout and Qbert; HL-Gauss on Seaquest and Asterix).
  c51-seaquest (231k) and c51-asterix (246k) have 225k. So 225k is complete for all four games; 250k pairs exist for
  Breakout and Qbert only.
- **Group B seed 1:** 6 of 8 runs started (19:41–20:31): Breakout and Qbert at 384k–475k, hl-seaquest at 150k,
  c51-seaquest at 23k. Asterix has not started.
- **Seed 2 (A and B) and all PDC runs:** not started.
- **Evaluations:** 299 of 3,840 (point × condition); all 299 pass the A2 audit (`scripts/check_evals.py`).

## Purpose

Study 2 trained one multi-task network on 26 Atari games and found that C51 beat HL-Gauss. Study 3 asks whether that
holds in independent single-game agents trained with the same procedure, and whether the result depends on the
network. It answers four questions (project.md §17):

1. Does C51 beat HL-Gauss in independent single-game agents under the study-2 training procedure (Group A)?
2. How does the gap change when the study-1 Nature-DQN network replaces the study-2 network (Group B)?
3. Do support and normalization diagnostics give a plausible explanation for differences from earlier studies?
4. Do eight C51 level heads improve an HL-Gauss base in single-task training (PDC)?

## Answers so far

Data cut-off Fri 20:33 EST. Each answer gives its magnitude, seed coverage and horizon. All answers rest on seed 1 only.

1. **Group A (study-2 network, single game).** Provisional yes under sticky 0.25. C51 scored above HL-Gauss at 38 of 39
   seed-1 evaluation points from 25k to 250k across all four games. At 225k (all four games) the gap was Breakout +2.3,
   Qbert +15.0, Seaquest +98.0, Asterix +430.0. Under sticky 0, C51 was ahead at 26 of 39 points and the sign changes
   between neighbouring points. Seed 2 has not started.
2. **Group B (study-1 network).** First data: Breakout, Qbert and Seaquest to 250k (matched points). C51 scored above
   HL-Gauss at 27 of 30 points under sticky 0.25 and 21 of 30 under sticky 0. The early sign is the same as in Group A, so the
   network change has not reversed the result so far. Asterix has no B data yet (data as of Fri 21:08).
3. **Diagnostics.** Partial. In Group A, targets sit well inside the [-10, 10] support for both critics, so support
   saturation does not explain the C51 lead. Group B targets sit closer to the upper edge (HL-Gauss target p90 7.5–9.2;
   up to 2.1 % of HL-Gauss targets clipped). Whether this matters for the gap needs more B data.
4. **PDC.** No data: no PDC run has started on `preempt`.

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

Coverage at the cut-off: see the header and `research-artifacts/results/coverage.md`.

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

**Data as of Fri 21:08 EST (seed 1 only).** Per-game learning curves: `figures/curves_sticky_on.svg` (primary) and `figures/curves_sticky_off.svg` (sensitivity). Matched-step gaps per seed with human-normalized values: `research-artifacts/results/gaps.md`. The table below is `research-artifacts/results/gap_trajectory.md` (generated by `scripts/gap_table.py`).

### Group A, C51 − HL-Gauss

| game | sticky | 25k | 50k | 75k | 100k | 125k | 150k | 175k | 200k | 225k | 250k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout | 0.25 | +3.0 | +1.0 | +2.5 | +3.4 | +6.8 | +1.9 | +6.2 | +3.6 | +2.3 | +1.6 |
| Breakout | 0 | +2.2 | +6.0 | -0.7 | +2.9 | +10.9 | -2.5 | +9.9 | +11.3 | +7.6 | -0.8 |
| Qbert | 0.25 | +340.0 | +1,177.5 | -50.0 | +57.5 | +445.0 | +2,040.0 | +3,182.5 | +385.0 | +15.0 | +1,737.5 |
| Qbert | 0 | +87.5 | +2,985.0 | -82.5 | -2.5 | -745.0 | +1,372.5 | +3,112.5 | +607.5 | -130.0 | +957.5 |
| Seaquest | 0.25 | +66.0 | +64.0 | +138.0 | +116.0 | +186.0 | +98.0 | +98.0 | +208.0 | +98.0 | — |
| Seaquest | 0 | +202.0 | -84.0 | +190.0 | -38.0 | -8.0 | +164.0 | +102.0 | +38.0 | +408.0 | — |
| Asterix | 0.25 | +165.0 | +190.0 | +275.0 | +430.0 | +165.0 | +85.0 | +485.0 | +385.0 | +430.0 | +505.0 |
| Asterix | 0 | +855.0 | +5.0 | -410.0 | +70.0 | +375.0 | -200.0 | +600.0 | +340.0 | +465.0 | -105.0 |

### Group A, PDC − HL-Gauss: no data yet

### Group B, C51 − HL-Gauss

| game | sticky | 25k | 50k | 75k | 100k | 125k | 150k | 175k | 200k | 225k | 250k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout | 0.25 | +0.7 | +7.8 | +8.5 | +5.4 | +9.3 | +5.7 | +5.0 | +5.6 | +3.9 | +9.0 |
| Breakout | 0 | -2.0 | +10.1 | +7.9 | +20.0 | +18.5 | +17.9 | -2.6 | +2.9 | +8.8 | +8.8 |
| Qbert | 0.25 | -152.5 | +15.0 | +215.0 | +347.5 | +350.0 | +507.5 | +287.5 | -85.0 | +182.5 | +127.5 |
| Qbert | 0 | -167.5 | -7.5 | +72.5 | +225.0 | +700.0 | +705.0 | +702.5 | -100.0 | +400.0 | -25.0 |
| Seaquest | 0.25 | -34.0 | +168.0 | +32.0 | +190.0 | +32.0 | +204.0 | +138.0 | +318.0 | +182.0 | +392.0 |
| Seaquest | 0 | +150.0 | +192.0 | -64.0 | -78.0 | +94.0 | +182.0 | -108.0 | +156.0 | +206.0 | +234.0 |
| Asterix | 0.25 | — | — | — | — | — | — | — | — | — | — |
| Asterix | 0 | — | — | — | — | — | — | — | — | — | — |

### Group B, PDC − HL-Gauss: no data yet

- **Sticky 0.25 (primary).** In Group A, C51 scored above HL-Gauss at 38 of 39 seed-1 points; the exception is Qbert at 75k (−50.0).
- **Sticky 0 (sensitivity).** In Group A, C51 scored above HL-Gauss at 26 of 39 points. The sign changes between neighbouring points on every game, so the sticky-off gap is not stable at one seed.
- **Group B (matched points ≤ 250k).** In Group B, C51 scored higher at 27 of 30 points under sticky 0.25 and 21 of 30 under sticky 0 (Breakout, Qbert, Seaquest; data as of Fri 21:08). At 100k: Breakout +5.4 (A +3.4), Qbert +347.5 (A +57.5), sticky 0.25. At 250k: Breakout +9.0 (A +1.6), Qbert +127.5 (A +1,737.5).
- **Size.** Range of the Group A gap over all seed-1 points and both conditions: Breakout −2.5 to +11.3; Qbert −745 to +3,182.5; Seaquest −84 to +408; Asterix −410 to +855. Under sticky 0.25, C51 Qbert scores range from 732.5 to 4,015 between points, while HL-Gauss Qbert stays at 467.5–1,360. All scores are far below human level at this horizon (human-normalized values in `research-artifacts/results/gaps.md`).
- **Limits.** One seed, 10 episodes per point. Group B covers two games so far; no seed-2 or PDC data. Group B beyond 250k is extended training and is not compared with Group A.

## Comparison with prior results

**Preliminary (seed 1 only; Group B on two games; no PDC data).** This section compares study 3 with
Farebrother et al. 2024, *Stop Regressing* (arXiv 2403.03950; "the paper"), and with study 1
(`reports/2026-11-17-pdc-atari/report.md`, with the corrections in `addendum-2026-11-18.md`). Every prior value next to
every current value, per game: `research-artifacts/results/prior_comparison.md` (generated by
`scripts/prior_compare.py`). Source notes with citations: `research-artifacts/results/prior_sources.md`.

### Setup

Agent step = one action after frame skip 4; frames = 4 × agent steps.

| item | paper (single-task online) | study 1 | study 2 (multi-task) | study 3 Group A | study 3 Group B |
|---|---|---|---|---|---|
| network | Nature-DQN, widths not stated (App. B.1) | Nature-DQN 32/64/64 conv, dense 512, no LayerNorm | IMPALA 128/256/256, LayerNorm, task embedding | study-2 IMPALA, one game | study-1 Nature-DQN (xavier init, linear heads) |
| games | 60 (incl. all four) | Breakout, Qbert, Seaquest, Asterix | 26 (incl. all four) | the four | the four |
| budget | 200M frames = 50M agent steps (skip 4 assumed; not stated) | 5M frames = 1.25M agent steps | 100k (main) and 500k (extended) agent steps per game | 250k agent steps = 1M frames | 10M agent steps = 40M frames |
| seeds | 5 | 3 | 2–5 (design-dependent) | 2 | 2 |
| reward processing | not stated | clipped to [−1, 1] | rescaled by 8 / max(running return scale, 1), no clipping | same as study 2 | same as study 2 |
| support | 51 bins/atoms on [−10, 10]; HL-Gauss σ = 0.75 bin width | same as paper | 101 on [−10, 10]; σ = 0.75 bin width | same as study 2 | same as study 2 |
| learning rate | 2.5e-4 for the categorical losses (Tab. B.2/B.3; per-critic value not verified) | 2.5e-4 (HL-Gauss, C51) | 1e-4 (C51 also 3e-4) | 1e-4 | 1e-4 |
| updates | 1 per 4 agent steps, batch 32 → 8 samples per agent step; 1-step; target copy every 8k | same as paper | 2 per agent step, batch 256 over 26 games; 3-step; Polyak 0.005 | 2 per agent step, batch 256 → 512 samples per agent step; 3-step; Polyak 0.005 | same as A |
| training sticky | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
| reported metric | training curves (Fig. C.1); IQM HNS (Fig. 4) | training return over last 10 % (primary); eval read, 5 episodes, eps 0.001 | evaluation, 10 episodes, sticky 0.25, eps 0.001 | evaluation, 10 episodes, eps 0.001, sticky 0.25 **and** 0, reported separately | same as A |

### Values side by side

Each cell: HL-Gauss / C51, raw game score. Generated as `research-artifacts/results/prior_comparison_compact.md` (refreshed Fri 21:08 EST); the full table with PDC, MSE, seed lists, intervals and citations is `research-artifacts/results/prior_comparison.md`. Sources: paper = Fig. C.1, midpoint of a range read off the plot (est.), 200M frames; study 1 = `2026-11-17-pdc-atari/tables.md` (Step 2), clipped rewards; study 2 = `results/historical.md`, mean over all seeds of each design; study 3 = `results/scores.csv`, seed 1 only. Horizons are in agent steps (frames = 4 ×). "—" = not yet evaluated.

| source, horizon (agent steps), metric, sticky | Breakout | Qbert | Seaquest | Asterix |
|---|---:|---:|---:|---:|
| paper, 50M, training curve (est.), 0.25 | est. 318 / est. 208 | est. 12,250 / est. 10,050 | est. 32,000 / est. 32,500 | est. 21,750 / est. 13,500 |
| study 1, 1.25M, training return, last 10 %, 3 seeds, 0.25 | 54.5 / 17.0 | 1,447 / 896 | 1,650 / 268 | 1,618 / 765 |
| study 1, 1.25M, eval read, 5 ep × 3 seeds, 0.25 | 63.2 / 19.5 | 578 / 680 | 1,241 / 251 | 1,967 / 1,017 |
| study 2, 100k, eval 10 ep, 0.25 | 19.2 / 27.9 | 807 / 641 | 384 / 568 | 764 / 1,180 |
| study 2, 500k, eval 10 ep, 0.25 | 19.3 / 32.2 | 1,278 / 4,766 | 485 / 1,020 | 1,062 / 2,052 |
| study 3 A, 100k, eval 10 ep, 0.25 | 9.2 / 12.6 | 675 / 732 | 168 / 284 | 590 / 1,020 |
| study 3 A, 250k, eval 10 ep, 0.25 | 9.9 / 11.5 | 762 / 2,500 | 198 / — | 595 / 1,100 |
| study 3 A, 100k, eval 10 ep, 0 | 9.0 / 11.9 | 675 / 672 | 242 / 204 | 630 / 700 |
| study 3 A, 250k, eval 10 ep, 0 | 11.1 / 10.3 | 625 / 1,582 | 160 / — | 770 / 665 |
| study 3 B, 100k, eval 10 ep, 0.25 | 9.6 / 15.0 | 518 / 865 | 290 / 480 | 905 / — |
| study 3 B, 250k, eval 10 ep, 0.25 | 8.8 / 17.8 | 600 / 728 | 274 / 666 | — |
| study 3 B, 800k, eval 10 ep, 0.25 | 9.4 / — | 685 / — | — | — |
| study 3 B, 100k, eval 10 ep, 0 | 11.0 / 31.0 | 500 / 725 | 384 / 306 | 805 / — |
| study 3 B, 250k, eval 10 ep, 0 | 8.7 / 17.5 | 650 / 625 | 272 / 506 | — |
| study 3 B, 800k, eval 10 ep, 0 | 9.9 / — | 675 / — | — | — |
| study 3 B, 450k, eval 10 ep, 0.25 | — | — | 282 / — | — |
| study 3 B, 450k, eval 10 ep, 0 | — | — | 310 / — | — |
| study 3 B, 150k, eval 10 ep, 0.25 | — | — | — | 840 / — |
| study 3 B, 150k, eval 10 ep, 0 | — | — | — | 750 / — |

### What the values show so far

- **The prior sources favour HL-Gauss.** The paper: HL-Gauss above C51 in aggregate (IQM est. 1.55 vs 1.39, Fig. 4)
  and per game at 200M frames on Breakout, Qbert and Asterix (est. from Fig. C.1); Seaquest is a tie. Study 1, at 1.25M
  agent steps: HL-Gauss above C51 in training return on all four games (`tables.md`); the evaluation read reverses Qbert
  (C51 680.0 vs HL-Gauss 578.3, 5 episodes per seed).
- **Study 3 leans to C51 in both groups so far** under sticky 0.25 (seed 1): Group A 38 of 39 points, Group B 27 of 30
  (Breakout, Qbert, Seaquest). Under sticky 0 the sign is mixed. Study 2 at 500k (evaluation) also had C51 ahead on all four games.
- **Early leads don't settle the paper's claim.** In the paper's own curves (Fig. C.1, est.), C51 rises fastest early, and
  HL-Gauss passes it only after about 40 iterations on Breakout and 90–100 on Asterix (one iteration = 1M frames).
  Group A stops at 1M frames, which is iteration 1.
  - So "C51 leads at 1M frames" doesn't contradict the paper.
  - It doesn't test the paper either. The paper's claim concerns late training, which Group A never reaches.
- **Study 1 is contradicted.** Study 1 found an HL-Gauss lead at 5M frames with the same Nature-DQN network as Group B,
  in training return; Group A and the first Group B points lean to C51.
- **No matched horizon with the paper.** Group B stops at 40M frames, before the paper's crossover points on Asterix and
  Seaquest; the paper's values at 40M frames can only be estimated from Fig. C.1 and are not yet read.
- **Matched horizon with study 1.** Group B at 1.25M agent steps uses the study-1 network at the study-1 horizon. It is
  the closest matched comparison. Group B seed 1 reaches it on Saturday 2026-11-28; it is not yet reached.

### Why no causal conclusion is possible yet

Study 3 changes several factors at once relative to the paper and study 1: 64× more replay samples per agent step
(512 vs 8), 3-step instead of 1-step targets, Polyak instead of hard target updates, 101 instead of 51 bins, reward
rescaling instead of clipping, learning rate 1e-4 instead of 2.5e-4, and evaluation scores instead of training
returns. Group B removes only the network difference. A reversal that persists in Group B therefore points to the
training procedure, not the network, but cannot name which part of the procedure.

### PDC

Study 1 is the only prior PDC source. Its HL-Gauss-base PDC with C51 levels scored close to plain HL-Gauss (IQM
0.143 for the random-acting variant vs 0.133; intervals overlap). The addendum shows the HL-Gauss-base advantage over
MSE-base PDC depends on the learning rate (23/24 vs 15/24 pairs). The paper has no PDC. Study-3 PDC: no data yet.

### Missing evidence

Paper: per-game numeric tables, frame skip, reward processing, evaluation episodes and epsilon, per-critic learning
rate (verified only via summary), feature-rank and gradient diagnostics. Study 1: results beyond 5M frames; C51 at
another learning rate. Study 3: seed 2; Group B on Seaquest and Asterix and beyond 475k; PDC; Group A 250k for c51-seaquest and c51-asterix.

## Historical comparison

`research-artifacts/results/historical.md` (study-2 evaluation records, recomputed on these four games; evaluation
scores only). In study 2 at 500k steps per game, C51 (lr 1e-4) minus HL-Gauss (lr 1e-4) was positive on all four
games for both seeds: Breakout +16.5 / +9.4, Qbert +3,547.5 / +3,430.0, Seaquest +486.0 / +584.0, Asterix +860.0 /
+1,120.0. At 100k the gap was positive on Breakout, Seaquest and Asterix and mixed on Qbert. Historical evidence alone
cannot assign any reversal to one changed factor.

## Diagnostics

Data cut-off Fri 20:33 EST; latest diagnostic point per run (seed 1). Source:
`research-artifacts/results/diag_summary.md` (1,024 replay windows per point; definitions in `scripts/diag_summary.py`).
Group B rows are at points beyond 250k for three runs; they describe the network, not a matched comparison.

| run | step | reward scale | target p50 / p90 / max | out of support | predicted std | feature erank | grad L2 |
|---|---:|---:|---|---|---:|---:|---:|
| A c51 Breakout | 250k | 8.2 | 2.41 / 3.71 / 7.86 | 6.0 % above | 0.630 | 345.1 | 0.054 |
| A hl Breakout | 250k | 6.8 | 2.01 / 3.90 / 7.21 | 0 % clipped | 0.201 | 363.3 | 0.289 |
| A c51 Qbert | 250k | 2,587.7 | 0.63 / 1.49 / 2.13 | 0.8 % above | 0.301 | 314.6 | 0.044 |
| A hl Qbert | 250k | 2,615.7 | 0.52 / 1.64 / 7.26 | 0 % clipped | 0.167 | 351.0 | 0.115 |
| A c51 Seaquest | 225k | 81.5 | 3.31 / 5.24 / 8.14 | 3.8 % above | 0.555 | 369.1 | 0.072 |
| A hl Seaquest | 250k | 87.9 | 2.77 / 4.54 / 8.68 | 0 % clipped | 0.196 | 384.4 | 0.431 |
| A c51 Asterix | 225k | 540.2 | 1.65 / 4.50 / 8.52 | 9.8 % above | 0.580 | 348.6 | 0.069 |
| A hl Asterix | 250k | 430.6 | 1.23 / 3.75 / 8.57 | 0 % clipped | 0.197 | 370.7 | 0.287 |
| B c51 Breakout | 400k | 14.7 | 2.80 / 4.42 / 10.20 | 6.6 % above | 1.116 | 244.3 | 0.201 |
| B hl Breakout | 475k | 9.6 | 4.72 / 7.53 / 10.86 | 0.1 % clipped | 0.453 | 251.8 | 2.086 |
| B c51 Qbert | 375k | 2,736.4 | 2.59 / 5.75 / 10.55 | 1.9 % above | 0.935 | 183.6 | 0.222 |
| B hl Qbert | 400k | 641.1 | 4.64 / 8.30 / 11.39 | 0.2 % clipped | 0.313 | 224.4 | 1.276 |
| B hl Seaquest | 150k | 95.0 | 7.87 / 9.16 / 10.85 | 2.1 % clipped | 0.355 | 264.6 | 1.113 |

- **Support, Group A.** Normalized targets stay inside [-10, 10]: p90 1.5–5.2, maximum 2.1–8.7. HL-Gauss clips no
  target. For C51, 0.8–9.8 % of states have some projected target mass above the support.
- **Support, Group B.** Targets sit higher: HL-Gauss p90 7.5–9.2 and maxima above 10, with 0.1–2.1 % of targets clipped.
  The reward scale differs between the two Qbert runs (641.1 vs 2,736.4) because each run sets its own running scale.
- **Spread.** C51 predicts wider distributions than HL-Gauss in both groups (A: 0.30–0.63 vs 0.17–0.20; B: 0.94–1.12
  vs 0.31–0.45).
- **Features and gradients.** Feature effective rank is lower with the Nature-DQN network (184–265) than with IMPALA
  (315–384). HL-Gauss gradient norms are 2.6–8× larger than C51's in Group A and 6–10× in Group B.
- **Stability.** No non-finite gradient or parameter value at any of the 150 diagnostic points.
- **Meaning.** Target saturation does not explain the C51 lead in Group A. In Group B, HL-Gauss targets reach the upper
  edge of the support; that is a candidate factor to test, not a cause shown here.

## Deviations and unresolved issues

| item | effect | status |
|---|---|---|
| D10: one learner per GPU (no packing) | throughput only | applied to all runs |
| D11: RTX A6000 excluded for Group A after a half-speed run; job 11289775 requeued from its checkpoint | ~1 min of training repeated; scheduling only | resolved 2026-11-26 20:27 |
| D13: an evaluation episode that reaches the 27,000-step cap counts as one of the ten episodes (protocol cap, project.md §7) | 1 of 4,380 episodes so far (dms-b-c51-breakout-s1, 425k, sticky 0, score 7.0) | recorded 2026-11-27 21:15 |
| D12 (owner A5): A seed 2 and B seed 2 moved from `preempt` to `general`, ordered B seed 1 → A seed 2 → B seed 2 by dependencies | seed-2 runs start only after B seed 1; no change to any run's configuration | applied 2026-11-27 08:27 |
| `preempt` pool: none of the 16 PDC jobs has started since submission (Thu 18:21–18:48; reason Priority) | A PDC and B PDC delayed; PDC question (4) unanswered | open |

## Compute and forecast

Data cut-off Fri 20:33 EST (`scripts/progress.py`, `ae status`).

- **GPU use.** All 8 `general` GPUs the account may hold (QOS `normal`) are busy, one learner per GPU (D10): 2 Group A
  seed-1 runs and 6 Group B seed-1 runs. The `preempt` pool has started none of the 16 PDC jobs since submission
  (Thu 18:21–18:48); their reason is Priority.
- **Throughput.** Group A (IMPALA, 23.1 M parameters): 2.49–2.80 agent steps/s per learner, including evaluation time.
  Group B (Nature-DQN, 5.0 M): 164–194 steps/s, including evaluation time, about 70× faster than Group A.
- **Group A seed 1:** 6 runs finished 19:40–20:33 (about 26 h each). c51-asterix finishes ~21:00 and c51-seaquest ~22:20.
- **Forecast.** Estimates from measured speeds; queue waits not included. Order on `general` (A5, D12):

| stage | GPUs | expected window |
|---|---|---|
| A seed 1 (8 runs) | 8 `general` | 6 done; last ~22:20 Fri |
| B seed 1 (8 runs) | 8 `general` | started 19:41–20:31 (Asterix ~21:00–22:20); ~15 h per run → ends ~Sat 11:00–14:00 |
| A seed 2 (8 runs) | 8 `general` | each starts as a B seed-1 run ends (Slurm `after:` dependency); ~27 h → ~Sun 14:00–17:00 |
| B seed 2 (8 runs) | 8 `general` | each starts as an A seed-2 run ends; ~15 h → ~Mon 05:00–08:00 |
| A PDC, B PDC (16 runs) | `preempt` only | unknown: no `preempt` start so far |

## Limitations

Two training seeds per configuration. Ten evaluation episodes measure one trained run; they are not independent
seeds. The comparison uses one shared learning rate; it says nothing about each method's tuned performance.
