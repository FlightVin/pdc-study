# When TD, QR and C51 estimate values best: a summary of three papers

Purpose: one table of what three papers show about when distributional critics (QR, C51, preconditioned C51) estimate
values better or worse than plain TD, and where our Atari settings sit. Written 2026-11-19 from the papers, not from
our runs.

Papers:
- Rowland et al. 2023, *The Statistical Benefits of Quantile Temporal-Difference Learning for Value Estimation*,
  [arXiv:2305.18388](https://arxiv.org/abs/2305.18388) (QR, i.e. quantile TD).
- Kastner et al. 2025, *Categorical Distributional Reinforcement Learning with Kullback-Leibler Divergence*,
  [PMLR v267](https://proceedings.mlr.press/v267/kastner25a.html) (C51 and its preconditioned version).
- Wang et al. 2023, *The Benefits of Being Distributional: Small-Loss Bounds for Reinforcement Learning*,
  [arXiv:2305.15703](https://arxiv.org/abs/2305.15703) (theory; no row in the table, see below).

## The table

Each cell compares one method with TD, with every method at its own best learning rate. "Random transitions" means
the next state is random but the reward is fixed.

| setting | TD | QR (Rowland et al.) | C51 (Kastner et al.) | preconditioned C51 (Kastner et al.) |
|---|---|---|---|---|
| everything deterministic | **best** | worse, by a lot | worse | worse |
| random transitions, fixed rewards | baseline | **better** | about equal* | about equal* |
| Gaussian reward noise | baseline | **better**, more as the noise grows | **better** (lowest error) | better |
| heavy-tailed (t₂) reward noise | baseline | **better**, by a lot | better | **better** (lowest on one transition type) |

\* Our reading of Kastner et al.'s Figure 7, which is a small plot. The paper says only that the preconditioned version
"performs well in all non-deterministic environments".

## How to read it

- **The pattern.** QR and C51 take bounded steps, so one extreme sample cannot move the estimate far. That helps when
  targets are noisy and hurts when nothing is noisy, because TD fixes a large error in one large step.
- **Compare each column with TD, not with the other columns.** QR and C51 were never run in the same experiment, and
  the two papers use different discounts (0.9 and 0.7) and different environments.
- **All results are tabular.** Each paper evaluates a fixed policy and measures the error of the value estimate. There
  is no control, no neural network, and no game score.
- **Kastner et al.'s support is wide.** Their atoms span −100 to 100, while most returns are a few units. By their own
  variance result, that may understate C51 and preconditioned C51 in the first three rows.
- **Wang et al. has no row.** Their benefit comes from a small optimal cost, not from noise, and they test none of
  these four methods.

## Where our Atari settings sit

Mostly in the second row. Sticky actions and ε-greedy make transitions random, and rewards are bounded. The frame
stack also hides part of the game, which adds mild reward noise of the third-row kind. Atari never reaches the
heavy-tailed fourth row. This holds for this study's single-game runs and for the planned multi-task study
([next_pdc_multi_task_atari_sketch.md](next_pdc_multi_task_atari_sketch.md)).
