# Next steps (sketch): PDC on a 1-D toy task with exact ground truth

Status: rough plan discussed with the owner on 2026-11-19. Not started; no code, no runs. Companion to
[next_pdc_multi_task_atari_sketch.md](next_pdc_multi_task_atari_sketch.md), whose §7 runs the same measurements on
Atari checkpoints.

**Question.** State by state, does each critic head learn the return distribution it is supposed to learn? In
particular, does PDC level k learn "k random steps, then the mean value", so that the levels move from the mean
towards the full return distribution?

**Why a toy task.** In Atari the true return distribution can only be estimated by rollouts, which are costly and
noisy. In a small chain whose rules we write, it can be computed exactly. Then every distance below compares a
head with the true answer, not with another estimate. The professor's suggestion: measure W1 and W2,
state-conditioned, between the ground truth (GT) and the predictions.

## 1. The metrics: W1 and W2

A **return** is one number, so each head predicts a distribution on a line (1-D). Let F and G be the CDFs of two
such distributions, and F⁻¹, G⁻¹ their quantile functions (F⁻¹(u) = the smallest x with F(x) ≥ u).

**Wasserstein-p distance.** Imagine each distribution as a pile of sand of total mass 1 on the line. W_p is the
cheapest way to move one pile into the other when moving mass m over a distance d costs m·dᵖ:

    W_p(F, G) = ( min over couplings of E |X − Y|ᵖ )^(1/p),   X ~ F, Y ~ G.

On a line the best coupling matches quantile to quantile (the u-th smallest of one to the u-th smallest of the
other). This gives closed forms:

    W1(F, G) = ∫₀¹ |F⁻¹(u) − G⁻¹(u)| du = ∫ |F(x) − G(x)| dx
    W2(F, G) = ( ∫₀¹ (F⁻¹(u) − G⁻¹(u))² du )^½

- **W1** is the average distance a unit of mass moves. It is in return units. It is 0 only if the distributions
  are equal.
- **W2** squares the distances first, so large moves (errors in the tails) count more. It is also in return units.
- **Ordering:** |mean(F) − mean(G)| ≤ W1 ≤ W2.
- **Bias and shape.** W2² = (mean(F) − mean(G))² + W2²(F̃, G̃), where F̃, G̃ are F, G shifted to mean 0. The second
  term is at least (sd(F) − sd(G))². So W2 splits exactly into a mean error (the value bias) and a shape error.
- **Example.** A point mass at 0 against a fair coin on ±1: means agree, yet W1 = 1 and W2 = 1. The distance is
  all shape.
- **Limit.** W2 needs a finite second moment. With t₂ (infinite-variance) rewards, W2 to the GT is infinite, so
  that variant reports W1 only.

**How each head's quantile function is read** (both sides are step functions in u, so the integrals are exact sums
over the merged breakpoints):

| head | what it predicts | F⁻¹(u) |
|---|---|---|
| MSE | one value v | v for all u |
| C51, preconditioned C51, PDC C51 levels | probabilities pᵢ on atoms zᵢ | the first zᵢ whose cumulative probability ≥ u |
| HL-Gauss | probabilities on bins | as C51, with mass at the bin centres |
| QR, PDC QR levels | m quantile values θⱼ | the ⌈u·m⌉-th smallest θⱼ (sorted, since learned quantiles can cross) |
| GT | a fine histogram (§3) | as C51 |

**Per state, also report:** mean, standard deviation, and the 10 %, 50 % and 90 % quantiles of each side.

## 2. The task

- **Chain.** States 0, 1, …, N−1 on a line (N = 20). The policy always moves right; the episode ends after state
  N−1. Discount γ = 0.9 (as in Rowland et al.). This is policy evaluation; a control version is optional (§7).
- **The delayed coin.** Leaving state c (c = 10), the reward is +R or −R with probability ½ each (R = 1). All other
  rewards are 0. From state s ≤ c, the coin reward is the (c − s + 1)-th reward, so the return's randomness lies
  exactly c − s steps ahead.
- **Variants** (the rows of the regime table in our discussion of Rowland et al. and Kastner et al.):

| variant | change | regime |
|---|---|---|
| D | no coin; all rewards fixed | deterministic |
| C | the delayed coin | randomness at a known distance |
| S | C, plus each move "slips" (stays in place) with probability p = 0.25, like sticky actions | random transitions |
| G | C, plus Gaussian noise (sd 0.5) on every reward | reward noise |
| T | C, plus t₂ noise (scale 0.5) on every reward | heavy-tailed reward noise (W1 only) |

## 3. Exact ground truth

- **Full return, per state.** Apply the distributional Bellman equation, η(s) = law of R(s) + γ·η(S′), on a fine
  grid (atom spacing Δ = 0.001) until it stops changing. Each projection onto the grid moves mass by at most Δ/2,
  and the Bellman operator shrinks W1 by γ, so the grid adds at most Δ / (2(1 − γ)) = 0.005 to W1. Check against
  10⁶ Monte Carlo episodes per state.
- **Level-k target, per state.** The law of the first k rewards plus γᵏ·V(S_k), where V is the true value.
  Computed the same way. For PDC also compute it with the learned base head's value in place of V: that is the
  target the level actually sees.
- **Rollout check for Atari.** Compare a 100-rollout estimate with the exact GT, state by state. This measures
  the estimation error the Atari diagnostic will have.

## 4. Learners

Same heads as the Atari anchors:
- MSE, HL-Gauss, C51, preconditioned C51, QR;
- PDC with HL-Gauss base and C51 levels; PDC with MSE base and QR levels; each with L = 4 and L = 8 levels.

Two stages:
1. **Tabular.** One set of outputs per state, no network. Plain SGD, as in the theory. This isolates the loss and
   the target.
2. **Small network.** Input: the state position (scaled to [0, 1]); a 2-layer MLP, width 64, with LayerNorm;
   Adam. This adds generalisation between states, which Atari has.

Training: sampled transitions, states drawn uniformly; a fixed number of updates (to set, about 20k); a sweep of
about 8 log-spaced step sizes per head, best per head chosen on separate seeds; 10 seeds for reporting. The
support covers every reachable return.

## 5. Measurements and figures

Per state, per head, at the end of training and at a few points during it:
- W1 and W2 to the full-return GT;
- for each PDC level, W1 and W2 to its own level-k target as well;
- mean error, standard-deviation error, and the three quantiles.

Figures:
- distance against state position, one panel per variant, one line per head;
- a "ladder" heat map for PDC: level k (rows) × state (columns), coloured by W1 to the full-return GT.

## 6. Predictions (fixed before the runs)

1. Each PDC level matches its own level-k target at every state (small W1).
2. Against the full return, level k is exact at states s ≥ c − k + 1 (the coin is among its first k rewards) and
   is a point mass at the mean value farther left, where W1 = R·γ^(c−s) (the coin's discounted size). So the
   ladder heat map shows a diagonal edge, and the distance falls as k grows.
3. The HL-Gauss base (one random step, then the mean, blurred) is right in the mean everywhere; its shape has a
   floor set by σ.
4. MSE is right in the mean; its W1 to the GT equals the mean absolute deviation of the return.
5. Variant D: every head reaches W1 ≈ 0.
6. Variants S, G, T: the order of MSE, QR, C51 and preconditioned C51 in mean error follows the tabular results of
   Rowland et al. and Kastner et al.

## 7. Plan

1. Write all code from scratch in a new, small package: the environment, the exact GT solver, the heads and the
   W1/W2 code. Do not import or adapt `src/pdc_initial/` or its tests; the old tests are not maintained.
2. Unit tests: W1 and W2 against closed forms (two point masses: |a − b|; two Gaussians: W2² = Δmean² + Δsd²);
   W1 against `scipy.stats.wasserstein_distance`; GT solver against Monte Carlo.
3. Tabular stage, all variants, all heads. Then the network stage.
4. Optional control version: two paths with the same mean, one through the coin and one safe, and a greedy agent.
5. Use the same W1/W2 code for the Atari diagnostic.

**Cost.** Minutes of CPU per configuration. Run as CPU jobs on Babel (`preempt_cpu_qos`), not on the laptop.

**Open settings** (defaults above): N, c, R, γ, slip probability, noise sizes, the number of updates.
