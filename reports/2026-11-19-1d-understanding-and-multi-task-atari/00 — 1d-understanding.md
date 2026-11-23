# Do Critic Heads Learn the Return Distributions They Are Meant to Learn? An Exact Study on a One-Dimensional Chain

*Study 2, Phase 1. Seven critic designs, five reward regimes, exact ground truth; a tabular and a small neural stage;
and a preliminary study of distribution-driven exploration.*

## Abstract

Distributional critics are judged in large benchmarks almost only by the score of the agent that uses them, because
the true distribution of returns is unknown there. We instead study the critics on a small chain task whose return
distribution can be computed exactly, state by state, and measure how far each learned head lies from it in
Wasserstein distance. We compare squared-error regression, HL-Gauss classification, C51, preconditioned C51, quantile
regression (QR) and two pseudo-distributional critics (PDC), whose level heads are defined to learn "k random
rewards followed by the mean value".

Categorical heads (C51 and its preconditioned variant) and QR heads with a nearly pure quantile loss learn the
return distribution closely. Mean-type heads cannot: squared error collapses the distribution to a point, and
HL-Gauss, trained on one-step targets, retains only the randomness of the next reward. QR with the Huber threshold
κ = 1, the setting used in the companion Atari study, has a large and exactly measurable bias: its fixed point lies
0.23 to 0.80 from the truth, and κ, not the number of quantiles, controls it. PDC levels learn precisely what they
are defined to learn. Their distance to the full return follows the predicted ladder, and their remaining error is
optimisation noise, not a defect of the target. Exact fixed-point analysis attributes every head's error to its
representation, its fixed point or its optimisation noise. We also show that a 100-rollout estimate of the return
distribution is as noisy as the better learned heads, which limits what rollout diagnostics in Atari can resolve.

A preliminary study of an "explorer" that ranks actions by the upper half of a PDC level found that learned levels
carry spread the exact distribution lacks, and that this spurious spread, not the true spread, explains most of the
explorer's few successes. That study was paused before its mechanisms were tested.

## 1. Introduction

A distributional critic predicts the whole distribution of the return, not only its mean. Several designs exist, and
they differ in what they can represent and in what their targets ask them to learn. In Atari, which motivates this
work, one cannot check whether a critic learned the right distribution: the true return distribution of a state is
unknown and can only be estimated by expensive, noisy rollouts. Differences in score then stand in for differences in
what was learned.

This report takes the opposite approach. It uses a task so small that the return distribution of every state can be
computed exactly, so every learned head can be compared with the truth itself. The task is built so that the
location of randomness is known: a single coin flip at a fixed point of a chain, optionally with random transitions or
reward noise added. This makes it possible to ask precise questions: does a head capture randomness that lies several
steps ahead? Does a pseudo-distributional level capture exactly the randomness within its horizon and nothing beyond?

The pseudo-distributional critic is the design of most interest. A PDC keeps an ordinary base head that estimates the
mean value and adds level heads. Level k is defined by a recursion: level 1 is the distribution of one reward
followed by the base value, and level k is one reward followed by level k−1 at the next state. If this works as
intended, level k describes "k random rewards, then the mean", so the levels move from the mean towards the full
return distribution as k grows. Whether learned levels actually behave this way, and with what error, had not been
measured.

The report addresses two questions.

- **A. Accuracy.** State by state, does each critic head learn the return distribution it is meant to learn, and if
  not, why not?
- **B. Exploration (preliminary; paused).** Can PDC levels guide exploration? A proposed "explorer" scores candidate
  actions by the upper half of a level's distribution instead of its mean.

## 2. Background

### 2.1 Measuring distance between distributions

We compare a learned distribution with the true one by the Wasserstein distances W1 and W2. W1 is the area between
the two cumulative distribution functions; equivalently, the average distance mass must move to turn one distribution
into the other. W2 is the root-mean-square difference between the two quantile functions. Both are in the units of
the return, and both are at least the difference of the means, |Δmean| ≤ W1 ≤ W2. When a head predicts a single number
v, its W1 to the true distribution is the mean absolute deviation of the return around v. W2 is infinite for
heavy-tailed rewards with infinite variance, so for those we report W1 only.

### 2.2 The critic heads

All heads here learn by temporal-difference updates from **one-step targets**: a reward plus the discounted
prediction at the next state. This matters, because a head can only reproduce randomness that its target carries.

- **Squared error (MSE)** learns a single number, the mean. Its distribution is a point mass.
- **HL-Gauss** (Farebrother et al. 2024) learns probabilities on fixed bins. Its target is the scalar one-step target, smoothed into a Gaussian
  of 0.75 bin width. Because that target already averages the next state's value, HL-Gauss can capture the spread of
  the next reward but not randomness further ahead.
- **C51** (Bellemare et al. 2017) learns probabilities on fixed atoms. Its target is the next state's whole predicted distribution, shifted by
  the reward, scaled by the discount and projected back onto the atoms. It can, in principle, represent the full
  return distribution up to the atom spacing.
- **Preconditioned C51** has the same target and the same fixed point as C51, but reshapes its gradient so that it
  acts on cumulative rather than individual probabilities (Kastner et al. 2025).
- **Quantile regression (QR)** (Dabney et al. 2018) learns 200 quantile values with the quantile Huber loss. Below a threshold κ the loss
  is quadratic; above it, linear. A pure quantile loss is the limit κ → 0. With κ = 1 and errors smaller than 1, the
  loss is mostly quadratic, and its minimiser moves from the quantile towards the expectile.
- **PDC** combines a base head with eight or four levels. We test two combinations: an HL-Gauss base with C51 levels,
  and an MSE base with QR levels.

All categorical heads use 101 atoms or bins; QR uses 200 quantiles.

## 3. The chain task

The task is a line of 20 states with one action, "move right". Leaving the last state ends the episode, and the
discount is 0.9. All rewards are zero except on the move from state 10 to state 11, where a fair coin pays +1 or −1.
From a state s ≤ 10 the coin is therefore the (11 − s)-th reward, and the return is ±0.9^(10 − s). The true value is
zero everywhere; the true distribution has two points, and its spread shrinks geometrically with distance from the
coin (Figure 1). Five variants change where randomness enters:

| variant | randomness | regime |
|---|---|---|
| D | none (no coin) | deterministic |
| C | the coin | randomness at a known distance |
| S | the coin, and each move fails with probability 0.25 | random transitions |
| G | the coin, and Gaussian noise (sd 0.5) on every reward | reward noise |
| T | the coin, and heavy-tailed t₂ noise (scale 0.5) on every reward | heavy-tailed noise |

![Figure 1. The chain task. Top: the twenty states; the coin is paid on the move from state 10 to 11. Bottom: at each state, the W1 distance between the true return and a point mass at its mean. This is the smallest error any head that predicts only the mean can reach, and the reference for the ladders of §5.3.](figures-00/fig00_chain.svg)

The ground truth is computed from the distributional Bellman equation on a grid of spacing 0.001, which adds at most
0.005 to any W1. It was checked against one million Monte Carlo episodes per state: every state passed in every
variant, with a largest discrepancy of 0.003 (0.007 in T, where both distributions were clipped to [−10, 10] because
t₂ returns have infinite variance).

This construction makes clear predictions. A PDC level k should be exact at states within k steps of the coin and a
point mass at the mean farther away, where its W1 to the full return is 0.9^(10 − s). In a heat map of W1 over states
and levels, this produces a diagonal edge, and the distance should fall as k grows. Mean-type heads should be right
about the mean but wrong about the shape, MSE by exactly the mean absolute deviation. Appendix A lists the predictions
registered before the runs and their outcomes.

## 4. Methods

Each of nine learners was trained on every variant: MSE, HL-Gauss, C51, preconditioned C51, QR, and the two PDC
designs with four and with eight levels. A further control trained QR and the MSE + QR PDC with κ = 0.01 alongside the
standard κ = 1.

**Two stages.** In the tabular stage, each state's prediction is a separate table entry updated by plain stochastic
gradient descent; this isolates what the targets and losses do, without any generalisation between states. In the
neural stage, a small network (two hidden layers of 64 units with LayerNorm, trained with Adam) represents all states,
on variant C.

**Training and selection.** Tabular learners ran for 200,000 updates, extended once to 400,000 when their error was
still falling by more than 5 % at the end; a pilot at 20,000–40,000 updates had shown that learners were far from
converged. For each learner, eight log-spaced step sizes were tried on three selection seeds, and the step size with
the lowest W1 was chosen. Results are reported on ten different seeds. This separation keeps the reported numbers free
of selection optimism.

**Measurements.** For every state and head we computed W1 and W2 to the true return distribution and, for PDC levels,
also to their own level-k target. We report state means over the 20 states, averaged over ten seeds, unless a
per-state reading is needed.

**Fixed-point decomposition.** To explain errors rather than only measure them, we computed for each tabular learner
the exact fixed point of its expected update: the table at which the update, averaged over transitions and reward
noise, is zero at every state. Every learner's error then splits into three parts. The *representation error* is the
distance from the truth to the best distribution the head can express. The *fixed-point error* is the distance from
the truth to the fixed point: the error that remains even with an exact expected update. The *optimisation error* is
the distance from the learned table to its fixed point: the noise of stochastic updates at a finite step size, plus
any drift of a run that has not converged. Because W1 is a metric, the total error lies between the difference and the
sum of the last two.

**Rollout check.** Finally, we measured how accurately an empirical distribution of K Monte Carlo rollouts estimates
the true distribution, for K = 25, 100 and 400. This is the estimation error that a rollout-based diagnostic in Atari
carries.

## 5. Results

### 5.1 Which heads learn the return distribution

Table 1 gives each base head's error at the end of training. Three patterns stand out.

**Table 1.** Base heads: mean error | W1 to the true distribution (state means, ten seeds).

| variant | MSE | HL-Gauss | C51 | preconditioned C51 | QR, κ = 1 | QR, κ = 0.01 |
|---|---|---|---|---|---|---|
| D | 0.000 \| 0.000 | 0.000 \| 0.016 | 0.000 \| 0.000 | 0.000 \| 0.000 | 0.000 \| 0.000 | 0.000 \| 0.000 |
| C | 0.006 \| 0.343 | 0.006 \| 0.297 | 0.024 \| 0.039 | 0.057 \| 0.070 | 0.144 \| 0.247 | 0.004 \| 0.019 |
| S | 0.005 \| 0.293 | 0.005 \| 0.254 | 0.016 \| 0.025 | 0.039 \| 0.045 | 0.051 \| 0.223 | 0.003 \| 0.018 |
| G | 0.015 \| 0.884 | 0.024 \| 0.451 | 0.036 \| 0.062 | 0.044 \| 0.065 | 0.158 \| 0.461 | 0.029 \| 0.038 |
| T | 0.041 \| 1.897 | 0.044 \| 1.058 | 0.078 \| 0.259 | 0.075 \| 0.223 | 0.359 \| 0.753 | 0.088 \| 0.302 |

First, **the categorical heads and QR at κ = 0.01 learn the distribution closely**, with W1 of 0.02 to 0.07 in the
variants without heavy tails. Second, **mean-type heads are right about the mean but cannot represent the
distribution.** MSE's W1 equals the mean absolute deviation of the return at every state, to within 0.0015. This
follows almost by definition once the mean is right, so it confirms the mean rather than adding a separate result.
HL-Gauss is also accurate in the mean (errors 0.005 to 0.044), but its W1 is large: 0.25 to 1.06 outside the
deterministic variant. With one-step targets it learns only the spread of the next reward, so it misses randomness
that lies several steps ahead. Its W1 is therefore close to MSE's (0.86–0.87 times) where only the coin is random, and
about half of MSE's (0.51–0.56 times) where every reward carries noise that it can partly represent. Third, **QR at
κ = 1 is far from the truth** in every random variant (W1 0.22 to 0.75), and lowering κ to 0.01 removes most of that
error.

The deterministic variant is a weak test. Every return in it is zero, which is itself an atom of every categorical
support, so the categorical heads are exactly right; only HL-Gauss keeps a small error (0.016), because its Gaussian
smoothing cannot form a point mass.

### 5.2 Why each head errs

The fixed-point decomposition explains the patterns of Table 1. Table 2 shows it for the base heads.

**Table 2.** Fixed-point error / optimisation error / total error (W1, state means). The last row gives the
representation floor of C51's atoms, HL-Gauss's bins and 200 quantiles.

| learner | C | S | G | T |
|---|---|---|---|---|
| MSE | 0.343 / 0.006 / 0.343 | 0.293 / 0.005 / 0.293 | 0.884 / 0.015 / 0.884 | 1.897 / 0.041 / 1.897 |
| HL-Gauss | 0.293 / 0.014 / 0.297 | 0.255 / 0.009 / 0.254 | 0.456 / 0.050 / 0.451 | 1.139 / 0.169 / 1.058 |
| C51 | 0.010 / 0.030 / 0.039 | 0.008 / 0.020 / 0.025 | 0.030 / 0.053 / 0.062 | 0.165 / 0.182 / 0.259 |
| preconditioned C51 | 0.010 / 0.062 / 0.070 | 0.008 / 0.041 / 0.045 | 0.030 / 0.057 / 0.065 | 0.165 / 0.120 / 0.223 |
| QR, κ = 1 | 0.271 / 0.182 / 0.247 | 0.234 / 0.055 / 0.223 | 0.459 / 0.177 / 0.461 | 0.798 / 0.521 / 0.753 |
| QR, κ = 0.01 | 0.008 / 0.011 / 0.019 | 0.008 / 0.011 / 0.018 | 0.015 / 0.032 / 0.038 | 0.179 / 0.142 / 0.302 |
| representation floor (atoms / bins / quantiles) | 0.003 / 0.004 / 0.000 | 0.004 / 0.004 / 0.001 | 0.030 / 0.030 / 0.009 | 0.145 / 0.145 / 0.101 |

Each head errs for a different reason.

- **MSE** errs only through its representation: a point mass at the mean is the best a single number can do, and its
  optimisation noise barely matters.
- **HL-Gauss** errs at its fixed point. Neither its bins nor its smoothing width is responsible: in variant C its
  fixed-point error is 0.2934, 0.2933 and 0.2932 at smoothing widths of 0.5, 0.75 and 1.0 bins. Its target uses the
  next state's mean value, so its fixed point holds one step of randomness and no more.
- **C51** has a fixed point close to the truth (0.010 in C, which halves each time the number of atoms doubles), and
  most of its remaining error is optimisation noise at the chosen step size. With a step size four times smaller and
  four times as many updates, its error in C falls from 0.039 to 0.026. In the noisy variants its fixed-point error
  reaches the representation floor.
- **Preconditioned C51** has exactly C51's fixed point. Its extra error in C and S is optimisation noise, about twice
  C51's; in T it is less noisy than C51. Whether preconditioning generally adds noise therefore remains undecided.
- **QR at κ = 1** errs at its fixed point, which lies 0.23 (S) to 0.80 (T) from the truth. κ controls this bias: in
  variant C the fixed-point error is 0.271, 0.084 and 0.0084 at κ = 1, 0.1 and 0.01, while changing the number of
  quantiles from 32 to 200 changes it by only 0.001. The mechanism is the one anticipated from the loss: with errors of
  about ±1, the κ = 1 loss is mostly quadratic, so its minimiser lies between quantile and expectile, and the heads
  place their values between the possible returns rather than at them. One further effect is visible: the selection
  rule picks very large step sizes for this head, at which the learned error can fall slightly below the fixed point's.
  The reported κ = 1 errors therefore differ from the fixed-point error by −0.045 to +0.002.
- **QR at κ = 0.01** has a small fixed-point error (0.008 to 0.015) except under heavy-tailed noise, where 200
  quantiles alone leave a representation error of 0.10.

Figure 2 shows the same decomposition state by state in variant C. For MSE the learned error, the fixed point and the
representation floor coincide with the curve of Figure 1. HL-Gauss follows that curve up to the coin and keeps a small
error after it, the floor of its Gaussian smoothing. C51's fixed point stays within 0.023 of the truth at every
state. Its learned error is about 2.5 times its fixed point's far from the coin (about 0.05) and grows near the coin,
to 0.165 at the coin state itself (12 times its fixed point's), where the ±1 target makes the stochastic updates
noisiest. QR at κ = 1 tracks its biased fixed point, with the learned error slightly
below it at most states because of the very large step size. At κ = 0.01 the fixed point falls towards zero near the
coin, and the remaining error is optimisation noise of nearly constant size across states.

![Figure 2. Per-state W1 of each base head in variant C. Blue: the learned head (mean of ten seeds, with a 95 % band). Dashed: the exact fixed point of its expected update. Dotted: the best distribution the head can represent (for MSE it coincides with the other two lines). Logarithmic vertical axis; values below 0.001 are drawn at 0.001.](figures-00/fig00_perstate_C.svg)

The decomposition also corrects a natural but wrong reading. Several runs were still slowly improving at the end of
training, and it is tempting to read their errors as upper bounds on the fixed point's. They are not: in five of the
fourteen runs still drifting, the learned error lies wholly below the fixed point's, because a constant step size
spreads the table around its fixed point or because the run has not converged.

### 5.3 PDC levels learn exactly what they are defined to learn

Figure 3 shows the ladder of the HL-Gauss + C51 PDC with eight levels on variant C. The left panel gives each level's
W1 to the full return at every state; the middle and right panels give its W1 to its own level-k target.

![Figure 3. PDC HL-Gauss base with eight C51 levels, variant C, tabular stage.](figures-00/partA_tab_k1_ladder_tabular_C_pdc_hlc51_L8.png)

The predicted diagonal edge is clearly visible. Each C51 level is exact at states within k steps of the coin and a
point mass at the mean farther away. At state 0, where the prediction is 0.9¹⁰ = 0.3487, the learned levels give
0.345 to 0.346. The full-return distance falls with k, from 0.293 at level 1 to 0.180 at level 4 and 0.078 at level 8
(state means). Against their own targets, the C51 levels are accurate: state-mean W1 of 0.011 to 0.03 in C and S,
0.02 to 0.09 in G and 0.19 to 0.29 in T, which is 0.2 to 1.0 atom spacings in every variant, since the atom spacing
widens with the noise. QR levels at κ = 0.01 behave the same way.

The one place where the levels deviate is the coin state itself, where the target is ±1 with equal probability. There
the learned levels are about 0.1 from their target, about three atom spacings. The fixed-point analysis shows this is
optimisation noise: at the coin state the fixed point is only 0.013 from the target, and a four-times smaller step size
with four times the updates lowers the learned error by a factor of 1.7, close to the factor of 2 expected for pure
noise. An independent simulation of the learning dynamics gave the same noise level (0.108).

QR levels at κ = 1 are the exception (Figures 4 and 5). Their error against their own targets grows with k: in C from
0.037 at level 1 to 0.126 at level 4, and the fixed points show the same order in every variant (C: 0.019, 0.109,
0.214 at levels 1, 4, 8). Each level inherits and adds to the κ = 1 bias of the level below, so the bias compounds up
the ladder. Their full-return distance falls only slightly with k in C and S, though by 21–33 % in G and T.

![Figure 4. PDC MSE base with eight QR levels, κ = 1, variant C.](figures-00/partA_tab_k1_ladder_tabular_C_pdc_mseqr_L8.png)

![Figure 5. The same with κ = 0.01.](figures-00/partA_tab_k001_ladder_tabular_C_pdc_mseqr_L8.png)

### 5.4 Inside the PDC critics: base heads, level-by-level errors and the number of levels

**Do the levels change the base head?** In the tabular stage they cannot. Every head is its own table, so the base
head of a PDC has exactly the fixed point of the corresponding stand-alone head: 0.293 for an HL-Gauss base and 0.343
for an MSE base in variant C. Its learned error differs from the stand-alone head's only because the step size was
selected for the PDC as a whole (variant C: 0.295 against 0.297 for HL-Gauss; 0.343 for MSE in both cases).

The neural stage is the only place in this study where levels can shape the base, because there all heads share one
network. There the HL-Gauss base inside a PDC reaches a W1 of 0.293 to 0.294, which is the fixed point its one-step
target allows, while a stand-alone HL-Gauss network stays at 0.358. Both are equally accurate in the mean (errors of
0.006). Sharing the network with C51 levels therefore brought the HL-Gauss base to the best distribution its target
permits, which the stand-alone network did not reach. This is the one-dimensional counterpart of the Atari finding
that C51 levels improve an HL-Gauss base. It is not a controlled comparison: the selected step sizes differ (0.03 for
the stand-alone network, trained for 400,000 updates; 0.004 and 0.00003 for the two PDC networks, trained for
200,000). The MSE base is unchanged by its QR levels (0.345 in both), as expected, because a point mass at the mean is
already the best it can represent.

**Where each level's error comes from.** The fixed-point decomposition of §5.2 applies level by level, with each level
compared with its own k-step target. Table 3 shows it for the three kinds of level.

**Table 3.** Level heads against their own k-step targets: fixed-point error / learned error (W1, state means, eight-level
learners). The representation floor is below 0.003 in variant C; in variant G it is 0.030 for C51 levels and 0.004 to
0.009 for QR levels.

| level type | variant | level 1 | level 2 | level 4 | level 8 |
|---|---|---|---|---|---|
| C51 levels (HL-Gauss base) | C | 0.001 / 0.013 | 0.001 / 0.016 | 0.003 / 0.021 | 0.006 / 0.028 |
| | G | 0.030 / 0.094 | 0.030 / 0.070 | 0.030 / 0.064 | 0.030 / 0.063 |
| QR levels, κ = 1 (MSE base) | C | 0.019 / 0.043 | 0.048 / 0.066 | 0.110 / 0.122 | 0.214 / 0.220 |
| | G | 0.129 / 0.134 | 0.209 / 0.210 | 0.318 / 0.319 | 0.420 / 0.422 |
| QR levels, κ = 0.01 (MSE base) | C | 0.000 / 0.017 | 0.001 / 0.017 | 0.002 / 0.016 | 0.005 / 0.017 |
| | G | 0.005 / 0.040 | 0.007 / 0.032 | 0.010 / 0.028 | 0.013 / 0.030 |

The table separates two kinds of level. For **C51 levels and κ = 0.01 QR levels**, the fixed point is almost exactly
the intended target at every level (within 0.006 in variant C; at or close to the representation floor in G). Their remaining
error, 0.013 to 0.094, is optimisation noise. It does not compound: it grows only slowly with k for C51 levels in C and
is flat for κ = 0.01 QR levels. For **κ = 1 QR levels**, the fixed point itself drifts from the target, by about 0.028 per
level in variant C (0.019 at level 1 to 0.214 at level 8) and from 0.13 to 0.42 in G. Their learned error is mostly
this bias: in C the fixed point accounts for 73 % of it at level 2, 90 % at level 4 and 97 % at level 8; in G, 96 % or
more at every level. Each level bootstraps from the biased level below and adds its own
bias, which is why the error accumulates up the ladder. The same pattern holds in variants S and T.

The full-return view confirms this. C51 levels and κ = 0.01 QR levels follow the predicted ladder down towards the full
return (variant C: 0.293, 0.180 and 0.078 at levels 1, 4 and 8, against fixed points of 0.294, 0.174 and 0.065). κ = 1
QR levels barely move (0.302, 0.279, 0.274), because the accumulating bias cancels most of what the extra horizon adds.

**Four or eight levels?** Levels 1 to 4 of a four-level and an eight-level PDC are the same heads with the same targets.
The extra levels 5 to 8 add heads that reach farther towards the full return, but they do not feed back into the lower
levels. Differences between the two learners in levels 1 to 4 therefore come only from the step sizes selected for
each. Where those step sizes coincide (the HL-Gauss + C51 PDC in variants C and T), the two learners produce identical
numbers and are not independent replications. Elsewhere their level 1 to 4 errors differ by up to 0.025 in C, S and G,
with no consistent direction. Under heavy-tailed noise, the eight-level MSE + QR learner's step size is five times
larger, and its level 1 error rises from 0.23 to 0.32. The number of levels thus changes how far the ladder reaches, not
what the lower levels learn.

### 5.5 Accuracy of the mean, and the distributional literature

A distributional head may also estimate the mean better than plain regression, which is one argument for using it. The
tabular literature reports that QR beats temporal-difference regression whenever targets are noisy, that C51 helps
under reward noise, and that all methods lose to regression when nothing is random. To compare like with like, we
re-selected each base head's step size for the accuracy of its mean rather than its distribution and compared it with
MSE.

The results agree with the literature for QR and only partly for C51. QR, at either κ, has a clearly lower mean error
than MSE under random transitions (0.54 to 0.60 times MSE's), Gaussian reward noise (0.42 to 0.47 times) and
heavy-tailed noise (0.18 to 0.19 times). C51 beats MSE under heavy-tailed noise (0.64 times), is lower but within noise
under Gaussian noise, and is worse under random transitions (1.81 times), where the literature reports rough equality.
Preconditioned C51 is worse than MSE under random transitions and within noise elsewhere. Three differences from the
original studies could explain the mismatches: different discounts and chains, a much wider atom range in the
preconditioning study, and a cell read from a small plot. These comparisons hold at a fixed budget of 200,000 updates,
at which MSE and C51 were still improving slightly, so the cells marked "within noise" could move with longer
training.

A notable side result is that **the best step size for the mean is not the best step size for the distribution.** For
C51 the mean-optimal step size is about four times smaller; for preconditioned C51, 13 to 70 times; for QR at κ = 1,
370 to 1,900 times. At its mean-optimal step size, preconditioned C51 even has a larger W1 than a point mass at the
mean in two variants.

### 5.6 The neural stage

The small neural network reproduces the tabular findings on variant C. MSE's W1 again equals the mean absolute
deviation; HL-Gauss is right in the mean but has a W1 of 0.358; C51 reaches 0.015, better than in the tabular stage,
preconditioned C51 0.104 and QR at κ = 1 0.289. The C51 levels of the PDC are close to their own targets (0.007 to 0.018
from level 1 to level 8), and their full-return distance falls with k (0.293, 0.178, 0.073 at levels 1, 4, 8). The QR
levels at κ = 1 again move further from their own targets as k grows (0.026 to 0.217).

![Figure 6. PDC HL-Gauss base with eight C51 levels, variant C, neural stage.](figures-00/partA_mlpC200k_ladder_mlp_C_pdc_hlc51_L8.png)

Two cautions arise from this stage. First, rankings between learners are fragile with respect to the step size: moving
to a neighbouring step size changes a learner's error by −26 % to +53 %, which reverses the order of several pairs of
learners (for example MSE and HL-Gauss). Second, one configuration is bimodal. The MSE + QR PDC with four levels at κ =
0.01 succeeds on some seeds and fails on others at its selected step size, which lies next to an unstable one. A
dedicated check confirmed that this is a step-size effect: 15 of 40 seeds fail at the selected step size and none of 40
at the next smaller one. In the failing seeds, level 4 ends far from its target.

### 5.7 How much a rollout estimate can resolve

A diagnostic that compares a learned head with an empirical distribution of rollouts inherits the rollouts' own
estimation error. With 100 rollouts per state, that error is 0.027 in variant C, 0.024 in S, 0.14 in G and 0.50 in T
(W1, state means). It falls as 1/√K, as expected, except under heavy tails, where it falls more slowly. These errors
are about the size of the better learned heads' errors in C and S (C51: 0.039 and 0.025) and larger than C51's error
in G and T. A 100-rollout diagnostic can therefore distinguish a collapsed head (MSE, HL-Gauss, QR at κ = 1, with W1
of 0.22 to 1.9) from a distributional one, but it cannot rank good distributional heads against each other. This bounds
what the Atari diagnostic, which uses the same number of rollouts, can show. Figure 7 makes the comparison direct: in
variants C and S the learned C51 error is as large as or larger than the error of 100 rollouts, while in G and T it is
smaller, so there the rollouts are the noisier measurement.

![Figure 7. Error of a K-rollout estimate of the return distribution (W1 to the exact law, state mean, ten seeds) for K = 25, 100 and 400, by variant. Diamonds beside K = 100: the error of the learned C51 head in the same variant.](figures-00/fig00_rollout.svg)

## 6. Distribution-guided exploration (preliminary; paused)

*This part of the study was paused before its mechanisms could be tested. Its measurements were completed as
planned; the explanations offered below are supported by the data but not confirmed by targeted experiments.*

### 6.1 Idea and design

A distributional critic could guide exploration as well as evaluation: an action whose return distribution has an
attractive upper tail may be worth trying even if its mean is lower. We tested one reading of this idea. The critic is
unchanged: a mean critic Q⁰ that drives a softmax policy, plus categorical PDC levels. The "explorer" draws four
candidate actions from the policy and picks the one whose level-k distribution has the highest upper-half mean. It was
compared with an "exploiter" that picks the candidate with the highest Q⁰, with ε-greedy exploration and with a count
bonus. We also ran an oracle explorer that uses exact, data-consistent level distributions instead of learned ones.

Two tasks were used. In the **deceptive line**, the agent starts near one end of a line of N = 10, 20 or 40 states.
The near end pays 0.1 and the far end 1, so a random walk usually finds the poorer reward first. In the **fork**, two
forced three-step paths lead to a safe reward of 1 or to a coin that pays either 2 or 0 (equal mean) or 1.8 or 0 (lower
mean). The fork asks whether the explorer is drawn to risk for its own sake.

A calculation before the runs showed an inherent limit. In the exact distributions, the gap between a level's
upper-half mean and its mean is large only while the policy is still undecided. For example, on a line of 10 states the
gap at level 1 is 0.089 when the policy moves right with probability 0.5, but only 0.018 at 0.7 and 0.002 at 0.9,
below one atom spacing (0.01). The explorer can therefore differ from the exploiter only early in learning or at high
softmax temperature.

### 6.2 Findings

**Learned levels carry spurious spread.** Where the exact gap is large (a policy undecided at 0.5), the learned gap
follows it closely. Where the exact gap is moderate (0.7), the learned levels overshoot it by 18 % to 86 %, more at
deeper levels. And where the exact gap falls below one atom spacing (0.99), the learned gap does not collapse: it stays
at 0.6 to 4.6 atom spacings and grows with k. The learned levels' error is 2.4 to 30 times the error that the atom
projection alone would cause. A plausible source is learning noise, for example from the moving mean critic that the
levels bootstrap from; this was not tested.

![Figure 8. Learned against exact upper-half gap on a line of 10 states, by policy decisiveness p and level k.](figures-00/partB_m1_gap_N10.png)

**Discovery and commitment.** Finding the far reward becomes sharply harder as the line grows, for every method:
nearly every exploiter seed finds it on a line of 10 states, about a third on 20, and almost none on 40. Contrary to
the prediction that no explorer would beat the exploiter, the learned explorer at level 2 and high temperature found
the far end in 30 of 30 seeds on a line of 20 states, against 13 of 30 for the exploiter (Fisher p = 6 × 10⁻⁷). The
count bonus, expected to be best, was fastest on the short line but also failed on the longest. Commitment to the far
reward was rare: it occurred only on the shortest line, for the oracle explorer at level 8 (final success 0.20 to 0.40)
and for the learned explorer at level 2 and high temperature (0.23), where the oracle at the same level never
committed. The likely reason for the rarity is that the mean critic locks in to the first reward it finds. The
exploiter's episodes average only about two steps, so after an early, lucky discovery the far end is never revisited.

**Choice or luck.** In the fork, every rule except some explorers quickly settled on the safe path, even when the coin
path had the same mean: after a warm-up phase with random choices, the exploiter's share of coin-path episodes fell from
0.5 to almost zero within about 800 episodes. The learned explorer at level 1 kept choosing the coin path in 39 % of
episodes with equal means, while the oracle at level 1 almost never did (3 %). The oracle at level 4 chose the coin path
in 37 % of episodes, but never in the majority, and paid a small cost in return when the coin path was worse. The
learned explorer's preference for the coin path fell with k, while the oracle's rose.

### 6.3 Interpretation

Three mechanisms account for most of these outcomes. First, **the mean critic locks in**: under a near-greedy policy it
settles on the first good option it finds, the near reward or the safe path, which prevents an even split in the fork
and leaves most commitment times beyond the 2,000-episode budget. Second, **the explorer re-ranks but cannot add
options**: it chooses among four candidates proposed by the policy, so once the policy rarely proposes the other
action, no score can select it; this matches the exact spread calculation. Third, **spurious spread acts like an
exploration bonus**: the learned explorer's few successes, in the fork at level 1 and on the line at level 2, occur
where the exact levels show no such spread. The oracle's genuine advantage is narrow, appearing at one depth on one
line length. The distribution-guided explorer as tested is therefore not a reliable exploration method; its successes
come mostly from estimation error, not from the true return distribution.

## 7. Implications for the Atari study

Three results carry over to the companion multi-task Atari study as hypotheses and measurement constraints. First,
quantile Huber κ = 1, the Atari setting, biases QR heads strongly whenever errors are of order κ. Whether the Atari QR
heads carry the same bias depends on the size of their errors relative to κ, which this study does not measure.
Second, learned PDC levels can show spread where the true distribution has none, so spread in a learned level is not
by itself evidence of real randomness. Third, a 100-rollout estimate can only separate collapsed heads from
distributional ones, not rank distributional heads. The Atari study's diagnostics were designed and read with these
limits in mind, and it found C51 levels erring mainly by excess spread, as here.

## 8. Limitations

The chain is a single, hand-made task with one action, so Part A tests policy evaluation, not control. Each variant
uses a single noise size and slip probability; other values could change the results. The neural stage covers only
variant C, so generalisation between states is tested only where randomness comes from the delayed coin. The
deterministic variant has zero returns everywhere, which happen to be an atom of every support, so it cannot reveal the
categorical heads' representation floor. Step sizes were selected on three seeds by a single criterion (W1), and
rankings between learners depend noticeably on that choice. Several runs were still improving slightly at the end of
their budget. The ground-truth grid adds at most 0.005 to W1, and for heavy-tailed noise the finite supports cut a
small mass from the tails (at most 0.0034). The step from these results to Atari is an argument, not a measurement.
The exploration study is tabular, with two actions and almost deterministic transitions; it tests only one reading of
the explorer idea and used a fixed budget of 2,000 episodes, so "no commitment" means none within that budget.

## 9. Conclusions

On a task with exact ground truth, distributional critics learn what their targets define, and the reasons they fall
short can be measured exactly. Categorical heads and near-pure quantile heads learn the return distribution closely;
their remaining error is mostly optimisation noise. Mean-type heads cannot represent the distribution, and HL-Gauss with
one-step targets retains only the next reward's randomness, however accurate its mean. QR with κ = 1 has a substantial
bias set by κ, not by the number of quantiles. Pseudo-distributional levels follow their intended ladder precisely:
each captures the randomness within its horizon and nothing beyond, except that QR levels at κ = 1 compound their bias
from level to level. In a shared neural network, C51 levels also brought the HL-Gauss base to the best
distribution its target allows, which a stand-alone HL-Gauss network did not reach; different selected step sizes keep
this from being a controlled result.

The exploration study points in a cautionary direction. Learned levels carry spread that the true distribution lacks,
and this spurious spread, rather than genuine distributional information, explains most of what a distribution-guided
explorer achieved. Testing that explanation directly, for example by removing the learning noise in the levels, is the
natural next step if the exploration question is resumed.

## Appendix A. Registered predictions and outcomes

| prediction | outcome |
|---|---|
| A1. Each PDC level matches its own level-k target at every state. | Supported for C51 levels and κ = 0.01 QR levels, up to a noise floor of one to three atom spacings near the coin; not supported for κ = 1 QR levels, whose error grows with k. |
| A2. Against the full return, level k is exact within k steps of the coin and a point mass beyond; the distance falls with k. | Supported for C51 levels and κ = 0.01 QR levels; not for κ = 1 QR levels. |
| A3. HL-Gauss is right in the mean everywhere; its shape has a floor set by its smoothing. | Mean: supported. Shape: supported only in the deterministic variant; elsewhere its error comes from multi-step randomness it does not learn. |
| A4. MSE is right in the mean, and its W1 equals the mean absolute deviation of the return. | Supported in all five variants. |
| A5. In the deterministic variant, every head reaches its representation floor. | Supported, but in a weak test (all returns are an atom of the support). |
| A6. Against MSE in mean error, QR, C51 and preconditioned C51 match the tabular literature in each noise regime. | Supported for QR; not supported for C51 and preconditioned C51 under random transitions; undecided for both under Gaussian noise and for preconditioned C51 under heavy-tailed noise. |
| B1. The learned upper-half gap matches the exact gap above one atom spacing and collapses below it. | Not supported: it matches only for an undecided policy, overshoots at moderate decisiveness, and does not collapse. |
| B2. Discovery slows sharply with line length for all methods; no explorer beats the exploiter; the count bonus is fastest. | First part supported; second and third not supported. |
| B3. The oracle explorer commits faster than the exploiter at high temperature, increasingly with k; the learned explorer matches it only where the gap exceeds one atom spacing. | Not supported: commitment occurred only on the shortest line, for the oracle at level 8 and for the learned explorer at level 2. |
| B4. In the fork, shallow levels split evenly between equal-mean paths; deep levels prefer the coin path. | Not supported: shallow levels locked in to the safe path, and deep oracle levels chose the coin path often but not in the majority. |

A further set of predictions about the causes of each head's error, fixed before the fixed-point analysis, was
supported in eight of nine cases; the remaining one, whether preconditioning adds optimisation noise, is undecided.

## Appendix B. Verification

The ground truth was checked against Monte Carlo episodes as described in §3. Every stored W1 value (48,000 in all) was
recomputed by separate code with a largest difference of 3 × 10⁻⁷; the analysis was rerun from scratch with
bit-identical results; and the test suites (127 tests) passed. A check of eighteen per-state statements against the
exact tables found two that were off by more than their stated precision (a rounding slip and a value read from a
colour scale); both were corrected, and neither changed an outcome. Every fixed point satisfies its defining equation to
within 10⁻⁸ (10⁻⁶ where reward noise is integrated numerically). Two independent audits recomputed more than 300
reported numbers with their own code and checked every interpretation against its evidence. Their findings, including
five incorrect statements in an earlier version, were corrected and the corrections re-checked. Per-state arrays that
remain on the compute cluster were read from figures and state means rather than re-audited.

## References

Bellemare, Dabney and Munos (2017). A distributional perspective on reinforcement learning. ICML.
Dabney et al. (2018). Distributional reinforcement learning with quantile regression. AAAI.
Farebrother et al. (2024). Stop regressing: Training value functions via classification for scalable deep RL. ICML.
Kastner et al. (2025). Categorical distributional reinforcement learning with Kullback-Leibler divergence. PMLR 267.

*The full experiment record (run lists, intermediate analyses, audit trails and decision log) is kept separately in
`research-artifacts/00-experiment-record.md`.*
