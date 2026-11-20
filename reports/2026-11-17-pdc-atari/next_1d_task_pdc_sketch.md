# Next steps (sketch): PDC on a 1-D toy task with exact ground truth

Status: rough plan discussed with the owner on 2026-11-19. Not started; no code, no runs. §8 adds a second question: does the
"explorer" reading of the professor's note do anything? Companion to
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

## 8. Second question: does the "explorer" reading of the professor's note do anything?

Added 2026-11-19. Not started; no code, no runs. The background, both readings of the note, and the reasons for this
design are in [initial-pondering-on-exploration.md](initial-pondering-on-exploration.md) (cited below as "the
exploration note").

### 8.1 What is tested

Reading 1 of the note keeps the PDC critic unchanged and adds a second action rule. Both rules draw N candidate
actions from the policy π and take the best one. They differ only in the score:

| rule | score of a candidate a at state s | job |
|---|---|---|
| exploiter | the base critic's mean, Q⁰(s, a) | evaluated; what OGPO does now |
| explorer | the top-share mean of level k at (s, a): the mean of the best ½ of its probability mass | collects data |

Three questions, cheapest first:
1. Is the spread that the policy creates in a level large enough for a learned head to represent? Note 09 found it
   below a third of an atom spacing.
2. Does the explorer help? Two different benefits are separated: **discovery** (reaching a reward never seen
   before) and **commitment** (moving the evaluated policy onto a good option it already knows).
3. In a world with luck, does the explorer gamble, and does the "actions only" statistic prevent that?

### 8.2 Why the chain tasks of §2 cannot test it

In §2 the policy always moves right, so it makes no choices, and every level's spread is luck from the coin or the
noise. Reading 1 needs the opposite: fixed transitions, real choices, and a policy that is still undecided. The tasks
below supply that.

### 8.3 Tasks

**Task B, the deceptive line.**
- States 0, 1, …, N − 1 on a line, N ∈ {10, 20, 40}. Two actions: left and right. Each move is fixed: one state in the
  chosen direction.
- States 0 and N − 1 end the episode. Entering state 0 gives 0.1 (near, small). Entering state N − 1 gives 1 (far,
  large). All other rewards are 0. Start at state 2. γ = 0.99, so that the far end stays the better one on the
  longest line (worth 0.99^(N−4) ≥ 0.69, against 0.099 for the near end). Step limit 4N.
- A random walk from state 2 reaches the far end before the near end with probability 2 / (N − 1): 0.22, 0.11 and
  0.05 for the three lengths. Once the agent has learned the near reward, it also prefers to go left. So discovery
  gets harder quickly as N grows. This is the standard test of deep exploration.
- Transitions are fixed, so in this task every level's spread comes from the policy's choices. The explorer's
  optimism is therefore over choices only, as in the draft's world.

**Task B2, choice or luck.** A fork with two paths of m = 3 steps each. All moves are fixed.
- B2a: the safe path ends with reward 1; the coin path ends with 2 or 0, chance ½ each. Equal means.
- B2b: the same, but the coin path pays 1.8 or 0. Its mean, 0.9, is lower, so taking it loses return.
- After the fork every move is forced, so the only spread in the levels comes from the coin, which is luck. Level k
  at the fork sees the coin only if k ≥ m, because the coin reward is the m-th reward.

### 8.4 Agents

All agents are tabular. They share one critic, trained as in the draft:
- **Base Q⁰:** mean regression toward r + γ × (mean of the target Q⁰ over N = 4 next actions drawn from π).
- **Levels 1 … 8:** categorical heads with 101 atoms on the reachable return range ([0, 1] for task B, [0, 2] for
  B2), giving spacings of 0.01 and 0.02. Level k is fitted to r + γ × (samples of the target's level k − 1 at the
  N next actions), with a C51 projection.
- **Policy π:** softmax(Q⁰ / T). The temperature T sets how undecided the policy stays. It is the main dial for
  question 1.

**Rules that collect data** (every arm is evaluated with the exploiter, every 10 episodes, over 20 episodes):

| arm | data-collecting rule | why it is included |
|---|---|---|
| exploiter | best of 4 on Q⁰ | the baseline: reading 1 with no explorer |
| explorer, learned | best of 4 on the top-half mean of learned level k, k ∈ {1, 2, 4, 8} | reading 1 as it would be built |
| explorer, oracle | the same, but on the **exact** level-k law for the current π and the current Q⁰, computed by listing all 2ᵏ action paths | separates "the idea does not work" from "the heads cannot learn it" |
| explorer, actions only | best of 4 on U_k: a scalar chain with U₀ = Q⁰ and U_k fitted by mean regression to r + γ × (top-half mean of U_(k−1)(s′, ·) over π's actions) | the IQL-style statistic of the exploration note §4.4: upper statistic over actions, mean over the world |
| ε-greedy | the exploiter with ε = 0.1 | a common, undirected baseline |
| count bonus | best of 4 on Q⁰ + β / √n(s, a) | a true exploration bonus that shrinks with data; the reference for discovery |

In task B, which has no luck, the "actions only" explorer and the level explorer both express optimism over choices.
They are not identical for a share of ½: the top half of a k-step distribution is not the same as taking the top half
at each step. They coincide as the share goes to 0, where both become the best k-step path. In task B2 they differ
by design.

### 8.5 Measurements

1. **Spread check (task B, policy evaluation, no control).** Fix π to "right with probability p" at every state, with
   p ∈ {0.5, 0.7, 0.9, 0.99}. For every state, action and k ∈ {1, 2, 4, 8}:
   - compute the exact level-k law, and its gap = top-half mean − mean;
   - train the learned levels on this fixed π, and report their W1 to the exact law and their learned gap.
2. **Control (task B).** For each arm, line length and T, with 30 seeds:
   - **discovery time:** episodes until state N − 1 is first reached;
   - **commitment time:** episodes from discovery until the evaluated exploiter reaches state N − 1 in at least 90 %
     of evaluation episodes;
   - final return, and the explorer's gap at the visited states over training (this links measurement 2 to
     measurement 1).
3. **Choice or luck (task B2).** For the level explorer at k ∈ {1, 2, 4} (below and above m = 3), the actions-only
   explorer and the exploiter: the share of episodes that take the coin path, and the return lost in B2b.

### 8.6 The exact spread of task B (computed 2026-11-19; arithmetic, not a run)

N = 10, γ = 0.99, π = "right with probability p". The table gives the median gap over all (state, action) pairs.

| p | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|
| 0.5 | 0.089 | 0.089 | 0.132 | 0.181 |
| 0.7 | 0.018 | 0.033 | 0.038 | 0.051 |
| 0.9 | 0.002 | 0.005 | 0.009 | 0.009 |
| 0.99 | 0.000 | 0.000 | 0.001 | 0.001 |

The atom spacing is 0.01. So the gap is well above one spacing while the policy is undecided (p ≤ 0.7). It is at
the spacing at p = 0.9 and lost at p = 0.99. Deeper levels have larger gaps. N = 20 gives the same pattern. The
script is in the session scratchpad and will be rewritten in the package with the rest of the code.

The consequence for the design: the explorer can act differently from the exploiter only early in training, or
under a high temperature T. Measurement 2 therefore sweeps T ∈ {0.02, 0.05, 0.2} and records the gap over training.

### 8.7 Predictions (fixed before any run)

| measurement | prediction | reason |
|---|---|---|
| 1 | The learned gap matches the exact gap where the exact gap exceeds one atom spacing, and collapses below it. | §8.6 |
| 2, discovery | Discovery time grows sharply with N for the exploiter, ε-greedy and every explorer. No explorer is faster than the exploiter; it may be slower. The count bonus is the fastest and grows slowly with N. | Before discovery, the only good option the levels know is the near end, so the explorer is drawn toward it. The spread carries no information about states never visited. |
| 2, commitment | The oracle explorer commits faster than the exploiter at high T, with the advantage growing with k. The learned explorer matches the oracle only where the gap exceeds the atom spacing. At low T, no arm differs. | Commitment is where look-ahead over undecided choices helps; §8.6 bounds when the levels can represent it. |
| 3 | For k < 3, every rule splits about evenly in B2a and prefers the safe path in B2b. For k ≥ 3, the level explorer prefers the coin path in both, and so loses return in B2b. The actions-only explorer behaves like the exploiter. | The level's spread contains the coin only when k ≥ m; the actions-only statistic averages the coin away. |

### 8.8 How to read the outcomes

| outcome | meaning | next step |
|---|---|---|
| the oracle and learned explorers both commit faster | reading 1 works in its ideal setting | test in a deterministic continuous-control task with a stochastic actor (exploration note §9, step 2) |
| the oracle commits faster, the learned explorer does not | the idea works, but the heads cannot resolve the spread | finer atoms, deeper levels, or the actions-only statistic, which needs no atoms |
| the oracle explorer does not commit faster | reading 1 gives nothing, even in its ideal setting | take the result to the professor before building more |
| the level explorer prefers the coin path for k ≥ 3 | the level explorer gambles wherever there is luck | in a random world, use only the actions-only statistic |

### 8.9 Settings and cost

Defaults: N = 4 candidates; top share ½; T ∈ {0.02, 0.05, 0.2}; tabular step size 0.1; 2,000 episodes per run;
30 seeds; β ∈ {0.01, 0.1} for the count bonus; target tables updated every 100 steps. All are open settings.

Cost: about 6 arms × 4 depths × 3 lengths × 3 temperatures × 30 seeds, each a tabular run of seconds to minutes. Run
as CPU jobs on Babel (`preempt_cpu_qos`). Shared code with §7: the environment framework, the exact solver, the heads
and W1.

Not covered here: function approximation and continuous actions. Those are step 2 of the exploration note §9.
