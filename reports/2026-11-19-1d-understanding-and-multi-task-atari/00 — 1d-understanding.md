# What Do C51 and Pseudo-Distributional Critics Actually Learn? An Exact Study on a One-Dimensional Chain

*Study 2, Phase 1. A task with exact ground truth, used to understand how C51 and pseudo-distributional critics
learn return distributions, where their errors come from, and what their learned spread can and cannot be used for.*

## Abstract

C51 and pseudo-distributional critics (PDCs) both learn probability distributions over returns, but in large
benchmarks such as Atari one can only observe how well the resulting agent plays, never whether the critic learned
the right distribution. We study both designs on a small chain task in which the true return distribution of every
state can be computed exactly. This allows every learned prediction to be compared with the truth and every error to
be traced to its source.

C51 learns the full return distribution, including randomness that lies many steps ahead. Its remaining error comes
almost entirely from the noise of stochastic learning, not from its target or its representation. Critics that train
on a single scalar target cannot do this, even when they output a distribution: an HL-Gauss critic captures only the
randomness of the next reward, however its smoothing is set. This is the property that distinguished C51 in the
companion Atari study.

PDC level heads learn exactly what they are defined to learn. Level k captures the randomness within k steps and
nothing beyond, so the levels form a ladder from the mean towards the full distribution. With categorical (C51-type)
levels the ladder is exact in expectation, and its errors do not accumulate from level to level. With quantile levels
under the standard Huber setting, a bias accumulates up the ladder. When base and levels share a neural network, C51
levels bring an HL-Gauss base to the best distribution its target allows, although this comparison is not fully
controlled. Finally, learned levels show spread where the true distribution has none. A preliminary test of
exploration guided by that spread found that its few successes came mostly from this spurious spread rather than from
genuine information about returns.

## 1. Introduction

Most value-based agents predict a single number for each action: the expected return. Distributional critics instead
predict the whole distribution of possible returns. C51 (Bellemare et al. 2017) is the best-known example. It
represents the distribution as probabilities on a fixed grid of return values ("atoms") and learns it by a
distributional version of the Bellman update. In the companion multi-task Atari study, C51 was the strongest critic
tested, and a control experiment showed that its advantage came from this distributional update rather than from its
loss function or its learning rate.

A pseudo-distributional critic (PDC) uses distributional heads in a different way. It keeps an ordinary *base* head
that estimates the mean value and acts for the agent. It then adds a ladder of *level* heads. Level 1 predicts the
distribution of one random reward followed by the base head's value; level k predicts one random reward followed by
level k−1 at the next state. If this works as intended, level k describes "k random rewards, then the mean", so
the levels move step by step from the mean towards the full return distribution. The levels never act. They can
influence the agent only through training, and in Atari, C51 levels attached to an HL-Gauss base improved its score
substantially.

Neither claim about what these heads learn can be checked in Atari, because the true return distribution of an Atari
state is unknown. This report therefore studies C51 and PDC on a task built so that the truth is known exactly, and
asks four questions:

1. Does C51 learn the full return distribution, and where does its remaining error come from?
2. Do PDC levels learn the k-step distributions they are defined to learn, and do their errors accumulate up the
   ladder?
3. Do the levels improve the base head they are attached to?
4. Does the spread that learned levels show reflect real randomness, and can it guide exploration?

Other critics appear only as reference points: a squared-error critic, which can represent only the mean; HL-Gauss,
which outputs a distribution but trains on a scalar target; and quantile regression, a different distributional
critic whose behaviour illuminates what makes C51's update work.

## 2. Background

### 2.1 How the critics learn

All critics in this study learn by temporal-difference updates from one-step targets: an observed reward plus the
discounted prediction at the next state. What differs is what the prediction at the next state contributes.

- **C51** takes the next state's entire predicted histogram, shifts every atom by the observed reward, shrinks it by the
  discount, and redistributes the shifted mass onto the fixed atoms. The target is therefore a full distribution, and
  any randomness the next state's prediction already contains is passed back to the current state.
- **HL-Gauss** (Farebrother et al. 2024) first reduces the next state's prediction to its mean, forms the scalar target
  "reward plus discounted mean", and spreads that single number into a narrow Gaussian over its bins. Its output is a
  distribution, but the only randomness its target carries is that of the immediate reward.
- **Squared error (MSE)** learns the mean directly. Its prediction is a single point.
- **Quantile regression (QR)** (Dabney et al. 2018) represents the distribution by 200 quantile values and learns them
  with the quantile Huber loss. Below a threshold κ this loss is quadratic, and a quadratic loss pulls each value
  towards an average rather than a percentile. The standard setting, κ = 1, is therefore expected to blur the
  distribution when errors are smaller than 1; we also test κ = 0.01, which is close to a pure quantile loss.
- **Preconditioned C51** (Kastner et al. 2025) uses C51's target but reshapes its gradient. It has the same exact
  solution as C51 and serves to show how the learning dynamics, as distinct from the target, affect the error.

A **PDC** combines a base head with four or eight levels. We test two combinations: an HL-Gauss base with C51 levels,
which is the design that performed well in Atari, and an MSE base with QR levels. Every level's target uses the base
head's value at its end, so all levels describe the returns of the same policy.

### 2.2 Measuring error

The main error measure in this report is the distance between a critic's predicted return distribution and a
reference distribution, usually the true one. The distance is the Wasserstein-1 distance (W1). This section defines W1,
shows how it is computed exactly, states how each critic's output is read as a distribution, and names the references.
We also report the error of the predicted mean where the mean alone matters (§5.1, §5.4).

**What W1 measures.** Picture each distribution as one unit of mass spread along the return axis. W1 is the least
total work needed to move the predicted mass into the shape of the reference, where work is the mass moved times the
distance it moves. W1 is therefore in units of return: a W1 of 0.1 means that, moved in the cheapest way, the mass
travels 0.1 on average. W1 is zero only when the two distributions are identical. It has two properties that matter here.
First, it grows with how far mass is misplaced, so a prediction that is slightly off scores better than one that is
far off. Second, it compares distributions with different supports: a histogram on fixed atoms, a set of free quantile
values and a single number are all measured on the same scale.

**Formula.** Let F be a distribution's cumulative distribution function (CDF): F(t) is the probability that the return
is at most t. Let F⁻¹ be its inverse, the quantile function. In one dimension W1 has two equal closed forms:

    W1(P, Q) = ∫ |F_P(t) − F_Q(t)| dt  =  ∫₀¹ |F_P⁻¹(u) − F_Q⁻¹(u)| du.

The first form is the area between the two CDFs; the second is the same area, measured along the probability axis.

**Exact computation.** Every distribution in this study is discrete: a finite set of support points, each with a
probability. Each CDF is therefore a step function, and the integral is a finite sum with no approximation. Merge the
support points of both distributions and sort them, t₁ < t₂ < … < tₙ. Both CDFs are constant between neighbouring
points, so

    W1 = Σⱼ |F_P(tⱼ) − F_Q(tⱼ)| · (tⱼ₊₁ − tⱼ),  summed over j = 1 … n − 1.

The evaluation code computes this sum, or the equal sum in the quantile form; tests check that the two agree. Two
cases are simpler. If both distributions lie on one grid of spacing δ, then W1 = δ · Σ |F_P − F_Q| over the grid
points. If the prediction is a single point v, then W1 = E|X − v|: the average absolute deviation of the true return X
around v.

*Example.* At state 10 of the coin variant, the true return is −1 or +1, each with probability ½. Compare two
predictions with it.

- *Prediction A: a single point at 0,* the correct mean. To turn it into the truth, half of its mass moves from 0 to
  −1 and half moves from 0 to +1. Each half moves a distance of 1, so W1 = ½ · 1 + ½ · 1 = 1.
- *Prediction B: probability ½ at −0.9 and ½ at +0.9.* Each half moves 0.1 outwards, so W1 = ½ · 0.1 + ½ · 0.1 = 0.1.

Both predictions have the correct mean, but W1 shows that B has nearly the right shape and A does not.

The CDF formula gives the same answer, and shows how the code computes it. For prediction B, the merged points are −1, −0.9, 0.9 and 1, which cut the
return axis into three intervals:

| interval | true CDF | predicted CDF | gap | width | gap × width |
|---|---|---|---|---|---|
| −1 to −0.9 | ½ | 0 | ½ | 0.1 | 0.05 |
| −0.9 to 0.9 | ½ | ½ | 0 | 1.8 | 0 |
| 0.9 to 1 | ½ | 1 | ½ | 0.1 | 0.05 |

Read each CDF from left to right: it rises by a point's probability when it passes that point. Between −1 and −0.9,
the true CDF has passed −1 and is at ½, but B's CDF has not yet reached −0.9 and is still 0. Between −0.9 and 0.9, both
have passed one point and are at ½. Between 0.9 and 1, B's CDF has passed both its points and is at 1, but the true CDF
has not yet reached +1. The sum of the last column is W1 = 0.1, as above.

**How each critic's output is read.** W1 compares two distributions, so every critic's output must first be read as
a distribution: a list of return values, each with a probability. The critics produce different kinds of output, so
each kind has its own reading. A *head* is the part of a critic that produces one prediction; most critics have one
head, and a PDC has several. The examples below use a handful of numbers instead of 101 or 200, but the reading is the
same.

*MSE.* The head outputs one number, v. It is read as all probability at v. Example: v = 0.02 is read as "the return is
0.02 with probability 1".

*C51 and preconditioned C51.* The head has 101 fixed return values, called *atoms*, evenly spaced across a range. In
the coin variant the range is [−1.5, 1.5], so the atoms are −1.5, −1.47, −1.44, …, 1.47, 1.5, 0.03 apart. The head
outputs 101 raw scores, called *logits*, one per atom. A softmax turns them into probabilities: atom i gets
e^(lᵢ) / Σⱼ e^(lⱼ), so the probabilities are positive and add up to 1. The prediction is the list of atoms,
each with its probability. The atoms never move; learning changes only the probabilities.

Example with five atoms at −1, −0.5, 0, 0.5 and 1. Suppose the softmax gives probabilities 0.45, 0.05, 0, 0.05 and
0.45. The prediction is: return −1 with probability 0.45, −0.5 with 0.05, 0.5 with 0.05 and 1 with 0.45. Against a
true return of ±1 with probability ½ each, mass 0.05 must move from −0.5 to −1 and 0.05 from 0.5 to 1, each a
distance of 0.5, so W1 = 0.05 · 0.5 + 0.05 · 0.5 = 0.05.

The fixed atoms have two consequences. First, a categorical head cannot put mass outside its range, so any true mass
outside it adds fully to its W1. The ranges are [−1.5, 1.5] in the deterministic, coin and slip variants (atom
spacing 0.03), [−6, 6] under Gaussian noise (0.12) and [−20, 20] under heavy-tailed noise (0.4). Second, a true
return that falls between two atoms cannot be matched exactly. The return +1 lies between the atoms 0.99 and 1.02,
so at state 10 even the best prediction keeps W1 = 0.01. Some other coin returns, such as ±0.9 and ±0.81, lie
exactly on atoms.

*HL-Gauss.* The head has 101 equal bins that cover the same range as the C51 atoms. It outputs 101 logits, and a
softmax turns them into one probability per bin. For W1, each bin's probability is placed at the bin's centre, so the
prediction is read exactly like a C51 histogram, on slightly different points (in the coin variant the centres are
−1.485, −1.455, …, 1.485, about 0.0297 apart). The Gaussian that gives HL-Gauss its name is used only to build the
training target: the target value y is spread over the bins near y as a Gaussian with a standard deviation of 0.75 bin
widths. W1 reads the predicted probabilities as they are, so any spread that this smoothing leaves in the prediction
counts as error. In the deterministic variant, where every return is exactly 0, this leftover spread gives HL-Gauss a
W1 of 0.016.

*QR.* The head outputs 200 numbers, θ₁ … θ₂₀₀. Number i is trained to be the return below which a fraction
τᵢ = (2i − 1) / 400 of the outcomes fall: θ₁ aims at the 0.25 % point of the distribution, θ₂₀₀ at the 99.75 %
point. (With the standard Huber threshold κ = 1, the values reach these points only approximately; see §2.1.) The
prediction is read as "each of the 200 values, with probability 1/200". Unlike C51's atoms, these values move during
learning, and the probabilities stay fixed.

Example with four values instead of 200. They aim at the fractions 0.125, 0.375, 0.625 and 0.875. Suppose the head
outputs θ = (−1.1, 0.9, −0.9, 1.1). Learned values can come out of order, as θ₂ and θ₃ do here, because each value
is trained separately. Sorting them gives −1.1, −0.9, 0.9 and 1.1, each with probability ¼; sorting does not change
which values are predicted. The true quantiles of a return of ±1 with probability ½ each are −1, −1, 1 and 1, so
each quarter of the mass must move 0.1, and W1 = 4 · ¼ · 0.1 = 0.1.

*PDC.* A PDC is not a new kind of output. It is several heads, each of a kind above, and each head is read and measured
on its own. We test two designs:

- an HL-Gauss base with C51 levels: the base is read as HL-Gauss, and each level as C51;
- an MSE base with QR levels: the base is read as a single point, and each level as 200 values.

The heads differ in what they aim at. The base aims at the mean return. Level k aims at its own k-step target: the
distribution of the first k rewards, plus 0.9ᵏ times the base's value at the state reached after k steps.

Example: an HL-Gauss base with C51 levels at state 9 of the coin variant. From state 9, the first move pays 0 and the
second pays the coin, ±1, discounted once, so the true return is +0.9 or −0.9 with probability ½ each. Its mean is 0.

- The base should predict a narrow histogram around 0, the mean.
- Level 1 sees one reward, 0, plus 0.9 times the base's value at state 10, which is 0. Its target is therefore a point at 0,
  and it should put nearly all its probability on the atom at 0. Its W1 to its own target is then near 0, but its W1
  to the true return is 0.9: from state 9 the coin lies beyond its one-step horizon.
- Level 2 sees the first two rewards, 0 and then ±1 discounted to ±0.9, plus 0.81 times the base's value at state
  11, which is 0. Its target is ±0.9 with probability ½ each, which is also the true return. It should put
  probability ½ on each of the atoms −0.9 and 0.9, and its W1 to both its target and the true return is then near 0.

Each head's W1 is computed separately. A PDC therefore yields one error for its base and, for each level, two kinds
of error: its W1 to the true return and its W1 to its own target (see "Reference distributions" below).

**Reference distributions.** Three references appear in the report.

1. *The true return distribution of each state.* It is computed from the distributional Bellman equation on a grid of
   spacing 0.001 (§3). Each projection onto that grid moves mass by at most half a spacing, and the discount shrinks
   earlier errors, so the grid adds at most 0.001 / (2 · (1 − 0.9)) = 0.005 to any W1.
2. *A PDC level's own target.* Level k aims at the distribution of the first k rewards plus 0.9ᵏ times the value of
   the state reached after k steps; an episode that ends sooner contributes only its rewards. This target is computed
   twice: with the true value, and with the PDC's learned base value. W1 to the true distribution asks how much of the
   full randomness a level captures. W1 to its own target asks whether the level learned what its update aims at.
3. *A rollout estimate* (§8): K simulated returns from the state, each with probability 1/K.

**The mean-only floor.** For a prediction that is a single point v, W1 = E|X − v|. This is smallest when v is a median
of X, not its mean. A critic that predicts one number therefore cannot get below the mean absolute deviation of the
return around its median, however accurate that number is. In the coin variant, the return at a state s up to
state 10 is +0.9^(10 − s) or −0.9^(10 − s) with equal probability, so its mean and median are both 0. The floor is
0.9^(10 − s): 0.349 at state 0, rising to 1 at state 10 (Figure 1). After the coin the return is always 0, and the
floor is 0.

**Representation floor.** The same distance defines the smallest error each kind of head can reach (§4.4). For a C51 or
HL-Gauss head, it is the W1 of the closest distribution on its atoms or bin centres: each true mass moved to its
nearest atom, with mass beyond the range moved to the end atom. For a QR head, it is the W1 of the 200 true quantiles
at the probability levels (2i − 1) / 400, i = 1 … 200. For an MSE head, it is the W1 of a point at the true value.

**From per-state values to reported numbers.** W1 is computed for every state, seed and checkpoint. The tables report
the mean over the 20 states, each with equal weight, and then the mean over the ten report seeds. Where a figure
shows a band around a seed mean, the band is a 95 % percentile-bootstrap interval over seeds. The neural setting uses
the same procedure.

**W2.** We also compute the Wasserstein-2 distance, W2 = ( ∫₀¹ (F_P⁻¹(u) − F_Q⁻¹(u))² du )^½, by the same exact
method. It is also in units of return, but it weighs large misplacements more heavily.

W2 is not reported for the heavy-tailed variant, because there it is infinite for every critic. The reason is as
follows.

1. The reward noise of that variant is a Student-t distribution with 2 degrees of freedom (scale 0.5). Its mean is
   finite, but its variance is infinite: the density falls off like 1/|x|³, so E[X²] diverges. Every return
   contains a discounted sum of independent noise terms, so it also has infinite variance.
2. W2 to a point at 0 equals the root mean square, √E[X²]. W2 is a distance, so by the triangle inequality, for any
   prediction P and true distribution Q, W2(P, Q) ≥ √E_Q[X²] − √E_P[X²].
3. Every prediction in this study has bounded support, so √E_P[X²] is finite. The true √E_Q[X²] is infinite, so
   W2(P, Q) is infinite for every critic and cannot rank them.

A W2 computed on the finite ground-truth grid would be finite, but it would measure the grid, not the critic: the
second moment of the clipped distribution grows with the logarithm of the grid's range. W1 does not have this problem.
It needs only a finite mean, E|X| < ∞, which the Student-t distribution with 2 degrees of freedom has, so W1 is
finite and comparable across critics in every variant.

## 3. A test bed with exact answers

The task is a line of 20 states with a single action, "move right"; leaving the last state ends the episode, and
returns are discounted by 0.9 per step. Every reward is zero except on the move from state 10 to state 11, where a fair
coin pays +1 or −1. From a state before the coin, the return is therefore +0.9^(10 − s) or −0.9^(10 − s) with equal
probability. The mean is zero everywhere, and the spread shrinks geometrically with distance from the coin (Figure 1).
This puts the randomness at a known distance from every state, which is what makes the task informative: a critic that
cannot carry randomness back over several steps will be visibly wrong at the states far from the coin.

![Figure 1. The chain task. Top: the twenty states; the coin is paid on the move from state 10 to 11. Bottom: at each state, the W1 distance between the true return and a single point at its mean. This is the smallest error any mean-only prediction can reach, and the reference against which the ladders of §6 are read.](figures-00/fig00_chain.svg)

Four further variants change where randomness enters. In the *deterministic* variant there is no coin. In the *slip*
variant each move fails with probability 0.25, which makes the timing of the coin random. The *Gaussian-noise* and
*heavy-tailed* variants add noise to every reward, Gaussian or with infinite variance respectively. We refer to the
plain coin task as the *coin* variant. (The figures label these variants D, C, S, G and T.)

The exact return distribution of every state was computed from the distributional Bellman equation on a fine grid and
checked against one million simulated episodes per state; the two agree to within 0.003 in W1, and to within 0.007
under heavy-tailed noise.

The structure of the task makes sharp predictions. C51 should match the truth at every state. HL-Gauss and MSE should
have the right mean but miss the coin's randomness at every state from which it lies more than one step ahead. A PDC
level k should be exact within k steps of the coin and a point at the mean farther away, so the levels' errors should
form a diagonal ladder that recedes as k grows. These predictions were registered before the runs; Appendix A lists
them with their outcomes.

## 4. Methods

Each critic was trained in two settings, which differ in how the critic stores its predictions. In the **tabular**
setting each state has its own separate set of numbers. In the **neural** setting one small neural network produces
the predictions for all states. The tabular setting shows what a critic's target and loss do on their own; the neural
setting adds the effects of sharing parameters between states and between heads. §4.1 and §4.2 describe each setting,
§4.3 the choice of step size, and §4.4 how each error is split into its causes.

### 4.1 The tabular setting

"Tabular" means that the critic is a lookup table with one row per state. A row holds the numbers that the head
outputs at that state:

- MSE: one value;
- HL-Gauss and C51: 101 logits, which a softmax turns into the 101 probabilities of the histogram;
- QR: 200 quantile values.

A PDC has one such table per head: one for the base head and one for each level. Nothing is shared: changing the row of
one state changes no prediction at any other state. The only link between states is the target, which reads the row
of the next state.

Every run starts from a random table: values and quantile values drawn uniformly from [−0.5, 0.5] (quantile values
sorted), logits drawn from a standard normal distribution. One update then does four things:

1. Draw a state s uniformly from the 20 states. The states are not visited along episodes.
2. Simulate one move from s: this gives a reward r and a next state s′, or the end of the episode.
3. Build each head's target from r and the row of s′ in the *current* table (§2.1). There is no separate, delayed copy
   of the table for targets.
4. Move each head's row at s one step towards its target. The step is plain stochastic gradient descent on the row's
   own numbers, with step size α:
   - MSE: v ← v − α (v − y), where y is the target value;
   - HL-Gauss and C51: logits ← logits − α (p − q), where p is the predicted histogram and q the target histogram;
     p − q is the gradient of the cross-entropy loss with respect to the logits;
   - preconditioned C51: the same, with p − q replaced by its reshaped gradient (§2.1);
   - QR: each quantile value takes a step of size α against the gradient of the quantile Huber loss.

In a PDC every head takes its own step, with the same step size. A tabular run lasted 200,000 updates, or 400,000
when extended (§4.3), so each state was updated about 10,000 or 20,000 times.

Each seed has one pre-drawn stream of transitions. Every critic and every step size with that seed learns from the same
stream, so differences between critics are not caused by different luck in the data.

The tabular setting has two advantages. First, with no sharing between states, an error at a state can come only from
the target, the loss and the noise of learning, never from changes that spread from other states. Second, the
expected update has an exact *fixed point* that we can compute (§4.4); this is what lets us split every error into its
causes.

### 4.2 The neural setting

In the neural setting one network computes the predictions for all states. Its input is a single number, the state
index divided by 19, which lies between 0 and 1. Two hidden layers of 64 units follow; each applies a linear map, layer
normalisation and a ReLU. A final linear layer for each head gives that head's outputs, in the same form as one table
row in §4.1 (one value, 101 logits or 200 quantile values).

All heads of one critic share the two hidden layers. In a PDC, the base head and every level therefore read the same
internal features, and a gradient from any head changes the features that the others use. Each critic has its own
network; critics never share one. The weights start from the usual random initialisation of each layer type. As in
the tabular setting, every critic and step size with the same seed learns from the same stream of transitions, and
the step sizes of one critic with the same seed also start from the same initial network.

Training differs from the tabular setting in four ways:

1. Each update uses a batch of 64 transitions, each from a state drawn uniformly, and averages the loss over them.
   The losses of a PDC's heads are added with equal weight.
2. Targets come from a *target network*: a copy of the network's weights that is refreshed every 100 updates. This is
   the standard way to keep the targets from chasing a network that changes at every step.
3. The optimiser is Adam, not plain gradient descent.
4. Training runs on the coin variant only, for 200,000 updates, or 400,000 when extended (§4.3).

Because the weights are shared, a step that improves the prediction at one state also changes the predictions at
other states. This is the main difference from the tabular setting: it can help, by generalising between similar
states, or hurt, by letting one state's or one head's errors spill into others. The neural setting tests whether the
tabular findings survive this sharing.

### 4.3 Step-size selection

Each critic's step size was chosen from eight values on three selection seeds, and results are reported on ten
different seeds. The selection criterion depends on what the critic aims to learn:

- C51, preconditioned C51 and QR: the lowest W1 to the true distribution (§2.2), averaged over states.
- MSE and HL-Gauss: the lowest absolute error of the predicted mean, averaged over states. Their targets carry only
  the mean.
- PDC: the lowest average over its heads, each with equal weight. The base head contributes its absolute error of the
  mean; each level contributes its W1 to its own k-step target computed with the true value (§2.2). Each term is
  averaged over states.

In both settings a run lasted 200,000 updates, or 400,000 when the selection criterion, on the selection seeds, still
fell by more than 5 % over the last tenth of training. In the neural setting this extension applied to MSE and
HL-Gauss. Because the step size determines how much learning noise remains at the end, its selection matters for
several conclusions below.

### 4.4 Splitting the error into its causes

To explain errors rather than only measure them, we computed for every tabular critic the exact *fixed point* of its
update: the prediction at which the update, averaged over all randomness, no longer changes anything. This splits
every error into three parts, each with a clear meaning:

- the **representation error**: how far the truth is from the closest distribution the critic can express at all;
- the **fixed-point error**: how far the critic would remain from the truth even with perfectly averaged updates;
  this measures what its *target* asks it to learn;
- the **optimisation error**: how far the learned prediction is from its fixed point; this is the noise of learning
  from individual samples at a finite step size.

## 5. What C51 learns, and why

### 5.1 C51 learns the full distribution; scalar targets cannot

C51 learns the return distribution closely in every variant. Its W1 to the truth is 0.039 on the coin variant, 0.025
with slips and 0.062 with Gaussian reward noise. Only under heavy-tailed noise is it larger (0.26). There its 101 atoms
are 0.4 apart and end at ±20, which cannot represent tails of infinite variance: the closest distribution they can
express is already 0.145 from the truth, averaged over states.

The scalar-target critics fail in the way the task predicts. Both MSE and HL-Gauss estimate the mean accurately, with
errors below 0.05 in every variant, but their distributions are far from the truth: W1 of 0.34 (MSE) and 0.30
(HL-Gauss) on the coin variant, about eight times C51's. MSE's error equals the mean absolute deviation of the return,
the cost of predicting a single point. HL-Gauss does barely better, although it outputs a full distribution. Table 1
summarises the comparison.

**Table 1.** Distance from the true return distribution (W1, mean over the 20 states and ten seeds), tabular setting.

| critic | coin | slip | Gaussian noise | heavy-tailed |
|---|---|---|---|---|
| C51 | 0.039 | 0.025 | 0.062 | 0.26 |
| HL-Gauss | 0.30 | 0.25 | 0.45 | 1.06 |
| MSE (mean only) | 0.34 | 0.29 | 0.88 | 1.90 |
| QR, κ = 1 | 0.25 | 0.22 | 0.46 | 0.75 |
| QR, κ = 0.01 | 0.019 | 0.018 | 0.038 | 0.30 |

The fixed-point decomposition shows why HL-Gauss fails. Its error is almost entirely fixed-point error, so it is what
its target asks for, not a failure of learning. Neither its bins nor its smoothing are responsible: on the coin
variant its fixed-point error is 0.293 whether the Gaussian is half a bin, three quarters of a bin or a full bin wide.
Because its target first collapses the next state's prediction to a mean, the coin's randomness is lost after a single
step backwards, and no choice of encoding can restore it. State 10 shows both sides of this (Figure 2, dotted line).
There the coin is the immediate reward, so the target itself is +1 or −1, and HL-Gauss learns both outcomes: its fixed
point is 0.020 from the truth, and its learned prediction 0.067 (mean of ten seeds). One step earlier, at state 9, the target is the reward
0 plus 0.9 times the *mean* value of state 10, which is 0. The target is therefore always a narrow bump at 0, the
coin's randomness never reaches state 9, and the fixed point is 0.884 from the truth, close to the mean-only floor of
0.9. Where every reward carries noise, HL-Gauss does recover part of
the spread (its error is about half of MSE's in the two reward-noise variants), because that noise enters through the
immediate reward that its target does carry.

This is the central contrast of the study. **What matters is whether the target carries the next state's distribution
or only its mean, not whether the output is a distribution.** C51 and HL-Gauss share the same kind of output and the
same loss; they differ in whether the Bellman update passes the distribution backwards. The Atari control experiment
isolated exactly this difference: a C51 critic given a scalar target ("two-hot") performed no better than HL-Gauss. The
chain task shows the mechanism directly. A scalar target cannot represent randomness more than one step away, however
it is encoded.

### 5.2 Where C51's remaining error comes from

C51's small remaining error is not a defect of its target. Its fixed point lies only 0.010 from the truth on the coin
variant, and that gap halves each time the number of atoms doubles; it is the cost of projecting onto a finite grid.
Most of the remaining error is optimisation noise: learning from individual coin flips at a constant step size keeps the
predicted probabilities fluctuating around their fixed point. Reducing the step size fourfold, with four times as many
updates, lowered C51's error on the coin variant from 0.039 to 0.026, as expected for noise.

Figure 2 shows where this noise sits. Away from the coin, C51's learned error is about two and a half times its
fixed-point error. It rises sharply towards the coin and is largest at the coin state itself, where every update
sees an outcome of +1 or −1 and the predicted probabilities are pushed back and forth hardest. The other panels show
the contrasting cases. MSE lies on the mean-only curve of Figure 1 at every state. HL-Gauss lies on it, or slightly
below it because its smoothing adds a little spread, at states 0 to 9, but drops far below it at state 10, where its
target carries the coin. QR with κ = 1 follows a fixed point that is itself biased.

![Figure 2. Error at each state on the coin variant, for six critics. Blue: the learned prediction (mean of ten seeds, with a 95 % band). Dashed: the exact fixed point of the critic's update. Dotted orange: the best distribution the critic can represent. Dotted vertical line: state 10, the last state before the coin, whose move pays +1 or −1. The vertical axis is logarithmic.](figures-00/fig00_perstate_C.svg)

Two further observations sharpen this picture. Preconditioned C51 has exactly C51's fixed point but, at its selected
step size, roughly twice its optimisation noise on the coin and slip variants. Changing the learning dynamics alone
therefore changes the error, even with an identical target. And because so much of C51's error is noise, its accuracy
depends strongly on the step size. In the neural setting, moving to a neighbouring step size changed a critic's error by a quarter to a
half, enough to reverse the order of several pairs of critics. Rankings at a single step size should therefore be read
with caution.

### 5.3 A distributional update is necessary but not sufficient

Quantile regression also passes the next state's distribution backwards, yet with the standard κ = 1 it is nearly as
far from the truth as HL-Gauss (Table 1). Its error is fixed-point error: even with perfectly averaged updates it would
remain 0.23 to 0.80 from the truth, depending on the variant. The threshold κ, not the number of quantiles, causes
this. On the coin variant the fixed-point error falls from 0.27 at κ = 1 to 0.08 at κ = 0.1 and 0.008 at κ = 0.01, while
using 32 instead of 200 quantiles changes it by only 0.001. With κ = 1, the loss treats the task's errors, which are
smaller than 1, quadratically, and so places the quantile values between the two possible returns instead of at them.
With κ = 0.01, QR learns the distribution as well as C51 does: better on the coin, slip and Gaussian-noise
variants, and slightly worse under heavy-tailed noise.

A distributional backup is therefore necessary to capture multi-step randomness, but the loss must also let the
distribution be expressed. C51's cross-entropy loss on a fixed grid does this without any setting to tune. This bears on
the Atari study, where QR, run with κ = 1, performed no better than HL-Gauss.

### 5.4 Does learning the distribution improve the mean?

One argument for distributional critics is that they may estimate the *mean* more accurately than regression, because
the distribution provides a richer learning signal. Earlier tabular studies found this for QR whenever targets are
noisy, and for C51 under reward noise. To test it fairly, each critic's step size was re-selected for the accuracy of its
mean rather than its distribution.

The answer for C51 is mostly no. C51 estimated the mean better than MSE only under heavy-tailed noise, where its error
was about two thirds of MSE's. It was within noise of MSE under Gaussian noise, and almost twice as inaccurate under
random slips, where earlier work had found the two about equal. QR, at either κ, was clearly more accurate than MSE in all
three noisy variants. So C51's value in this task lies in representing the distribution, not in estimating the mean more
precisely. The best step size for the mean was also much smaller than the best for the distribution, about four times
smaller for C51, so a single setting cannot optimise both.

## 6. What PDC levels learn

### 6.1 The levels form the predicted ladder

Figure 3 shows the eight C51 levels of an HL-Gauss + C51 PDC on the coin variant. The left panel gives each level's
distance from the full return distribution at each state; the other panels give its distance from its own k-step
target.

![Figure 3. PDC with an HL-Gauss base and eight C51 levels, coin variant, tabular setting. Left: distance of each level (vertical) from the full return at each state (horizontal). Middle and right: distance of each level from its own k-step target.](figures-00/partA_tab_k1_ladder_tabular_C_pdc_hlc51_L8.png)

The predicted diagonal edge appears exactly. Each level matches the full distribution at states within k steps of
the coin and is a point at the mean farther away, with the distance that Figure 1 predicts for a mean-only prediction:
0.349 at state 0, against a learned 0.345 to 0.346. As k grows, the edge recedes and the average distance to the full
return falls, from 0.29 at level 1 to 0.18 at level 4 and 0.08 at level 8. Against their own targets, the C51 levels are
accurate to within about one atom spacing in every variant. A level's spread therefore tells exactly how much
randomness lies within its horizon, and nothing about what lies beyond.

The levels fall short in one place: the coin state, where they are about 0.1 from their targets, roughly three atom
spacings. This is the same optimisation noise that affects C51 itself. There the fixed point is only 0.013 from the
target, and a step size four times smaller reduced the error by a factor of 1.7, close to the factor of two expected
for pure noise.

### 6.2 Errors do not accumulate up a C51 ladder, but do up a κ = 1 quantile ladder

Each level is trained towards a target built from the level below, so one might expect errors to compound as k
grows. The fixed-point decomposition, applied level by level, shows that this depends on the kind of level.

For C51 levels, the fixed point of every level lies almost exactly on its intended target: within 0.006 on the coin
variant even at level 8. The learned error grows only slowly with k (from about 0.013 at level 1 to 0.028 at level 8),
and almost all of it is optimisation noise. QR levels with κ = 0.01 behave the same way, with an error that stays
flat across levels. Neither kind of ladder accumulates bias.

QR levels with κ = 1 are different (Figures 4 and 5). Each level inherits the κ = 1 bias of the level below and adds
its own, so the fixed-point error grows steadily, by about 0.03 per level on the coin variant, reaching 0.21 at level 8.
At the deeper levels this bias is nearly the whole of the learned error. As a consequence, these levels hardly
approach the full return as k grows, because the accumulating bias cancels most of what the longer horizon adds.

![Figure 4. PDC with an MSE base and eight QR levels at κ = 1, coin variant. Panels as in Figure 3.](figures-00/partA_tab_k1_ladder_tabular_C_pdc_mseqr_L8.png)

![Figure 5. The same PDC with κ = 0.01.](figures-00/partA_tab_k001_ladder_tabular_C_pdc_mseqr_L8.png)

The number of levels does not change what the lower levels learn. Levels 1 to 4 of a four-level and an eight-level
PDC are the same heads with the same targets, and the extra levels do not feed back into them. The two versions differ
only where different step sizes were selected for them, and then by small amounts in no consistent direction. More
levels simply extend the ladder towards the full return.

### 6.3 Do the levels improve the base head?

In Atari, C51 levels raised the score of the HL-Gauss base they were attached to. Whether levels can affect the base at
all depends on whether the heads share parameters.

In the tabular setting they cannot. Each head has its own table, so the base head of a PDC has exactly the same fixed
point as a stand-alone head of its kind, and any difference in its learned error reflects only the step size.

In the neural setting all heads share one network, so the levels' gradients shape the features the base uses. There the
HL-Gauss base inside a PDC reached a W1 of 0.29, which is the best its scalar target allows (its tabular fixed point),
while a stand-alone HL-Gauss network remained at 0.36, with the same accuracy in the mean. Sharing a network with C51
levels thus brought the HL-Gauss base to the limit of what its own target permits, a one-dimensional counterpart of the
Atari result. The comparison is not fully controlled, however: the step-size selection chose a much larger step size
for the stand-alone network than for the PDC networks, and that difference alone could explain part of the gap. The
MSE base of the other PDC was unaffected by its QR levels, as expected, since a point at the mean was already the best
it could represent.

### 6.4 The neural setting confirms the tabular picture

The neural network reproduces the tabular findings on the coin variant (Figure 6). C51 learns the distribution even more
closely than in the tabular setting (W1 0.015). The C51 levels of the PDC stay close to their own targets at every
level, and their distance to the full return recedes with k as in Figure 3. QR levels at κ = 1 again drift further from
their targets as k grows.

![Figure 6. PDC with an HL-Gauss base and eight C51 levels, coin variant, neural setting.](figures-00/partA_mlpC200k_ladder_mlp_C_pdc_hlc51_L8.png)

One configuration was unstable. The four-level MSE + QR PDC at κ = 0.01 succeeded on some seeds and failed on others at
its selected step size, which lay next to an unstable one. A dedicated check confirmed that this is a step-size effect:
15 of 40 seeds failed at the selected step size and none at the next smaller one.

## 7. Does the learned spread mean anything?

*This part of the study was paused before its explanations could be tested directly. The measurements were completed;
the interpretation is supported by them but not confirmed by targeted experiments.*

If a level's spread reflects real randomness, it could guide exploration: an action whose returns have an attractive
upper tail may be worth trying even if its mean is lower. We tested this with an "explorer" that draws four candidate
actions from the agent's policy and picks the one whose level distribution has the highest upper-half mean. It was
compared with an "exploiter" that picks the candidate with the highest mean, with ε-greedy exploration, with a count
bonus, and with an *oracle* explorer that uses exact rather than learned level distributions. Two small tasks were used:
a line on which the nearby end pays 0.1 and the far end pays 1, so that a random walk usually finds the poorer reward
first; and a fork between a safe reward and a coin of equal or lower mean, which asks whether the explorer is drawn to
risk for its own sake.

**The true spread is small once the policy has decided.** An exact calculation before the runs showed that the gap
between a level's upper half and its mean is substantial only while the policy is still undecided between actions; for
a policy that moves right 90 % of the time it falls below one atom spacing. An explorer based on true spread can
therefore differ from an exploiter only early in learning.

**Learned levels carry spread that the truth lacks.** Where the true gap is large, the learned gap follows it. Where it
is moderate, the learned levels overshoot it, more at deeper levels. And where the true gap is essentially zero, the
learned gap does not vanish but stays at up to several atom spacings and grows with k (Figure 7). The learned levels'
error is many times what the atom grid alone would cause. Learning noise, for example from the moving mean critic that
the levels bootstrap from, is a plausible source; this was not tested.

![Figure 7. Learned against exact gap between a level's upper-half mean and its mean, on a line of 10 states, by policy decisiveness and level.](figures-00/partB_m1_gap_N10.png)

**What the explorer achieved.** Finding the far reward became much harder as the line grew, for every method. The
learned explorer did better than expected in one setting, finding the far reward on a line of 20 states in all 30 seeds
against 13 of 30 for the exploiter. But committing to the far reward was rare for every method, and occurred only on the
shortest line. In the fork, nearly every rule settled on the safe path within several hundred episodes, even when the coin
had the same mean. The learned explorer at level 1 kept choosing the coin far more often than the oracle with exact
levels did, and its preference for risk fell with k, while the oracle's rose.

**Interpretation.** Three effects explain most of these results. The mean critic locks in to the first good option it
finds, which leaves little room for any exploration rule. The explorer can only re-rank actions the policy proposes,
so once the policy has decided it cannot change the outcome. And the learned explorer's few successes occurred where
the exact levels show no spread, so its spurious spread acted as an accidental exploration bonus. The oracle's genuine
advantage was narrow. As tested, distribution-guided exploration is not a reliable method, and the spread of learned
levels should not be read as evidence of real randomness.

## 8. Implications for the Atari study

Four results carry over to the companion Atari study.

1. **The mechanism of C51's advantage.** On the chain, only critics whose update passes the next state's distribution
   backwards capture randomness that lies more than one step ahead. This is a concrete mechanism for the Atari finding
   that C51's advantage disappears when its target is replaced by a scalar.
2. **The quantile Huber setting.** κ = 1 biases quantile critics strongly whenever their errors are of order κ, and the
   bias accumulates up a ladder of quantile levels. Whether the Atari QR critics are affected depends on the size of their
   errors, which this study does not measure.
3. **Spurious spread.** Learned C51 levels can show spread where the true distribution has none. The Atari diagnostic
   likewise found C51 levels erring mainly by too much spread.
4. **The resolution of rollout diagnostics.** In Atari the true distribution can only be estimated from a finite
   number of rollouts. On the chain, the error of a 100-rollout estimate is about as large as C51's own error on the
   coin and slip variants and larger with reward noise (Figure 8). Such a diagnostic can tell a collapsed, mean-only
   critic from a distributional one, but it cannot rank good distributional critics.

![Figure 8. Error of an estimate of the return distribution from K rollouts (W1 to the exact distribution, mean over states, ten seeds), by variant. Diamonds beside K = 100: the error of the learned C51 critic in the same variant.](figures-00/fig00_rollout.svg)

## 9. Limitations

The chain is a single, hand-made task with one action, so the main study concerns learning to evaluate a fixed policy,
not learning to act. Each variant uses one noise level and one slip probability. The neural setting covers only the coin
variant, so interactions between heads through shared parameters were tested only there, and the comparison of base
heads in that setting is confounded by different step sizes. The deterministic variant cannot reveal the categorical
critics' representation limits, because its only return, zero, lies exactly on their grid. Step sizes were selected on
three seeds by one criterion per critic (§4.3), and conclusions that depend on optimisation noise are sensitive to that choice.
Several runs were still improving slightly at the end of training. The exploration study used small tabular tasks,
tested one reading of the idea, and ran for a fixed budget, so "no commitment" means none within that budget. The step
from the chain to Atari is an argument, not a measurement.

## 10. Conclusions

On a task with exact answers, C51 learns the full return distribution, and its remaining error is the noise of learning
from samples rather than a limitation of its target. Critics trained on scalar targets cannot capture randomness more
than one step away, however their output is shaped. The decisive property is that C51's update carries the next state's
distribution backwards, which is the same property that the Atari study identified as the source of C51's advantage.
A distributional update is not sufficient on its own: quantile regression with the standard Huber setting has it, yet
learns a strongly biased distribution.

PDC levels do what they are defined to do. Each captures the randomness within its horizon and none beyond, and a
ladder of C51 levels is exact in expectation, with errors that do not accumulate from level to level. Quantile levels
under κ = 1 accumulate bias instead. In a shared network, C51 levels appear to help an HL-Gauss base reach the limit of
its own target, consistent with the Atari result, although the evidence here is not fully controlled. The spread that
learned levels display is partly spurious, which limits its use: an exploration rule built on it succeeded mainly by
accident. Testing whether that spread can be cleaned of learning noise, and testing the base-head effect with matched
step sizes, are the natural next steps.

## Appendix A. Predictions registered before the runs

| prediction | outcome |
|---|---|
| Each PDC level matches its own k-step target at every state. | Supported for C51 levels and κ = 0.01 quantile levels, up to learning noise of one to three atom spacings near the coin; not supported for κ = 1 quantile levels, whose error grows with k. |
| Against the full return, level k is exact within k steps of the coin and a point at the mean beyond, so its distance falls as k grows. | Supported for C51 levels and κ = 0.01 quantile levels; not for κ = 1 quantile levels. |
| HL-Gauss is right in the mean, and its distribution is limited only by its smoothing. | Right in the mean: supported. Limited only by smoothing: supported only in the deterministic variant; elsewhere it misses randomness more than one step ahead. |
| MSE is right in the mean, and its distance equals the mean absolute deviation of the return. | Supported in every variant. |
| In the deterministic variant, every critic reaches the limit of its representation. | Supported, but the test is weak, because the only return lies on every grid. |
| Distributional critics estimate the mean better than MSE in the noise regimes where earlier tabular studies found this. | Supported for quantile regression; not for C51 or preconditioned C51 under random slips; undecided under Gaussian noise for both and under heavy-tailed noise for preconditioned C51. |
| The learned upper-half gap of a level matches the true gap where that gap exceeds one atom spacing, and vanishes below it. | Not supported: it matches only for an undecided policy, overshoots for a moderately decided one, and does not vanish. |
| Finding the far reward becomes much harder as the line grows; no explorer beats the exploiter; the count bonus is fastest. | First part supported; second and third not supported. |
| An explorer with exact levels commits to the far reward faster than the exploiter, increasingly with k; the learned explorer matches it only where the true gap is large. | Not supported: commitment occurred only on the shortest line, for the exact explorer at level 8 and the learned explorer at level 2. |
| In the fork, shallow levels split evenly between paths of equal mean, and deep levels prefer the risky path. | Not supported: shallow levels locked in to the safe path, and deep exact levels chose the risky path often but never in the majority. |

A second set of predictions, about the causes of each critic's error and registered before the fixed-point analysis,
was supported in eight of nine cases. The remaining one, whether preconditioning generally adds learning noise, is
undecided: it did on the coin and slip variants but not under heavy-tailed noise.

## Appendix B. Verification

The exact return distributions were checked against simulation as described in §3. All 48,000 stored distance values
were recomputed by independent code, with a largest difference of 3 × 10⁻⁷, and the analysis was rerun from scratch with
bit-identical results. Every fixed point satisfies its defining equation to numerical precision. Two independent audits
recomputed more than 300 reported numbers and checked each interpretation against its evidence; the incorrect
statements they found in earlier versions were corrected, and the corrections re-checked. Per-state arrays that
remain on the compute cluster were read from figures and averages rather than re-audited.

## References

Bellemare, Dabney and Munos (2017). A distributional perspective on reinforcement learning. ICML.
Dabney et al. (2018). Distributional reinforcement learning with quantile regression. AAAI.
Farebrother et al. (2024). Stop regressing: Training value functions via classification for scalable deep RL. ICML.
Kastner et al. (2025). Categorical distributional reinforcement learning with Kullback-Leibler divergence. PMLR 267.

*The full experiment record, with run lists, intermediate analyses, audit trails and the decision log, is kept in
`research-artifacts/00-experiment-record.md`.*
