# Classification, Distributional and Pseudo-Distributional Critics in a Multi-Task Atari Agent

*Study 2, Phase 2. A single DrQ(ε) + BRC agent trained on the 26 Atari-100k games; six critic designs; three seeds
each, plus targeted control experiments and diagnostics.*

## Abstract

Value-based agents increasingly train their critics with a cross-entropy loss over a fixed set of return values,
rather than with squared error. Two families of such critics exist. *Classification* critics (HL-Gauss) encode a
single scalar target as a smoothed histogram. *Distributional* critics (C51, quantile regression) learn the whole
distribution of the return. A third, newer design, the *pseudo-distributional critic* (PDC), adds auxiliary heads
that learn the return distribution over increasing horizons while the agent acts on an ordinary base head. We compare
all three families in one demanding setting: a single network that learns 26 Atari games at once from 100,000 agent
steps per game.

The tuned C51 critic is the clear winner, with an interquartile mean human-normalised score of 0.49, against 0.28
for HL-Gauss. Two control experiments explain why. The lead survives when C51 is trained at HL-Gauss's learning rate.
It disappears when C51's distributional target is replaced by a scalar target on the same atoms with the same loss.
So, in this setting, the gain comes from backing up the full next-state return distribution, not from the
cross-entropy loss or the learning rate. The same change compresses the shared representation.

Pseudo-distributional levels on an HL-Gauss base raise its score by 0.10. On a squared-error base, quantile levels
produce the weakest agent of all, and their gradients are 33 to 40 times the base's. The level heads themselves are
poor policies. We show that this is not because they choose worse single actions. Their choices are as good as the
base's one step at a time, but their errors compound over sequences of steps. Every critic overestimates its value,
and none ranks the actions of a single state much better than chance. Both findings limit how far per-state value
accuracy can explain differences in score.

*Addendum (§9, 2026-11-26).* Trained to 500,000 steps (two seeds), C51 at HL-Gauss's learning rate still leads HL-Gauss, and the gap grows from
0.16 to 0.34–0.37. The lead also holds with sticky actions off (one seed). The PDC gain over HL-Gauss holds at about
0.13–0.18 but does not grow, and part of it may come from seed selection.

## 1. Introduction

Deep RL agents for Atari estimate the action value Q(s, a): the expected discounted return after taking action a in
state s. For a decade this estimate was trained by regression. Two lines of work changed that. Distributional RL
(Bellemare et al. 2017) predicts the whole distribution of the return and trains it with cross-entropy against a
projected Bellman target. The "Stop Regressing" study (Farebrother et al. 2024) then argued that the benefit comes
mainly from the classification loss, not from modelling the distribution: its HL-Gauss critic, which encodes only a
scalar target, outperformed C51 on 60 Atari games. Separately, the BRC recipe (Nauman et al. 2025) showed that one
large critic trained with a categorical loss can learn many tasks at once, including all 26 Atari-100k games.

These results leave open which critic design works best when one network must learn many games from little data,
and why. Pseudo-distributional critics add a further question. A PDC keeps an ordinary base head for acting and adds
a ladder of level heads. Level k learns the distribution of k rewards followed by the base head's value. The levels
are meant to enrich the training signal without changing how the agent acts. Whether they help, and what they
actually learn, had not been tested in a multi-task agent.

This report asks four questions:

1. **Ranking.** In a single multi-task agent, how do classification, distributional and pseudo-distributional
   critics compare when each is given its own best learning rate?
2. **Mechanism of the winner.** Does C51's advantage come from its distributional target, from its cross-entropy loss
   and atom encoding, or from its learning rate?
3. **Pseudo-distributional levels.** Do level heads improve the base critic, and why do they make poor policies when
   the agent acts with them?
4. **Accuracy.** How accurately do the trained critics predict values and return distributions?

The answers in brief: C51 wins, and its distributional backup is the reason (§5.2). Levels help an HL-Gauss base but
not a squared-error base (§5.3). Level heads fail as policies because their errors compound over time, not because
their single choices are worse (§5.4). All critics overestimate, by 2 to 4 standard deviations of the true return in
typical states (§5.5).

## 2. Background

### 2.1 The Atari setting

The Arcade Learning Environment emulates the Atari 2600 console. It produces a 210 × 160 colour frame 60 times per
second and accepts one of 18 joystick inputs. The reward is the change in the game score. The agent does not see
every raw frame. It decides once every four frames ("frame skip") and the action is repeated in between. Each
processed frame is the pixel-wise maximum of the last two raw frames (which removes sprite flicker), converted to
grayscale and resized to 84 × 84. The network receives the last four processed frames as an 84 × 84 × 4 array, which
lets it see motion. One decision therefore covers 1/15 of a second of play.

```
emulator frames (210×160 colour, 60 per second)
   │  one decision per 4 frames; max over the last 2 frames; grayscale; resize to 84×84
   ▼
processed frame (84×84)  ──keep the last 4──▶  observation 84×84×4  ──▶  network
```

Two choices make the games harder and less predictable. With *sticky actions*, the console repeats the previous
action instead of the new one with probability 0.25 at every frame (Machado et al. 2018), so the agent cannot
memorise fixed input sequences. We use the *full action set* of 18 actions in every game, so that all games share
one output layout. Rewards are not clipped; games score on very different scales, so the agent rescales them per game
(§2.3). A lost life ends the bootstrapped return in training but does not end the game. Games are cut off after
27,000 decisions (30 minutes of play).

The **Atari-100k** benchmark (Kaiser et al. 2020) allows 100,000 decisions per game: 400,000 frames, or about two
hours of play. For comparison, the original DQN trained on 50 million frames per game, and the Stop Regressing
experiments on 200 million. Scores are reported as **human-normalised scores** (HNS): (agent − random) / (human −
random), so 0 is random play and 1 is the reference human. Across games we report the **interquartile mean** (IQM),
the mean of the middle 50 % of scores. It is less dominated by a few games with very large HNS than the mean, and
less noisy than the median (Agarwal et al. 2021).

### 2.2 From DQN to DrQ(ε)

DQN (Mnih et al. 2015) learns Q(s, a) for all actions with one network and acts greedily on it. It trains by temporal
difference learning: for a stored transition (s, a, r, s′), the target is r + γ max_a′ Q⁻(s′, a′), where Q⁻ is a
slowly updated copy of the network (the target network). Because the target uses the network's own prediction, the
method *bootstraps*. Transitions are stored in a replay buffer and sampled at random, which breaks the correlation
between consecutive frames. Exploration is ε-greedy: with probability ε the agent takes a random action.

```mermaid
flowchart LR
  E[game] -->|observation| A["act ε-greedily on Q(s,·)"]
  A -->|action| E
  E -->|"reward, next observation"| R[("replay buffer")]
  R -->|random batch| L["loss against target<br/>r + γ·Q⁻(s′, a′)"]
  L -->|gradient step| N[online network]
  N -->|slow copy| T[target network Q⁻]
  T --> L
  N --> A
```

Later work added refinements that our agent uses. Double Q-learning lets the online network choose the next action
and the target network value it, which reduces overestimation. Dueling heads split each output into a state value and
per-action advantages. Multi-step targets sum n real rewards before bootstrapping; we use n = 3.

DrQ (Kostrikov et al. 2021) adapts DQN to the 100k budget with image augmentation. Each observation in a batch is
padded by four pixels and randomly cropped back to 84 × 84, a random shift of up to four pixels. The value of a
state should not depend on such a shift, so the network learns to ignore it, which reduces overfitting to the few
frames it has seen. DrQ(ε) is DrQ with a short exploration schedule: ε falls from 1 to 0.01 over 5,000 steps after
1,600 warm-up steps, and evaluation uses ε = 0.001 (Agarwal et al. 2021).

### 2.3 BRC: one critic for many tasks

BRC ("Bigger, Regularized, Categorical"; Nauman et al. 2025) is a recipe for training one value network on many tasks.
Its three components are a large network (for Atari, an Impala encoder with 128, 256 and 256 channels, followed by a
LayerNorm, a 512-unit layer and dueling outputs), weight decay through AdamW, and a categorical critic trained with
cross-entropy over 101 atoms on [−10, 10], following C51. Two further mechanisms make multi-task training work. First,
each task's rewards are divided by a running estimate of that task's largest return, so every task's returns fit
inside the fixed range of atoms. Second, each task has a learned 32-dimensional embedding that is appended to the
image features, so the shared network knows which game it is playing.

BRC applies the recipe to DrQ(ε) on the 26 Atari-100k games. All games run in parallel and the network makes two
updates per round of steps across all games. A single network then reaches a mean HNS of 0.849, against 0.667 for
separate BRC networks per game and 0.465 for single-game DrQ.

### 2.4 The critic designs compared

All designs share the agent described in §3.1 and differ only in the critic's output head, its target and its loss.
Every head acts on its predicted mean, so a critic's distribution affects behaviour only through training. The target
is built from a window of three transitions: three rescaled rewards and the target network's prediction at the state
three steps later, for the action that the online network prefers there.

| design | what the head outputs | training target | loss |
|---|---|---|---|
| **HL-Gauss** (classification) | probabilities on 101 bins | the scalar 3-step target, smoothed into a Gaussian of 0.75 bin width | cross-entropy |
| **C51** (distributional) | probabilities on 101 atoms | the next state's predicted distribution, shifted by the rewards, scaled by γ³ and projected onto the atoms | cross-entropy |
| **Two-hot** (control) | as C51 | the scalar 3-step target, split between its two neighbouring atoms | cross-entropy |
| **QR** (distributional) | 200 quantiles | the next state's 200 quantiles, shifted and scaled | quantile Huber |
| **Preconditioned C51** | as C51 | as C51 | cross-entropy with a gradient that acts on cumulative probabilities (Kastner et al. 2025) |
| **PDC HL-Gauss + C51** | an HL-Gauss base head and 8 C51 level heads | base as HL-Gauss; level 1: the 1-step scalar target; level k: one reward plus level k−1's distribution at the next state | sum of nine cross-entropies |
| **PDC MSE + QR** | a scalar base head and 8 QR level heads | base: the scalar 3-step target; levels as above, with quantiles | squared error plus eight quantile Huber losses |

The difference between the three cross-entropy designs is easiest to see on one example. Suppose the scalar target
is 1.07 and the atoms are 0.2 apart:

```
two-hot:    probability 0.65 on the atom at 1.0 and 0.35 on the atom at 1.2; nothing else
HL-Gauss:   probability spread over about six bins around 1.07 (Gaussian, σ = 0.15)        ▁▃█▆▂▁
C51:        no single number; the next state's whole predicted histogram, for example a two-peaked one,
            is shifted by the rewards, shrunk by γ³, and each shifted atom's mass is split between its neighbours
```

Two-hot and HL-Gauss therefore ask the network to reproduce one number, while C51 carries the predicted distribution
forward through the Bellman update. C51 and two-hot share the atoms, the loss, the network and (in §5.2) the learning
rate. Their comparison isolates the effect of the distributional target.

In a PDC network, every level's target uses the base head's preferred action and ends in the base head's value. All
heads therefore estimate the same action values, those of the base head's greedy policy, but through different
numbers of explicit reward steps:

```
level 1  ←  r₀ + γ · (base value at the next state)                "one reward, then the base's value"
level 2  ←  r₀ + γ · (level 1's distribution at the next state)     "two rewards, then the base's value"
   ⋮
level 8  ←  r₀ + γ · (level 7's distribution at the next state)     "eight rewards, then the base's value"
```

The agent acts with the base head. The levels influence it only through their gradients on the shared network.

## 3. Methods

### 3.1 The agent

The agent is the DrQ(ε) + BRC agent described above, rebuilt from the BRC paper because its Atari code is not
public. Observations pass through the Impala encoder (6.2 million parameters), are concatenated with a 32-dimensional
task embedding normalised to unit length, and go through LayerNorm, a 512-unit dense layer, a second LayerNorm and a
ReLU. This 512-dimensional *torso* output feeds every head; each head is a dueling linear layer. Networks have 23 to
38 million parameters, depending on the heads.

```
84×84×4 observation → Impala encoder → 30,976 features ─┐
                          32-d task embedding (unit norm) ─┴→ LayerNorm → Dense 512 → LayerNorm → ReLU → torso (512)
                                                                                   torso → one dueling head per output
```

A run trains one network on all 26 games for 100,000 joint steps; a joint step is one decision in every game. After
1,600 joint steps of random play, the network makes two updates per joint step: 196,800 updates in total, each on a
batch of 256 transitions drawn evenly from the 26 games (nine per game, plus one more from 22 randomly chosen games).
Each game has its own replay buffer of 100,000 transitions. Rewards are rescaled per game so that returns lie within
about ±8, inside the ±10 range of the atoms; the margin absorbs later growth of the scale. Every observation in a
batch is randomly shifted. Optimisation uses AdamW (weight decay 10⁻⁴) and a target network that tracks the online
network with a Polyak rate of 0.005 per update. The discount is 0.99, and exploration follows the DrQ(ε) schedule.

Our agent departs from the published BRC agent in a few documented ways. Sticky actions are on, while DrQ(ε)'s
reference configuration turns them off and BRC does not state its setting. The task embedding is normalised in L2
rather than L1. The augmentation is a shift only, without DrQ(ε)'s small brightness noise. The batch is stratified
over games, which BRC does not specify. These choices make our games harder and our comparison with BRC's published
numbers approximate (§6.1). They apply equally to every critic we compare.

### 3.2 Learning-rate selection and final runs

Critics trained with different losses can need different learning rates, and an unfair choice can decide a
comparison. Each design was therefore trained once (seed 0) at three learning rates, 3 × 10⁻⁵, 10⁻⁴ and 3 × 10⁻⁴,
and the best was selected by the IQM of the training return over the last 10 % of training. A pre-set tie rule kept
10⁻⁴ unless another rate beat it by more than 0.0087 HNS. Because C51's best value lay at the edge of the grid, one
further C51 run at 10⁻³ was added; it scored lower. Only the learning rate was tuned; atom counts, quantile counts,
the number of levels and the HL-Gauss width stayed at their default values.

Five designs kept 10⁻⁴. C51 took 3 × 10⁻⁴ (training-return IQM 0.540, against 0.463 at 10⁻⁴). HL-Gauss was
insensitive to the learning rate (0.334 to 0.337 across the grid), as Stop Regressing also reported. The selection
seed was then set aside. The comparison uses three fresh seeds per design, each trained for 100,000 joint steps.

### 3.3 Evaluation and statistics

Every 25,000 joint steps, training pauses and the agent plays ten new games of each title with ε = 0.001 and sticky
actions on. Each game runs until game over or the 27,000-step limit; evaluation data never enter the replay buffer.
A title's score is the mean of its ten games. The main metric is the IQM of HNS over 26 titles and 3 seeds (78
values). Intervals are 95 % stratified bootstrap intervals that resample seeds within each title. For comparisons
between designs we report the difference in IQM with its interval and the number of titles in which one design scores
higher. For PDC networks, the final evaluation is repeated once with each level head acting.

### 3.4 Diagnostics

Five diagnostics probe what the critics learn. Each was specified, with the reading of its possible outcomes, before
its results were seen.

1. **Value error against rollouts.** For 100 states per title, visited by the network's own greedy policy, we play
   100 continuations from the saved emulator state until the first life loss or 500 steps. The discounted returns
   form a sample of the true return distribution under that policy. We compare each head's predicted distribution
   with this sample using the Wasserstein-1 distance (W1), which for a single number reduces to the mean absolute
   error. Because returns are rescaled per title, W1 is compared across networks as a ratio to the standard
   deviation of the true return.
2. **Calibration of level heads.** For each PDC level k, we check whether the observed k-step returns look like
   random draws from the head's predicted distribution. If they do, the predicted cumulative probabilities at the
   observed returns are uniform, and their Kolmogorov–Smirnov distance from uniform is near the value expected from
   sampling noise.
3. **Action values.** For 30 states per title, each of the 18 actions is taken first and the base policy continues
   (six rollouts per action). This measures the true Q(s, a) of the base policy for every action. We ask whether each
   head's preferred action is better than a random action, and how well its predicted values rank the actions.
4. **Head-follow rollouts.** From the same states, each head controls the entire rollout (eight rollouts per head,
   up to 500 steps or a life loss). This tests whether a head's weakness, if any, appears only when it acts for many
   steps in a row. A variant also counts how often the head changes its action.
5. **Representation.** On 100 states per title, we measure the effective rank of the 512 torso features (the number
   of singular directions needed to capture 99 % of their spectrum) and the fraction of dormant units, whose mean
   activity is below 2.5 % of the layer average.

### 3.5 Control experiments

Two control experiments test why C51 wins. **C51 at the shared learning rate** repeats the C51 runs at 10⁻⁴, the rate
of every other design, with three seeds. **Two-hot** replaces C51's distributional target with the two-hot encoding of
the scalar 3-step target, keeping C51's atoms, loss, network and the learning rate of 10⁻⁴. Before these runs we fixed
how their results would be read: if two-hot matched C51, the gain would come from the encoding and loss; if two-hot
matched HL-Gauss while C51 stayed ahead, the gain would come from the distributional backup; if C51 at 10⁻⁴ matched
HL-Gauss, the gain would come from the learning rate.

## 4. Verification

The agent was specified in writing before implementation and built with reference tests that compare each target and
loss with a slow, direct implementation. Independent reviews checked the code against the specification, the tests,
and the protocol against the BRC paper and the Atari-100k conventions; every finding of medium severity was fixed
before the main runs. Two independent audits of this report recomputed every reported score, interval and diagnostic
statistic from the stored evaluation files with separate code. They found one methodological defect in the analysis
of the control experiments (the bootstrap resampled two designs with shared random draws, which made their
difference intervals too narrow); it was fixed and all affected intervals were recomputed, with no change to any
conclusion. Raw rollout arrays and checkpoints, which remain on the compute cluster, were not re-audited.

## 5. Results

### 5.1 The tuned C51 critic scores highest

Table 1 gives the final scores. The tuned C51 critic is clearly best: its interval lies above every other design's,
and it beats each of them in 17 to 21 of the 26 titles. The HL-Gauss base with C51 levels is second. Preconditioned
C51, HL-Gauss and QR follow, and the squared-error base with QR levels is last.

**Table 1.** Evaluation HNS at 100,000 steps, IQM over 26 titles × 3 seeds, with 95 % intervals.

| design | learning rate | IQM [95 % interval] |
|---|---|---|
| C51 | 3 × 10⁻⁴ | **0.493** [0.439, 0.554] |
| PDC HL-Gauss + C51 (base head) | 10⁻⁴ | 0.377 [0.337, 0.420] |
| Preconditioned C51 | 10⁻⁴ | 0.334 [0.303, 0.370] |
| HL-Gauss | 10⁻⁴ | 0.276 [0.244, 0.306] |
| QR | 10⁻⁴ | 0.270 [0.226, 0.323] |
| PDC MSE + QR (base head) | 10⁻⁴ | 0.217 [0.174, 0.264] |

The remaining differences are smaller. HL-Gauss and QR are indistinguishable (difference +0.006 [−0.063, +0.063]).
Preconditioned C51 is above HL-Gauss by 0.059 [0.008, 0.113], an interval that only just excludes zero and should be
read as weak evidence given that fifteen pairwise comparisons were made without correction. Rankings by the training
return are similar at the top and bottom, but QR ranks higher on training return (0.326) than in evaluation (0.270).
Three seeds at 100,000 steps give wide intervals, so these smaller differences should be read with care.

**Learning curves.** Figures 1 and 2 show how each design reached its final score, with every seed drawn separately.
The ranking at 100,000 steps was not settled early. At 25,000 steps all designs except the squared-error PDC lie within
0.08 to 0.12 of each other, and C51's lead opens between 25,000 and 75,000 steps. The seeds of a design agree closely
for HL-Gauss, QR and preconditioned C51. They spread more for C51, whose seeds end at 0.45 to 0.52, and for the HL-Gauss
+ C51 PDC (0.34 to 0.45). Most designs were still improving at the end. Over the last 25,000 steps, training return
rose for every design, by 0.03 (QR) to 0.12 (C51). But HL-Gauss and preconditioned C51 had flattened
over the last 15,000 steps (training return about 0.26 and 0.33 from 85,000 steps on). QR's evaluation score fell
slightly from 0.29 at 75,000 steps to 0.27 at 100,000, although its training return kept rising. The ranking may
therefore change with longer training, and not necessarily in favour of the designs that lead now.

![Figure 1. Evaluation score during training. Each panel is one design. Thin lines: the three seeds (IQM over 26 games); thick line: pooled IQM over 26 games and three seeds, labelled at 100,000 steps. Evaluations every 25,000 steps.](figures-01/fig_eval_curves.svg)

![Figure 2. Training return during training, in windows of 5,000 steps (per game, the mean score of the training games that ended in the window; HNS; IQM over games). Thin lines: seeds; thick line: pooled IQM. The value at 100,000 steps covers only the last window, so it differs slightly from the last-10 % training score used for selection.](figures-01/fig_train_curves.svg)

The selection seed scored above the three-seed IQM for every design, by 0.02 to 0.11 (for example, C51 0.595 against
0.493). This is the expected optimism of selecting on a single run, and it is why the selection seed is excluded from
the comparison.

### 5.2 C51 wins because it backs up the full return distribution

C51 was the only design selected at the higher learning rate, so its lead in Table 1 could partly reflect tuning
rather than the critic. The two control experiments (§3.5) resolve this.

At the shared learning rate of 10⁻⁴, C51 still scores far above HL-Gauss: 0.441 [0.399, 0.480] against 0.276, a
difference of 0.166 [0.113, 0.216] that holds in 20 of 26 titles. Its own higher learning rate adds only 0.052
[−0.018, 0.125], which is not distinguishable from zero. About three quarters of C51's lead therefore remains when the
learning rates are equal.

The two-hot critic shares everything with C51 except the target: the same atoms, the same cross-entropy loss, the
same network and the same learning rate. Yet it scores no better than HL-Gauss, 0.291 [0.255, 0.331] against 0.276
(difference +0.015 [−0.032, 0.065]), and 0.150 [0.094, 0.202] below C51 (C51 higher in 21 of 26 titles). The same
pattern holds at every evaluation point: two-hot matches HL-Gauss at 50,000 and 75,000 steps, and C51 at the shared
learning rate leads both from 50,000 steps onward. Under the reading fixed before the runs, this outcome means that
the advantage comes from the distributional backup, not from the cross-entropy loss or the atom encoding. At 75,000
steps the higher learning rate added a measurable 0.072 [0.007, 0.143], which then shrank to the non-significant 0.052
at 100,000 steps.

Figure 3 shows the same comparison over time. From 50,000 steps on, both C51 configurations separate from the
scalar-target designs, while two-hot and HL-Gauss stay together at every evaluation point. One two-hot seed ends
higher than the others (0.36 against 0.26 and 0.28), which widens two-hot's interval at 100,000 steps but does not
bring it near C51.

![Figure 3. The control experiments over training. Thin lines: seeds; thick lines: pooled IQM. All designs at learning rate 10⁻⁴ except C51 at 3 × 10⁻⁴.](figures-01/fig_control_curves.svg)

**Table 2.** The control experiments at 100,000 steps (all at learning rate 10⁻⁴ except the first row).

| design | target | IQM [95 % interval] |
|---|---|---|
| C51, tuned learning rate (3 × 10⁻⁴) | distribution | 0.493 [0.436, 0.554] |
| C51 | distribution | 0.441 [0.399, 0.480] |
| Two-hot | scalar, on C51's atoms | 0.291 [0.255, 0.331] |
| HL-Gauss | scalar, Gaussian-smoothed | 0.276 [0.245, 0.306] |

The distributional backup also changes the shared representation. In both C51 configurations the torso is markedly
more compressed: its effective rank is 432 to 456 of 512, and 6 % to 16 % of its units are dormant. In HL-Gauss and
two-hot networks the effective rank is 496 to 497 and no unit is dormant. Two-hot, again, behaves like HL-Gauss and
not like C51. The compression therefore travels with the distributional target, as the score gain does. A related
difference, a halved feature norm, appears only in C51 at the higher learning rate and is a learning-rate effect. We
did not test whether compression causes the gain; it may be a by-product of the same training signal. What the data
do rule out is the idea that C51 helps by keeping more of the representation active.

### 5.3 Pseudo-distributional levels help an HL-Gauss base but not a squared-error base

The HL-Gauss base with C51 levels and the plain HL-Gauss critic differ only in the eight level heads, which send
their gradients into the shared network. The PDC network's base head scores 0.101 [0.055, 0.150] higher, in 18 of 26
titles. This is the study's only like-for-like test of pseudo-distributional levels, and it shows a clear benefit.
The benefit appears late in training: at 50,000 steps the difference was only 0.019 [−0.008, 0.052], and it grew to
0.072 at 75,000 steps. On the selection seed the two designs scored about the same, a reminder that a single run
carries little information. How the levels help is not established. They may act as an auxiliary prediction task, or
their extra gradients may change the effective step size of the shared layers; in this network the level gradients
are of the same order as the base's (1.6 times for level 1, falling to 0.3 times for level 8).

The squared-error base with QR levels behaves very differently, and it is the weakest design in the study. Here the
eight QR levels each send a gradient 33 to 40 times larger than the base's into the shared network. The quantile loss
also weights the 26 games very unevenly: the largest per-game loss of the acting head is 5,837 times the smallest,
against factors of 1.6 to 2.5 for the HL-Gauss and C51 designs. The acting base head is therefore served by a
representation shaped almost entirely by the levels. The value diagnostics agree with this picture: on the three
final networks, the base head's value error is 3.8 to 4.6 standard deviations of the true return, against 2.2 to 3.0
for the base heads of the HL-Gauss, C51 and HL-Gauss + C51 networks measured in the same way. These observations are
consistent with the levels dominating the shared network to the base head's cost, but the study contains no
squared-error critic without levels and no run with reweighted levels, so this explanation is not tested.

### 5.4 Level heads are poor policies because their errors compound

When the agent acts with a level head instead of the base head, its score falls. This holds for 47 of the 48
level heads across both PDC designs. For the HL-Gauss + C51 design it is pronounced: the base scores 0.377, the
best level 0.272 and the worst, level 1, 0.185; the base's interval lies above every level's. Level 1 is the weakest
level head in every seed. An extra fourth seed repeated the pattern, with all eight levels below the base.

Because every head of a PDC network estimates the same action values (§2.4), there were three plausible explanations:
(a) a level ranks the actions of a state worse than the base; (b) a level's error grows with its horizon k; or (c) a
level's small errors accumulate when it acts for many steps. We tested each in turn.

**Single decisions are not worse.** For each state we measured the true value of all 18 actions under the base
policy (§3.4, item 3). Level heads disagree with the base on the best action in about two of every three states, yet
their chosen actions are worth the same: the difference in true value between the base's choice and a level's choice
is −0.006 to +0.001 on average, with a standard error of about 0.05. Explanation (a) is therefore rejected. A
measurement check confirmed that this test has power: about 69 % of the measured variation across actions is real
signal rather than rollout noise, and two independent halves of the rollouts agree on the ranking of actions.

**Error growth with k does not explain it.** Level 1 has the smallest error against its own target of all levels
(W1 about 0.17, against about 0.30 for level 4 and 0.40 for level 8), yet it acts worst. Explanation (b) is
therefore rejected as the cause.

**The weakness builds up over sequences of steps.** When each head controls an entire rollout from the same states,
the levels earn less than the base. Level 1 loses most, about 0.23 to 0.25 of normalised return per state compared
with the base, and does worse in 21 or 22 of 26 titles in every seed. Its rollouts are also the shortest (174 to 207
steps against 222 to 234 for the base), because it loses lives sooner. Every level's average return is below the
base's in every seed. This short test reproduces the ordering of the full evaluation: across the 24 level heads, the
loss in head-follow rollouts and the loss in evaluation score have a rank correlation of 0.76. Explanation (c) is
supported.

Why errors compound is only partly explained. Level heads predict smaller gaps between their best and second-best
actions than the base (about 0.010 against 0.016), so their choices can flip with small changes in the input. Level 1
does change its action more often than the base (by 3.2 percentage points on a base rate of 31.7 % of steps; more
often in 21 of 26 titles), and level 2 slightly more often. But levels 6 to 8 lose return without switching more. A
remaining hypothesis is that a level, acting on its own, drives the game into states that the base rarely visits. All
heads learn only from the base's experience, so such states are poorly trained for every head; this was not tested.

### 5.5 All critics overestimate, and none ranks single actions well

Every critic overestimates the value of the states it visits. During evaluation, the predicted value of the chosen
action exceeds the return that actually followed in 24 to 26 of 26 titles for every run. The median overestimate lies
between 0.5 and 1.9 normalised units, smallest for the HL-Gauss + C51 design and largest for preconditioned C51 and
QR. The bias does not grow during training: it falls for the four single-head designs and stays flat for the two PDC
designs. It varies considerably between titles, and it is not related to a title's score (rank correlations −0.07 to
+0.31, none significant). A pre-specified rule called for considering pessimistic value estimates if the bias was
uneven across games or grew over time. The bias is uneven, so that condition is met, though "uneven" had no threshold
fixed in advance. We did not add pessimism, which would be a new experiment.

The rollout diagnostic confirms the overestimate with an independent method and shows that it dominates the error.
For every acting head, the mean error accounts for 91 % to 99 % of the W1 distance to the true return distribution,
and the typical error is 2.5 to 4.1 standard deviations of the true return. The shape of the predicted distribution
matters little next to this shift: the two C51 critics predict too much spread, and HL-Gauss and QR slightly too
little. At 100,000 steps, a per-state distributional error therefore mostly ranks critics by their bias. Errors also
vary widely between states within a title (the 90th-percentile state has three to six times the error of the 10th).
These per-state measurements on the selection seed were repeated on the final networks of three designs with the same
result: an overestimate in 25 or 26 of 26 titles and errors of 2.2 to 3.0 standard deviations for the HL-Gauss, C51 and
HL-Gauss + C51 base heads.

The action-value check adds a further, more surprising result: no network ranks the 18 actions of a single state
well. Even for the best network, C51, the action it prefers is worth only 0.005 to 0.018 more than a random action,
and the rank correlation between predicted and true action values is at most about 0.06. HL-Gauss and two-hot are no
better. Yet these networks play far better than random. A single deviation from the policy matters little in most
Atari states, because the policy recovers on the next step; what distinguishes a good policy is its behaviour over
many steps. Single-step action ranking therefore does not separate strong from weak critics in this setting, which is
consistent with the compounding effect found for the level heads.

**What the pseudo-distributional levels learn.** The level heads do learn their intended targets. Each level is 2 to
10 times closer to its own k-step target than to the full return, so the levels learn horizon-limited returns rather
than the full return. Their accuracy declines steadily with k: by level 8 the error against the own target is 2.4
times level 1's for the C51 levels and 2.6 times for the QR levels. The final networks repeat this (2.3 to 2.5 for the
C51 levels in seeds 1–3; 2.8 for the QR levels in seed 1). The two kinds of level fail differently. C51 levels err mainly by predicting too much
spread, as the one-dimensional experiments of Phase 1 also found. QR levels err mainly by a shift of the mean. In the
calibration test, the C51 levels are closer to calibrated (1.2 to 1.9 times the noise level) than the QR levels (3.2 to
5.8 times), and the QR levels overestimate their targets more as k grows. These measurements have two caveats. The
own target contains the base head's value, which is itself biased upward, so "accurate" means accurate against that
target. And at high levels few probe windows match the current policy, so levels 5 to 8 are measured on fewer,
probably easier, titles.

## 6. Relation to prior work

### 6.1 BRC

Our C51 critic at the shared learning rate is the closest of our designs to BRC's own Atari agent: the same games,
encoder, torso, embedding size, atoms, batch size, replay size, update rate, n-step, discount, target update,
exploration and learning rate. Its mean HNS is 0.738 (0.807 for the tuned C51), against BRC's 0.849; by IQM ours is
0.441 against 0.392 computed from BRC's per-game table. The agreement is reasonable, but it is not a controlled
comparison. Our games use sticky actions, and BRC's reference DrQ(ε) configuration does not, which makes our setting
harder. BRC does not state its evaluation protocol or its sticky-action setting. Smaller differences remain in the
embedding normalisation, the augmentation, the batch composition and the handling of truncated episodes. BRC also
averages more seeds per method.

### 6.2 Stop Regressing

Stop Regressing found HL-Gauss better than C51 and two-hot in online single-game Atari, and concluded that C51's
benefit lies mainly in its cross-entropy loss rather than in modelling the distribution. Our results point the other
way: C51 is clearly better than HL-Gauss, and a two-hot control with C51's loss but a scalar target does not reproduce
C51's gain. The two studies do not contradict each other, because their settings differ in almost every respect that
could matter. Stop Regressing trains one network per game for 200 million frames, 500 times our budget. It uses the
small Nature DQN network, one-step targets, batches of 32, 51 atoms, hard target updates and clipped rewards. We train
one network for 26 games from 400,000 frames each, with an Impala network of over 20 million parameters, three-step
targets and BRC's per-game reward rescaling. Its two multi-task experiments are also unlike ours: one trains on
variants of a single game with an actor-critic method and compares HL-Gauss only with squared error; the other is
offline training on 40 games from fixed datasets. Neither is online multi-game training from scratch.

Stop Regressing attributes HL-Gauss's advantage partly to robustness against noisy targets; with sticky actions off,
HL-Gauss lost its edge over squared error. Our agents, at 400,000 frames, are limited more by how quickly they can
learn from little data than by overfitting a noisy target, and a richer target may help most in that regime. Both
studies agree that HL-Gauss is insensitive to the learning rate. On representations, Stop Regressing finds that
cross-entropy critics give features that support better linear re-learning, whereas we find C51's features more
compressed than HL-Gauss's. These measure different properties and are not in conflict.

### 6.3 The earlier single-game study

An earlier study in this project trained single-game DQN agents on four games. There, HL-Gauss beat squared error only
at its own learning rate, C51 levels harmed a squared-error base, QR levels helped it, and on an HL-Gauss base C51
levels beat QR levels. The present study confirms the importance of matching learning rates and finds C51 levels
helpful on an HL-Gauss base. It cannot test the effect of QR levels on a squared-error base, because it has no
squared-error critic without levels.

## 7. Limitations

The comparison rests on three seeds per design at 100,000 steps, so intervals are wide, and fifteen pairwise
comparisons were made without correction for multiplicity. Most learning curves were still rising at the end of
training, while HL-Gauss and preconditioned C51 had flattened and QR's evaluation score had dipped, so the ranking may
change with longer training. Only the learning rate was tuned, each value from a single
seed, under the assumption that it interacts weakly with the other settings; the tie margin came from a different,
earlier setting.

The agent is a reconstruction of BRC from its paper, with sticky actions that BRC's reference configuration omits;
comparisons with published scores are approximate. The study has no squared-error critic without levels, so the
effect of QR levels on such a base is not isolated.

The rollout diagnostics estimate the true return from 100 rollouts per state under the network's own greedy policy,
truncated at 500 steps or the first life loss. At this sample size the estimate resolves the large mean shifts we
report but not fine differences in distributional shape. States come from the greedy policy rather than the training
distribution. The level heads' targets contain the biased base value. The calibration test has few matching windows
at high levels. Several diagnostics were run on one network per design (the selection seed) and repeated on final
networks only for the HL-Gauss, C51 and PDC designs. The task embeddings were logged but not analysed.

## 8. Conclusions

In a single agent that learns 26 Atari games from 100,000 decisions each, the C51 critic is the strongest design we
tested, and the reason is its distributional backup. The advantage survives equal learning rates and vanishes when the
distributional target is replaced by a scalar target on the same atoms with the same loss. This is the reverse of the
attribution made for single-game Atari at 500 times the data. It suggests that the value of distributional targets
depends on the regime, and may be largest when data are scarce and many tasks share one network. The distributional
target also leaves a distinctive mark on the shared representation, which becomes lower-rank and partly dormant.

Pseudo-distributional levels are not a uniform improvement. On an HL-Gauss base they add a substantial, late-emerging
gain. On a squared-error base, quantile levels dominate the shared gradient and coincide with the weakest agent. As
policies, level heads fail through compounding rather than through worse individual choices. This distinction is
invisible to one-step diagnostics.

All critics overestimate their values by several standard deviations of the true return, and none ranks individual
actions much better than chance. Per-state value accuracy is therefore a poor predictor of performance here: what
separates the designs shows up only over sequences of decisions and in the score itself.

Several questions remain open. Does compression of the representation cause C51's gain, or merely accompany it? Do
QR levels harm a squared-error base, as the gradient evidence suggests? Why do level heads drift into failure: by
visiting unfamiliar states, or by some other mechanism? Would pessimistic value estimates help, given the uneven
overestimation? And does the ranking hold beyond 100,000 steps, where most designs are still improving?

## 9. Addendum: training to 500,000 steps, and a control without sticky actions

*Added 2026-11-26. The runs in this section ended between 2026-11-25 22:00 and 2026-11-26 04:45 EST.*

**Main result.** With five times the training data, C51 still leads HL-Gauss, and its lead grows. The lead also
holds when sticky actions are off. The PDC levels keep their gain over plain HL-Gauss, but this gain does not grow,
and PDC falls further behind C51. These results come from two seeds per design (one seed without sticky actions),
so they describe these runs and do not test significance.

### 9.1 What we ran

We continued three designs from their 100,000-step checkpoints to 500,000 steps, with sticky actions on as in §3:

| design | seeds | note |
|---|---|---|
| C51 at learning rate 10⁻⁴ | 1, 2 | the control of §5.2; equal learning rate to HL-Gauss |
| HL-Gauss | 1, 2 | as in §5.1 |
| PDC HL-Gauss + C51 | 1, 3 | the two best of four seeds at 100k (see 9.3) |

We also trained C51 (10⁻⁴) and HL-Gauss from scratch to 500,000 steps with sticky actions off (repeat probability 0)
and up to 30 random no-op actions at the start of each game. This setting is closer to BRC's reference configuration
(§6.1). Each design has one seed (seed 1).

The agent evaluated every 50,000 steps, as in §3.3 (ten games per title, ε = 0.001). At 500,000 steps the PDC runs
also evaluated each level head on its own. Scores are HNS IQM over the 26 games. "Pooled" means the IQM over 26
games × 2 seeds, as in §5. A single evaluation of one run can move by 0.1 or more between neighbouring points (for
example, PDC seed 1: 0.698 at 450k, 0.571 at 500k). We therefore also give the mean of the 450k and 500k evaluations.

![Figure 4. Evaluation score to 500,000 steps. Left: sticky actions on, continued from the 100k checkpoints; thin lines are seeds, thick lines the pooled IQM over 26 games × 2 seeds. Right: sticky actions off, one seed per design, trained from scratch. Evaluations every 50,000 steps.](figures-01/fig_h7_curves.svg)

### 9.2 C51's lead over HL-Gauss grows with more data

| C51 − HL-Gauss | 100k | 200k | 300k | 400k | 500k | mean of 450k and 500k |
|---|---|---|---|---|---|---|
| seed 1 | +0.213 | +0.256 | +0.175 | +0.328 | +0.286 | +0.340 |
| seed 2 | +0.100 | +0.163 | +0.314 | +0.420 | +0.393 | +0.399 |
| pooled | +0.161 | +0.198 | +0.235 | +0.373 | +0.344 | +0.367 |

In both seeds the gap at 400k and 500k is larger than at 100k. At 500k the pooled scores are 0.859 for C51 and 0.515
for HL-Gauss. HL-Gauss improves slowly after 350k; C51 keeps rising to 450k.

§8 suggested that the value of distributional targets may be largest when data are scarce. This result does not
support that idea: in this range of data, the advantage does not shrink as data grow.

### 9.3 PDC keeps its gain over HL-Gauss, but the gain does not grow

| PDC − HL-Gauss | 100k | 200k | 300k | 400k | 500k | mean of 450k and 500k |
|---|---|---|---|---|---|---|
| pooled | +0.125 | +0.171 | +0.182 | +0.144 | +0.134 | +0.149 |
| mean of the seed IQMs | +0.128 | +0.165 | +0.189 | +0.163 | +0.181 | +0.177 |

The gap is about the same at 500k as at 100k: it holds. It does not grow as C51's lead does. Pooled PDC scores
0.649 at 500k, so C51's lead over PDC grows from +0.036 at 100k to +0.210 at 500k.

**Selection bias.** We continued PDC seeds 1 and 3, the two highest of four seeds at 100k (0.375 and 0.446; seeds 2
and 4: 0.344 and 0.355). HL-Gauss and C51 seeds 1 and 2 were not chosen by score. With all four PDC seeds and all
five HL-Gauss seeds, the gap at 100k is +0.090 (mean of seed IQMs), not +0.128. The continued PDC runs therefore
start with an advantage that is partly due to selection. The two PDC seeds also differ a lot from each other (0.571
and 0.835 at 500k).

### 9.4 Level heads remain poor policies at 500k

| acting head | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | base |
|---|---|---|---|---|---|---|---|---|---|
| seed 1 | 0.281 | 0.445 | 0.483 | 0.487 | 0.524 | 0.522 | 0.493 | 0.539 | 0.571 |
| seed 3 | 0.318 | 0.532 | 0.555 | 0.558 | 0.539 | 0.628 | 0.582 | 0.585 | 0.835 |
| pooled | 0.293 | 0.481 | 0.511 | 0.510 | 0.525 | 0.563 | 0.526 | 0.550 | 0.649 |

All 16 level heads score below their base, and level 1 is the weakest head in both seeds. This repeats the pattern
of §5.4 at 100k (base 0.377, best level 0.272, level 1 0.185). The gap between the base and the best level is
similar: 0.105 at 100k, 0.086 at 500k (pooled).

### 9.5 Without sticky actions, C51 still leads

| sticky actions off, seed 1 | 100k | 200k | 300k | 400k | 500k | mean of 450k and 500k |
|---|---|---|---|---|---|---|
| C51 | 0.366 | 0.670 | 0.830 | 0.929 | 0.961 | 0.909 |
| HL-Gauss | 0.280 | 0.452 | 0.536 | 0.504 | 0.566 | 0.537 |
| C51 − HL-Gauss | +0.086 | +0.218 | +0.294 | +0.425 | +0.394 | +0.372 |

The rule fixed before the runs was: C51 clearly above HL-Gauss (a gap of about 0.1 or more) means that C51's
advantage does not depend on random (stochastic) game dynamics. The gap is +0.394 at 500k and +0.372 on the
two-point mean, so C51's advantage does not need sticky actions. Stop Regressing's explanation for HL-Gauss (robustness
to noisy targets, §6.2) therefore does not reverse the ranking here. Compare these scores only with each other: the
setting differs from §5.

### 9.6 What this changes

- §7 said the ranking might change with longer training. For C51 against HL-Gauss it does not change up to
  500,000 steps; the gap grows.
- §8 linked C51's advantage to data scarcity. These runs do not support that link up to 5× the data.
- The PDC gain over HL-Gauss holds but does not grow. It may be smaller than it looks because of seed selection.
- The analysis script is `research-artifacts/scripts/h7_addendum.py`. It recomputes every score from the raw game
  returns; all 80 evaluations and 16 head scores match the stored values (largest difference 5 × 10⁻⁶).

## Appendix A. Learning-rate grid (selection seed, training-return IQM)

| design | 3 × 10⁻⁵ | 10⁻⁴ | 3 × 10⁻⁴ | 10⁻³ | selected |
|---|---|---|---|---|---|
| HL-Gauss | 0.337 | 0.334 | 0.337 | — | 10⁻⁴ (tie rule) |
| C51 | 0.373 | 0.463 | 0.540 | 0.318 | 3 × 10⁻⁴ |
| QR | 0.370 | 0.381 | 0.324 | — | 10⁻⁴ |
| Preconditioned C51 | 0.290 | 0.381 | 0.283 | — | 10⁻⁴ |
| PDC HL-Gauss + C51 | 0.308 | 0.422 | 0.306 | — | 10⁻⁴ |
| PDC MSE + QR | 0.239 | 0.262 | 0.157 | — | 10⁻⁴ |

## Appendix B. Scores per seed and per acting head

Evaluation IQM at 100,000 steps for seeds 1, 2 and 3: C51 0.452, 0.522, 0.524; PDC HL-Gauss + C51 (base) 0.375, 0.344,
0.446; preconditioned C51 0.322, 0.374, 0.347; HL-Gauss 0.263, 0.302, 0.290; QR 0.274, 0.279, 0.285; PDC MSE + QR
(base) 0.269, 0.201, 0.219; C51 at 10⁻⁴ 0.475, 0.402, 0.461; two-hot 0.260, 0.275, 0.359. Extra fourth and fifth
seeds, run where compute allowed and not used in the comparison, fell within or near these ranges (HL-Gauss 0.319 and
0.275; preconditioned C51 0.306; QR 0.308; C51 0.617; PDC HL-Gauss + C51 0.355).

Acting with each head of the PDC networks (pooled IQM over seeds 1–3): for HL-Gauss + C51, base 0.377 [0.337, 0.420],
best level (level 7) 0.272 [0.220, 0.324], worst level (level 1) 0.185 [0.165, 0.207]; for MSE + QR, base 0.217
[0.175, 0.265], best level (level 7) 0.193 [0.155, 0.242], worst level (level 3) 0.162 [0.127, 0.209]. For the
MSE + QR design every level's interval overlaps the base's, but 23 of 24 level scores are lower than the base of the
same run; the exception exceeds it by 0.0001.

## Appendix C. Agent settings compared with DQN, DrQ(ε) and BRC

| setting | DQN (2015) | DrQ(ε) | BRC (Atari) | this study |
|---|---|---|---|---|
| tasks per network | 1 | 1 | 26 | 26 |
| frames per game | 50 million | 400,000 | 100,000 steps | 400,000 |
| sticky actions | no | no | not stated | 0.25 |
| action set | minimal | minimal | full (18) | full (18) |
| reward clipping | yes | yes | no; per-task rescaling | no; per-game rescaling |
| encoder | 3 convolutional layers | as DQN | Impala (128, 256, 256) | Impala (128, 256, 256) |
| task embedding | — | — | 32-d, L1 norm 1 | 32-d, L2 norm 1 |
| critic | regression | regression | C51, 101 atoms | per design (§2.4) |
| n-step | 1 | 10 | 3 | 3 (PDC levels 1) |
| target network | copied every 10,000 updates | — | Polyak 0.005 per update | Polyak 0.005 per update |
| replay | 1 million | 100,000 | 100,000 per task | 100,000 per game |
| batch | 32 | 32 | 256 | 256, stratified by game |
| updates per step | 1 per 4 steps | 1 | 2 | 2 per joint step |
| optimiser | RMSProp | Adam | AdamW | AdamW |
| learning rate | 2.5 × 10⁻⁴ | 10⁻⁴ | 10⁻⁴ | tuned per design |
| augmentation | none | shift and brightness | yes | shift |
| exploration | ε 1 → 0.1 over 1M frames | ε 1 → 0.01 over 5,000 steps | as DrQ(ε) | as DrQ(ε) |
| evaluation ε | 0.05 | 0.001 | not stated | 0.001 |

## References

Agarwal et al. (2021). Deep reinforcement learning at the edge of the statistical precipice. NeurIPS.
Bellemare, Dabney and Munos (2017). A distributional perspective on reinforcement learning. ICML.
Farebrother et al. (2024). Stop regressing: Training value functions via classification for scalable deep RL. ICML.
Kaiser et al. (2020). Model-based reinforcement learning for Atari. ICLR.
Kastner et al. (2025). Categorical distributional reinforcement learning with Kullback-Leibler divergence. PMLR 267.
Kostrikov, Yarats and Fergus (2021). Image augmentation is all you need: Regularizing deep RL from pixels. ICLR.
Machado et al. (2018). Revisiting the Arcade Learning Environment. JAIR.
Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature.
Nauman et al. (2025). Bigger, regularized, categorical: High-capacity value functions are efficient multi-task
learners. arXiv:2505.23150.

*The full experiment record (run lists, intermediate analyses, audit trails and decision log) is kept separately in
`research-artifacts/01-experiment-record.md`.*
