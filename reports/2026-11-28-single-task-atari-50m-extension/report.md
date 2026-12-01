# Distributional value learning on Atari at 50M steps: C51, HL-Gauss and PDC with rescaled raw rewards, LayerNorm, and upper-tail exploration

**Status: preliminary.** This report covers the 64 of 160 planned runs that have finished. They comprise all 48
mean-behavior controls on four games (Breakout, Qbert, Seaquest, Asterix) and the 16 upper-tail runs with the
standard ("plain") network. The 16 upper-tail runs with the LayerNorm network are still training, and the study's
four additional games have not started. Every result below is therefore limited to four games and two training seeds
per condition. The report has not been externally reviewed. Per-run tables, the full comparator material and the
reproduction details are in the appendix ([report_appendix.md](report_appendix.md)).

## Summary

We trained three distributional value learners for 50 million agent steps (200 million frames) per game: C51,
HL-Gauss, and PDC, a hybrid with an HL-Gauss acting head and eight auxiliary C51 heads. Game rewards keep their
natural magnitudes and are divided by a running scale instead of being clipped. We asked three questions. How do the
methods compare under this reward treatment? Does a LayerNorm network change the comparison? Does an exploration
policy that favors actions with a high upper tail of the predicted return distribution help the agent learn a better
policy?

1. **With the plain network, HL-Gauss is the strongest method and PDC the weakest, but the margins are
   game-specific.** Four of twelve per-game final-score comparisons hold for both seeds and both evaluation modes,
   and all four favor HL-Gauss. Over the whole learning curve, PDC is also consistently behind C51 on three games. The
   interquartile mean (IQM) of human-normalized score (HNS) is 0.65 for HL-Gauss, 0.48 for C51 and 0.35 for PDC.
2. **LayerNorm raises scores substantially and reverses the method order.** At the primary evaluation setting, all 24
   seed-matched runs score higher with LayerNorm (by factors of 1.1 to 7.8); under the secondary setting, 22 of 24 do.
   The IQMs become 2.32 (C51), 1.77 (HL-Gauss) and 1.19 (PDC), and C51 is now consistently above PDC on three games.
   No ranking of the three methods holds for both networks.
3. **Upper-tail exploration does not consistently change the final score of either method.** No game shows the same
   direction of effect for both seeds under both evaluation modes, and the IQMs move little. Over the course of
   training the picture is mixed. C51 learned Qbert faster and ended higher on average in both seeds. On Breakout,
   both methods ended slightly lower on average. PDC learned Seaquest worse.
4. **The upper-tail bonus lowers PDC's returns during training.** Upper-tail PDC earns less than mean-behavior PDC
   during training on all four games. A rough measure of how many distinct screens the agents see rises with the
   bonus in only 4 of 16 matched pairs. The data therefore give no sign that the bonus collected more useful
   experience.
5. **A single 50M snapshot is a noisy summary.** Some runs swing widely between neighbouring evaluations, so we report
   learning-curve areas and late-training averages beside final scores.
6. **Our plain C51 scores far below published C51 baselines with the same hyperparameters; our LayerNorm C51 is in
   their range.** On training returns, plain C51 reaches 8–47% of the Dopamine and "Stop Regressing" C51 scores on
   Breakout, Qbert and Asterix. LayerNorm C51 exceeds them on Qbert and Asterix and falls short on Breakout. None of these
   comparisons identifies a cause, because reward treatment, implementation and the number of runs differ, and no
   clipped-reward control was run.

With two training seeds, none of these statements is a significance test. *Consistent* means the same direction for
both seeds under both evaluation modes (Section 2.5).

## 1. Research questions and motivation

Most deep reinforcement learning on Atari clips every reward to [−1, 1]. Clipping lets one set of hyperparameters work
across games, but it discards the size of rewards: a 10-point and a 1,000-point event look the same. This study
keeps reward magnitudes and instead divides rewards by a running scale, so that returns stay inside the fixed value
range of the distributional methods. It extends an earlier 10-million-step study of C51 and HL-Gauss under this
reward treatment to 50 million steps, adds PDC, and adds two interventions.

- **Q1. Method comparison.** C51 learns a full return distribution through a recursive distributional target.
  HL-Gauss learns only the mean value, but trains it as a classification problem, which has been reported to make
  value learning more stable and scalable. PDC tests a middle ground. Its acting head is HL-Gauss, and eight
  auxiliary C51 heads learn the distributions of 1- to 8-step returns on the shared network. The hypothesis is that
  these finite-horizon distributional targets give the shared network useful extra training signal without the
  compounding error of a fully recursive distribution. Q1 asks how the three methods compare.
- **Q2. Normalization.** LayerNorm has been reported to stabilize value learning in deep RL. Does adding it to the
  network change the relative performance of the three methods? This is a single architectural intervention within
  the same recipe, not a reproduction of any published agent.
- **Q3. Exploration.** A distributional critic predicts how variable the return of each action is. An agent that
  prefers actions whose upper tail is high might try promising but uncertain options more often and so collect more
  informative experience. Q3 asks whether choosing training actions by the mean of the upper half of the predicted
  return distribution improves the mean-value policy that is evaluated. It also asks whether PDC's finite-horizon
  heads give a different exploration benefit from C51's recursive distribution.

The comparisons by game, seed and evaluation mode, and the consistency rule, were fixed in an analysis plan before any
comparative result was read. The IQM summaries across games, and the PDC − C51 architecture contrast in Section 3.2,
were added after results were available. They are secondary, post-hoc summaries; the IQMs come with a caveat (Section
2.5).

## 2. Methods

### 2.1 Environment and training

All runs use the Arcade Learning Environment with the minimal action set, a frame skip of 4, sticky actions with
probability 0.25 during training, no no-op starts, and a cap of 27,000 agent steps (108,000 frames) per episode. A
lost life does not end the episode. Each run trains for 50 million agent steps. Learning starts once the replay
buffer holds 20,000 transitions; these warm-up steps count toward the 50 million.

All methods share one recipe: the convolutional network of Mnih et al. (2015); Adam with learning rate 2.5 × 10⁻⁴ and
ε = 3.125 × 10⁻⁴; a uniform replay buffer of one million transitions; batches of 32; one update every 4 agent steps;
a target network copied every 8,000 agent steps; one-step targets with discount 0.99; and ε-greedy exploration that
decays linearly to ε = 0.01 over the first 250,000 steps. These values are those of Dopamine's C51 configuration.

**Reward treatment.** Each reward is multiplied by α = 8/D, where D is the largest absolute discounted return of any
trajectory suffix seen so far in training (at least 1). D never decreases. In most runs it grows quickly in the first 5–15M steps
and afterwards changes only occasionally; in a few runs it keeps rising late in training (plain C51 Seaquest seed 1 grows
from about 130 to 2,000 between 10M and 50M). The two seeds of one condition can end with
different values of D, so they train on differently scaled targets late in training.

### 2.2 The three methods

- **C51** represents the return distribution with 51 fixed atoms on [−10, 10] and trains it with the projected
  distributional Bellman target.
- **HL-Gauss** encodes the scalar target r + γ·Q(s′, a′) as a Gaussian histogram over 51 bins on [−10, 10] (smoothing
  width 0.75 bin) and trains the network with cross-entropy. The value estimate is the mean of the predicted histogram.
- **PDC** has an HL-Gauss base head and eight C51 heads on one shared network. The base head chooses all actions.
  Head k is trained toward the distribution of the k-step return followed by a mean-value bootstrap: head 1 learns
  the projected scalar target, and head k bootstraps from head k−1 of the target network. All heads use the action
  that is greedy for the target network's base head. The nine losses are summed with equal weight. Each head's loss
  trains only that head and the shared layers.

### 2.3 LayerNorm network

The LayerNorm variant adds one LayerNorm layer after each of the four hidden layers (three convolutions and the
512-unit dense layer), before the ReLU. Nothing else changes.

### 2.4 Upper-tail behavior policy

In an upper-tail run, only the greedy training actions change. With probability ε the agent still acts randomly.
Otherwise it picks the action with the highest score S instead of the highest mean value. S is the mean value plus β
times an upper-tail premium, with β = 1. The premium is U₀.₅ − μ, where U₀.₅ is the mean of the upper half of the
probability mass of a predicted return distribution and μ is its mean:

- C51: S = μ(Z) + (U₀.₅(Z) − μ(Z)) = U₀.₅(Z), using the C51 distribution Z.
- PDC: S = Q₀ + U₀.₅(Z₄) − μ(Z₄), the base-head mean plus the premium of head 4's distribution.

Targets, losses and evaluation are exactly those of the mean-behavior run. Each upper-tail run shares its initial
network parameters, training environment seed and evaluation seeds with the mean-behavior run of the same game,
method, network and seed, so the two form a matched pair. The settings (β = 1, the upper half, PDC head 4) were fixed
in advance and not tuned.

### 2.5 Evaluation and summary measures

Evaluation always uses the greedy policy on the mean value with ε = 0.001, under two settings: sticky actions 0.25 (the
primary setting, matching training) and sticky actions 0 (secondary). There are 74 evaluation points per run. Each
point has 10 episodes, except 100 episodes at 10M and at 50M. We report:

- the **final score**, the mean return of the 100 episodes at 50M;
- the **learning-curve area**, the area under the evaluation curve divided by the step span, which also credits
  early learning;
- the **late-training mean**, the average of the last 20 evaluation points (45.25M–50M), which is less sensitive to a
  single snapshot.

**Consistency.** The unit of replication is the training seed; there are two per condition. Evaluation episodes are
repeated measurements of one trained agent, not extra seeds. Two seeds cannot support confidence intervals or
significance tests. We therefore call a difference *consistent* when it has the same sign for both seeds under both
evaluation settings. This is a descriptive filter, not a statistical test. A consistent label can rest on one sign
that is well inside episode noise; for example, LayerNorm PDC is below C51 on Seaquest in seed 1 at sticky 0 by only 69
points on scores near 9,400. Such borderline cases are pointed out where they matter.

**Episode cap.** Episodes end at 27,000 agent steps. Some final evaluations, mostly on Breakout, contain episodes that
reach this cap, usually with a low score. In 15 of the 64 runs at least one final-evaluation episode is truncated, and in
the worst case 30 of 100 are, which lowers those Breakout means. Truncated episodes are scored as recorded, as the protocol
prescribes.

**Seeds.** Each condition has two seeds by design. A third seed was planned at first; the change of scope that added
the LayerNorm network cancelled it before any seed-3 run started.

**Human-normalized score and IQM.** HNS = (score − random) / (human − random), unclipped, with the reference values of
DQN Zoo. The IQM of a condition sorts its eight run scores (four games × two seeds), drops the two lowest and two
highest, and averages the remaining four. Two cautions apply. First, Seaquest's human reference (42,055) is far above
any of our scores, so every Seaquest run has HNS below 0.25. In seven of the eight conditions both Seaquest runs fall
among the two lowest values and are dropped, so the IQMs mostly reflect Qbert, Asterix and Breakout. Second, the
reference was measured with no-op starts and no sticky actions, so our HNS values at sticky 0.25 are not directly
comparable with published HNS values.

**Consistency across measures.** The analysis plan treats the final score and the curve area as primary outcomes. We
report final-score consistency in the main text and give the consistency of all three measures for every comparison in
appendix A.2c.

**Run origin.** The plain C51 and HL-Gauss runs continue the earlier study's runs from their 10M checkpoints, with
identical settings and an exact restore. All PDC, LayerNorm and upper-tail runs were trained from step 0 here.

## 3. Results

### 3.1 Mean-behavior controls with the plain network

![Evaluation curves, plain network](figures/curves_eval_plain_mean_sticky025.png)

*Figure 1. Mean-policy evaluation return with the plain network, sticky 0.25. Thin lines: seeds 1 and 2; thick line:
their mean. The dotted line at 10M marks where the C51 and HL-Gauss runs continue from the earlier study.*

HL-Gauss is the strongest method with the plain network. Four of the twelve per-game method comparisons are
consistent, and all four favor HL-Gauss: over C51 on Qbert and Seaquest, and over PDC on Qbert and Breakout. The
learning-curve areas and late-training means agree in sign in all four cases. C51 and PDC have no consistent order in
final score on any game, but over the whole curve PDC is consistently behind: its curve area is below C51's on Breakout,
Qbert and Asterix and below HL-Gauss's on Seaquest and Asterix. PDC learned more slowly than either single-head method.
The IQMs follow the same order: HL-Gauss 0.65, C51 0.48 and PDC 0.35 at sticky 0.25 (0.56, 0.43 and 0.30 at sticky 0).

The clearest case is Seaquest. HL-Gauss ends at 6,215 and 6,686 in its two seeds, while C51 ends at 1,899 and 1,812
after reaching about 2,000–3,000 in mid-training. This lead does not enter the IQM, because the Seaquest scores are
trimmed (Section 2.5). On Qbert, HL-Gauss seed 2 rises again after 35M, to about 8,000.

Extending training to 50M changed the ranking. Between 10M and 50M, the IQM of HL-Gauss rises from 0.37 to 0.65, while
that of C51 is nearly unchanged (0.49 to 0.48). At 10M, C51 was above HL-Gauss.

**An unexplained collapse.** PDC seed 2 on Seaquest ends at 782, against 6,136 for seed 1. Its training return rose to
about 3,000 by 28M and then fell to about 600. Neither a change in the reward scale nor a support error coincides with
the decline. The cause is unknown. Because the Seaquest scores are trimmed, this run does not affect PDC's IQM.

### 3.2 The effect of LayerNorm

![Evaluation curves, LayerNorm network](figures/curves_eval_layernorm_mean_sticky025.png)

*Figure 2. As Figure 1, LayerNorm network. All LayerNorm runs start at step 0; the 10M line is only a reference.*

LayerNorm raises the final score in all 24 seed-matched pairs (3 methods × 4 games × 2 seeds) at sticky 0.25, by
factors from 1.12 to 7.8. At sticky 0, 22 of 24 pairs improve; the exceptions are two Breakout runs (PDC seed 2,
×0.75; HL-Gauss seed 1, ×0.89). By our rule, the improvement is therefore consistent for 22 of the 24 pairs.

| IQM of HNS (4 games × 2 seeds) | C51 | HL-Gauss | PDC |
|---|---|---|---|
| plain, sticky 0.25 | 0.48 | **0.65** | 0.35 |
| plain, sticky 0 | 0.43 | **0.56** | 0.30 |
| LayerNorm, sticky 0.25 | **2.32** | 1.77 | 1.19 |
| LayerNorm, sticky 0 | **3.00** | 1.59 | 1.03 |

LayerNorm helps C51 most and changes the method order. With LayerNorm, five of the twelve per-game comparisons are
consistent. C51 is above PDC on Breakout, Qbert and Seaquest and above HL-Gauss on Breakout; HL-Gauss is above PDC on
Qbert. HL-Gauss is not consistently above C51 on any game, whereas with the plain network every consistent difference
favored HL-Gauss. The late-training means point the same way: with LayerNorm, C51 is consistently above HL-Gauss
by this measure on Breakout, Qbert, Seaquest and Asterix. The planned interaction contrasts confirm the shift. The
change from plain to LayerNorm in the C51 − HL-Gauss difference is positive in both seeds and both settings on Breakout
and Seaquest; no PDC − HL-Gauss contrast is consistent. A post-hoc PDC − C51 contrast is consistently negative on
Breakout, Qbert and Seaquest. LayerNorm therefore mainly moves C51 relative to the other two methods (appendix A.2b).
One of the five final-score labels is borderline: C51's lead over PDC on Seaquest rests in one of its four cells on a
69-point difference (Section 2.5).

Two details qualify this result. On Seaquest, LayerNorm C51 learned more slowly than PDC seed 1 early and overtook it
late, so its curve area is smaller than PDC's in that seed even though its final score and late-training mean are
higher in both seeds. And the
weakest LayerNorm PDC run is again Seaquest seed 2, which scores 4,083 at 50M against 8,957 for seed 1. It did not
collapse: its late-training mean is 7,227, close to seed 1's 8,589, so the 50M snapshot falls in a dip. Why the same
seed is the weak PDC Seaquest run with both networks is unknown. PDC's position behind C51 with LayerNorm does not
depend on this run: it also holds on Breakout and Qbert.

### 3.3 Upper-tail exploration (plain network)

![Evaluation curves, upper-tail runs](figures/curves_eval_plain_upper_tail_sticky025.png)

*Figure 3. Mean-policy evaluation return of the upper-tail runs, plain network, sticky 0.25 (thin: seeds; thick:
mean). Compare with Figure 1 for the matched mean-behavior runs. Only C51 and PDC have upper-tail runs; the HL-Gauss
legend entry has no data. The dotted line at 10M is only a reference; all upper-tail runs start at step 0.*

The upper-tail bonus changes many decisions. It alters the greedy training action in 18–33% of decisions for C51
and in 30–49% for PDC. We compare each upper-tail run with its matched mean-behavior run on three measures.

**Final score: no consistent effect.** In none of the eight method-by-game cells does the final score move in the same
direction for both seeds under both settings. Individual pairs change a lot, in both directions. On Qbert, C51 seed 1
nearly doubles (4,337 to 8,842) while seed 2 falls by a quarter. On Seaquest, C51 seed 2 more than triples (1,812 to
6,521) while seed 1 is unchanged, and PDC seed 1 falls from 6,136 to 275. Per-pair values are in appendix A.3.

The IQMs reflect the lack of a systematic effect. For C51 the IQM changes from 0.48 to 0.43 at sticky 0.25 but from
0.43 to 0.48 at sticky 0; for PDC it changes from 0.35 to 0.39 and from 0.30 to 0.36. One run can move an eight-run IQM
by this much.

**Learning-curve area and late-training mean: three consistent effects.** These measures summarize the whole curve or
its last 5M steps rather than one snapshot.

- *C51 on Qbert improves.* Both the curve area and the late-training mean are higher with the upper-tail policy in both
  seeds under both settings (late-training mean +2,257 and +547 at sticky 0.25). C51 learned Qbert faster and ended
  higher on average, even though its final score is mixed.
- *Both methods end slightly lower on Breakout.* The late-training mean is lower in both seeds under both settings,
  by 4–7 points at sticky 0.25 on late-training means of 20–45 points.
- *PDC learns Seaquest worse.* Its curve area is lower in both seeds under both settings. Both upper-tail PDC seeds
  stayed below about 3,600 at every evaluation point and ended at 275 and 1,147, while mean-behavior seed 1 reached
  about 6,000.

**The two methods respond differently.** The analysis plan also compares the behavior effects directly:
(upper-tail C51 − mean C51) − (upper-tail PDC − mean PDC). On Seaquest the final-score difference of effects is
positive in both seeds under both settings (about +4,300 to +5,700 at sticky 0.25), so the bonus is more favorable to
C51 than to PDC there. On Breakout it is consistently negative but small (about 12 points). On Qbert only the curve area
gives a consistent sign (positive, favoring C51), and on Asterix nothing is consistent. Within the upper-tail runs, C51
is consistently above PDC on Seaquest (one of its four cells, a 17-point difference at sticky 0, is borderline) and,
by curve area and late-training mean, on Qbert.

**What the bonus does to the data the agent collects.** Two measurements address whether the bonus improves data
collection:

- *Training returns.* Over the last 1M training frames, the behavior policy of upper-tail PDC earns less than that of
  mean-behavior PDC on all four games (two-seed means: Breakout 6.8 vs 21.9; Qbert 3,557 vs 4,140; Seaquest 720 vs
  2,891; Asterix 3,959 vs 5,782). This holds in 7 of 8 seed pairs; the exception is Seaquest seed 2, whose
  mean-behavior run had collapsed. For C51 the upper-tail policy earns more on Qbert in both seeds (6,997 and 4,437
  against 4,438 and 4,399), less on Asterix in both seeds (4,285 and 4,085 against 6,213 and 6,366), and the seed pairs
  are mixed on Breakout and Seaquest.
- *Coverage.* We count the distinct coarse screens seen in each 250,000-step window (each frame is reduced to a 7 × 7
  grid of quantized block averages). Averaged over the last 10M steps, this count is higher with the upper-tail
  policy in only 4 of 16 matched pairs. The count also depends on how far an agent gets in a game, so it is a weak
  proxy for exploration.

Neither measurement shows that the upper-tail policy collects more useful experience. The diagnostics also do not
separate the conditions on approximation error: C51's target mass outside the support is small with both behaviors
(early peaks of 0.33% with mean behavior and 0.24% with the upper-tail policy), and the PDC base head has none. Matched upper-tail and mean-behavior runs can, however, end with different
reward scales; for example, the two upper-tail C51 Seaquest seeds end at D ≈ 2,000 and ≈ 600. Differences in
normalization history may therefore contribute to some pair differences; we have not separated them.

**What remains open for Q3.** Several planned analyses are not yet done:
- whether new reward events or new screens precede lasting improvements of the mean policy;
- measures that separate risk-seeking from better data collection, such as the size of the upper-tail premium, the
  mean value given up by the chosen action, and the bonus relative to the gap between the two best actions;
- the projection error of PDC's auxiliary heads in relation to the behavior effect;
- the LayerNorm upper-tail runs, which are still training.

For the plain network, the answer so far is as follows. The upper-tail policy produced no consistent change in the
final mean policy of either method on any game; with two seeds, a small or game-specific effect cannot be ruled out.
It helped C51's learning on Qbert and hurt PDC's on Seaquest, and it was more favorable to C51 than to PDC on Seaquest.

### 3.4 Snapshot noise and late-training stability

Single evaluations at 50M can mislead, most of all on Asterix. There, the standard deviation of a mean-behavior run's
last 20 evaluation points is large compared with the score: up to 5,200 with the plain network and up to 24,300 with
LayerNorm (appendix A.1). For example, plain HL-Gauss seed 1 on Asterix scores 1,576 at 50M at sticky 0 but averages
7,670 over the last 5M steps. In all nine
consistent method differences (four plain, five LayerNorm), the late-training means agree in sign with the final
scores. The curve areas agree in all but one case: LayerNorm C51 against PDC on Seaquest, where C51 learned later.

### 3.5 Training diagnostics

The diagnostics found no numerical or representational failure, and they do not explain any method difference.

- **Support errors.** C51's target mass outside [−10, 10] peaks at 0.33% early in training (mean behavior; 0.24% with
  the upper-tail policy). After 15M it is mostly below 0.06%, with short spikes of up to about 0.1%. HL-Gauss and the PDC base head never produce targets outside the support. The rescaling keeps targets inside
  the support, as designed.
- **Reward scale.** Paired seeds can end at different scales (Seaquest HL-Gauss: about 1,100 and 750).
- **PDC heads.** As a diagnostic, each auxiliary head was also evaluated by acting greedily on its own mean value (10
  episodes per head and setting). The heads agree with the base head's greedy action in 14–79% of probe states. On
  Breakout with the plain network, most heads score higher than the base head (seed 1: 21–28 against 10.7). Elsewhere
  no head is reliably better. The
  PDC agent always acts with the base head.
- **Integrity.** No run produced a non-finite value. Every run completed all 74 evaluation points. The update count,
  sampled-transition count and target-copy count match their expected values in every run.

Other planned diagnostics are recorded for every run but not yet summarized here: PDC per-head losses and gradient
interactions, LayerNorm activation statistics, feature rank and action gaps.

## 4. Comparison with published and earlier results

These comparisons place our scores in context. None of them is a controlled test: the reward treatment, the
implementation and the number of runs differ from every comparator, and no clipped-reward control was run.

**Dopamine C51 (matched hyperparameters).** Dopamine's C51 baseline uses the same hyperparameters as our C51 but clips
rewards to [−1, 1] and reports training returns. We therefore compare the mean return of our training episodes in the
last 1M frames. Each IQM is taken over the individual game–run values.

| training return, last 1M frames | Breakout | Qbert | Seaquest | Asterix | IQM of HNS |
|---|---|---|---|---|---|
| Dopamine C51 (5 runs) | 314 | 13,308 | 1,914 | 25,834 | 2.04 |
| ours C51, plain (2 seeds) | 26 | 4,418 | 1,973 | 6,289 | 0.48 |
| ours C51, LayerNorm (2 seeds) | 151 | 15,173 | 8,963 | 28,087 | 2.25 |

Plain C51 reaches 8% of Dopamine's training return on Breakout, 33% on Qbert and 24% on Asterix, and matches it on
Seaquest. LayerNorm C51 is above Dopamine's C51 on Qbert, Seaquest and Asterix and below it on Breakout. Dopamine did
not use LayerNorm, so the second comparison mixes an architecture change with the other differences.

Dopamine also publishes an older (TensorFlow) C51 baseline with the same hyperparameters. Its scores are very different
from the newer JAX baseline: Breakout 202, Qbert 9,762, Seaquest 31,026 and Asterix 13,453, with an IQM over per-game
means of about 1.17. Against this baseline, plain C51 is far lower on all four games, including Seaquest, and LayerNorm
C51 is higher on Qbert and Asterix and lower on Breakout and Seaquest. Why the two Dopamine baselines differ is unknown.
The table above uses the JAX baseline because it reports individual runs; the conclusion that plain C51 matches Dopamine
on Seaquest holds only for that baseline.

**"Stop Regressing" (Farebrother et al., 2024).** This paper introduced HL-Gauss for deep RL and compared it with C51
on Atari at 200M frames. It publishes per-game results only as training curves, so we digitized its values at 200M
frames; they are estimates. Its HL-Gauss is above its C51 on Breakout, Qbert and Asterix, and level with it on
Seaquest. Our plain network agrees on Qbert, where HL-Gauss is consistently above C51. It differs on Seaquest, where our
HL-Gauss is far above our C51, and on Breakout and Asterix, where our two methods have no consistent order. Both
studies give HL-Gauss the higher four-game IQM with the plain network (paper: 1.75 against 1.20; ours, training return:
0.60 against 0.53, both as IQMs over per-game means). Our LayerNorm network reverses the order. Our plain scores are
6–53% of the paper's on every game. LayerNorm C51 exceeds the paper's C51 on Qbert and Asterix but stays far below it on
Seaquest (8,963 against about 32,000) and below it on Breakout. LayerNorm HL-Gauss exceeds the paper's HL-Gauss on
Qbert (14,732 against about 12,400) and is below it on the other three games. The paper does not state its reward
processing. Its code base clips rewards by default, but we could not confirm that the paper did. The paper's C51 scores
are close to Dopamine's older baseline and far from the newer JAX baseline on three games (appendix B). These are
training-return comparisons of two-seed means against five-seed means; our IQM over per-game means (0.53 for plain C51)
differs slightly from the run-level value in the table (0.48), because the two conventions trim different values.

**Published evaluation results.** Evaluation scores reported in the Rainbow paper give four-game IQMs of 10.1–11.2 for
C51 and 7.2–8.5 for Rainbow, depending on the start condition. The C51 values are four to five times our LayerNorm
C51 evaluation IQM at sticky 0.25. Stronger agents (IQN, MuZero, Agent57) reach about 14–36. These results use other protocols: mostly no
sticky actions, no-op or human starts, sometimes best-snapshot selection, and in several cases far more computation.
They show the range of published scores; they are not evidence about any method under our protocol.

**Our earlier experiments.** Our earlier multi-task experiments trained one shared network on 26 games, with 100 to 500
times fewer frames per game than here, and reached four-game IQMs of 0.06–0.32. They give context for scale, not a test
of single-task against multi-task training. The earlier 10M single-task study is the first fifth of our plain C51 and
HL-Gauss runs (Section 3.1).

## 5. Interpretation

**Q1, method comparison.** Under rescaled raw rewards and the plain network, HL-Gauss was consistently better than C51
on Qbert and Seaquest and better than PDC on Qbert and Breakout, and it was never consistently worse than either. PDC
did not improve on its HL-Gauss acting head. Adding eight C51 heads made it consistently worse than HL-Gauss alone on
two games with the plain network, and worse than C51 on three games with LayerNorm; it also learned more slowly than
both single-head methods on most games. Part of the plain-network gap could reflect run origin, because plain PDC was
trained from step 0 while plain HL-Gauss and C51 continue earlier runs; with LayerNorm, all methods start from step 0
and PDC is still last. The hypothesis that finite-horizon
distributional heads strengthen the shared network is not supported at this scale.

**Q2, normalization.** LayerNorm is the largest effect in the study, and it interacts with the method: it multiplies
C51's IQM by about five and HL-Gauss's by under three, and it reverses their order. Any statement that one of these
losses is better than another therefore depends on the architecture. The data do not show why LayerNorm helps C51 most.

**Q3, exploration.** With the plain network, the upper-tail bonus changed between a fifth and a half of greedy training
decisions. It did not improve the final mean policy of either method on any game. Over training it helped C51 on Qbert,
cost both methods a little on Breakout, and hurt PDC on Seaquest. For PDC it lowered training returns without a later
gain. Some matched pairs differ by large amounts in both directions; mean-behavior seeds differ by similar amounts, so
these changes do not show that the bonus adds variability. The two methods respond differently on Seaquest, where C51
fares better. With one bonus setting (PDC head 4)
and two seeds this is limited evidence, and it says nothing about how the effect depends on the head depth. Whether the
differences reflect risk-seeking, data collection, approximation error or normalization history is not yet resolved.

## 6. Limitations

- **Two seeds per condition.** Large single-run effects, such as upper-tail C51 on Qbert or PDC on Seaquest, can
  decide whether a difference is consistent. No confidence intervals are reported, because two seeds cannot support
  them.
- **Four games, and IQMs that mostly ignore one of them.** The four games were chosen in the earlier study and are not
  a representative sample of Atari. Seaquest drops out of almost every IQM (Section 2.5).
- **No clipped-reward control.** Differences from published results cannot be attributed to reward processing, and
  the method comparison may not transfer to clipped rewards.
- **Different run origins.** Plain C51 and HL-Gauss continue the earlier study's runs from 10M; all other runs were
  trained from step 0. Settings are identical and the restores are exact, but the asymmetry remains.
- **One upper-tail setting.** The bonus weight, the tail fraction and the PDC head were fixed in advance. Other settings
  could behave differently.
- **Incomplete analysis.** The LayerNorm upper-tail runs, the discovery analysis, the mechanism measures of Section
  3.3 and the diagnostics listed in Section 3.5 are pending.
- **Infrastructure restarts.** 39 of the 64 runs were restarted at least once (preemption, moves between nodes, a code
  update, or a cluster storage failure). Each restart resumed from a verified checkpoint, including the replay buffer,
  with exact step counts; work after the checkpoint was repeated. We do not expect restarts to change results, but we
  have not tested this directly.

## 7. Next steps

The next version of this report will add the LayerNorm upper-tail runs, the analyses listed as pending above and an
independent audit. The four additional games follow that version.

## References

- Bellemare, Dabney and Munos (2017). A distributional perspective on reinforcement learning (C51). ICML.
- Castro et al. (2018). Dopamine: a research framework for deep reinforcement learning. arXiv:1812.06110. Baseline data
  from google/dopamine (commit 1cba1f9).
- Farebrother et al. (2024). Stop regressing: training value functions via classification for scalable deep RL.
  arXiv:2403.03950v1.
- Hessel et al. (2018). Rainbow: combining improvements in deep reinforcement learning. AAAI.
- Machado et al. (2018). Revisiting the Arcade Learning Environment. JAIR.
- Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature.
- DQN Zoo human and random reference scores: google-deepmind/dqn_zoo, `atari_data.py` (commit 359945d).
- Other published comparators (IQN, MuZero, Agent57, MEME, BBF) and their exact tables are listed in appendix B.
