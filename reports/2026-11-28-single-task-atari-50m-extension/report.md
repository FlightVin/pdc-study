# Distributional value learning on Atari at 50M steps: C51, HL-Gauss and PDC with rescaled raw rewards, LayerNorm, and upper-tail exploration

**Status: preliminary.** This report covers the 64 of 160 planned runs that have finished. These are all 48
mean-behavior controls on the original four games (Breakout, Qbert, Seaquest, Asterix) and the 16 upper-tail runs with
the plain network. The 16 upper-tail runs with the LayerNorm network are still training. The four added games (phase 2)
have not started. Every result below is therefore limited to four games and two training seeds per condition. The
report has not been externally reviewed. Per-run tables, the full comparator material and the reproduction details are
in the appendix ([report_appendix.md](report_appendix.md)).

## Summary

We trained three distributional value learners for 50 million agent steps (200 million frames) per game: C51,
HL-Gauss, and PDC, a hybrid with an HL-Gauss acting head and eight auxiliary C51 heads. Game rewards keep their
natural magnitudes and are divided by a running scale, rather than clipped. We asked three questions. How do the
methods compare under this reward treatment? Does a LayerNorm network change the comparison? Does an exploration
policy that favors actions with a high upper tail of the predicted return distribution improve what the agent learns?

1. **With the standard network, HL-Gauss is the strongest method, but the margins are game-specific.** Its
   interquartile mean (IQM) of human-normalized score (HNS) is 0.65, against 0.48 for C51 and 0.35 for PDC. Only four
   of twelve game-by-method comparisons hold for both seeds and both evaluation modes, and all four favor HL-Gauss.
2. **LayerNorm improves every method, by large factors, and reverses the order.** Every one of the 24 seed-matched
   runs scores higher with LayerNorm. The IQMs become 2.32 (C51), 1.77 (HL-Gauss) and 1.19 (PDC). C51 is now
   consistently above PDC on three games and above HL-Gauss on one. No conclusion about which method is best holds
   across both networks.
3. **Upper-tail exploration has no consistent effect on the final score of either method.** For C51 and PDC, no game
   shows the same direction of effect in both seeds. Individual runs change a lot in both directions. The four-game
   IQM moves little (C51 0.48 → 0.43; PDC 0.35 → 0.39). The two methods do respond differently on Seaquest, where the
   upper-tail policy helps C51 relative to PDC in both seeds.
4. **Upper-tail exploration lowers PDC's own training returns.** The behavior policy of upper-tail PDC earns less
   than mean-behavior PDC on all four games (training-return IQM 0.22 against 0.49). Neither method sees more distinct
   screens in most matched pairs. So in this setting the upper-tail bonus shows no sign of better data collection.
5. **A single 50M snapshot is a noisy summary.** Several runs swing widely between neighbouring evaluations. We
   therefore report learning-curve areas and late-training averages beside every final score.
6. **Our plain-network scores are far below published C51 results; our LayerNorm C51 is comparable to them.** On
   training return with the same hyperparameters, plain C51 reaches 8–33% of Dopamine's C51 on three games. LayerNorm
   C51 exceeds Dopamine's C51 on three of four games. These comparisons do not identify a cause, because the reward
   treatment, implementation and number of runs all differ, and no clipped-reward control was run.

With two training seeds, none of these statements is a significance test. A difference is called *consistent* only
when both seeds and both evaluation modes agree in sign.

## 1. Research questions

The study extends an earlier 10-million-step study of C51 and HL-Gauss to 50 million steps and adds two
interventions. It asks:

- **Q1. Method comparison.** How do C51, HL-Gauss and PDC compare when rewards keep their magnitudes and are rescaled
  during training?
- **Q2. Normalization.** Does adding LayerNorm to the network change the relative performance of the three methods?
  This is a single architectural intervention within the same recipe, not a reproduction of any published agent.
- **Q3. Exploration.** If the agent chooses its training actions by an optimistic statistic of the predicted return
  distribution (the mean of its upper half), does it discover experience that improves the mean-value policy? Does
  PDC's finite-horizon distributional heads give a different benefit from C51's recursive distribution?

Q1 and Q2 are answered here for the original four games. Q3 is answered for the plain network only. The analysis
plan, including which comparisons are primary and the consistency rule, was fixed before any comparative result was
read.

## 2. Methods

### 2.1 Environment and training

All runs use the Arcade Learning Environment with the minimal action set, a frame skip of 4, sticky actions with
probability 0.25 during training, no no-op starts, and a cap of 27,000 agent steps (108,000 frames) per episode. A
lost life does not end the episode. Each run trains for 50 million agent steps. Learning starts once the replay buffer holds
20,000 transitions; these warm-up steps count toward the 50 million.

All methods share one recipe: the convolutional network of Mnih et al. (2015); Adam with learning rate 2.5 × 10⁻⁴ and
ε = 3.125 × 10⁻⁴; a uniform replay buffer of one million transitions; batches of 32; one update every 4 steps; a
target network copied every 8,000 agent steps; one-step targets with discount 0.99; and ε-greedy exploration that decays
linearly to ε = 0.01 over the first 250,000 steps. These are the same values as Dopamine's C51 configuration.

**Reward treatment.** Rewards are not clipped. Each reward is multiplied by α = 8/D, where D is the largest absolute
discounted return of any trajectory suffix seen so far in training (at least 1). D only increases. It grows quickly in
the first 5–15M steps and then changes only occasionally. This keeps the scaled returns inside the value support
without discarding reward magnitudes. The two seeds of one condition can end with different values of D, so they
train on differently scaled targets late in training.

### 2.2 The three methods

- **C51** represents the return distribution with 51 fixed atoms on [−10, 10] and trains it with the projected
  distributional Bellman target.
- **HL-Gauss** is a classification approach to value regression. The scalar target r + γ·Q(s′, a′) is encoded as a
  Gaussian histogram over 51 bins on [−10, 10] (smoothing width 0.75 bin), and the network is trained with
  cross-entropy. The value estimate is the mean of the predicted histogram.
- **PDC** combines an HL-Gauss head with eight C51 heads on one shared network. The HL-Gauss head (the base head)
  chooses all actions. Head k is trained toward the distribution of the k-step return with a mean bootstrap after k
  steps: head 1 learns the projected scalar target, and head k bootstraps from head k−1 of the target network. All
  heads use the action that is greedy for the target network's base head. The losses of all nine heads are summed
  with equal weight. The base head's loss does not reach the auxiliary heads, and their losses do not reach the base
  head; both train the shared layers.

### 2.3 LayerNorm network

The LayerNorm variant adds one LayerNorm layer after each of the four hidden layers (three convolutions and the
512-unit dense layer), before the ReLU. Nothing else changes.

### 2.4 Upper-tail behavior policy

In an upper-tail run, only the greedy training actions change. With probability ε the agent still acts randomly. Otherwise it picks the
action with the highest score S instead of the highest mean value:

- C51: S = U₀.₅(Z), the mean of the upper half of the probability mass of the predicted return distribution Z.
- PDC: S = Q₀ + U₀.₅(Z₄) − μ(Z₄), the base-head mean plus the upper-half premium of head 4's distribution, both on the C51
  atoms.

The targets, losses and evaluation are exactly those of the mean-behavior run. Each upper-tail run shares its initial
network parameters, training environment seed and evaluation seeds with the mean-behavior run of the same game,
method, network and seed, so the two form a matched pair. The parameters are fixed (upper half, weight 1, PDC head 4).
They were not tuned.

### 2.5 Evaluation and summary measures

Evaluation always uses the mean-value greedy policy with ε = 0.001, under two conditions: sticky actions 0.25 (the
primary measure, matching training) and sticky actions 0 (secondary). There are 74 evaluation points per run. Each
point has 10 episodes, except 100 episodes at 10M and at 50M. We report:

- the **final score**: the mean return of the 100 episodes at 50M;
- the **learning-curve area**: the area under the evaluation curve divided by the step span, which rewards learning early;
- the **late-training level**: the mean and standard deviation of the last 20 evaluation points (45.25M–50M), which is
  less sensitive to one snapshot.

**Human-normalized score.** HNS = (score − random) / (human − random), unclipped, with the human and random reference
values of DQN Zoo (also used by many published studies). The **IQM** for a condition sorts the eight individual run scores (four games
× two seeds), drops the two lowest and two highest, and averages the rest. The reference protocol used no-op starts
and no sticky actions, so our HNS values at sticky 0.25 are not directly comparable with published HNS values.

**Replication.** The unit of replication is the training seed; there are two per condition. Evaluation episodes are
repeated measurements of one trained agent, not extra seeds. Two seeds cannot support uncertainty intervals for the
IQM or significance tests. We call a difference **consistent** when it has the same sign for both seeds under both
evaluation modes. This is a descriptive filter, not a statistical test.

**Run origin.** The plain C51 and HL-Gauss runs continue the earlier study's runs from their 10M checkpoints, with
identical settings and an exact restore. All PDC, LayerNorm and upper-tail runs were trained from step 0 in this study.

## 3. Results

### 3.1 Mean-behavior controls with the plain network

![Evaluation curves, plain network](figures/curves_eval_plain_mean_sticky025.png)

*Figure 1. Mean-policy evaluation return with the plain network, sticky 0.25. Thin lines: seeds 1 and 2; thick line:
their mean. The dotted line at 10M marks where the C51 and HL-Gauss runs continue from the earlier study.*

HL-Gauss is the strongest method with the plain network. Its four-game IQM of HNS is 0.65, against 0.48 for C51 and
0.35 for PDC (sticky 0 gives the same order: 0.56, 0.43, 0.30). Per game, four of the twelve method comparisons are
consistent, and all four favor HL-Gauss: over C51 on Qbert and Seaquest, and over PDC on Qbert and Breakout. The
learning-curve areas agree in sign in all four cases.

The clearest case is Seaquest. HL-Gauss reaches about 6,200–6,700 in both seeds, while C51 stays near 1,800–1,900
throughout. On Qbert, HL-Gauss seed 2 rises again after 35M, to about 8,000. C51 and PDC have no consistent order on
any game. Asterix has no consistent order for any pair: C51 led on Asterix at 10M in the earlier study, but at 50M it
leads in one seed and trails in the other.

The extension to 50M matters. Between 10M and 50M, the four-game IQM of HL-Gauss rises from 0.38 to 0.65, while that
of C51 is nearly unchanged (0.49 to 0.48). A 10M comparison would have ranked C51 first.

**An unexplained collapse.** PDC seed 2 on Seaquest ends at 782, against 6,136 for seed 1. Its training return rose
to about 3,000 by 28M and then fell to about 600. Neither a change in the reward scale nor a support error coincides
with the decline. The cause is unknown. This single run lowers PDC's Seaquest average and its IQM noticeably.

### 3.2 The effect of LayerNorm

![Evaluation curves, LayerNorm network](figures/curves_eval_layernorm_mean_sticky025.png)

*Figure 2. As Figure 1, LayerNorm network. All LayerNorm runs start at step 0; the 10M line is only a reference.*

LayerNorm raises the final score of every method on every game. All 24 seed-matched pairs (3 methods × 4 games ×
2 seeds) improve at sticky 0.25, by factors from 1.12 to 7.8. At sticky 0, 22 of 24 improve; the exceptions are two
Breakout runs (PDC seed 2, ×0.75; HL-Gauss seed 1, ×0.89). The gains are largest for C51.

| IQM of HNS (4 games × 2 seeds) | C51 | HL-Gauss | PDC |
|---|---|---|---|
| plain, sticky 0.25 | 0.48 | **0.65** | 0.35 |
| plain, sticky 0 | 0.43 | **0.56** | 0.30 |
| LayerNorm, sticky 0.25 | **2.32** | 1.77 | 1.19 |
| LayerNorm, sticky 0 | **3.00** | 1.59 | 1.03 |

LayerNorm also changes the order. With it, five of the twelve per-game comparisons are consistent. C51 is above PDC on
Breakout, Qbert and Seaquest and above HL-Gauss on Breakout; HL-Gauss is above PDC on Qbert. HL-Gauss is not
consistently above C51 on any game. With the plain network, every consistent difference favored HL-Gauss. The
method order therefore depends on the architecture, and Q1 has no architecture-independent answer.

Two details qualify this result. First, the curve areas tell a partly different story on Seaquest: LayerNorm C51
learned more slowly than HL-Gauss and PDC early and overtook them late. Second, PDC remains last with both networks,
but its LayerNorm deficit is driven by the same Seaquest seed that collapsed with the plain network. LayerNorm PDC
seed 2 on Seaquest scores 4,083 at 50M (seed 1: 8,957). It did not collapse: its late-training mean is 7,227, close
to seed 1's 8,589, so the 50M snapshot falls in a dip. Why the same seed is the weak PDC Seaquest run with both networks is unknown.

### 3.3 Upper-tail exploration (plain network)

![Evaluation curves, upper-tail runs](figures/curves_eval_plain_upper_tail_sticky025.png)

*Figure 3. Mean-policy evaluation return of the upper-tail runs, plain network, sticky 0.25 (thin: seeds; thick:
mean). Only C51 and PDC have upper-tail runs; the HL-Gauss entry in the legend has no data.*

The upper-tail bonus changes many decisions. It alters the greedy training action in 18–33% of decisions for C51
and in 30–49% for PDC. Yet the final mean-policy scores show no consistent effect.

**Neither method improves consistently.** For each method and game, we compare the upper-tail run with its matched
mean-behavior run. In none of the eight method-by-game cells does the final score move in the same direction for both
seeds and both evaluation modes. Individual pairs change a lot, in both directions:

- C51 on Qbert: seed 1 rises from 4,337 to 8,842, but seed 2 falls from 5,441 to 3,938.
- C51 on Seaquest: seed 2 rises from 1,812 to 6,521, while seed 1 is unchanged (1,899 to 1,753).
- PDC on Seaquest: seed 1 falls from 6,136 to 275, while seed 2 rises slightly (782 to 1,147).

The learning-curve areas show two consistent effects. C51 on Qbert has a larger area with the upper-tail policy in
both seeds, so it learned faster on average even though its final score is mixed. PDC on Seaquest has a smaller area
in both seeds. Upper-tail PDC never learned Seaquest well. Both seeds stayed below about 2,500 throughout and ended at
275 and 1,147, near the level of the collapsed mean-behavior seed, while mean-behavior seed 1 reached about 6,000.

The four-game IQMs summarize the lack of a systematic effect:

| IQM of HNS (plain, 4 games × 2 seeds) | mean behavior | upper-tail behavior |
|---|---|---|
| C51, sticky 0.25 | 0.48 | 0.43 |
| C51, sticky 0 | 0.43 | 0.48 |
| PDC, sticky 0.25 | 0.35 | 0.39 |
| PDC, sticky 0 | 0.30 | 0.36 |

The differences are small and change sign between evaluation modes for C51. With eight runs per cell, one run can
move an IQM by this much.

**The two methods respond differently on two games.** The analysis plan also compares the behavior effects of the two
methods directly: (upper-tail C51 − mean C51) − (upper-tail PDC − mean PDC). On Seaquest this difference is positive
for both seeds and both evaluation modes (+5,716 and +4,344 at sticky 0.25). The upper-tail policy is more favorable
for C51 than for PDC there. On Breakout it is negative and small (−11.7 for both seeds). On Qbert and Asterix it has no
consistent sign. Within the upper-tail runs, C51 is consistently above PDC on Seaquest.

**What the bonus does to the data the agent collects.** Two measurements address whether the bonus improves data
collection:

- *Training returns.* The behavior policy's own returns over the last 1M training frames are lower with the upper-tail
  bonus for PDC on all four games (two-seed means: Breakout 6.8 vs 21.9; Qbert 3,557 vs 4,140; Seaquest 720 vs 2,891;
  Asterix 3,959 vs 5,782). This holds for 7 of 8 seed pairs. The exception is Seaquest seed 2, where the mean-behavior run had collapsed.
  For C51 the training returns are higher on Breakout, Qbert and Seaquest and lower on Asterix. PDC's bonus thus costs
  reward during training, which is the expected price of risk-seeking choices, without a later gain in the mean policy.
- *Coverage.* We count the distinct coarse screens seen in each 250,000-step window (each frame is reduced to a 7 × 7
  grid of quantized block averages). Averaged over the last 10M steps, this count is higher with the upper-tail
  policy in only 4 of 16 matched pairs. It also depends on how far an agent gets in a game, so it is a weak proxy for
  exploration.

Neither measurement shows that the upper-tail policy collects more useful experience. The approximation diagnostics
do not separate the conditions either: C51's target mass outside the support stays below 0.25% with both behaviors,
and the PDC base head has none.

**What remains open.** We have not yet analysed whether the discovery of new reward events precedes lasting
improvements of the mean policy (the third planned outcome). We have also not analysed the LayerNorm upper-tail runs,
which are still training. Q3 is therefore answered only in part. For the plain network, upper-tail-guided behavior
did not improve the mean policy, and the bonus was more harmful for PDC than for C51 on Seaquest.

### 3.4 Snapshot noise and late-training stability

Single evaluations at 50M can mislead. On Asterix, the late-training standard deviation of a run's evaluation
score is 4,300–5,200 with the plain network (sticky 0) and 7,200–12,900 with LayerNorm (sticky 0.25). For example,
plain HL-Gauss seed 1 on Asterix scores 1,576 at 50M at sticky 0 but averages 7,670 over the last 5M steps. Where a
final-score difference is consistent, the late-training means and curve areas agree with it. Where they disagree, as
for LayerNorm C51 on Seaquest, we report both.

### 3.5 Training diagnostics

The diagnostics found no evidence of numerical or representational failure. They do not explain any method
difference.

- **Support errors.** C51's target mass outside [−10, 10] peaks at 0.33% early in training and stays below 0.06%
  after 15M. HL-Gauss and the PDC base head never produce targets outside the support. Thus the rescaling keeps the
  targets inside the support, as designed.
- **Reward scale.** D settles after 5–15M steps. Paired seeds can end at different scales (Seaquest HL-Gauss:
  about 1,100 and 750).
- **PDC heads.** The auxiliary heads agree with the base head's greedy action in 20–70% of probe states. Acting on
  them is a diagnostic only; with 10 episodes per head, no head is reliably better than the base head.
- **Integrity.** No run produced a non-finite value. Every run completed all 74 evaluation points. The update count,
  sampled-transition count and target-copy count match their expected values in every run.

## 4. Comparison with published and earlier results

These comparisons place our scores in context. None of them is a controlled test, because the reward treatment, the
implementation and the number of runs differ from every comparator. No clipped-reward control was run in this study.

**Dopamine C51 (matched hyperparameters).** Dopamine's C51 baseline uses the same hyperparameters as our C51 but clips
rewards to [−1, 1] and reports training returns. We therefore compare the mean return of training episodes in the
last 1M frames.

| training return, last 1M frames (raw) | Breakout | Qbert | Seaquest | Asterix | IQM of HNS |
|---|---|---|---|---|---|
| Dopamine C51 (5 runs) | 314 | 13,308 | 1,914 | 25,834 | 2.04 (run-level) |
| ours C51, plain (2 seeds) | 26 | 4,418 | 1,973 | 6,289 | 0.48 (run-level) |
| ours C51, LayerNorm (2 seeds) | 151 | 15,173 | 8,963 | 28,087 | 2.25 (run-level) |
| "Stop Regressing" C51 (digitized) | ≈ 205 | ≈ 9,632 | ≈ 32,090 | ≈ 13,754 | 1.20 (game-level) |
| "Stop Regressing" HL-Gauss (digitized) | ≈ 313 | ≈ 12,382 | ≈ 31,537 | ≈ 21,660 | 1.75 (game-level) |

*Run-level IQM is taken over the individual game–run values; game-level IQM over the four per-game means (the middle
two). The paper publishes only per-game curves, so only its game-level value exists. For comparison, our game-level
IQMs are 0.53 (plain C51) and 2.25 (LayerNorm C51).*

Plain C51 reaches 8% of Dopamine's training return on Breakout, 33% on Qbert and 24% on Asterix, and matches it on
Seaquest. LayerNorm C51 is above Dopamine's C51 on Qbert, Seaquest and Asterix and below it on Breakout. Dopamine did
not use LayerNorm, so this second comparison mixes an architecture change with the other differences.

**"Stop Regressing" (Farebrother et al., 2024).** This paper introduced HL-Gauss for deep RL. It publishes per-game
results only as training curves; the values above were digitized from its figure at 200M frames and are estimates.
Its HL-Gauss is above its C51 on Breakout, Qbert and Asterix, and level with it on Seaquest. Our plain network agrees
on Qbert, where HL-Gauss is consistently above C51. It differs on Seaquest, where our HL-Gauss is far above our C51,
and on Breakout and Asterix, where our two methods have no consistent order. Both studies give HL-Gauss the higher
game-level IQM with the plain network. Our LayerNorm network reverses the order: C51 is above HL-Gauss.
Our plain scores are below the paper's on every game, at 6–53% of its values. The paper's reward processing is not
stated. Its code base clips rewards by default, but we could not confirm that the paper did. Dopamine's released C51
baseline also disagrees with the paper's C51 on three games, so the two are treated as separate comparators.

**Earlier pdc-study runs.** The 10M single-task study is the first fifth of our plain C51 and HL-Gauss runs; its
IQMs (C51 0.49, HL-Gauss 0.38) are discussed in Section 3.1. The earlier multi-task runs trained one shared network on
26 games, with 100 to 500 times fewer frames per game, and reached four-game IQMs of 0.06–0.28. They give context for
scale, not a test of single-task against multi-task training.

**Published state of the art.** Agents such as Rainbow, IQN, MuZero and Agent57 reach four-game IQMs of about 8.5–36
on these games. They use other evaluation protocols (no-op starts, mostly no sticky actions, often best-snapshot
selection) and in several cases far more computation. These numbers show the range of published scores and are not
evidence about any method under our protocol.

## 5. Interpretation

**Q1, method comparison.** Under rescaled raw rewards and the standard network, HL-Gauss learned best on two of four
games and was never consistently worse. This agrees with the main claim of "Stop Regressing" that classification-based
value learning helps. PDC did not improve on its HL-Gauss acting head. Adding eight C51 heads to the shared network
made it weaker than HL-Gauss alone with the plain network, and weaker than C51 with LayerNorm.

**Q2, normalization.** LayerNorm is the largest effect in the study, and it interacts with the method. It multiplies
C51's IQM by about five and HL-Gauss's by under three, and it reverses their order. Any statement that one of these
losses is better than another is conditional on the architecture. The data do not show why LayerNorm helps C51 most.

**Q3, exploration.** With the plain network, the upper-tail bonus changed a fifth to a half of greedy training
decisions but did not improve the mean policy of either method on any game. For PDC it lowered training returns
without a compensating gain. Large single-run changes in both directions show that this exploration rule adds
variability more than it adds a reliable benefit. The two methods differ in their response on Seaquest. With one
bonus setting (PDC head 4) and two seeds, this is limited evidence. It does not show how the effect depends on the
head depth.

## 6. Limitations

- **Two seeds per condition.** Large single-run effects (for example PDC Seaquest seed 2, or upper-tail C51 on Qbert)
  can dominate a four-game IQM. No confidence intervals are reported, because two seeds cannot support them.
- **Four games.** The added four games have not been run. The four original games were chosen in the earlier study
  and are not a representative sample of Atari.
- **No clipped-reward control.** Differences from published results cannot be attributed to reward processing, and
  the method comparison may not transfer to clipped rewards.
- **Different run origins.** Plain C51 and HL-Gauss continue the earlier study's runs from 10M; all other runs are
  trained in this study from step 0. Settings are identical and the restores are exact, but the asymmetry remains.
- **One upper-tail setting.** The bonus weight, the tail fraction and the PDC head were fixed in advance. Other
  settings could behave differently.
- **Incomplete analysis.** The LayerNorm upper-tail runs, the discovery analysis and the eight-game aggregates are
  pending.
- **Infrastructure restarts.** 39 of the 64 runs were restarted at least once (preemption, moves between nodes, a
  code update, or a cluster storage failure). Each restart resumed from a verified checkpoint, including the replay
  buffer, with exact step counts; work after the checkpoint was repeated. We do not expect restarts to change results, but
  we have not tested this directly.

## 7. Next steps

The 16 LayerNorm upper-tail runs are expected to finish on 2 December. The audited interim report will then add the
upper-tail comparison for the LayerNorm network, the discovery analysis and an independent audit. The four added games
follow after that report.
