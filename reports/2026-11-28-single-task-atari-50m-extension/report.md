# Distributional value learning on Atari at 50M steps: C51, HL-Gauss and PDC with rescaled raw rewards, LayerNorm, and upper-tail exploration

**Status: final, all 80 runs complete; not externally reviewed.** The study trained 80 runs on four games
(Breakout, Qbert, Seaquest, Asterix), with two training seeds per condition:
- 48 mean-behavior controls: three methods, two networks;
- 32 upper-tail exploration runs: two methods, two networks.

A planned extension to four more games was cancelled, so every result is limited to these four games and two seeds.
Per-run tables, comparator material and reproduction details are in the appendix
([report_appendix.md](report_appendix.md)).

## Summary

We trained three distributional value learners for 50 million agent steps (200 million frames) per game: C51,
HL-Gauss, and PDC, a hybrid with an HL-Gauss acting head and eight auxiliary C51 heads. Game rewards keep their
natural magnitudes and are divided by a running scale instead of being clipped. We asked three questions. How do the
methods compare under this reward treatment? Does a LayerNorm network change the comparison? Does an exploration
policy that favors actions with a high upper tail of the predicted return distribution help the agent learn a better
policy?

1. **With the plain network, HL-Gauss is the strongest method and PDC generally the weakest.** All four per-game
   final-score differences that hold for both seeds and both evaluation modes favor HL-Gauss. By learning-curve area,
   PDC learned more slowly than HL-Gauss on all four games and more slowly than C51 on three; on Seaquest it learned
   faster than C51. Plain PDC was trained from step 0, while plain C51 and HL-Gauss continue earlier 10M runs, so run
   origin may contribute to these gaps.
2. **LayerNorm raises scores substantially and changes the method order.** At the primary evaluation setting, all 24
   seed-matched pairs score higher with LayerNorm. C51 gains most. In final score it is consistently above PDC on three
   games and above HL-Gauss on one, and HL-Gauss is never consistently above C51; by learning-curve area, HL-Gauss
   still leads C51 on Seaquest, while C51 leads on Breakout and Asterix. No ranking of the three methods holds for both networks.
3. **Upper-tail exploration did not improve the evaluated policy.** Across the 16 combinations of method, game and
   network, the final score moved in the same direction for both seeds under both evaluation modes only once. That
   one effect was a loss: LayerNorm PDC on Qbert, which was lower with the bonus by every measure. By learning-curve
   area, the bonus sped up C51 on Qbert (plain network) and on Breakout (LayerNorm), without a consistent final gain. It
   was more favorable to C51 than to PDC in most cells where the two methods' responses differ.
4. **The bonus did not collect more useful experience by any measure we have.**
   - It mostly reorders actions whose mean values are nearly tied, giving up less than 3% of an atom spacing per
     changed decision.
   - It lowers the reward earned while training, most of all for PDC.
   - A coarse screen-coverage count rises with the bonus in only 9 of 32 matched pairs.
   - New reward discoveries are not followed by lasting improvement more often than without it.
   - Projection error in PDC's bonus head is negligible.
5. **A single 50M snapshot is a noisy summary.** Some runs swing widely between neighboring evaluations, so we report
   learning-curve areas and late-training means beside final scores.
6. **Our plain C51 scores far below published C51 baselines with the same hyperparameters; our LayerNorm C51 is
   closer to them.** On training returns, plain C51 reaches 8–47% of the published C51 scores on Breakout, Qbert and
   Asterix. LayerNorm C51 exceeds them on Qbert and Asterix and falls short on Breakout. None of these comparisons
   identifies a cause, because reward treatment, implementation and the number of runs differ, and no clipped-reward
   control was run.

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
comparative result was read. Three items were added after results were available and are post hoc:
- the IQM summaries across games;
- the PDC − C51 architecture contrast;
- the exact definition of "discovery followed by sustained improvement" (Section 3.3.3).

They are secondary summaries.

## 2. Methods

### 2.1 Environment and training

All runs use the Arcade Learning Environment with the minimal action set, a frame skip of 4, sticky actions with
probability 0.25 during training (the environment repeats the previous action with that probability), no no-op starts, and a cap of 27,000 agent steps (108,000 frames) per episode. A
lost life does not end the episode. Each run trains for 50 million agent steps. Learning starts once the replay
buffer holds 20,000 transitions; these warm-up steps count toward the 50 million.

All methods share one recipe: the convolutional network of Mnih et al. (2015); Adam with learning rate 2.5 × 10⁻⁴ and
numerical-stability constant 3.125 × 10⁻⁴; a uniform replay buffer of one million transitions; batches of 32; one update every 4 agent steps;
a target network copied every 8,000 agent steps; one-step targets with discount 0.99; and ε-greedy exploration that
decays linearly to ε = 0.01 over the first 250,000 steps. These values are those of the C51 configuration of Dopamine, a public reference implementation.

**Reward treatment.** Each reward is multiplied by α = 8/D, where D is the largest absolute discounted return of any
trajectory suffix seen so far in training (at least 1). D never decreases. In most runs it grows quickly in the first
5–15M steps and afterwards changes only occasionally; in a few runs it keeps rising late in training (plain C51
Seaquest seed 1 grows from about 200 to 2,000 between 10M and 50M). The two seeds of one condition can end with
different values of D, so they train on differently scaled targets late in training.

### 2.2 The three methods

- **C51** represents the return distribution with 51 fixed atoms on [−10, 10] and trains it with the projected
  distributional Bellman target.
- **HL-Gauss** (histogram loss with Gaussian smoothing; Imani and White, 2018) encodes the scalar target r + γ·Q(s′, a′) as a Gaussian histogram over 51 bins on [−10, 10] (smoothing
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
method, network and seed, so the two form a matched pair. The pair does not share everything. The random streams for
exploration, replay sampling and diagnostics are separate for each run, the two runs were trained in different jobs
on different GPUs, not always of the same type (three runs per GPU for the plain mean-behavior controls, two for the
upper-tail runs), and the GPU kernels are not bit-for-bit deterministic. A difference within a pair therefore contains
ordinary run-to-run variation as well as any effect of the behavior policy; two seeds show how large that variation
can be but do not remove it. The settings (β = 1, the upper half, PDC head 4) were fixed
in advance and not tuned.

### 2.5 Evaluation and summary measures

Evaluation always uses the greedy policy on the mean value with ε = 0.001, under two settings: sticky actions 0.25 (the
primary setting, matching training) and sticky actions 0 (secondary). There are 74 evaluation points per run. Each
point has 10 episodes, except 100 episodes at 10M and at 50M. We report three measures:

- the **final score**, the mean return of the 100 episodes at 50M;
- the **learning-curve area**, the area under the evaluation curve divided by the step span, which also credits
  early learning;
- the **late-training mean**, the average of the last 20 evaluation points (45.25M–50M), which is less sensitive to a
  single snapshot.

The analysis plan treats the final score and the curve area as primary outcomes. Where the measures disagree, the text
says so; appendix A.2c lists the consistency of all three for every comparison.

**Consistency.** The unit of replication is the training seed; there are two per condition. Evaluation episodes are
repeated measurements of one trained agent, not extra seeds. Two seeds cannot support confidence intervals or
significance tests. We therefore call a difference *consistent* when it has the same sign for both seeds under both
evaluation settings. This is a descriptive filter, not a statistical test. For scale, the standard error of a 100-episode
final score is typically about 4% of the score (10–90% range: 1–9%). A consistent label can rest on one sign that is
smaller than this noise; such borderline cases are pointed out where they matter.

**Episode cap.** Episodes end at 27,000 agent steps. In 19 of the 80 runs, at least one final-evaluation episode
reaches this cap, in the worst case 30 of 100. Sixteen of these runs are on Breakout, where truncated episodes usually
score low and lower the run's mean. The other three are PDC Seaquest runs with the plain network: the collapsed
mean-behavior seed 2 (6 truncated episodes) and both upper-tail seeds (13 and 5 at sticky 0.25). In these three runs
the truncated episodes scored below the run's own mean: the agent survived to the cap while scoring little.
Truncated episodes are scored as recorded, as the protocol prescribes.

**Human-normalized score and interquartile mean (IQM).** HNS = (score − random) / (human − random), unclipped, with the reference values of
DQN Zoo. The IQM of a condition sorts its eight run scores (four games × two seeds), drops the two lowest and two
highest, and averages the remaining four. Three cautions apply.
- Seaquest's human reference (42,055) is far above any of our scores, so every Seaquest run has HNS below 0.25. In
  seven of the eight conditions both Seaquest runs are among the dropped values.
- Each IQM averages a different subset of runs. For example, LayerNorm C51 at sticky 0.25 keeps its two Qbert and two
  Asterix runs, while LayerNorm PDC keeps its two Qbert and two Breakout runs. Differences between IQMs therefore
  partly reflect which games survive trimming, and ratios of IQMs are rough.
- The reference was measured with no-op starts and no sticky actions, so our HNS values at sticky 0.25 are not directly
  comparable with published HNS values.

**Run origin.** The plain C51 and HL-Gauss runs continue the earlier study's runs from their 10M checkpoints; all PDC,
LayerNorm and upper-tail runs were trained from step 0 here. A continued run starts from the same initial parameters and
uses the same environment seed as a run trained from scratch would, with identical settings. Its first 10M steps were
run by the earlier study's code, which a bitwise test (run on one node, comparing the two code versions) found to train these runs identically to the
current code, and
the restore at 10M is exact. We know of no difference that this origin introduces. Comparisons between continued and
fresh runs are nevertheless flagged as a precaution, because the two were produced by separate executions. In all
24 plain mean-behavior runs, the action counters and the per-segment code record start where the runs moved to the
final code version (11.8–24.1M steps), not at step 0. Their earlier history is documented by checkpoint hashes and
submission records instead (appendix C).

## 3. Results

### 3.1 Mean-behavior controls with the plain network

![Evaluation curves, plain network](figures/curves_eval_plain_mean_sticky025.png)

*Figure 1. Mean-policy evaluation return with the plain network, sticky 0.25. Thin lines: seeds 1 and 2; thick line:
their mean. The dotted line at 10M marks where the C51 and HL-Gauss runs continue from the earlier study.*

HL-Gauss is the strongest method with the plain network. Four of the twelve per-game final-score comparisons are
consistent, and all four favor HL-Gauss: over C51 on Qbert and Seaquest, and over PDC on Qbert and Breakout. The
curve areas and late-training means agree in all four cases. The IQMs follow the same order: HL-Gauss 0.65, C51 0.48
and PDC 0.35 at sticky 0.25 (0.56, 0.43 and 0.30 at sticky 0).

C51 and PDC have no consistent order in final score on any game. Their learning curves do differ. PDC's curve area is
below C51's on Breakout, Qbert and Asterix but above it on Seaquest, and below HL-Gauss's on all four games. PDC thus
learned more slowly than HL-Gauss everywhere and more slowly than C51 on three of four games.

The clearest final-score case is Seaquest. HL-Gauss ends at 6,215 and 6,686 in its two seeds, while C51 ends at 1,899
and 1,812. Between 22M and 42M, C51 seed 1 fluctuated between about 2,600 and 5,400 at sticky 0.25 (2,000–6,500 at sticky
0) and then fell back, with a matching
decline in its training return. Its reward scale D kept rising in steps from about 27M to 50M (to about 2,000), overlapping
the period of the decline; we note the overlap but have not established a cause. This lead does not enter the IQM, because the Seaquest
scores are trimmed (Section 2.5). On Qbert, HL-Gauss seed 2 rises again after about 30M, to about 8,000.

Extending training to 50M changed the IQM ranking. Between 10M and 50M, the IQM of HL-Gauss at sticky 0.25 rises from 0.37 to 0.65, while
that of C51 is nearly unchanged (0.49 to 0.48). At 10M, C51 was above HL-Gauss.

**An unexplained collapse.** PDC seed 2 on Seaquest ends at 782, against 6,136 for seed 1. Its training return rose to
about 3,000 by 28M and then fell to about 600. No change in the reward scale coincides with
the decline. The cause is unknown. Because the Seaquest scores are trimmed, this run does not affect PDC's IQM.

### 3.2 The effect of LayerNorm

![Evaluation curves, LayerNorm network](figures/curves_eval_layernorm_mean_sticky025.png)

*Figure 2. As Figure 1, LayerNorm network. All LayerNorm runs start at step 0; the 10M line is only a reference.*

**LayerNorm raises every method's score.** All 24 seed-matched pairs (3 methods × 4 games × 2 seeds) score higher with
LayerNorm at sticky 0.25, by factors from 1.12 to 7.8. At sticky 0, 22 of 24 do; the exceptions are two Breakout runs
(PDC seed 2, ×0.75; HL-Gauss seed 1, ×0.89). By the two-seed rule, the improvement is consistent in 10 of the 12
method-by-game cells.

| IQM of HNS (4 games × 2 seeds) | C51 | HL-Gauss | PDC |
|---|---|---|---|
| plain, sticky 0.25 | 0.48 | **0.65** | 0.35 |
| plain, sticky 0 | 0.43 | **0.56** | 0.30 |
| LayerNorm, sticky 0.25 | **2.32** | 1.77 | 1.19 |
| LayerNorm, sticky 0 | **3.00** | 1.59 | 1.03 |

**LayerNorm changes the order, mainly by lifting C51.** With LayerNorm, five per-game final-score comparisons are
consistent. C51 is above PDC on Breakout, Qbert and Seaquest and above HL-Gauss on Breakout, and HL-Gauss is above PDC
on Qbert. HL-Gauss is never consistently above C51, whereas with the plain network every consistent difference favored
HL-Gauss. The planned interaction contrast agrees with this shift. From plain to LayerNorm, the C51 − HL-Gauss
difference grows in both seeds and both settings on Breakout and Seaquest, while no PDC − HL-Gauss contrast is
consistent. A post-hoc PDC − C51 contrast becomes more negative on Breakout, Qbert and Seaquest: with LayerNorm, PDC falls
further behind C51 (appendix A.2b).

**How robust the new order is.** The late-training means agree with it and go further: with LayerNorm, C51 is above
HL-Gauss by this measure on all four games. The curve areas tell a partly different story on Seaquest. There,
HL-Gauss learned faster than C51 in both seeds (larger curve area) and C51 overtook it only after about 30M.

Two of the five final-score results are borderline. Each rests on four seed-by-setting differences, and some of these are
small. On Seaquest, C51's lead over PDC is only 69 points (on scores near 9,400) in one difference and about 1.6
standard errors in another; on Qbert, C51's lead over PDC is under two standard errors in one difference.

The weakest LayerNorm PDC run is again Seaquest seed 2 (4,083 at 50M against
8,957 for seed 1), but it did not collapse: its late-training mean of 7,227 is close to seed 1's 8,589. Why the same
seed is the weak PDC Seaquest run with both networks is unknown. PDC's place behind C51 also holds on Breakout and
Qbert, so it does not depend on this run.

### 3.3 Upper-tail exploration

Each upper-tail run is compared with its matched mean-behavior run: same game, method, network, seed and initial
parameters (Section 2.4). The bonus changes many decisions. Over the whole run, it alters the greedy training action in
17–33% of decisions for C51 and in 30–55% for PDC, with similar ranges for the two networks (appendix A.6).

#### 3.3.1 Plain network

![Evaluation curves, upper-tail runs, plain network](figures/curves_eval_plain_upper_tail_sticky025.png)

*Figure 3. Mean-policy evaluation return of the upper-tail runs, plain network, sticky 0.25 (thin: seeds; thick:
mean). Compare with Figure 1 for the matched mean-behavior runs. Only C51 and PDC have upper-tail runs; the HL-Gauss legend
entry has no line. The dotted line at 10M is only a reference; all upper-tail runs start at step 0.*

**Final score: no consistent effect.** In none of the eight method-by-game cells does the final score move in the same
direction for both seeds under both settings. Individual pairs change a lot, in both directions. On Qbert, C51 seed 1
slightly more than doubles (4,337 to 8,842) while seed 2 falls by about a quarter at sticky 0.25. On Seaquest, C51 seed 2 more than triples (1,812 to
6,521) while seed 1 changes little at sticky 0.25 and falls at sticky 0, and PDC seed 1 falls from 6,136 to 275. The IQMs
change by at most 0.07; PDC's rises slightly at both settings, and C51's falls at sticky 0.25 but rises at sticky 0.

**Curve area and late-training mean: a few consistent effects.**
- *C51 on Qbert improves.* Both the curve area and the late-training mean are higher with the upper-tail policy in
  both seeds under both settings. C51 learned Qbert faster and ended higher on average, even though its final score is
  mixed.
- *Both methods end lower on Breakout.* The late-training mean is lower in both seeds under both settings: by 4–7
  points at sticky 0.25 and by 7–17 points at sticky 0, on late-training means of about 13–60 points. The curve areas and
  final scores do not show this consistently.
- *PDC's Seaquest curve area is lower.* Both upper-tail PDC seeds stayed below about 3,600 at every evaluation point
  and ended at 275 and 1,147. This effect should be read with care. The seed-2 comparison is against the collapsed
  mean-behavior run of Section 3.1, and for that seed the final score and late-training mean are higher with the bonus.
  Only seed 1 loses on all three measures.

**The two methods respond differently.** The analysis plan also compares the two behavior effects directly, as
(upper-tail C51 − mean C51) − (upper-tail PDC − mean PDC). On Seaquest this difference is positive in both seeds under
both settings, in final score and in curve area: the bonus is more favorable to C51 than to PDC there. On Qbert the
curve-area difference is also consistently positive, though the final-score difference is not. On Breakout the
difference goes the other way: it is consistently negative in final score and in curve area. This Breakout result is
borderline: the final-score differences are 2–12 points, two of the four only about two standard errors, and one of
the four curve-area differences is nearly zero. On Asterix nothing is consistent.

**A precaution about run origin.** With the plain network, the mean-behavior C51 runs continue the earlier study's
runs, while every upper-tail run, and every PDC run, starts from step 0 (Section 2.5). We know of no difference this
introduces, but the plain C51 behavior effects, and the comparison of the two methods' effects, could in principle
include it. The LayerNorm runs below do not have this asymmetry.

#### 3.3.2 LayerNorm network

![Evaluation curves, upper-tail runs, LayerNorm network](figures/curves_eval_layernorm_upper_tail_sticky025.png)

*Figure 4. As Figure 3, LayerNorm network. Compare with Figure 2 for the matched mean-behavior runs.*

With LayerNorm, every run starts from step 0 on the same code, so the matched pairs have no difference in origin.

**PDC on Qbert is the one consistent effect, and it is harmful.** Upper-tail PDC scores lower than mean-behavior PDC
in both seeds under both settings, by every measure. The final score falls from 14,073 and 13,989 to 11,312 and 10,407
at sticky 0.25 (by 3,365–4,325 at sticky 0). The curve area falls by 2,312 and 3,828, and the late-training mean by
about 3,300–3,700 at sticky 0.25. Figure 4 shows the shape: both upper-tail PDC seeds stay near 5,000 from about 10M to 33M, while the
mean-behavior runs keep improving. With the plain network, the same comparison was mixed.

**C51 learned Breakout faster with the bonus.** The curve area of upper-tail C51 on Breakout is higher in both seeds under
both settings (by 14 and 19 points at sticky 0.25). Its final score is mixed: it falls from 160.5 to 105.2 in seed 1
and rises from 157.5 to 192.4 in seed 2.

**Other games: no consistent final-score or curve-area effect.** The late-training mean, a secondary measure, is
consistently lower with the bonus for C51 on Qbert, Seaquest and Asterix. On Asterix the decrease (about 230–590
points) is small against a late-training standard deviation of 7,000–13,000. On Seaquest it is about 1,650–1,910
points at sticky 0.25. For PDC on Seaquest the late-training mean is consistently *higher* with the bonus, but by
as little as 47 points in one seed. Asterix final scores again swing widely: upper-tail PDC is about 5,800 lower in both seeds at
sticky 0.25, yet seed 2 is 22,085 higher at sticky 0.

**The two methods respond differently here too.** The difference of the two behavior effects is consistently
positive on Qbert, in final score and curve area: the bonus is more favorable to C51 than to PDC. On Breakout it is
consistently positive in curve area. On Seaquest the final-score difference is consistently negative, so there the bonus is
more favorable to PDC. Among the upper-tail runs themselves, C51 is above PDC in both seeds under both settings on
Breakout, Qbert and Asterix, by all three measures.

**IQMs.** The IQM of upper-tail C51 is above that of mean-behavior C51 at both settings (2.43 against 2.32 at sticky 0.25;
3.48 against 3.00 at sticky 0). For PDC the change has opposite signs at the two settings: 1.00 against 1.19 at sticky
0.25 and 1.50 against 1.03 at sticky 0. Neither change is supported by a consistent per-game final-score effect, and the
IQM keeps a different subset of runs in each condition (Section 2.5).

#### 3.3.3 How the bonus acts, and what it does to the collected data

The analysis plan asked whether the upper-tail policy collects better data, whether it is simply risk-seeking, and
whether new discoveries precede lasting improvement. The measurements below are descriptive. None of them answers the
question of the mean policy, which only evaluation does.

**The bonus mostly breaks near-ties.** In the last 5M training steps of the upper-tail runs (appendix A.10), the median
premium U₀.₅ − μ is about 0.6–1.9 atom spacings for C51 and about 0.24–0.50 for PDC, whose head-4 distributions are
narrower. When the bonus changes a decision, the mean value given up is small: about 0.001–0.005 in rescaled units for
C51 and 0.003–0.011 for PDC. This is similar to the typical gap between the two best mean actions (median 0.001–0.006),
and under 3% of an atom spacing. The bonus therefore mostly reorders actions whose mean values are nearly equal. PDC
changes more decisions than C51 and gives up more mean value per change. The mean-behavior runs do not record these
quantities, so we cannot say how often their own greedy actions are near-ties.

**The behavior policy earns less while training, and the gap is larger for PDC.** Over the last 1M training frames,
upper-tail PDC earns less than mean-behavior PDC in both seeds on every game with LayerNorm, and on three games with the
plain network (Seaquest is mixed, against the collapsed control). With LayerNorm it earns 16–29% as much on Breakout
and 33–69% as much on Asterix. Upper-tail C51 earns less with LayerNorm on Qbert, Seaquest and Asterix in both seeds.
Yet its evaluated mean policy can score far above its training return. On Asterix with LayerNorm, for example, the
upper-tail C51 runs earn about 15,500 in training but score 30,733 and 27,605 in evaluation; the matched mean-behavior
runs score close to their training returns. Acting by the bonus costs reward during training, but this does not carry
over to the mean policy in the same proportion.

**Coverage and new rewards do not show more exploration.** The number of distinct coarse screens per 250K-step window,
averaged over the last 10M steps, is higher with the bonus in only 9 of 32 matched pairs (4 of 16 plain, 5 of 16
LayerNorm). Distinct single-step reward values can only be compared for the LayerNorm pairs, because the plain controls
did not record them from step 0 (appendix C). Upper-tail PDC found more distinct values than mean-behavior PDC on
Seaquest (16 and 15 against 6 and 12) and on Qbert (11 and 9 against 10 and 8), and fewer on Asterix. Upper-tail C51
found fewer on Seaquest (19 and 10 against 24 and 21) and about as many elsewhere (appendix A.9). These counts do not
line up with the score effects. Upper-tail PDC found more reward values on Qbert yet scored consistently lower there.
Its Seaquest seed 2, which found 15 values, gained 5,845 points at 50M, but seed 1, which found 16, lost 1,028.

**Discoveries are not followed by more lasting improvement.** We marked every 250K-step window between 1M and 45M in which a run's
largest single-step reward reached a new high. We then asked whether the evaluated mean policy stayed above its level
of the preceding 2M steps in each of the next five 1M blocks. This definition was set after the curves had been seen,
so it is post hoc. Over all C51 and PDC runs, 40 of 85 such events in the upper-tail runs were followed by sustained
improvement, against 44 of 86 in the mean-behavior runs. The direction differs between cells. Upper-tail C51 has a
higher share with the plain network (12 of 16 against 8 of 22) and a lower one with LayerNorm (8 of 25 against 20 of 32).
This measure gives no evidence that the bonus turns discoveries into lasting gains more often.

**The early picture differs from the final one.** At the matched 10M budget (appendix A.8), some behavior effects are
consistent that are not consistent at 50M:
- *Upper-tail C51 is ahead on Seaquest* with both networks at 10M (by 340–3,000 points). With LayerNorm it
  ends behind at 50M in three of four comparisons.
- *Other consistent 10M effects.* Upper-tail C51 is also ahead on Breakout and Asterix with LayerNorm, and behind on
  Breakout with the plain network. Upper-tail PDC is behind on Seaquest with LayerNorm and on Asterix with the plain
  network.

Of these, only LayerNorm C51 on Breakout remains favorable over the whole run, in curve area. The plain C51 values at
10M compare runs of different origin (Section 2.5).

**Approximation error does not explain the PDC results.** When PDC's head-4 targets are projected onto the fixed atoms,
the mean changes by about 10⁻⁷–10⁻⁵ rescaled units on average (appendix A.11). This is four to six orders of magnitude
below the premium the bonus adds, so projection error cannot drive PDC's bonus. Head 4's mean stays within 0.02 of the base
head's mean. C51's target mass outside the support is also small with both behaviors (Section 3.5).

**Reward scale.** Matched runs can end with different reward scales D, so late in training they learn from differently
scaled targets.
- *Plain Seaquest.* The two largest changes both occur in pairs whose final scales differ strongly. In C51 seed 2 (the
  gain from 1,812 to 6,521), the upper-tail run ends at D ≈ 640 against about 2,060. In PDC seed 1 (the fall from 6,136
  to 275), it ends at about 2,080 against 1,130.
- *LayerNorm Seaquest.* PDC seed 2, which gains 5,845 points, has similar final scales (about 4,050 against 3,520).
  PDC seed 1, whose mean-behavior run ends at D ≈ 720, loses 1,028 points against a final scale of about 4,270. Upper-tail C51 ends at
  about 4,400 and 2,070 against about 6,330 and 6,360.

This co-occurrence does not show that the scale difference caused any score difference, and we have not separated the
two (per-run scales in `results/final-20261202/final_reward_scale.txt`).

**Answer to Q3.** Choosing training actions by the upper half of the predicted return distribution did not improve the
evaluated mean policy in any consistent way. Across 16 method-by-game-by-network cells, the final score moved
consistently in only one, and that move was a loss: LayerNorm PDC on Qbert. The bonus helped learning speed in two
cells, plain C51 on Qbert and LayerNorm C51 on Breakout, without a consistent final gain. Where the two methods
differ, the bonus is more favorable to C51 in most cells: on Qbert and Seaquest with the plain network and on Qbert and
Breakout with LayerNorm. It is more favorable to PDC on Seaquest with LayerNorm and, borderline, on Breakout with the plain network. The measurements
of coverage, reward discovery and approximation error do not reveal a mechanism by which the bonus helps. The bonus
mostly reorders near-tied actions and lowers the reward earned while training. With two seeds and one bonus setting, a
small or game-specific benefit cannot be ruled out.

#### 3.3.4 Learning curves across all conditions

Figures 5 and 6 put every condition side by side. Each row is one game and each column one combination of network
and training behavior. Within a panel, C51, HL-Gauss and PDC share consistent colors and line styles, thin lines are
individual seeds, and the thick line is the mean of the two seeds. All panels in a row share one y-axis, and all panels
share the 0–50M x-axis, so a reader can compare networks and behaviors directly. Evaluation always uses the mean
policy; "upper-tail" refers only to how training actions were chosen. HL-Gauss has no upper-tail runs.

![Learning-curve grid, sticky 0.25](figures/curve_grid_sticky025.png)

*Figure 5. Mean-policy evaluation return for every condition, sticky 0.25 (primary). Rows: games. Columns: plain or
LayerNorm network, with mean or upper-tail training behavior. All 80 runs are complete, so every panel shows both seeds
and their mean.*

![Learning-curve grid, sticky 0](figures/curve_grid_sticky000.png)

*Figure 6. As Figure 5, sticky 0 (secondary).*

The grid shows the main results of Sections 3.1–3.3 at a glance:
- *LayerNorm.* It lifts every method's curve, most of all C51's late in training.
- *Upper-tail, plain network (first and third columns).* Upper-tail C51 runs higher than mean-behavior C51 on Qbert
  for most of training. On Breakout the upper-tail curves sit slightly lower late in training. On Seaquest the
  upper-tail C51 mean ends higher, entirely because of seed 2, while upper-tail PDC stays low throughout.
- *Upper-tail, LayerNorm (second and fourth columns).* Upper-tail PDC on Qbert stalls between about 10M and 33M, and
  upper-tail C51 on Breakout rises earlier.
- *Method order under the bonus.* In the LayerNorm upper-tail column, C51 is well above PDC on Breakout, Qbert and
  Asterix.

Figures 1–4 each show one column, laid out as a row.

### 3.4 Snapshot noise and late-training stability

Single evaluations at 50M can mislead, most of all on Asterix. There, the standard deviation of a mean-behavior run's
last 20 evaluation points is large compared with the score: up to 5,200 with the plain network and up to 24,300 with
LayerNorm (appendix A.1). For example, plain HL-Gauss seed 1 on Asterix scores 1,576 at 50M at sticky 0 but averages
7,670 over its last 20 evaluation points. In all nine consistent final-score method differences among the mean-behavior runs (and the four among the
upper-tail runs), the late-training means agree in sign. The curve areas agree in all but one, LayerNorm C51 against PDC on Seaquest, where the areas are mixed: PDC has
the larger area in seed 1 and C51 in seed 2. Curve
areas also reveal differences that final scores miss, as Sections 3.1 and 3.2 show.

### 3.5 Training diagnostics

The diagnostics found no numerical failure in any run, and they do not explain any method difference.

- **Integrity.** No run produced a non-finite value. Every run completed its full evaluation schedule. In every run
  the update count, the sampled-transition count and the target-copy count match their expected values. At 50M the
  target network equals the online network in every module of all 80 runs.
- **Support errors.** C51's target mass outside [−10, 10] peaks early in training at 0.33% (plain network), 0.35%
  (LayerNorm) and 0.24% (plain upper-tail runs). After 15M it is mostly below 0.06%, with short spikes of up to about 0.1%
  (plain) and 0.2% (LayerNorm Qbert). HL-Gauss and the PDC base head never produce targets outside the support. The
  rescaling keeps nearly all target mass inside the support, as designed.
- **Reward scale.** Paired seeds can end at different scales. Examples: Seaquest HL-Gauss, about 1,100 and 750;
  LayerNorm PDC Seaquest, about 720 and 3,520.
- **PDC's shared network is driven mainly by the auxiliary heads.** In the last 5M steps, the gradient that the eight
  auxiliary losses send into the shared layers is 10–33 times larger in norm than the base head's gradient. The two
  gradients point in similar directions (cosine 0.71–0.89). With equal loss weights, PDC's shared representation is
  therefore shaped mostly by the C51 heads, not by the HL-Gauss head that acts. This is consistent with PDC learning
  more like C51 than like HL-Gauss, but we have not tested it as a cause.
- **PDC heads as actors.** As a diagnostic, each auxiliary head was also evaluated at 50M by acting greedily on its own
  mean value, for 10 episodes per setting. The heads agree with the base head's greedy action in 11–79% of probe states
  (a fixed set of game frames per game, used for diagnostics). At sticky 0.25, in 6 of the 32 PDC runs (3 of the 16
  mean-behavior runs), at least six of the eight heads scored above the base head; the clearest case is plain Breakout
  seed 1 (heads 21–28 against 10.7). These head scores rest on 10 episodes, against 100 for the base head, so they are
  indications, not established differences. The PDC agent always acts with the base head.
- **Representation.** The effective rank of the last hidden layer's features on the probe states has overlapping ranges
  across methods at 10M and 50M (appendix A.12). In LayerNorm runs, the share of normalized vectors with near-zero variance is zero at
  every probe after initialization. The action gaps on the probe are small for every method (about 0.001–0.02 in
  rescaled units).

## 4. Comparison with published and earlier results

These comparisons place our scores in context. None of them is a controlled test: the reward treatment, the
implementation and the number of runs differ from every comparator, and no clipped-reward control was run.

**C51 and HL-Gauss baselines with the same hyperparameters.** Dopamine publishes two C51 baselines with the same
listed hyperparameters as ours, a newer JAX implementation and an older TensorFlow one, both with clipped rewards.
"Stop Regressing" (Farebrother et al., 2024), which studied the HL-Gauss loss of Imani and White (2018) at scale in
deep RL, publishes C51 and HL-Gauss only as training curves; we digitized its values at 200M frames. All rows below use
the mean return of training episodes in the last 1M frames and the IQM over the four per-game means.

| training return, last 1M frames | Breakout | Qbert | Seaquest | Asterix | IQM of HNS |
|---|---|---|---|---|---|
| Dopamine C51, JAX (5 runs) | 314 | 13,308 | 1,914 | 25,834 | 2.04 |
| Dopamine C51, TensorFlow (5 runs) | 202 | 9,762 | 31,026 | 13,453 | 1.17 |
| "Stop Regressing" C51 (digitized, 5 seeds) | ≈ 205 | ≈ 9,632 | ≈ 32,090 | ≈ 13,754 | 1.20 |
| "Stop Regressing" HL-Gauss (digitized, 5 seeds) | ≈ 313 | ≈ 12,382 | ≈ 31,537 | ≈ 21,660 | 1.75 |
| ours C51, plain (2 seeds) | 26 | 4,418 | 1,973 | 6,289 | 0.53 |
| ours HL-Gauss, plain (2 seeds) | 26 | 6,513 | 6,395 | 6,119 | 0.60 |
| ours C51, LayerNorm (2 seeds) | 151 | 15,173 | 8,963 | 28,087 | 2.25 |
| ours HL-Gauss, LayerNorm (2 seeds) | 85 | 14,732 | 8,171 | 15,969 | 1.50 |

*The Dopamine TensorFlow data file does not itself state whether its values are training or evaluation returns;
Dopamine's documentation describes them as training runs. The "Stop Regressing" values are read from training curves at
the last iteration; the paper does not state the averaging window, so the 1M-frame window is inferred.*

**Absolute level.** Plain C51 reaches 8–47% of the published C51 scores on Breakout, Qbert and Asterix. On Seaquest it
matches the JAX baseline (1,914) but is far below the TensorFlow baseline and the paper (about 31,000–32,000); the two
Dopamine baselines disagree with each other by a factor of 16 on this game, for unknown reasons. LayerNorm C51 is above
all three C51 references on Qbert and Asterix, below them on Breakout, and on Seaquest between the JAX value and the
other two. Our plain HL-Gauss is below the paper's HL-Gauss on every game; our LayerNorm HL-Gauss is above it on Qbert
only. Dopamine and the paper used no LayerNorm, so the LayerNorm comparisons mix an architecture change with the other
differences.

**Method order.** The paper's HL-Gauss is above its C51 on Breakout, Qbert and Asterix and level with it on Seaquest.
Our plain network agrees on Qbert, where HL-Gauss is consistently above C51. It differs on Seaquest, where our HL-Gauss
is far above our C51, and on Breakout and Asterix, where our two methods have no consistent order. Both studies give
HL-Gauss the higher four-game IQM with the plain network. Our LayerNorm network reverses the order.

**Reward processing.** The paper does not state its reward processing. Its code base clips rewards by default, but we
could not confirm that the paper did. The paper's C51 scores are close to Dopamine's TensorFlow baseline. Further
comparator detail, including a protocol table, is in appendix B.

**Published evaluation results.** Evaluation scores reported in the Rainbow paper give four-game IQMs of 10.1–11.2
for C51 and 7.2–8.5 for Rainbow, depending on the start condition. C51 ranks above Rainbow on these four games because
of its higher Breakout score; Asterix, the highest game for both, is trimmed from the IQM. These published values use no
sticky actions; the C51 values are about 3.4–3.7 times our LayerNorm C51 evaluation IQM at sticky 0 (3.00). Stronger
agents (IQN, MuZero, Agent57) reach about 14–36. These results use other protocols: mostly no sticky actions, no-op or
human starts, sometimes best-snapshot selection, and in several cases far more computation. They show the range of
published scores; they are not evidence about any method under our protocol.

**Our earlier experiments.** Our earlier multi-task experiments trained one shared network on 26 games, with 100 to 500
times fewer frames per game than here, and reached four-game IQMs of 0.06–0.32. They give context for scale, not a test
of single-task against multi-task training. The earlier 10M single-task study is the first fifth of our plain C51 and
HL-Gauss runs (Section 3.1).

## 5. Interpretation

**Q1, method comparison.** Under rescaled raw rewards and the plain network, HL-Gauss was consistently better than C51
on Qbert and Seaquest and better than PDC on Qbert and Breakout, and it was never consistently worse than either. PDC
did not improve on its HL-Gauss acting head. With its eight C51 heads it was consistently worse than HL-Gauss alone on
two games with the plain network, and worse than C51 on three games with LayerNorm. With the plain network it also
learned more slowly than HL-Gauss on every game. Part of the plain-network gap could reflect run origin, because plain PDC was trained from step
0 while plain HL-Gauss and C51 continue earlier runs; with LayerNorm, all methods start from step 0 and PDC still has the
lowest IQM and trails C51 consistently on three games. With LayerNorm, where all methods start from step 0, PDC trails HL-Gauss consistently in final score on Qbert only;
by curve area and late-training mean it also trails on Breakout. The hypothesis that finite-horizon distributional heads strengthen the shared
network is not supported at this scale. The auxiliary heads send a gradient 10–33 times larger than the base head's
into the shared layers, so PDC's representation is shaped mostly by its C51 heads. Two leads remain open: whether
reweighting the heads would change the picture, and why the auxiliary heads sometimes act better than the base head.

**Q2, normalization.** LayerNorm is the largest effect in the study, and it interacts with the method. With LayerNorm, HL-Gauss's consistent leads over C51 disappear and C51
becomes consistently better on Breakout. By late-training mean, C51 leads on every game, although HL-Gauss still
learns Seaquest faster. The IQMs tell the same story: C51's rises from 0.48 to 2.32 and HL-Gauss's from 0.65 to 1.77. Any statement that one of these losses is
better than another therefore depends on the architecture. The data do not show why LayerNorm helps C51 most.

**Q3, exploration.** The upper-tail bonus changed about a sixth to a half of greedy training decisions (17–55%).
It did not improve the evaluated mean policy of either method on any game with either network. The only consistent
final-score effect was a loss, for PDC on Qbert with LayerNorm. The gains were in learning speed: C51 on Qbert with the
plain network and C51 on Breakout with LayerNorm. Some matched pairs differ by large amounts in both directions, which
two seeds cannot resolve. The two methods respond differently, and the bonus is usually more favorable to C51 than to
PDC. The hypothesis that PDC's finite-horizon heads give a better exploration signal than C51's full distribution is
therefore not supported.

The measurements point away from the intended mechanism. The bonus mostly reorders near-tied actions rather than
choosing actions with clearly lower mean values. It lowers training reward without a matching loss in the evaluated
policy. It does not raise coverage or the rate at which discoveries become lasting improvement, and projection error
does not distort PDC's bonus. Several early advantages at 10M (for example, C51 on Seaquest) faded or reversed by 50M.
These results concern one setting (β = 1, the upper half of the distribution, PDC head 4). They say nothing about other
settings or about how the effect depends on head depth.

## 6. Limitations

- **Two seeds per condition.** Large single-run effects, such as upper-tail C51 on Qbert or PDC on Seaquest, can
  decide whether a difference is consistent. No confidence intervals are reported, because two seeds cannot support
  them.
- **Four games, and IQMs that mostly ignore one of them.** The study covers four games, chosen in the earlier study;
  they are not a representative sample of Atari. Seaquest drops out of almost every IQM, and each IQM keeps a different subset of
  runs (Section 2.5).
- **No clipped-reward control.** Differences from published results cannot be attributed to reward processing, and
  the method comparison may not transfer to clipped rewards.
- **Different run origins.** Plain C51 and HL-Gauss continue the earlier study's runs from 10M; all other runs were
  trained from step 0. Settings are identical and the restores are exact, but the asymmetry remains. It affects the
  plain-network method comparisons and the plain C51 behavior effects, not the LayerNorm results.
- **Incomplete records for the plain controls.** Their action counters, coverage history and distinct-reward records
  start at their move to the final code (11.8–24.1M steps). Coverage is therefore compared only per window, and
  reward discovery only for the LayerNorm pairs.
- **One upper-tail setting.** The bonus weight, the tail fraction and the PDC head were fixed in advance. Other settings
  could behave differently.
- **Mechanism quantities only for the upper-tail runs.** The mean-behavior runs do not record the premium, the
  sacrifice or the near-tie measures, so these cannot be compared across behaviors. The discovery analysis uses a
  definition chosen after the curves had been seen, and the tables of appendix A.8–A.12 have not been recomputed by
  an independent script.
- **Restarts.** 45 of the 80 runs were restarted at least once (preemptions, node problems, storage write errors, and a
  planned code update for the plain controls). Each restart resumed from a verified checkpoint, including the replay
  buffer, with exact step counts; work after the checkpoint was repeated. We do not expect restarts to change results,
  but we have not tested this directly.

## 7. Next steps

This report completes the planned study. Four questions remain open; each needs new experiments:
- a clipped-reward control, to separate reward treatment from the other differences to published results;
- more seeds on the cells where single runs decide the outcome (plain Seaquest, LayerNorm Asterix);
- PDC with reweighted auxiliary losses, to test whether the auxiliary gradient's dominance of the shared layers
  explains PDC's position;
- other upper-tail settings (weight, tail fraction, PDC head), if exploration is pursued further.

## References

- Bellemare, Dabney and Munos (2017). A distributional perspective on reinforcement learning (C51). ICML.
- Castro et al. (2018). Dopamine: a research framework for deep reinforcement learning. arXiv:1812.06110. Baseline data
  from google/dopamine (commit 1cba1f9).
- Farebrother et al. (2024). Stop regressing: training value functions via classification for scalable deep RL.
  arXiv:2403.03950v1.
- Hessel et al. (2018). Rainbow: combining improvements in deep reinforcement learning. AAAI.
- Imani and White (2018). Improving regression performance with distributional losses. ICML.
- Machado et al. (2018). Revisiting the Arcade Learning Environment. JAIR.
- Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature.
- DQN Zoo human and random reference scores: google-deepmind/dqn_zoo, `atari_data.py` (commit 359945d).
- Other published comparators (IQN, MuZero, Agent57, MEME, BBF) and their exact tables are listed in appendix B.
