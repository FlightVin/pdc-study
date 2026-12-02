# Distributional value learning on Atari at 50M steps: C51, HL-Gauss and PDC with rescaled raw rewards, LayerNorm, and upper-tail exploration

**Status: final; all 80 runs complete; not externally reviewed.** The study covers four games (Breakout, Qbert,
Seaquest, Asterix) with two training seeds per condition: 48 mean-behavior runs, which act greedily on the mean value, and
32 upper-tail runs, which act by an upper-tail exploration policy. A planned extension to four more games was cancelled. Per-run tables,
comparator material and reproduction details are in the appendix ([report_appendix.md](report_appendix.md)).

## Summary

We trained three distributional value learners for 50 million agent steps (200 million frames) per game. C51 learns a
full return distribution, HL-Gauss learns the mean value as a classification problem, and PDC combines an HL-Gauss
acting head with eight auxiliary C51 heads. Rewards keep their natural magnitudes and are divided by a running scale
instead of being clipped. We asked three questions.

**Q1. How do the methods compare?** With the standard ("plain") network, HL-Gauss is the strongest method. Every
per-game final-score difference that holds for both seeds in both evaluation settings favors HL-Gauss. PDC has the lowest summary
score (IQM; Section 2.5), never beats HL-Gauss consistently, and learns more slowly than HL-Gauss on all four games.
Adding eight auxiliary C51 heads to an HL-Gauss acting head (PDC) did not outperform HL-Gauss alone.

**Q2. Does LayerNorm change the comparison?** LayerNorm is the largest effect in the study. At sticky 0.25 all 24
seed-matched pairs score higher with it (22 of 24 at sticky 0), and C51 gains most. With LayerNorm, HL-Gauss is never
consistently above C51 in final score, C51 is
consistently above PDC on three games (two of them borderline; Section 2.5), and C51 has the highest IQM. Which method is best therefore depends
on the network.

**Q3. Does upper-tail exploration help?** Choosing training actions by the upper half of the predicted return
distribution did not improve the final evaluated policy. In 16 combinations of method, game and network, the final
score changed consistently only once, and that change was a loss (PDC on Qbert with LayerNorm). The policy helped C51
learn faster on two games without a consistent final-score gain. Curve area rose and fell equally often (two cells each), and the secondary
late-training mean fell in six cells and rose in two (Section 3.3). Our measurements, some defined post hoc, found no sign that the policy collected more useful experience. For C51 it mostly swaps actions whose values
are nearly equal; it lowers the reward PDC earns while training; and it does not raise screen coverage or turn new
discoveries into lasting gains more often.

All conclusions rest on four games and two seeds per condition, so none is a significance test. Some comparisons mix
runs that continue an earlier study, or changed code version during training, with runs trained from step 0 on one
code version (Section 2.5). The IQM summaries were added after the analysis plan (post hoc). No clipped-reward control was
run, so we cannot say how much of the gap to published C51 results comes from the reward treatment (Section 4).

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

The comparisons by game, seed and evaluation setting, and the consistency rule, were fixed in an analysis plan before
any result of this extension was read. Several items were added later and are post hoc or descriptive:
- the IQM summaries across games, including the 10M-to-50M change in IQM ranking;
- the PDC − C51 architecture contrast;
- the comparison of C51 with PDC within the upper-tail runs;
- the evaluation of PDC's auxiliary heads as actors;
- the exact definition of "discovery followed by sustained improvement" (Section 3.3.3);
- the label "borderline" for consistent differences that include one smaller than two standard errors;
- the coverage summary over the 40–50M windows, compared per window only.

All are secondary to the planned comparisons.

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
5–15M steps (read from the diagnostics figures) and afterwards changes only occasionally; in a few runs it keeps rising late in training (plain C51
Seaquest seed 1 grows to about 2,100 by 50M). Values and returns after this scaling are in *rescaled units*.

### 2.2 The three methods

- **C51** represents the return distribution with 51 fixed atoms on [−10, 10], spaced 0.4 rescaled units apart (the
  *atom spacing*). It trains toward the distribution of r + γZ(s′, a′), projected back onto the fixed atoms.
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
method, network and seed, so the two form a matched pair. The pair does not share everything. Each run has its own random
streams for exploration and replay sampling, the two runs were trained in different jobs on different GPUs, and the GPU
kernels are not bit-for-bit deterministic. A difference within a pair therefore contains
ordinary run-to-run variation as well as any effect of the behavior policy; two seeds show how large that variation
can be but do not remove it. The settings (β = 1, the upper half, PDC head 4) were fixed
in advance and not tuned.

### 2.5 Evaluation and summary measures

Evaluation always uses the *mean policy*: the greedy action on the mean value, with ε = 0.001. This holds for
upper-tail runs too; "upper-tail" describes only how training actions were chosen. Each evaluation runs under two
settings of the sticky-action probability: 0.25, the primary setting, which matches training, and 0, the secondary
setting. There are 74 evaluation points per run. Each point has 10 episodes, except the points at 10M and 50M, which
have 100. We report three measures:

- the **final score**, the mean return of the 100 episodes at 50M (primary);
- the **curve area**, the area under the evaluation curve divided by the step span, which also credits early
  learning (primary); a larger curve area means the run learned faster;
- the **late-training mean**, the average of the last 20 evaluation points (45.25M–50M), which is less sensitive to a
  single snapshot (secondary).

**Consistency.** The unit of replication is the training seed; there are two per condition. Evaluation episodes are
repeated measurements of one trained agent, not extra seeds. Two seeds cannot support confidence intervals or
significance tests. We therefore call a difference *consistent* when it has the same sign for both seeds under both
evaluation settings. This is a descriptive filter, not a statistical test. For scale, the standard error of a
100-episode final score is typically about 4% of the score (10–90% range: 1–9%). We call a consistent difference
*borderline* when at least one of its four seed-by-setting differences is smaller than two standard errors of that
difference, where the standard error of a difference is the root sum of squares of the runs' standard errors. Appendix A.2c lists all
three measures for every method comparison, and A.3 the behavior comparisons.

**Episode cap.** Episodes end at 27,000 agent steps. In 19 of the 80 runs, at least one final-evaluation episode
reaches this cap, in the worst case 30 of 100. Sixteen of these runs are on Breakout, where truncated episodes usually
score low. The other three are plain-network PDC runs on Seaquest that survive to the cap while scoring little. Truncated
episodes are scored as recorded, as the protocol prescribes.

**Human-normalized score and interquartile mean (IQM).** The human-normalized score (HNS) is (score − random) /
(human − random), unclipped, with the reference values of DQN Zoo. The IQM of a condition sorts its eight run scores
(four games × two seeds), drops the two lowest and two highest, and averages the remaining four. IQMs were added after
the analysis plan was fixed, so they are secondary, post-hoc summaries. Three cautions apply.
- Seaquest's human reference (42,055) is far above any of our scores, so every Seaquest run has HNS below 0.28. Both
  Seaquest runs are dropped from 18 of the 20 IQMs (10 conditions × 2 settings); the exception is plain upper-tail
  C51, which keeps its Seaquest seed-2 run.
- Each IQM averages a different subset of runs. LayerNorm C51 at sticky 0.25, for example, keeps its Qbert and
  Asterix runs, while LayerNorm PDC keeps its Qbert and Breakout runs. Differences between IQMs therefore partly
  reflect which games survive trimming.
- The reference was measured with no-op starts and no sticky actions, so our HNS values are not directly comparable
  with published HNS values.

**Run origin.** The plain C51 and HL-Gauss runs continue the earlier study's runs from their 10M checkpoints. All other
runs were trained from step 0 here. The continued runs use the same initial parameters, environment seeds and
settings, and the restore at 10M is exact. In addition, all 24 plain-network mean-behavior runs, including the 8 plain PDC
runs, moved once to the final code version during training (at 11.8–24.1M steps). The final version added diagnostics and the upper-tail policy. A bitwise regression test on one node found that it
leaves mean-behavior training unchanged. The LayerNorm runs and all
upper-tail runs used the final code version throughout. We know of no difference that either history introduces.
Because the runs were produced by separate executions, we flag the comparisons that mix them:
- the plain-network method comparisons;
- the LayerNorm effect, which compares plain with LayerNorm runs;
- the plain-network behavior effects.

Appendix C gives the continuation and code records.

## 3. Results

### 3.1 Method comparison with the plain network

![Evaluation curves, plain network](figures/curves_eval_plain_mean_sticky025.png)

*Figure 1. Mean-policy evaluation return with the plain network, sticky 0.25. Thin lines: seeds 1 and 2; thick line:
their mean. The dotted line at 10M marks where the C51 and HL-Gauss runs continue from the earlier study.*

HL-Gauss is the strongest method with the plain network. Four of the twelve per-game final-score comparisons are
consistent, and all four favor HL-Gauss: over C51 on Qbert and Seaquest, and over PDC on Qbert and Breakout. The
curve areas and late-training means agree in all four cases. The IQMs follow the same order: HL-Gauss 0.65, C51 0.48
and PDC 0.35 at sticky 0.25 (0.56, 0.43 and 0.30 at sticky 0).

C51 has no consistent final-score order against HL-Gauss on Breakout or Asterix, but on Breakout it learned more
slowly (smaller curve area in both seeds and both settings). C51 and PDC have no consistent order in final score on
any game. Their learning curves do differ. PDC's curve area is
below C51's on Breakout, Qbert and Asterix but above it on Seaquest, and below HL-Gauss's on all four games. PDC thus
learned more slowly than HL-Gauss everywhere and more slowly than C51 on three of four games.

The clearest final-score case is Seaquest. HL-Gauss ends at 6,215 and 6,686 in its two seeds, while C51 ends at 1,899
and 1,812. C51 seed 1 peaked near 5,300 at 27M, averaged about 4,000 until 42M and then fell back, with a matching decline in its
training return. Over the same period its reward scale D kept rising in steps, to about 2,100 at 50M; we have not
established a cause. Because the Seaquest scores are trimmed, this lead does not enter the IQM (Section 2.5).

Extending training to 50M changed the IQM ranking. At 10M, C51 was above HL-Gauss (0.49 against 0.37 at sticky 0.25);
by 50M HL-Gauss had risen to 0.65 while C51 stayed at 0.48.

**An unexplained collapse.** PDC seed 2 on Seaquest ends at 782, against 6,136 for seed 1. Its training return rose to
about 3,000 by 28M and then fell to about 600 (read from the training-return figures), with no change in the reward
scale at the time. From about 30M its gradient norm grew about threefold, most in the first convolutional layer, and the gap
between head 4's mean and the base mean doubled. We did not find the cause. C51 seed 2 on Seaquest also ends lower
at 50M (1,812) than at 10M (2,469).

These plain-network comparisons mix run origins (Section 2.5).

### 3.2 The effect of LayerNorm

![Evaluation curves, LayerNorm network](figures/curves_eval_layernorm_mean_sticky025.png)

*Figure 2. As Figure 1, LayerNorm network. All LayerNorm runs start at step 0; the 10M line is only a reference.*

**LayerNorm raises every method's score.** All 24 seed-matched pairs (3 methods × 4 games × 2 seeds) score higher with
LayerNorm at sticky 0.25, by factors from 1.12 to 7.8. At sticky 0, 22 of 24 do; the exceptions are two Breakout runs
(PDC seed 2, ×0.75; HL-Gauss seed 1, ×0.89). By the two-seed rule, the improvement is consistent in 10 of the 12
method-by-game cells.

| IQM of HNS (4 games × 2 seeds; post hoc) | C51 | HL-Gauss | PDC |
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
HL-Gauss learned faster than C51 in both seeds (larger curve area) and C51 overtook it only after about 30–35M.

Two of the five final-score results are borderline: C51's lead over PDC on Qbert includes one difference of 1.7
standard errors, and its lead on Seaquest includes two (1.6 and 0.08 standard errors).

The weakest LayerNorm PDC run is again Seaquest seed 2 (4,083 at 50M against
8,957 for seed 1), but it did not collapse: its late-training mean of 7,227 is close to seed 1's 8,589. Why the same
seed is the weak PDC Seaquest run with both networks is unknown. PDC's place behind C51 also holds on Breakout and
Qbert, so it does not depend on this run. The size of the LayerNorm gain mixes run histories for all three methods (Section 2.5).

### 3.3 Upper-tail exploration

Each upper-tail run is compared with its matched mean-behavior run: same game, method, network, seed and initial
parameters (Section 2.4). The upper-tail policy changes many decisions: over the whole run it alters the greedy
training action in 17–33% of decisions for C51 and in 30–55% for PDC, with similar ranges for both networks
(appendix A.6). Per-pair differences are in appendix A.3.

#### 3.3.1 Plain network

![Evaluation curves, upper-tail runs, plain network](figures/curves_eval_plain_upper_tail_sticky025.png)

*Figure 3. Mean-policy evaluation return of the upper-tail runs, plain network, sticky 0.25 (thin: seeds; thick:
mean). Compare with Figure 1 for the matched mean-behavior runs. HL-Gauss has no upper-tail runs.*

With the plain network, the upper-tail policy changed no final score consistently. Individual pairs moved a lot in
both directions. On Qbert, C51 seed 1 roughly doubled (4,337 to 8,842) while seed 2 fell by about a quarter. On
Seaquest, C51 seed 2 more than tripled (1,812 to 6,521), and PDC seed 1 fell from 6,136 to 275.

The other two measures show a few consistent effects:
- **C51 on Qbert learned faster and had a higher late-training mean.** Its curve area and late-training mean are higher in both seeds
  under both settings, although its final score is mixed.
- **PDC on Seaquest learned more slowly.** Its curve area is lower in both seeds. This needs care: the seed-2
  comparison is against the collapsed mean-behavior run of Section 3.1, and for that seed the final score and
  late-training mean are higher with the upper-tail policy.
- **Both methods had lower late-training means on Breakout.** The late-training mean is lower in both seeds under
  both settings, by 4–17 points; the mean-behavior runs' late-training means are 20–59.

The two methods respond differently. We compare their effects directly as (upper-tail C51 − mean C51) − (upper-tail
PDC − mean PDC). The upper-tail policy is more favorable to C51 on Seaquest, in final score and curve area, and on Qbert, in curve area.
It is more favorable to PDC on Breakout, by small margins (the smallest of the four final-score differences is 2.1
standard errors). Within the upper-tail runs, C51 is above PDC on Seaquest by all three measures, but the final-score
result is borderline: seed 1 at sticky 0 differs by 17 points, 0.4 standard errors.

The IQMs of the plain upper-tail runs change little and in mixed directions. Upper-tail C51 is lower than
mean-behavior C51 at sticky 0.25 (0.43 against 0.48) and higher at sticky 0 (0.48 against 0.43). Upper-tail PDC is higher in both settings
(0.39 against 0.35; 0.36 against 0.30). No consistent per-game final-score effect supports these changes.

These plain-network behavior comparisons mix run histories (Section 2.5). Appendix A.2c and A.3 list further
consistent differences in the secondary late-training mean, for example upper-tail C51 above PDC on Qbert.

#### 3.3.2 LayerNorm network

![Evaluation curves, upper-tail runs, LayerNorm network](figures/curves_eval_layernorm_upper_tail_sticky025.png)

*Figure 4. As Figure 3, LayerNorm network. Compare with Figure 2 for the matched mean-behavior runs.*

With LayerNorm, every run started from step 0 on the final code version, so these pairs have no difference in origin.

**PDC on Qbert is the one consistent final-score effect in the study, and it is a loss.** Upper-tail PDC is lower in
both seeds under both settings, by every measure. Its final scores at sticky 0.25 fall from about 14,000 to 11,312
and 10,407. Figure 4 shows why: upper-tail PDC stays near 5,000 from about 10M until 27M (seed 1) or 35M (seed 2),
while the mean-behavior runs keep improving.

**C51 on Breakout learned faster.** Its curve area is higher in both seeds under both settings. The final score is
mixed: it falls from 160.5 to 105.2 in seed 1 and rises from 157.5 to 192.4 in seed 2.

**Other games show no consistent final-score or curve-area effect.** By the secondary late-training mean, upper-tail
C51 is lower on Qbert, Seaquest and Asterix, and upper-tail PDC is higher on Seaquest (by as little as 47 points in
one seed). The measures disagree for C51 on Qbert: the late-training mean is lower, yet the final score at sticky
0.25 is higher in both seeds. On Asterix, single evaluations swing by thousands of points (Section 3.4).

The two methods again respond differently. The upper-tail policy is more favorable to C51 on Qbert, in final score
and curve area, and on Breakout, in curve area. It is more favorable to PDC on Seaquest, in final score. Within the
upper-tail runs, C51 is above PDC on Breakout, Qbert and Asterix by all three measures; the Asterix final-score
result is borderline (1.9 standard errors). On Seaquest, upper-tail PDC has the higher late-training mean.

The IQM of upper-tail C51 is higher than that of mean-behavior C51 in both settings (2.43 against 2.32 at sticky
0.25). The IQM of upper-tail PDC is lower at sticky 0.25 (1.00 against 1.19) and higher at sticky 0 (1.50 against 1.03). No consistent per-game final-score
gain supports either change.

#### 3.3.3 How the upper-tail policy acts

The analysis plan asked three questions about mechanism. Does the policy collect better data? Is it simply
risk-seeking? Do new discoveries precede lasting improvement? The measurements are descriptive, and they come from
training, not from evaluation. Values per run are in appendix A.8–A.11.

**C51 swaps near-tied actions; PDC gives up more value.** Late in training, the median premium U₀.₅ − μ is about 0.6–1.9
atom spacings for C51 and 0.24–0.50 for PDC, whose head-4 distributions are narrower. When the premium changes a C51
decision, the mean value given up is about the size of the typical gap between the two best actions (0.6–1.3 times
that gap). C51 therefore mostly swaps actions whose mean values are nearly equal. PDC changes more decisions, and each
change gives up 1.5–3.1 times that gap. The mean-behavior runs do not record these quantities.

**PDC earns much less while training; C51 is mixed.** Over the last 1M training frames, upper-tail PDC earns less than
mean-behavior PDC in both seeds on every game with LayerNorm (16–30% as much on Breakout) and on three of four games
with the plain network. In one plain-network run, upper-tail PDC on Breakout seed 1, the training behavior
collapsed from about 25M: its training return fell from about 23 to 4 and its screen coverage from about 32,000 to
3,700 cells per window. Its evaluated mean policy still scored like mean-behavior PDC (11.2 against 10.7). Upper-tail C51 earns less on three games with LayerNorm, but more in several plain-network
pairs. The evaluated mean policy does not lose in the same proportion. On Asterix with LayerNorm, upper-tail C51
earns about 15,500 in training but scores about 31,000 and 28,000 in evaluation. The matched mean-behavior C51 runs score close to
their training returns. A gap between training and evaluation return is not unique to the upper-tail policy, however:
LayerNorm mean-behavior PDC seed 1 on Asterix earns 10,379 in training and scores 28,825 in evaluation.

**Coverage and reward discovery show no gain.** The coverage proxy counts the distinct coarse screens per 250K-step
window, after reducing each frame to a 7 × 7 grid of quantized block averages. Over the last 10M steps it is higher
with the upper-tail policy in only 9 of 32 matched pairs. For distinct reward values, only the LayerNorm pairs can be
compared, because the plain mean-behavior runs did not record them from step 0. Upper-tail PDC found more values on
Seaquest and Qbert and fewer on Asterix. Upper-tail C51 found fewer on Seaquest and about as many elsewhere. These
counts do not track the scores: upper-tail PDC found one more reward value per seed on Qbert, where its scores fell.

**Discoveries do not lead to lasting gains more often.** We marked each 250K-step window between 1M and 45M in which a
run's largest single-step reward reached a new high. We then asked whether the evaluated policy stayed above its
level of the preceding 2M steps in each of the next five 1M blocks. This definition was set after the curves had been
seen. In the upper-tail runs, 40 of 85 such events were followed by sustained improvement, against 44 of 86 in the
matched mean-behavior runs.

**Effects at 10M mostly did not persist.** At the matched 10M budget, seven behavior effects are consistent in final
score: four gains and three losses (appendix A.8). At 50M only one final-score effect is consistent, the LayerNorm PDC
Qbert loss, which was not among the seven. Two of the seven persist in another measure. LayerNorm C51 on Breakout, a gain,
keeps a larger curve area. Plain C51 on Breakout, a loss, keeps a lower late-training mean. Upper-tail C51 led on
Seaquest at 10M with both networks; with LayerNorm it ends behind at 50M in three of four comparisons. By late-training
mean, three of the seven 10M effects reversed sign: LayerNorm C51 on Seaquest and on Asterix (gains at 10M) and
LayerNorm PDC on Seaquest (a loss at 10M).

These measurements reveal no mechanism by which the upper-tail policy would help. Projection error in PDC's premium
and differences in reward scale were also examined (Section 3.5).

#### 3.3.4 Learning curves across all conditions

Figures 5 and 6 show every condition side by side. Each row is one game and each column one combination of network
and training behavior. C51, HL-Gauss and PDC keep the same colors and line styles. Thin lines are seeds, and the
thick line is their mean. Panels in a row share one y-axis, and all panels share the x-axis. Figures 1–4 above are the
four columns of this grid, one per figure.

![Learning-curve grid, sticky 0.25](figures/curve_grid_sticky025.png)

*Figure 5. Mean-policy evaluation return for every condition, sticky 0.25 (primary). Rows: games. Columns: plain or
LayerNorm network, with mean or upper-tail training behavior.*

![Learning-curve grid, sticky 0](figures/curve_grid_sticky000.png)

*Figure 6. As Figure 5, sticky 0 (secondary).*

The grid shows two results at a glance. LayerNorm lifts every method's curve, most of all C51's late in training. And
under the upper-tail policy with LayerNorm, C51 stays well above PDC on Breakout, Qbert and Asterix.

### 3.4 Snapshot noise and late-training stability

Single evaluations at 50M can mislead, most of all on Asterix. There, the standard deviation of a run's last 20
evaluation points is large compared with the score: up to 5,200 with the plain network and up to 24,300 with
LayerNorm (appendix A.1). Plain HL-Gauss seed 1 on Asterix, for example, scores 1,576 at 50M at sticky 0 but averages
7,670 over its last 20 evaluation points. The consistent final-score method differences hold up under the other
measures. All 13 (nine among the mean-behavior runs, four among the upper-tail runs) agree in sign with the
late-training means. The curve areas agree in all but one, LayerNorm C51 against PDC on Seaquest, where PDC has the
larger area in seed 1 and C51 in seed 2. Four of the 13 are borderline, all C51 above PDC: LayerNorm Seaquest
and Qbert, plain upper-tail Seaquest and LayerNorm upper-tail Asterix. The smallest difference is 69 points on
LayerNorm Seaquest, 0.08 standard errors. Curve areas also reveal differences that final scores miss, such as plain C51 learning Breakout more slowly than
HL-Gauss (Section 3.1).

### 3.5 Training diagnostics

The diagnostics found no numerical failure in any run, and none was shown to explain a method or behavior difference.

**Integrity.** No run produced a non-finite value, and every run completed its evaluation schedule. In every run the
update count, sampled-transition count and target-copy count match their expected values. At 50M the target network
equals the online network in every module of all 80 runs.

**Support and projection errors.** C51's target mass outside [−10, 10] peaks early in training at 0.24–0.35% and
afterwards stays mostly below 0.06%, with short spikes up to about 0.2%. These values are read from the diagnostics
figures of the mean-behavior and plain upper-tail runs; we did not examine this measure for the LayerNorm
upper-tail runs. HL-Gauss and the PDC base head never produce targets outside the support. When
PDC's head-4 targets are projected onto the fixed atoms, the mean changes by only 10⁻⁷–10⁻⁵ in rescaled units on
average. This is four to six orders of magnitude below the premium, so projection error cannot drive PDC's
upper-tail policy (appendix A.11).

**Reward scale.** The two seeds of one condition, and the two runs of a matched pair, can end at different scales D.
Late in training they therefore learn from differently scaled targets. Two of the largest plain-network behavior
effects on Seaquest occur in pairs whose final scales differ by factors of about 3.2 and 1.8: the C51 seed-2 gain
and the PDC seed-1 loss. With LayerNorm, large Seaquest changes occur both with similar and with very different
scales. We have not separated scale from other causes (final scales in appendix A.3).

**PDC's auxiliary gradients dominate its shared layers.** In the last 5M steps, the gradient of the eight auxiliary
losses in the shared layers is 9.9–33 times larger in norm than the base head's gradient. The two point in similar
directions (cosine 0.71–0.89). With equal loss weights, the auxiliary C51 heads therefore dominate the shared-layer
update in magnitude, not the HL-Gauss head that acts. We have not tested whether this explains PDC's results.

**PDC heads as actors.** As a diagnostic, each auxiliary head was also evaluated at 50M, acting greedily on its own
mean value, for 10 episodes per setting. On the probe states, the fixed set of game frames per game used for diagnostics,
the heads agree with the base head's greedy action in 11–79% of states. At sticky 0.25, in 6 of the 32 PDC runs, at
least six of the eight heads scored above the base head; the clearest case is plain Breakout seed 1 (auxiliary-head scores 21–28
against the base head's 10.7). These head scores rest on 10 episodes, against 100 for the base head, so they are indications, not
established differences.

**Representation.** On the probe states, the effective rank of the last hidden layer's features (roughly, how many
feature directions are in use) has overlapping ranges across methods at 10M and 50M (appendix A.12). In LayerNorm
runs, the share of normalized vectors with near-zero variance is zero at every probe after initialization.

## 4. Comparison with published and earlier results

These comparisons place our scores in context. None of them is a controlled test: the reward treatment, the
implementation and the number of runs differ from every comparator, and no clipped-reward control was run.

**C51 and HL-Gauss baselines with the same hyperparameters.** Dopamine publishes two C51 baselines with the same
listed hyperparameters as ours, a newer JAX implementation and an older TensorFlow one, both with clipped rewards.
"Stop Regressing" (Farebrother et al., 2024), which studied the HL-Gauss loss of Imani and White (2018) at scale in
deep RL, publishes C51 and HL-Gauss only as training curves; we digitized its values at 200M frames. All rows below use
the mean return of training episodes in the last 1M frames. The IQM in this table is taken over the four per-game
means, because the comparators publish per-game values; it is therefore not the same statistic as the run-level IQM of
Section 3.

| training return, last 1M frames | Breakout | Qbert | Seaquest | Asterix | IQM of HNS |
|---|---|---|---|---|---|
| Dopamine C51, JAX (5 runs) | 314 | 13,308 | 1,914 | 25,834 | 2.04 |
| Dopamine C51, TensorFlow (5 runs) | 202 | 9,762 | 31,026 | 13,453 | 1.17 |
| "Stop Regressing" C51 (digitized, 5 seeds) | ≈ 205 | ≈ 9,632 | ≈ 32,090 | ≈ 13,754 | 1.20 |
| "Stop Regressing" HL-Gauss (digitized, 5 seeds) | ≈ 313 | ≈ 12,382 | ≈ 31,537 | ≈ 21,660 | 1.75 |
| ours C51, plain (2 seeds) | 26 | 4,418 | 1,973 | 6,289 | 0.53 |
| ours HL-Gauss, plain (2 seeds) | 26 | 6,513 | 6,394 | 6,119 | 0.60 |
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
on Qbert and Seaquest and better than PDC on Qbert and Breakout. It was never consistently worse than either. PDC did
not improve on its own HL-Gauss acting head. It was consistently worse than HL-Gauss alone on two games with the
plain network, and worse than C51 on three games with LayerNorm. Part of the plain-network gap could reflect run
origin, but the LayerNorm runs, which share one origin, also put PDC last by IQM (whose kept games differ between methods) and below C51 on three games (two of them borderline);
HL-Gauss is also consistently above PDC on Qbert. The hypothesis that finite-horizon
distributional heads strengthen the shared network is not supported at this scale. Two observations remain open
leads. With equal loss weights, the auxiliary heads dominate the shared-layer update, so reweighting them might change
the picture. The auxiliary heads sometimes act better than the base head, although
these readouts rest on only 10 episodes each.

**Q2, normalization.** LayerNorm is the largest effect in the study, and it interacts with the method. With LayerNorm,
HL-Gauss's consistent leads over C51 disappear and C51 becomes consistently better on Breakout. C51 also leads every
game by late-training mean, although HL-Gauss still learns Seaquest faster. C51's IQM rises from 0.48 to 2.32 and
HL-Gauss's from 0.65 to 1.77 (post-hoc summaries; the plain and LayerNorm runs have different histories, Section 2.5). Any statement that one of these losses is better than another therefore depends on the
architecture. The data do not show why LayerNorm helps C51 most.

**Q3, exploration.** The upper-tail policy changed 17–55% of greedy training decisions. It did
not improve the final evaluated policy of either method on any game with either network. Its effects, in summary:
- *Final score.* Only one effect is consistent, a loss for PDC on Qbert with LayerNorm.
- *Curve area.* There are two gains, for C51 on Qbert (plain) and on Breakout (LayerNorm), and two losses, for PDC on
  Seaquest (plain) and on Qbert (LayerNorm).
- *Late-training mean (secondary).* It is lower in six method-by-game cells and higher in two.
- *Method difference.* Of the six cells where the two methods' responses differ consistently, four favor C51 and two
  favor PDC.

The hypothesis that PDC's finite-horizon heads give a better exploration signal than C51's full distribution is
therefore not supported.

The measurements in Section 3.3.3 also argue against the intended mechanism:
- For C51 the policy mostly swaps near-tied actions.
- It costs PDC much of its training reward without a matching loss in the evaluated policy.
- It does not raise coverage or the rate at which discoveries become lasting gains.
- Effects present at 10M mostly did not persist.

These conclusions concern one setting of the upper-tail policy (weight β = 1, the upper half of the distribution, PDC
head 4) and two seeds. A small or game-specific benefit, or a benefit at other settings, cannot be ruled out.

## 6. Limitations

- **Two seeds per condition.** Single runs can decide whether a difference is consistent, and no confidence intervals
  can be computed.
- **Four games.** They were chosen in the earlier study and are not a representative sample of Atari. Seaquest drops
  out of almost every IQM, and each IQM keeps a different subset of runs.
- **No clipped-reward control.** Differences from published results cannot be attributed to reward processing, and
  the method comparison may not transfer to clipped rewards.
- **Different run histories.** Plain C51 and HL-Gauss continue earlier runs, and all plain mean-behavior runs changed
  code version once during training (Section 2.5). The LayerNorm results do not have this asymmetry among themselves.
- **Incomplete records for the plain mean-behavior runs.** Their action counters, coverage history and reward-value
  records start at their move to the final code version (11.8–24.1M steps). Coverage is therefore compared only per
  window, and reward discovery only for the LayerNorm pairs.
- **One upper-tail setting.** The premium weight, the tail fraction and the PDC head were fixed in advance.
- **Mechanism measures only for upper-tail runs.** The mean-behavior runs do not record the premium or the near-tie
  measures. The discovery measure was defined after the curves had been seen. The tables of appendix A.8–A.12 come
  from one analysis script and were not recomputed independently.
- **Restarts.** 45 of the 80 runs were restarted at least once, after preemptions, node problems, storage write errors
  or the planned code move. Each restart resumed from a verified checkpoint, including the replay buffer, with exact
  step counts. We do not expect restarts to change results, but we have not tested this directly.

## 7. Next steps

This report completes the planned study. Four open questions would need new experiments:
- a clipped-reward control, to separate reward treatment from the other differences to published results;
- more seeds where single runs decide the outcome (plain Seaquest, LayerNorm Asterix);
- PDC with reweighted auxiliary losses, to test whether the dominance of the auxiliary gradient explains PDC's
  position;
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
