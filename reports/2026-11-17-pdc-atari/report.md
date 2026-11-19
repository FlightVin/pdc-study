# Distributional and pseudo-distributional critics on Atari — FINAL REPORT

Status: **final, data as of 03:38 EST, 2026-11-18**. Replaces interim 2. Online only (A2). Revised 2026-11-18 on the
owner's request (amendment A4): §2.1 (tasks, network, training) and §5.1 (formerly `pomdp-analysis.md`) added,
Figures 1–2 new, Figures 4 and 6 redrawn, figures renumbered; Figure 3 shows corrected values. The revision's audit
found an error in the original: the Asterix human reference score was 7,127.7 (Alien's) instead of 8,503.3. It is
corrected: every Asterix HNS is divided by 1.199, so every four-game IQM is lower and every optimality gap higher. No
pair count, arm order stated in the text or conclusion changes. The report now exceeds the PROJECT §9 limits (10
figures, about 3,200 words outside tables). Control runs made after this report: `addendum-2026-11-18.md`.
Reduced-scale replication: 4 games, 5M frames, 3 seeds (the paper: 60 games, 200M frames, 5 seeds). Audit:
`audit.md`; deviations: `deviations.md`; every run: `manifest.csv`; per-game tables: `tables.md`. Literature note on
when TD, QR and C51 estimate values best (three papers, one table): [`distributional_td_regimes.md`](distributional_td_regimes.md).

## 1. Answer

1. HL-Gauss beats the squared-error (MSE) critic in 12 of 12 game–seed pairs and C51 beats it in 2 of 12, so on
   these four games the paper's HL-Gauss result holds and its C51 result does not.
2. In a pseudo-distributional critic (PDC: a scalar base head plus four level heads on one trunk), an HL-Gauss base
   beats an MSE base on Breakout and Seaquest (12 of 12 pairs each) but not clearly on Qbert (9/12) or Asterix
   (8/12), and the level loss depends on the base: on an MSE base, C51 levels lower the score in 24 of 24 pairs,
   QR levels raise it in 21 of 24, and `pdc-mse-c51-base` overestimates value on every game.
3. A flow actor trained beside each critic (Step 3, Design B) keeps most of the critic ranking (Spearman ρ 0.70–0.98
   with the Step 2 order): HL-Gauss beats MSE in 12 of 12 pairs and `pdc-mse-c51-base` is lowest on every game.
4. No single feature measurement explains the score differences. Across the 13 arms, how well the features predict
   reward 5 steps ahead tracks score on all four games with one probe-state set (ρ 0.65–0.97), but with the other set
   it is at chance level on Qbert and Seaquest. Feature rank tracks score on Seaquest and Qbert, is at chance level on
   Asterix, and does not track it on Breakout. These are correlations; they do not show that better features cause
   higher scores (§5.2).
5. Observability gives no general answer: a 1-frame stack shrinks the HL-Gauss lead over MSE on Breakout (35 → 3.5)
   but widens it on Asterix (194 → 793), and without sticky actions the lead grows on Breakout (53) but reverses on
   Asterix (MSE ahead in 3 of 3 seeds); these are training returns; the Asterix evaluation means point the same way but
   meet the seed rule for neither change.

## 2. What was run

| step | games | arms × seeds | runs |
|---|---|---|---|
| 2: critic only | Breakout, Qbert, Seaquest, Asterix | 13 × 3 | 156 / 156 |
| 3: flow actor beside the critic (Design B) | same 4 | 13 × 3 | 156 / 156 |
| 3 gate: actor in the loop (Design A) | Breakout, Pong | 1 learner × 4 | failed gate; not results |
| 4: probes F1–F3 (2 probe-state sets), value bias F4 | same 4, Steps 2 and 3 | 13 × 3 | 312 checkpoints |
| 4: observability manipulation | Breakout, Asterix | 6 × 3 × 2 conditions per game | 72 / 72 |
| offline (paper Fig. 4 right) | — | — | not run (A2) |

Arms: `mse`, `twohot`, `hlgauss`, `c51`, `qr`, and eight PDC arms `pdc-{mse,hlg}-{c51,qr}-{base,rand}` (base loss,
level loss, acting head: base head or a random head). Score: training return over the last 10 % of frames; a
separate evaluation read uses ε 0.001 and 5 episodes. HNS: (score − random) / (human − random). Offline learning
(the paper's Fig. 4, right) was deferred on the owner's instruction (A2) and was not run.

### 2.1 The tasks, the network and the training

This section explains the setting for a reader who does not know the Atari benchmark. Its numbers come from the code,
from the environment (`analysis/task_frames.py`, job `pdc-task-frames`) or from the cited papers.

**The benchmark.** The Arcade Learning Environment (ALE) runs original Atari 2600 games in an emulator. An agent
sees the screen, presses one joystick input at a time, and receives the points that the game awards. Nothing else
about the game is given: the agent must learn from pixels and points alone. Since DQN (Mnih et al. 2015) the ALE
has been the standard test of value-based deep reinforcement learning. This study uses four games.

![](figures/fig_tasks.png)
*Figure 1. The four games at agent step 100 of a random-policy episode. Left: the colour screen. Right: the four gray
84×84 frames that form one network input, oldest first, made by the same environment code as in
training.*

| game | goal | actions (count from the environment; names from the ALE documentation) | lives | points per agent step seen in random play (times seen) | random-play episode: mean length, mean score |
|---|---|---|---|---|---|
| Breakout | Move a paddle to bounce a ball into rows of bricks; each brick hit scores. A missed ball costs a life. | 4: no-op, fire (launch the ball), right, left | 5 | 1 (173), 4 (2) | 214 steps, 2 points |
| Qbert | Hop across a pyramid of cubes and turn every cube top to the target colour. Falling off or meeting an enemy costs a life. | 6: no-op, fire, up, right, left, down (one hop each) | 4 | 25 (340), 300 (4), 325 (2) | 334 steps, 174 points |
| Seaquest | Steer a submarine, shoot sharks and enemy submarines, pick up divers, and surface before the oxygen runs out. | 18: no-op, fire, 8 directions, and the 8 directions with fire | 4 | 20 (166) | 556 steps, 91 points |
| Asterix | Move across eight lanes and collect the objects that pass; touching a harmful object costs a life. | 9: no-op and 8 directions | 3 | 50 (394), 100 (1) | 274 steps, 271 points |

Random play here means a uniform random action at every step for 20,000 agent steps per game. Its mean scores (1.9,
174, 91, 271) are near the published random scores used for HNS below (1.7, 163.9, 68.4, 210.0), which DQN Zoo
describes as starting each episode after 1 to 30 no-op actions. Better play reaches other point values; Breakout's
top rows, for example, give 7 points.

**States, actions and rewards as the agent sees them.**
- **Observation (state input).** 4 × 84 × 84 numbers, each 0–255. Each frame is the screen in gray, resized to
  84 × 84, and is the pixel-wise maximum of the last two emulator frames. The network sees the four most recent
  frames, so it can see motion. At an episode start the missing frames are zeros.
- **Action.** One of the game's legal inputs (the minimal action set, table above). The chosen action is applied
  for 4 emulator frames (frame skip 4): one agent step is 4 frames, and 5M frames are 1.25M agent steps. With
  probability 0.25 at each emulator frame, the emulator repeats the previous action instead ("sticky actions",
  Machado et al. 2018). This makes the outcome of an action random and prevents the agent from replaying one fixed
  action sequence.
- **Reward.** The points scored during the 4 frames. For learning, each reward is clipped to [−1, 1], so every
  scoring event counts about the same. Reported scores use the unclipped points.
- **Episode.** An episode ends when the last life is lost, or after 27,000 agent steps (108,000 frames, 30 minutes
  of play). Losing a life does not end the episode.
- **Objective.** Maximise the expected discounted sum of clipped rewards, with discount γ = 0.99 per agent step.

**Is the task an MDP?** The game runs on a deterministic emulator; the only randomness is the sticky-action rule's
random generator. Their full state (emulator memory, registers and that generator) would make the game a Markov
decision process (MDP): the next state would depend only on the current state and action.
The agent does not see that state. It sees four recent frames, which do not show hidden timers, the random state
that decides enemy spawns, or which action the sticky-action rule actually executed. The task is therefore a
partially observed MDP. The four-frame stack makes it close to Markov for motion: on Breakout, the ball's direction
needs at least two frames. Sticky actions add real randomness. §5.1 lists what stays hidden in each game and what
that predicts; §5.2 tests it by giving the agent one frame instead of four.

![](figures/fig_network.png)
*Figure 2. The network. A shared convolutional trunk turns the input into 512 features; one output head per arm
turns the features into predicted returns for every action.*

**The network.** Every arm uses the same trunk: the convolutional network of DQN (Mnih et al. 2015), three
convolution layers and one dense layer, with 512 features at the end. The arms differ only in the output head and
its loss:

| arm | output per action | loss |
|---|---|---|
| `mse` | one number: the predicted return | squared error to the target return |
| `twohot` | 51 probabilities on fixed returns −10, −9.6, …, +10 | cross-entropy to a target that puts all mass on the two points next to the target return |
| `hlgauss` | 51 probabilities on 51 equal bins that span −10 to +10 (centres −9.8, …, +9.8) | cross-entropy to a Gaussian histogram around the target return (σ = 0.75 bin widths) |
| `c51` | 51 probabilities on the same 51 points as `twohot` | cross-entropy to the next state's predicted distribution, scaled by γ, shifted by the reward and projected back onto the 51 points |
| `qr` | 200 quantiles of the return | quantile regression (Huber, κ = 1) to 200 target samples |
| `pdc-*` | a base head (`mse` or HL-Gauss) and 4 level heads (C51 or QR) on the same trunk | base loss, plus level 1 fitted to the base's target and each higher level fitted to the level below it |

The agent acts on the mean of its acting head: the predicted mean return of each action. `rand` arms draw the
acting head at random from the base and the four levels at each episode start.

**Training (the same for every arm except the learning rate; Castro et al. 2018 Dopamine settings, paper Tab.
B.1–B.3).** The agent plays and stores every transition (input, action, reward, next input) in a replay memory of the
last 1,000,000 transitions. It explores with ε-greedy actions: a random action with probability ε. ε is 1.0 for the
first 20,000 agent steps, then falls linearly to 0.01 at step 270,000 and stays there. Learning starts after 20,000
agent steps. Every 4 agent steps, the agent samples 32 transitions and takes one Adam step. The target is the reward
plus γ times the value of the next state, read from a target network: a copy of the network that is refreshed every
8,000 agent steps. Learning rates follow the base loss: 6.25e-5 for MSE bases, 2.5e-4 for HL-Gauss, two-hot and C51,
5e-5 for QR. Each run lasts 1.25M agent steps (5M frames), about 1/40 of the paper's 200M frames. Arms with the same
seed see the same environment random stream, so their scores pair by seed. For speed, many learners share one GPU (in
most Step 2 jobs, the 13 arms of one seed per process, two processes per GPU); each keeps its own network, memory and
random stream, so the algorithm is unchanged.

**How runs are scored.** The *score* of a run is its training return: the mean game score of the episodes in the last
10 % of training (ε = 0.01). A separate *evaluation read* plays 5 episodes after training with ε = 0.001. Game scores
differ by orders of magnitude between games (Breakout tens of points, Seaquest hundreds to thousands), so results
across games use the **human-normalised score**, HNS = (score − random) / (human − random). HNS 0 is the score of the
reference random policy; HNS 1 is that of the reference human player. The reference scores are those tabled by Badia
et al. (2020); DeepMind's DQN Zoo uses the same values:

| | Breakout | Qbert | Seaquest | Asterix |
|---|---|---|---|---|
| random | 1.7 | 163.9 | 68.4 | 210.0 |
| human | 30.5 | 13,455.0 | 42,054.7 | 8,503.3 |

At 5M frames every arm is far below human level on Qbert, Seaquest and Asterix (best mean HNS 0.11, 0.05 and 0.18).
On Breakout, 8 of the 13 arms pass human level (best 2.19).

## 3. Step 2 — critic arms

![](figures/fig1_aggregate_dqn.png)
*Figure 3. Aggregate score of each arm over 4 games × 3 seeds (12 runs): interquartile mean (IQM) of HNS, left,
higher is better; optimality gap, right, lower is better; bars are 95 % stratified bootstrap intervals.*

How to read Figure 3. Each run's score becomes an HNS (§2.1), so 12 numbers describe an arm. The **IQM** sorts
these 12 numbers, drops the lowest 3 and the highest 3, and averages the middle 6. It is less sensitive than the
mean to one extreme game and less noisy than the median. The **optimality gap** is the mean amount by which the
runs fall short of human level: the mean of max(0, 1 − HNS). A run at or above human level adds 0. The **interval**
comes from a stratified bootstrap: 2,000 times, redraw the 3 seeds of each game with replacement and recompute the
statistic; the bar holds the middle 95 % of the results. Overlapping bars mean the data do not clearly separate the arms.
These are the methods of Agarwal et al. (2021, `rliable`), now standard for Atari results with few seeds. Here the
3 runs that the IQM drops at the top are the 3 Breakout runs for every arm, so the IQM in effect ranks the arms
on Qbert, Seaquest and Asterix.

| comparison (training return) | Breakout | Qbert | Seaquest | Asterix |
|---|---|---|---|---|
| HL-Gauss > MSE, seeds | 3/3 | 3/3 | 3/3 | 3/3 |
| C51 > MSE, seeds | 0/3 | 2/3 | 0/3 | 0/3 |
| QR > MSE, seeds | 3/3 | 1/3 | 2/3 | 2/3 |
| HL-Gauss base − MSE base, HNS (pairs > 0) | +1.28 (12/12) | +0.040 (9/12) | +0.032 (12/12) | +0.045 (8/12) |
| C51 levels on MSE base lower the score, pairs | 6/6 | 6/6 | 6/6 | 6/6 |
| random head − base head, HNS (pairs > 0) | +0.038 (6/12) | +0.024 (10/12) | +0.002 (8/12) | +0.046 (11/12) |
| best / worst arm | pdc-hlg-c51-rand / pdc-mse-c51-base | pdc-hlg-qr-rand / pdc-mse-c51-base | pdc-hlg-c51-base / pdc-mse-c51-base | pdc-hlg-c51-rand / pdc-mse-c51-base |

- The four highest arms by IQM (0.128–0.143) are `pdc-hlg-c51-rand`, `pdc-hlg-qr-rand`, `hlgauss` and
  `pdc-mse-qr-rand`; their intervals overlap. `pdc-mse-c51-base` is lowest (0.019). The HL-Gauss HNS on
  Breakout is 11–49 times its HNS on the other games. The IQM drops these Breakout runs, so it ranks the arms on
  Qbert, Seaquest and Asterix; Breakout's results are in the table above and in Figure 4.
- The random acting head helps on Qbert and Asterix only.
- QR levels beat C51 levels on an MSE base in 6 of 6 pairs on every game; on an HL-Gauss base C51 levels beat QR
  levels in 6 of 6 on Breakout, Seaquest and Asterix (Qbert 3 of 6).
- Rule for "beats", "helps" and "agrees" in this report: at least 3 of 3 seeds, 5 of 6 or 10 of 12 pairs in one
  direction. Fewer is "no clear effect".

**Choosing a PDC variant: a decision tree.** The table and Figure 4 pool each PDC choice over the other two. The tree
in Figure 3a asks the three choices in order instead, so each comparison holds the earlier choices fixed. It answers
two questions for each base loss: do C51 or QR levels give the higher score, and does a random acting head beat the
base head? The main result: the best level loss depends on the base loss, and the acting head has no clear effect
except where it replaces the base head of an MSE base with C51 levels.

![](figures/fig_pdc_tree.png)
*Figure 3a. Decision tree for the eight PDC arms, Step 2 training return (HNS). Each box compares two variants on
pairs of runs with the same game and seed, and counts the pairs where the first-named variant scores higher. Small
line: the count per game (B Breakout, Q Qbert, S Seaquest, A Asterix). Green: the first-named variant wins by this
report's rule; red: it loses; grey: no clear effect. p: exact two-sided sign test over all pairs of the box. Italic:
what the counts support.*

How to read Figure 3a. Start at the top and follow one branch down. Level 1 compares the two base losses (48 pairs:
2 level losses × 2 heads × 4 games × 3 seeds). Level 2 fixes the base loss (24 pairs). Level 3 fixes the base and
the level loss (12 pairs, 3 per game). The sign test asks how likely the count is if each variant wins a pair with
probability ½. With 3 pairs it can never reach p < 0.05 (3 of 3 gives p = 0.25), so one game's count at level 3 is
weak evidence alone. The test treats pairs as independent; pairs that share a game and seed are not fully
independent, so the p-values are approximate.

Mean difference per pair, in game points (training return, last 10 %), with the pairs above zero. HNS is a linear
rescaling per game, so the signs and counts are the same in HNS.

| comparison | all games (p) | Breakout | Qbert | Seaquest | Asterix |
|---|---|---|---|---|---|
| HL-Gauss base: C51 − QR levels | 21/24 (< 0.001) | +7.0 (6/6) | −72.8 (3/6) | +1164.7 (6/6) | +305.1 (6/6) |
| MSE base: C51 − QR levels | 0/24 (< 0.001) | −21.2 (0/6) | −715.1 (0/6) | −187.3 (0/6) | −807.6 (0/6) |
| HL-Gauss base: random − base head | 16/24 (0.15) | −2.3 (1/6) | +448.6 (5/6) | +91.1 (4/6) | +326.9 (6/6) |
| … with C51 levels | 7/12 (0.77) | +2.2 (1/3) | +312.7 (2/3) | −70.2 (1/3) | +243.8 (3/3) |
| … with QR levels | 9/12 (0.15) | −6.7 (0/3) | +584.6 (3/3) | +252.5 (3/3) | +410.0 (3/3) |
| MSE base: random − base head | 19/24 (0.007) | +4.5 (5/6) | +181.3 (5/6) | +39.0 (4/6) | +436.0 (5/6) |
| … with C51 levels | 12/12 (< 0.001) | +5.6 (3/3) | +83.0 (3/3) | +128.6 (3/3) | +616.0 (3/3) |
| … with QR levels | 7/12 (0.77) | +3.4 (2/3) | +279.5 (2/3) | −50.6 (1/3) | +256.0 (2/3) |

What Figure 3a and the table show:
- **On an HL-Gauss base, C51 levels beat QR levels** in 21 of 24 pairs (6 of 6 on Breakout, Seaquest and Asterix).
  Qbert shows no clear effect (3 of 6). The result holds with either acting head (base head 11 of 12, random head
  10 of 12).
- **On an MSE base, QR levels beat C51 levels in every pair** (24 of 24, every game, either head). So the better
  level loss depends on the base loss.
- **On an HL-Gauss base, the random head beats the base head in 16 of 24 pairs: no clear effect.** The direction
  depends on the game. The random head wins on Asterix (6 of 6) and Qbert (5 of 6) and loses on Breakout (1 of 6;
  with QR levels 0 of 3, −6.7 points). Seaquest shows no clear effect (4 of 6).
- **On an MSE base, the random head beats the base head in 19 of 24 pairs** (sign test p = 0.007, but below this
  report's 20-of-24 share). The gain comes from the C51 levels (12 of 12). With QR levels there is no clear effect
  (7 of 12). The base head of `pdc-mse-c51-base` overestimates value on every game (§5.2, Figure 8). A random head
  acts with that head in only 1 of 5 episodes, which may explain the gain; this was not tested.
- The path that the counts support is HL-Gauss base → C51 levels → either head. It ends at `pdc-hlg-c51-base` and
  `pdc-hlg-c51-rand`, the best arms on Seaquest, Breakout and Asterix.

Limits of the tree. Each base used its own learning rate. At MSE's learning rate the HL-Gauss base wins only 15 of 24
base-acting pairs (addendum A6), so level 1 depends on the learning rate. Within one base, all compared arms share one
learning rate; whether the level and head results hold at another learning rate is untested. With the evaluation read
(ε 0.001) instead of training return, the MSE-base results are the same (C51 − QR 0 of 24; random − base head with C51
levels 11 of 12). The HL-Gauss-base results are weaker: C51 − QR levels 17 of 24 (p = 0.06), random − base head 15 of 24.
The Qbert evaluation read ranks arms poorly (§5.2, footnote 1). The script `analysis/pdc_heads.py` computes every count
here (output `figures/pdc_tree.json`).

![](figures/fig3_factors_dqn.png)
*Figure 4. Effect of each PDC design choice, one game per row. Each dot is one pair of runs that differ in that
choice only, with the same game and seed: HNS of the first-named variant minus HNS of the second. Open circle: mean
over pairs; grey bar: its 95 % bootstrap interval; label: pairs above zero.*

How to read Figure 4. A PDC arm combines three choices: the base loss (MSE or HL-Gauss), the level loss (C51 or QR)
and the acting head (base or random). A row compares the two values of one choice and pools the other choices: the
base-loss row has 12 pairs per game (2 level losses × 2 acting heads × 3 seeds). Dot colour shows one pooled choice:
the level loss in rows 1, 4 and 5, the base in rows 2 and 3. A row whose colours fall on opposite sides of zero shows
an effect that depends on that choice. Example: on Breakout and Seaquest, QR levels beat C51 levels on an MSE base
(blue) and lose on an HL-Gauss base (orange). The last two rows compare a PDC arm with its plain base arm (6 pairs: 2
level losses × 3 seeds). Each game has its own x scale: on the base-loss row, the mean difference on Breakout is 28
to 40 times that on the other games. By this report's rule (above), a choice has an effect on a game when at least 10
of 12 (or 5 of 6) pairs fall on one side of zero.

![](figures/fig8_curves_dqn.png)
*Figure 5. Step 2 training return against frames, mean of 3 seeds in bins of 0.2M frames. One row per game. The
three panels of a row share one y scale, so curve heights compare across the row. Left: the paper's arms and QR.
Middle: PDC arms on an MSE base, with `mse` as a thin line. Right: PDC arms on an HL-Gauss base, with `hlgauss` as a
thin line. Green: C51 levels; purple: QR levels; solid: the base head acts; dashed: a random head acts.*

What the curves show:
- Training is not finished at 5M frames. In 43 of 52 curves, the return over 4.4–5.0M frames is more than 5 %
  above the return over 3.4–4.0M frames. The scores in this report are early-training scores.
- On Breakout, every curve stays near the random score (about 2 points) for the first 0.8M frames, while ε is
  still high. ε reaches its floor of 0.01 at 1.08M frames.
- `pdc-mse-c51-base` is the lowest curve on all four games. On Asterix it rises only from about 250 to 370.
- On Seaquest, `mse`, `qr` and every MSE-base PDC arm stay below 500. `twohot`, `hlgauss` and the HL-Gauss-base
  PDC arms rise to 980–2,240 (mean over 4.4–5.0M frames).
- `hlgauss` ends above `mse` on all four games. This gap depends on the learning rate: at MSE's learning rate,
  HL-Gauss wins only 5 of 12 seed pairs (addendum A4).
- On Asterix, `hlgauss` peaks at 3.8M frames (1,952) and falls to about 1,630 over 4.4–5.0M frames. The order
  of the arms on Asterix therefore depends on when training stops.

## 4. Step 3 — flow actor

Design A (the actor acts and supplies the critic's targets, as in OGPO) failed its pre-registered gate: the actor
froze at the bound of its latent mean. The primary is Design B: a PPO flow actor trains on detached critic features
beside an unchanged Step 2 critic, and the critic acts. The actor is measured by its evaluation read (SDE-N1).

![](figures/fig_s3_reads.png)
*Figure 6. Step 3 evaluation reads per arm, two games per row; mean of 3 seeds, 5 episodes each. Filled circle:
the flow actor's action from one noisy sample (SDE-N1, primary). Square: the same flow without noise (ODE).
Triangle: 8 noisy samples, of which the critic picks the one it values most (best-of-8). Cross: the critic's own
greedy action.*

| | Breakout | Qbert | Seaquest | Asterix |
|---|---|---|---|---|
| SDE-N1 − critic greedy (mean over 39 runs) | −0.7 | +284.5 | −53.3 | +24.4 |
| Spearman ρ, SDE-N1 vs greedy arm order | 0.93 | 0.55 | 0.94 | 0.61 |
| HL-Gauss > MSE on SDE-N1, seeds | 3/3 | 3/3 | 3/3 | 3/3 |
| ρ, Step 3 SDE-N1 vs Step 2 training order | 0.93 | 0.70 | 0.98 | 0.84 |

- The actor keeps its critic's ranking on Breakout and Seaquest. On Qbert the greedy read is a weak reference (§7). On Asterix the actor ranks HL-Gauss above MSE in 3 of 3 seeds and the critic's greedy read ranks
  MSE above HL-Gauss in 3 of 3 (5 episodes per read).

## 5. Step 4 — partial observability and features

### 5.1 Where the input does not determine the state, and what that predicts

This analysis was written before any Step 2 result was seen (formerly `pomdp-analysis.md`, committed
2026-11-17 00:32, 8d0355b). The agent sees the four most recent preprocessed frames (§2.1). Anything this input does
not determine is hidden, and the task is then a partially observed MDP (POMDP) rather than an MDP.

| hidden quantity | why it is hidden | games most affected |
|---|---|---|
| velocity, hidden only with a 1-frame stack (§6) | one frame shows positions only. The standard 4-frame stack shows motion: the last two frames give the current direction and speed, so velocity is not hidden. What the input does not show is when the speed will change next | Breakout. The ball's speed changes during play: per agent step it moves 4, 6 or 8 screen pixels vertically and 2 to 8 horizontally. It moved 8 pixels after the 4th to 7th counted paddle hits of a ball, and 4 or 6 at other times (the cause of each change was not checked). In the 84 × 84 input this is 1.6–3.2 and 1.1–4.2 pixels, enough to see (measured with a paddle-following policy, job `pdc-breakout-ball`, `figures/breakout_ball.json`) |
| the executed action | with sticky actions (probability 0.25 per emulator frame) the emulator may repeat the previous action; only its effect, such as the paddle's shift, appears later | all |
| timers and random state | enemy spawns come from emulator memory that the screen does not show | Seaquest, Asterix |
| time in the episode | the 27,000-step limit is not observed; targets keep the bootstrap at the limit, so it is not treated as a terminal | agents that stall |
| point values | learning uses rewards clipped to [−1, 1]: Breakout's 1-, 4- and 7-point bricks all count as +1 | all; the critic values clipped reward, the score is unclipped |

Correction (2026-11-18): the pre-registered version of the velocity row (8d0355b) listed velocity as hidden without
saying that this holds only with a 1-frame stack. The row above is corrected; predictions P-a to P-c are unchanged.

Flicker matters little: each frame is the maximum of two emulator frames, which removes most sprites drawn on
alternate frames. Qbert moves in discrete hops, so a single frame carries more of its state.

None of the agents has a learned memory: the input is a fixed four-frame window. A critic's loss can then change how
the network organises information that is in the window, but not what information is available. A distributional
critic can represent the spread of returns that hidden variables cause, but an agent that acts on the mean reads one
number (project notes, note 13 §7.1, case "input insufficient and fixed"). Three predictions followed:

| prediction | test | outcome (this report) |
|---|---|---|
| P-a. No critic makes a variable outside the window decodable (the executed action beyond its visible effect; future life loss) | probes (§5.2) | not tested directly: the executed-action probe favoured the arm whose policy made the probe states, so it was not compared; the RAM probe failed; life loss 5 steps ahead is decodable but tracks score only on Breakout and Seaquest (§5.2), and was not compared with a within-window baseline |
| P-b. With a 1-frame stack all critics lose velocity equally; no critic gains on `mse` (R7) | manipulation, stack 1 | disagrees on both games tested (§6) |
| P-c. Without sticky actions HL-Gauss's lead over MSE disappears (paper Fig. 15) | manipulation, no sticky actions | Breakout disagrees (the lead grows); on Asterix the lead reverses on training return (−175.9, 0/3 seeds) and the evaluation read does not confirm it (§5.2, §6) |

### 5.2 Probes, value bias and the observability manipulation

This section uses three tools. Each answers one question.

| tool | question | where |
|---|---|---|
| probes | Do the networks of high-scoring arms carry more information about the game? | Figure 7 and the probe table |
| value bias | Does the critic predict the return that the agent then receives? | Figure 8 |
| observability manipulation | How does each arm cope when the input hides more, or when actions are executed exactly as chosen? | Figures 9–10 |

**Probes: what they measure.** A probe tests what a trained network has learned to represent. The network stays
frozen; only a small linear model is fitted on its output.

1. **Probe states.** For each game, one reference agent (the Step 2 `mse` network of seed 0) plays 20 episodes with
   ε = 0.05 and sticky actions. 6,000 of its states are sampled. Every arm is measured on these same states (set
   v2). Set v3 repeats this with the `hlgauss` network of seed 0 as the reference agent; it plays better and reaches
   later parts of each game.
2. **Features.** Each trained Step 2 network (13 arms × 3 seeds) turns every probe state into its 512 features, the
   trunk output of Figure 2.
3. **Fit and score.** A ridge regression (a linear model with a penalty on large weights) predicts a target from the
   features. It is fitted on 70 % of the reference episodes and scored by R² on the other 30 %. R² = 1 means the
   features predict the target exactly through a linear map; R² = 0 means no better than always predicting the
   average.

The targets are:
- **F1 return:** the discounted clipped return that the reference agent received from the state onward (a long
  horizon).
- **reward 5 ahead:** the clipped reward that the reference agent received in the next 5 agent steps.
- **life loss 5 ahead:** whether the reference agent lost a life in the next 5 agent steps (0 or 1).

**srank** (F3) is not a probe. It is the effective rank of the 6,000 × 512 feature matrix: the number of directions
that hold 99 % of the sum of its singular values (Kumar et al. 2021). A low srank means the features vary along few independent
directions. The idea behind all four measurements: if a critic loss gives better features, the arms that score
higher should also measure higher.

![](figures/fig_probes_Breakout-dqn-k4-st0.25.png)
*Figure 7. Breakout, Step 2: probe results on probe-state set v2. One row per arm, one panel per measurement, each
panel with its own x scale. Dots: seeds; open circle: mean of 3 seeds. Further right means a better prediction (for
srank, more directions).*

How to read Figure 7. Compare the order of the arms in each panel with their scores. On Breakout, `twohot`,
`hlgauss` and the four `pdc-hlg-*` arms score highest (evaluation means 47–65). The two `pdc-mse-c51-*` arms score
lowest (8 and 16). A measurement that tracks score puts the first group on the right and the second on the left.

What Figure 7 shows:
- **Reward and life loss 5 steps ahead track score.** The high scorers reach R² 0.82–0.87 for reward and 0.66–0.71
  for life loss. `mse` (score 23) reaches 0.79 and 0.47; `pdc-mse-c51-base` (score 8) reaches 0.62 and 0.45.
- **The long-horizon probe F1 does not.** 11 of the 13 arms lie between 0.34 and 0.39, although their scores range
  from 20 to 65. Only the two `pdc-mse-c51-*` arms are lower (0.21 and 0.24).
- **srank does not.** `mse` has the highest srank (415) and scores 23. The two `pdc-hlg-qr-*` arms have the lowest
  (153 and 157) and score 56 and 53.

So, on Breakout, the networks of high-scoring arms represent near-term events better: whether a brick will be hit or
a life lost in the next 5 steps. They do not represent the long-run return of the reference agent better, and their
features do not vary along more directions. This is a correlation across arms, not a cause. A better agent also
trains on more varied states, so its better features can be a result of better play rather than its source. The
probes cannot separate the two.

**The probe table: all four games.** Each cell is the Spearman rank correlation ρ across the 13 arms between an arm's
mean probe value and its mean score (evaluation read). ρ = +1 means the probe orders the arms exactly as the score
does; ρ = 0 means no relation. With 13 arms, |ρ| below about 0.56 can arise by chance (two-sided 5 % level,
permutation test). The two values in each cell are for probe-state sets v2 and v3.

| probe (Spearman ρ across arms with score; state set v2 / v3) | Breakout | Qbert¹ | Seaquest | Asterix |
|---|---|---|---|---|
| reward 5 steps ahead R² | +0.93 / +0.97 | +0.50 / +0.65 | +0.41 / +0.91 | +0.76 / +0.84 |
| life loss 5 steps ahead R² | +0.84 / +0.95 | +0.41 / +0.26 | +0.60 / +0.72 | −0.13 / −0.10 |
| feature rank (srank) | +0.08 / +0.09 | +0.66 / +0.63 | +0.91 / +0.86 | +0.56 / +0.52 |

Step 2 checkpoints. ¹ Qbert against training return, because its greedy read agrees poorly with it (ρ 0.55).

What the table shows:
- **Reward 5 steps ahead** tracks score on every game with set v3 (ρ 0.65–0.97). With set v2 it is below the chance
  level on Qbert (0.50) and Seaquest (0.41).
- **Life loss 5 steps ahead** tracks score on Breakout and Seaquest (0.60–0.95), but not on Qbert (0.41 and 0.26) or
  Asterix (−0.13 and −0.10).
- **Feature rank** does not track score on Breakout (0.08 and 0.09). It does on Seaquest (0.91 and 0.86) and Qbert
  (0.66 and 0.63); Asterix is at the chance level (0.56 and 0.52). On the Step 3 checkpoints it tracks score on Qbert,
  Seaquest and Asterix (ρ 0.51–0.93).
- **F1** (not in the table) changes its order of the arms when the probe states change from v2 to v3.

No single feature measurement tracks score on all four games in both state sets. The probes therefore do not
identify one feature property that explains why some critic losses score higher.

**Value bias: what it measures.** On every state of the evaluation episodes, the value bias is the critic's predicted
value of the action taken minus the discounted clipped return (γ = 0.99) that followed. The bias of a run is the mean
over the states of its complete episodes. For a PDC arm the prediction comes from the base head. The unit is
discounted clipped reward; with at most +1 per step, no return exceeds 100. A bias of 0 means the critic is right on
average; a positive bias means it overestimates.

![](figures/fig_f4_bias.png)
*Figure 8. Value bias (predicted value minus realised discounted clipped return) on evaluation episodes. One row
per game. Left: Step 2, where the critic acts (greedy read). Right: Step 3, where the flow actor acts (SDE-N1
read). The two panels of a row share one x scale. Dots: seeds; open circle: mean of 3 seeds. A positive bias means
the critic predicts more return than the agent then receives.*

What Figure 8 shows:
- In Step 2, `pdc-mse-c51-base` overestimates value in every seed on every game (Breakout +2.6 to +4.1, Qbert +4.4
  to +5.5, Seaquest +8.4 to +9.7, Asterix +6.4 to +7.4). Every other arm stays within −0.9 to +4.2.
- Step 3 (the actor's evaluation episodes) shows the same pattern: +1.9 to +9.2 against −2.4 to +4.2.
- So C51 levels on an MSE base inflate the base head's values, and this arm also scores lowest on every game. On
  Breakout, stopping the level gradients at the trunk removes both the inflation and the score loss (addendum A2):
  the harm reaches the base head through the shared trunk.

**Observability manipulation: what it is.** Six arms are trained again from the start (Step 2, 3 seeds, 5M frames)
on Breakout and Asterix, in two changed conditions:
- **stack 1:** the input is only the newest frame, so velocity is hidden (prediction P-b, §5.1);
- **no sticky actions:** every action is executed as chosen, so the game responds to the agent without added
  randomness (prediction P-c).

The score is training return (deviation D13); the evaluation read is shown beside it.

![](figures/fig_manip_Breakout.png)
*Figure 9. Breakout: training return (left) and evaluation read (right) of six arms under three observation
conditions, mean of 3 seeds. One row per arm. Black circle: standard input (stack 4, sticky actions); blue square:
stack 1; orange triangle: no sticky actions. The distance between the markers of a row is the effect of the
condition on that arm.*

![](figures/fig_manip_Asterix.png)
*Figure 10. Asterix, same layout as Figure 9.*

| HL-Gauss − MSE (seeds > 0) | Breakout | Asterix |
|---|---|---|
| stack 4, sticky 0.25 (standard) | +35.1 (3/3) | +193.9 (3/3) |
| stack 1, sticky 0.25 | +3.5 (3/3) | +793.0 (3/3) |
| stack 4, no sticky actions | +53.1 (3/3) | −175.9 (0/3) |

What Figures 9 and 10 show:
- **Breakout needs velocity.** With a 1-frame stack every arm drops to 4.6–11.6, and the HL-Gauss lead over MSE
  shrinks from +35.1 to +3.5 (still 3 of 3 seeds).
- **On Breakout, removing sticky actions helps the HL-Gauss arms most.** `hlgauss` rises from 54.5 to 77.6 and
  `pdc-hlg-c51-base` from 62.6 to 98.5. The other four arms change by −0.5 to +5.1. The lead grows, against
  prediction P-c.
- **Asterix behaves the other way.** With a 1-frame stack MSE drops in 2 of 3 seeds (mean 1424 → 1063) and HL-Gauss
  rises in 3 of 3 (1618 → 1856). Without sticky actions both rise in 3 of 3 seeds, MSE more (1424 → 1926) than
  HL-Gauss (1618 → 1750), so the lead reverses.
- The evaluation read agrees on Breakout (3/3 in each condition). On Asterix it does not confirm the training
  result: without sticky actions HL-Gauss leads on evaluation in 2 of 3 seeds, and with a 1-frame stack its
  evaluation mean falls (1967 → 1517); see D13.
- `pdc-mse-c51-base` is lowest in every condition on both games.

So the effect of observability on the HL-Gauss − MSE comparison depends on the game. These two games do not support
a general claim that HL-Gauss gains because it copes better with partial observability.

## 6. Agreement with the paper and the registered predictions

| claim | source | Breakout | Qbert | Seaquest | Asterix |
|---|---|---|---|---|---|
| HL-Gauss > MSE | paper | agrees | agrees | agrees | agrees |
| C51 > MSE | paper; R1 | disagrees | unclear (2/3) | disagrees | disagrees |
| two-hot last of the four paper arms | paper; R1 | disagrees | disagrees | disagrees | disagrees |
| QR ≈ C51 | R2 | QR higher (3/3) | ≈ (1/3) | QR higher (3/3) | QR higher (3/3) |
| HL-Gauss base − MSE base ≈ HL-Gauss − MSE | R3 | agrees (1.28 vs 1.22) | agrees (0.040 vs 0.037) | agrees (0.032 vs 0.031) | larger (0.045 vs 0.023) |
| C51 levels ≈ QR levels | R4 | disagrees: sign depends on base | disagrees on MSE base | disagrees: sign depends on base | disagrees: sign depends on base |
| random head ≤ base head | R5 | agrees (6/12) | disagrees (10/12) | agrees (8/12) | disagrees (11/12) |
| `pdc-mse-*-base` ≈ MSE | R6 | disagrees | disagrees | disagrees | disagrees |
| under a 1-frame stack no critic gains relative to MSE | R7 | disagrees: `pdc-mse-c51-base` gains 3/3 (−9.5 → −3.4, near the floor); HL-Gauss lead shrinks 3/3 (35 → 3.5) | not run | not run | disagrees: HL-Gauss gains 3/3 (+194 → +793) |
| HL-Gauss loses its lead without sticky actions | paper Fig. 15; R7 | disagrees: lead grows (3/3) | not run | not run | agrees on training return (MSE ahead 3/3); evaluation 1/3 |

Four games cannot test the paper's 60-game ranking. Each cell says only whether one game points the same way.

## 7. Limits

- Offline learning was deferred on the owner's instruction (A2) and was not run.
- 4 games, 5M frames (1.25M agent steps), 3 seeds: early-training results. Rankings can change with more training.
- The base-loss factor is confounded with the learning rate (C1); no learning-rate control was run.
- Evaluation uses 5 episodes; 5 of 852 reads have 3–4, because of the evaluation step cap. Qbert's greedy read
  agrees poorly with its training return (ρ 0.55).
- Step 3 tests a passenger actor (Design B) that neither acts nor supplies targets, not the OGPO loop. The actor differs from OGPO's (deviations D8, D9).
- The cause of the C51-level value inflation is not tested; its stop-gradient control (`pdc-x-ctrl-breakout`) was
  held behind the minimum runs and released at 03:44. It is not part of this report.
- The manipulation score (training return) was chosen after the Asterix evaluation reads were seen (D13).
- Each probe-state set comes from one policy (MSE seed 0, HL-Gauss seed 0).

## 8. Coverage and forecast

All PROJECT §6 minimums are met: P1 (156/156), P3 (156/156), P4 (analysis, F1–F4 on both steps, manipulation on 2
games). Extensions not run (x-ctrl released 03:44). Deadlines: Breakout complete at 13:47 (+227 min
against 10:00); Step 2 on all games at 18:56 (+296 min against 14:00); Step 3 complete at 01:00.

## 9. Certification

Independent sub-agents audited this report (`audit.md`) with code that does not import the analysis code. They made
357 checks against raw result files, checked every run against the ledger and Slurm, every caption, and the
deviations tied to results (D11–D13, E2, E4); every mismatch found was fixed. Not checked: learner and simulator
code, every number, the other deviations. Open: x-ctrl, the learning-rate confound (C1), Asterix evaluation noise
(x-ctrl and C1 are answered in `addendum-2026-11-18.md`).

Revision A4 (2026-11-18): an independent sub-agent checked the revised parts in two passes
(`audit/audit-revision-a4.md`). Pass 1: 104 items, 92 match, 6 mismatch, 6 cannot verify. It found the wrong Asterix
human score, which the earlier passes had copied from the analysis code. Every HNS-based number was then recomputed.
Pass 2 (the fixes and the corrected numbers): 46 items, 43 match, 2 mismatch, 1 cannot verify. The pass-2 fixes (two
wording errors, four objections) were not re-audited. The action names in §2.1 come from the ALE documentation and
were not checked against the environment. Later changes on 2026-11-18 (Figures 5 and 8
redrawn, the §5.1 velocity row, the §5.2 explanations) state numbers that I checked by script against the analysis
output, but the sub-agent did not audit them. The same holds for the decision tree added to §3 on 2026-11-19
(Figure 3a and its table, from `analysis/pdc_heads.py`; its pair means were checked against `numbers.json`).
The audit does not prove that the report has no errors.
