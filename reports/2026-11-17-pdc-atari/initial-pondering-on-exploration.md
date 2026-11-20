# Initial pondering on exploration: what the professor's note may mean

Purpose: give a precise reading of one note from the professor about exploration with pseudo-distributional critics
(PDC). It states the note, the background needed to read it, two readings with their conditions and risks, what
earlier experiments already say, and the questions to confirm with the professor.

Status: interpretation only. Nothing here has been run. Written 2026-11-19.

## 1. The note

> "Explorer and exploitative (dist vs mean) – uses argmax of distribution (top-N); IQL style."

## 2. The read in brief

**Main read (reading 1).** Keep the PDC critic exactly as the draft trains it. Act with two rules:
- The **explorer** scores candidate actions by the top of a PDC level's distribution.
- The **exploiter** scores them by the mean.

The optimism covers only the policy's own action choices, never lucky transitions. IQL's optimism is limited in the
same way.

**Alternative (reading 2).** Put the optimism into the critic's training target instead: replace the draft's mean
over N next actions with an upper expectile, exactly as IQL does.

Reading 1 uses every phrase of the note. Reading 2 explains "IQL style" more literally but leaves "explorer and
exploitative" unexplained. Section 3 gives the background that both readings need. Sections 4–6 state and compare
them. Section 7 gives earlier evidence. Sections 8–9 explain why multi-task Atari is not a clean test, and where to
test instead.

## 3. Background

### 3.1 The PDC critic

The draft (`agent-docs/pseudo_distributional_critics.pdf` in the notes vault, Definition 2.1 and Lemma 2.1) defines a
chain of critics for a policy π:

| object | definition | kind |
|---|---|---|
| base critic Q⁰(s, a) | the ordinary value Q^π(s, a) | one number |
| level k, Q^k(s, a) | Law( r(s, a) + γ · Q^(k−1)(s′, a′) ), with s′ ∼ P(· \| s, a) and a′ ∼ π(· \| s′) | a distribution |

Unrolled (Lemma 2.1), a level-k sample at (s₀, a₀) is:

```
r₀ + γ r₁ + … + γ^(k−1) r_(k−1)  +  γ^k · Q⁰(s_k, a_k)
```

Here a₁ … a_k are drawn from the policy. So level k follows the real policy for k steps and then uses the plain mean
Q⁰. Level 0 is the mean critic. As k grows without limit, level k becomes the full return distribution that C51 or QR
learn.

**Training (draft §2).** The base critic is trained toward r + γ times the **mean** of Q⁰ over N sampled next actions
a′⁽¹⁾ … a′⁽ᴺ⁾. Level k is trained with a distributional loss toward r + γ times samples of level k − 1 at those next
actions. With N = 1, the draft notes, one recovers an ordinary distributional critic.

### 3.2 The spread of a level, in the draft's world

The draft assumes that transitions are deterministic (draft §2, "Step 1"). The policy's random action choice is then
the only source of spread. For the true values, the level-k sample telescopes into:

```
level-k sample  =  Q⁰(s₀, a₀)  +  Σ_(j=1..k) γ^j · A(s_j, a_j)
```

Here A(s, a) = Q⁰(s, a) − V(s) is the advantage, and V(s) is the policy's average of Q⁰(s, ·). The advantages at
different steps are uncorrelated. Therefore:

| property | value |
|---|---|
| mean of every level | Q⁰(s₀, a₀): all levels agree on the mean |
| variance of level k | Σ_(j=1..k) γ^(2j) · E[A(s_j, a_j)²] |
| spread is zero when | the policy commits to one action at each of the next k states |

**Example.** At s′ the policy picks a move worth 2 or a move worth 4, each with chance 0.5 (ignore reward and
discount). Level 1 at the action leading to s′ is two spikes, at 2 and at 4. Its mean, 3, is the value of the current,
undecided policy. Nothing about this spread is luck. It records that the policy has not yet made up its mind.

### 3.3 Three kinds of uncertainty

| kind | source | measured by | shrinks with |
|---|---|---|---|
| epistemic | too little data | disagreement between critics or heads (OAC and BRO: \|Q₁ − Q₂\|/2; Bootstrapped DQN: head variance), or visit counts | more data |
| aleatoric | randomness of the world (transitions, rewards) | the spread of one distributional critic, where the world is random | never |
| policy-made | randomness of the policy's own choices | the spread of a PDC level in a deterministic world (§3.2) | the policy committing |

A return distribution mixes the last two. Separating out epistemic uncertainty needs several estimators, for example
an ensemble of distributional heads.

### 3.4 Optimism, and when it is exploration

**Optimism** means acting on *estimate + bonus* while learning the plain estimate.

Optimism counts as **exploration** only when the bonus measures what the agent does not yet know, and shrinks as data
arrives. A fixed bonus for a slot machine with a wide payout does not shrink: it is gambling, not exploration. A
bonus for a machine that has been tried only twice does shrink: that is exploration.

### 3.5 Quantiles, top-N means and expectiles

These are three ways to read the upper part of a distribution Z.

| statistic | definition | behaviour |
|---|---|---|
| quantile at level u | the value below which a share u of Z lies | jumps as u changes, for spiky distributions |
| top-N mean | with Z stored as M equal-weight quantiles (or atoms), the mean of the best N of them | the mean of the best N/M share; from the mean (N = M) to the maximum (N = 1) |
| τ-expectile | the number m that solves τ·E[(Z − m)₊] = (1 − τ)·E[(m − Z)₊] | smooth; τ = 0.5 gives the mean, τ → 1 gives the maximum |

The expectile is the minimiser of the asymmetric squared loss E[ |τ − 1(Z < m)| · (Z − m)² ].

**Example.** Z = 0 with chance 0.8 and 10 with chance 0.2.

| τ | 0.5 | 0.7 | 0.9 | 0.99 |
|---|---|---|---|---|
| τ-expectile | 2.0 | 3.7 | 6.9 | 9.6 |

For the two-spike level of §3.2 (2 or 4, chance 0.5 each), the τ-expectile is 2 + 2τ. At τ = 0.9 it is 3.8.

### 3.6 What IQL is

IQL (Implicit Q-Learning; Kostrikov et al. 2021) is an **offline** method: it learns from a fixed dataset of
transitions (s, a, r, s′) and collects no new data.

**The problem it solves.** Q-learning builds its target from max over a′ of Q(s′, a′). Offline, most actions a′ never
occur in the data, so their Q values are untested guesses. The max selects the guesses that are too high, and values
inflate. IQL never evaluates an action that is not in the data.

**How it works.** IQL fits three things separately:

| step | fit | loss (IQL equation) |
|---|---|---|
| 1. state value V(s) | an upper τ-expectile of Q(s, a) over the dataset's actions at s | Eq. 5: E_(s,a)∼D [ L^τ( Q(s, a) − V(s) ) ], with L^τ(u) = \|τ − 1(u < 0)\| · u² |
| 2. action value Q(s, a) | ordinary mean regression | Eq. 6: E_(s,a,s′)∼D [ ( r + γ·V(s′) − Q(s, a) )² ] |
| 3. policy π | imitate the dataset's actions, weighting each by exp(β·(Q − V)) | Eq. 7 (advantage-weighted regression) |

**The τ dial.**
- τ = 0.5: V is the average over the dataset's actions, so the method evaluates the policy that collected the data
  (like SARSA).
- τ → 1: V approaches the value of the best action present in the data (Theorem 3). The method becomes Q-learning
  restricted to actions in the data.

The paper uses τ = 0.9 on AntMaze and τ = 0.7 on locomotion tasks.

**IDQL** (Hansen-Estruch et al. 2023) reuses IQL's critic. It acts by drawing N actions from a behaviour model and
taking the one with the highest Q (Alg. 2, Eq. 13). It reports that "the expectile objective performs the strongest
with greedy extraction".

### 3.7 "Optimism over actions only": the precise meaning

The value one step ahead varies for two reasons: which **action** is taken, and which **next state** the world
produces. IQL separates them:

1. Step 2 fits Q(s, a) by mean regression. That averages over the next state, so all luck of the world is averaged
   away inside each Q(s, a). The paper says the Q update "averages over the stochasticity from the transitions" (§4.2).
2. Step 1 then applies the upper expectile **across actions only**, to those already-averaged Q values. The paper
   describes V as an expectile "only with respect to the action distribution" (§4.2).

**The property this buys.** An expectile over actions can never exceed the mean value of the best action available:

```
V_τ(s)  ≤  max over actions a in the data of Q(s, a)
```

Some policy, the one that always takes that action, reaches that value. So the optimism is about a **choice the
agent could make**. An upper statistic taken over raw outcomes, luck included, can exceed every action's mean. No
policy can reach such a value.

**Example.** At state s the data has two actions, each in half of the samples:
- a₁ always leads to a state worth 5;
- a₂ leads to a coin flip: a state worth 10 or one worth 0, chance 0.5 each.

Both actions are worth 5 on average.

| | expectile over actions (IQL) | expectile over raw targets |
|---|---|---|
| what is fitted | Q(s, a₁) = 5 and Q(s, a₂) = 5; then the expectile across the two actions | the targets 5 (chance 0.5), 10 (0.25) and 0 (0.25) together |
| value at τ = 0.9 | **5** | **8.3** |
| reachable by some policy? | yes | no: 8.3 is a lucky coin flip, not a choice |

IQL names this failure: a large target "might not necessarily reflect the existence of a single action that achieves
that value"; it may be "a 'lucky' sample that happened to have transitioned into a good state" (§4.2).

**The link to PDC.** In the draft's deterministic world, the next state s′ is fixed. Level 1 at (s, a) is the law of
r + γ·Q⁰(s′, a′) with a′ ∼ π, so its spread comes from actions alone. An expectile moves with a constant shift and
scales with a positive factor. Therefore:

```
τ-expectile of level 1 at (s, a)  =  r + γ · [ τ-expectile of Q⁰(s′, a′) over a′ ∼ π ]  =  r + γ · V_τ(s′)
```

This is IQL's target, with the current policy in place of IQL's dataset. In the draft's world, the upper part of a PDC
level is therefore "IQL style" by construction: it is optimism over the policy's own action choices.

In a random world, such as Atari with sticky actions, level 1 also contains the coin flips of the world. Its upper part
is then the right-hand column of the table above: optimism about luck. To stay IQL-style there, apply the upper
statistic only across the Q⁰ values of sampled next actions, each of which is already a mean over the world.

### 3.8 Best-of-N acting, and why it is improvement

**The rule.** At state s, draw N candidate actions from the current policy. Score each candidate with a critic. Take
the candidate with the highest score.

**OGPO's version** (`ogpo/agents/ogpo.py`, `sample_actions_one_step_BON`). The one-step flow policy turns N noise
samples into N candidates. Each candidate's score is the minimum over the Q ensemble, a cautious estimate. The agent
takes "max ( min ( Q(s, a)))". In the code read for this note, this rule runs when the one-step policy is evaluated
(`ogpo/main.py`).

**Why it is improvement.** Every action best-of-N takes has a score at least as high as the policy's average. The
policy improvement theorem then says that the new policy is at least as good everywhere. Example, with the two moves
of §3.2:

| policy | chance of picking the move worth 4 | value |
|---|---|---|
| the policy itself | 0.5 | 3 |
| best-of-4 on Q | 1 − 0.5⁴ = 0.94 | 3.88 |
| best-of-N, N → ∞ | 1 | 4 |

**Why it is not exploration.**

| test for exploration (§3.4) | best-of-N with the mean or the min |
|---|---|
| bonus for what is unknown? | no; OGPO's min even penalises actions the critics disagree on |
| reaches actions the policy rarely tries? | no; every candidate comes from the policy, and a larger N only makes the agent greedier |
| anything that shrinks with data? | no; there is no bonus |

If the critic underestimates a good action, best-of-N rarely picks it, so the error is corrected slowly. OAC
(Ciosek et al. 2019) calls this "pessimistic underexploration".

### 3.9 Optimism in targets inflates values; optimism in acting does not

**Maximization bias.** The best of several noisy estimates is too high on average. If every action is truly worth 0
and each estimate has noise with standard deviation 1:

| N candidates | 1 | 4 | 10 |
|---|---|---|---|
| expected score of the winner | 0 | +1.03 | +1.54 |

A maximum, a top-N mean and a high expectile all have this bias. A lower τ gives less of it.

**Where the bias goes.**

| | optimism in acting | optimism in the training target |
|---|---|---|
| what is optimistic | which action is taken | the number Q(s, a) is trained toward |
| next | the action runs; a real reward and next state come back | Q(s, a) absorbs the extra amount b |
| does the error persist? | no: the critic learns from the real outcome, so an overrated action loses its excess once tried | yes: the inflated Q(s, a) enters the target at the previous state, which adds its own b |
| total error | about one step's bias, until the action is tried | b + γb + γ²b + … = **b / (1 − γ)** |

With b = 1.03, the total is about 10 at γ = 0.9 and about 103 at γ = 0.99. A neural critic makes this worse: larger
values come with larger errors, which give more bias. OGPO's DSRL code states the consequence: "No Best-of-N for TD
targets (BoN causes maximization bias → Q-value explosion)" (`ogpo/agents/dsrl_plus_expo.py`).

The common design is therefore cautious targets (double Q-learning, a minimum over an ensemble) with optimistic
acting. BRO (Nauman et al. 2024) uses the acting half of this design: an optimistic actor, scored by mean + β·|Q₁ − Q₂|/2, collects the data;
a second actor, scored by the mean, is evaluated.

One exception: a bonus that a known schedule shrinks, such as a count-based bonus, can enter the target safely. Its
total stays bounded and falls as counts grow. Self-generated estimation noise has no such schedule.

### 3.10 The depth of optimism

The **depth** of optimism is the number of future decisions the agent is optimistic about.

| method | depth | optimistic about |
|---|---|---|
| best-of-N on the mean critic | 0 | only the choice made now; it assumes the current policy afterwards |
| upper statistic of PDC level k | k | the policy's next k choices; after that, the plain mean Q⁰ |
| upper statistic of a full distributional critic (C51, QR; DLTV, Mavrin et al. 2019) | unlimited | every future choice and every future coin flip |
| a max or upper expectile in the target (Q-learning; IQL with τ → 1) | unlimited | every future choice, with the error compounding (§3.9) |

The second row follows from §3.1: level k is random only through the next k actions, then Q⁰ averages. Its maximum is
the best k-step path among actions the policy can take, a k-step look-ahead inside the policy's own actions. This
reading of depth is a hypothesis of this note, not a claim of the draft.

**Example.** Three actions at s; reward and discount ignored.
- **A** leads to a state where the policy is undecided now: {2, 4}.
- **B** always gets 3.
- **C** leads to one forced move, then to a state where the policy is undecided: {1, 5}.

| action | level 0 (mean) | level 1, top half | level 2, top half |
|---|---|---|---|
| A | 3 | 4 | 4 |
| B | 3 | 3 | 3 |
| C | 3 | 3 | **5** |

Depth 0 cannot separate the actions. Depth 1 picks A. Depth 2 picks C.

**Costs of depth.**

| cost | why it grows with k |
|---|---|
| more maximization bias when acting | the top of level k selects among many more paths |
| more luck in a random world | each extra step adds one more coin flip to the spread |
| harder to learn | each level is learned from the one before, so errors pile up |

Depth does not compound through the targets, because the critic still learns plain means.

## 4. Reading 1 (main read): two action rules, critic unchanged

### 4.1 Statement

| phrase in the note | meaning under reading 1 |
|---|---|
| "Explorer and exploitative" | two action rules with two jobs: the explorer collects data; the exploiter is evaluated (it is what OGPO does now) |
| "(dist vs mean)" | the explorer scores with a PDC level's distribution; the exploiter scores with the base critic's mean Q⁰ |
| "argmax of distribution (top-N)" | the explorer's score is the top-N mean of level k (§3.5); it takes the argmax over N candidate actions drawn from the policy |
| "IQL style" | the upper part reflects only which actions the policy might take, never lucky transitions (§3.7) |

**The rules.** At state s, draw candidates a₁ … a_N from the policy. Then:

```
exploiter:  a = argmax_i  Q⁰(s, a_i)
explorer:   a = argmax_i  TopMean_k(s, a_i)      TopMean_k = mean of the best share of level k at (s, a_i)
```

The critic trains exactly as in the draft: the base target uses the mean over N next actions.

### 4.2 What it does

The explorer prefers actions that lead to good choices the policy does not yet always make. In the example of §3.10,
the explorer at depth 1 picks A, while the exploiter sees a three-way tie. A really is better than its mean of 3
suggests, because best-of-N at the next state keeps raising the chance of the move worth 4.

This is BRO's two-actor design with one substitution: the bonus is the policy-made spread of a PDC level, not the
disagreement between two critics.

### 4.3 What kind of optimism it is

The bonus is the gap between the top of level k and its mean. By §3.2, that gap closes when the policy commits at the
next k states. So the bonus shrinks, but because the policy decides, not because the agent learns about the world:

| bonus | shrinks when |
|---|---|
| exploration bonus (ensemble disagreement, counts) | data about the world arrives |
| PDC level spread | the policy makes up its mind |

Reading 1 is therefore **improvement with a k-step look-ahead**. It is not exploration in the strict, epistemic sense
of §3.4. It can still change which data is collected, which is what "explorer" may mean in the note.

### 4.4 Conditions

1. **Deterministic transitions.** "IQL style" holds by construction only in the draft's world (§3.7). In a random world,
   take the upper statistic over the Q⁰ values of sampled next actions only, for example
   r + γ·expectile_τ{ Q⁰(s′, a′⁽ⁱ⁾) }. Do not read it from the level's raw spread.
2. **A resolvable spread.** The spread must be large compared with the critic's resolution. Otherwise the top of the
   level equals its mean, and the explorer acts like the exploiter. Section 7 shows this has failed before.
3. **A chosen depth k.** The note does not fix the level. Depth trades look-ahead against bias and luck (§3.10).

### 4.5 Risks

- **Low risk to the critic.** The optimism is used only when acting, so values do not inflate (§3.9).
- **Maximization bias when acting**, larger for deeper levels and larger N.
- **Off-policy data.** The explorer's data comes from a different rule than the one evaluated. The draft's critic
  evaluates the policy π from its own sampled next actions, so this is the usual off-policy gap of a two-actor design.

## 5. Reading 2: optimism in the critic's target

### 5.1 Statement

Replace the draft's mean over N next actions with an upper τ-expectile, exactly as IQL's Eq. 5–6 do:

```
draft:      Q⁰(s, a)  ←  r + γ · mean_i       Q⁰_targ(s′, a′⁽ⁱ⁾)
reading 2:  Q⁰(s, a)  ←  r + γ · expectile_τ  { Q⁰_targ(s′, a′⁽ⁱ⁾) : i = 1..N }
```

The next actions a′⁽ⁱ⁾ come from the current policy, so the policy takes the place of IQL's dataset. Acting is then
plain best-of-N on this critic.

| phrase in the note | meaning under reading 2 |
|---|---|
| "IQL style" | IQL's expectile target, literally |
| "argmax of distribution (top-N)" | the upper statistic of the distribution of next-action values |
| "Explorer and exploitative (dist vs mean)" | not explained, unless one keeps two critics (§5.4) |

### 5.2 What it does

In the example of §3.2, the draft learns Q = 3 for the action leading to s′. Reading 2 at τ = 0.9 learns
2 + 2·0.9 = 3.8. As τ → 1, the critic learns the value of the **improved** policy, the one that always takes the move
worth 4, rather than the value of the current, undecided one. This is IQL's main idea, applied online.

The optimism is still over actions only, so it is IQL-style in the precise sense of §3.7, provided the base critic
already averages over the world.

### 5.3 Risks

- **Value inflation.** The upper expectile over N noisy estimates is biased upward. The bias enters the target and
  compounds to about b / (1 − γ) (§3.9). IQL limits this with moderate τ (0.7–0.9) and by staying inside the data.
  Online, a finite sample of N actions adds its own noise.
- **The levels change meaning.** If the base critic learns an improved policy's value, each level built on it no
  longer describes the current policy.
- **Mitigations to consider:** a moderate τ, a minimum over an ensemble inside the expectile, and logging value bias
  against Monte Carlo returns. The multi-task Atari sketch already logs value bias.

### 5.4 A sub-variant that restores "explorer and exploitative"

Train two base critics on the same data: one at τ = 0.5 (the exploiter's mean) and one at a high τ (the explorer's
optimistic critic). Act with best-of-N on the optimistic critic to collect data, and evaluate with the mean critic.
This explains "explorer and exploitative" but not "dist", because neither critic uses a PDC level's distribution.

## 6. The two readings side by side

| | reading 1 | reading 2 |
|---|---|---|
| what is optimistic | the explorer's action choice | the critic's values |
| critic learns | the current policy's value (unchanged) | an improved policy's value |
| "dist vs mean" | explorer reads the distribution; exploiter reads the mean | not used (§5.4 uses two τ values instead) |
| "IQL style" | the upper statistic covers only the policy's action choices | IQL's expectile target, literally |
| depth of optimism | k (the level read) | unlimited, compounding |
| main risk | small spread makes it inert; bias when acting | value inflation |
| code change | a second action rule | a new target |

Reading 1 ranks first, because it uses every phrase in the note, including "explorer" and "exploitative" as two
separate roles.

### A weaker third variant: a description of current practice

"Distribution" may mean the **policy's** action distribution, not the critic's. Then the explorer samples from the
policy, and the exploiter takes the argmax among N samples under the mean critic. That is OGPO's best-of-N, which is
IDQL's in-support argmax ("IQL style"). This reading is consistent with the note but proposes nothing new, so it is
unlikely to be the note's point.

## 7. What earlier experiments already say

Note 09 in the notes vault ("Where pseudo-distributional critics can help", §8.8 and §8.9) ran the draft's own
setting: a stochastic policy in a world with deterministic transitions. It used SAC (16 critics, 8 seeds) and a flow
policy trained as in OGPO (14 critics, 8 seeds).

| finding of note 09 | consequence for this note |
|---|---|
| In every arm, the actor read the **mean** of one head. | An explorer that reads the **top** of a level (reading 1) was never run. Reading 1 is untested. |
| No PDC arm beat the best standalone critic. | The mean of a level is no better than other critics' means. Reading 1 uses the levels for something else: their upper part. |
| "the policy-made spread of the one-step target is at most a third of an atom spacing after the first few thousand steps, so the levels represent projection blur" | Condition 2 of §4.4 failed there. The top of level 1 would have been almost equal to its mean. |
| "Eight copies of level 1 do as well as eight levels." | Depth gave no benefit when the actor read the mean. It is untested as a depth of optimism (§3.10). |

Reading 1 can help only where the spread is resolvable: finer atoms, a policy that stays undecided longer, or a deeper
level. The 1-D toy task ([`next_1d_task_pdc_sketch.md`](next_1d_task_pdc_sketch.md)) has exact ground truth for every
level, so it could check the spread directly before any control experiment.

## 8. The multi-task Atari setting breaks the draft's assumptions

The draft's world has two properties: transitions are deterministic, and a stochastic policy supplies N sampled next
actions. The multi-task Atari agent
([`next_pdc_multi_task_atari_sketch.md`](next_pdc_multi_task_atari_sketch.md) §1) has neither.

**Transitions are random from the agent's view.**

| source | why the next state is random |
|---|---|
| sticky actions (0.25) | with chance 0.25 the emulator repeats the previous action instead of the chosen one |
| hidden state | 4 stacked frames do not fix the emulator's full state, so one observation and action can lead to different next observations |
| 3-step returns | the two intermediate actions come from replay data, chosen by an older, ε-greedy behaviour policy |

The emulator is deterministic when it knows its full state. Sticky actions exist in Atari benchmarks to make it random
from the agent's view.

**The target policy is deterministic.** Under double Q-learning, "the online network chooses a′ (argmax of its mean
value)", with "one a′ per update, from the online base head, used by every head" (sketch §1). The policy therefore
adds no spread to the target. A level's spread comes from the world, from the ε-greedy actions inside the 3-step
return, and from the critic's own errors.

**Consequence.**

| | draft's world | multi-task Atari |
|---|---|---|
| spread of a PDC level | the policy's indecision (§3.2) | mostly luck from the world |
| upper part of a level | optimism over action choices, like IQL | optimism about luck: gambling (the 8.3 column of §3.7) |
| reading 1 as written | IQL style | not IQL style |

A partial repair exists: turn sticky actions off, and sample next actions from a softmax policy over Q⁰. The frame
stack would still hide state, so luck would stay in the spread. The repair also changes the protocol of the critic
study.

**Conclusion.** Multi-task Atari is not a clean first test of reading 1. It remains the right setting for the purpose
it was designed for: comparing the six critics.

## 9. Where to test it

Test in this order. Each step answers a cheaper question than the next.

| order | setting | what it answers | cost |
|---|---|---|---|
| 1 | **branching toy task** with fixed transitions, real decision points, a stochastic policy and exact ground truth ([`next_1d_task_pdc_sketch.md`](next_1d_task_pdc_sketch.md) §8) | Is the policy-made spread large enough to resolve? Does the explorer pick different actions from the exploiter? Does it speed up commitment, and does it stay out of gambles? | minutes of CPU |
| 2 | **the draft's intended world**: a stochastic actor in a deterministic, fully observed simulator, as in OGPO's continuous-control tasks and note 09 §8.8–§8.9; a sparse-reward task | Does the explorer collect more useful data than best-of-N on the mean? | GPU-days |
| 3 | **Atari**, with the action-only statistic of §4.4 (condition 1) and sampled next actions | Does the idea survive a random, partly observed world? | the most |

**A prediction that separates the two kinds of benefit.** The spread of a level describes only choices at states the
policy already visits. It carries no information about a reward the agent has never seen. Reading 1 should therefore
not help **discovery** (reaching an unseen reward for the first time). It may help **commitment** (moving the policy
to a good option it already knows but does not yet always take). A true exploration bonus, such as counts or ensemble
disagreement, should do the reverse. Step 1 measures both.

## 10. Questions to confirm with the professor

1. Does "distribution" mean a PDC level (the critic) or the policy's action distribution?
2. Does "top-N" mean the top quantiles of the critic's distribution, or the best of N sampled actions?
3. Is the optimism only in acting, or also in the training target?
4. Which level should the explorer read? Should the depth k be a tuned setting?
5. Is the draft's world, with deterministic transitions, assumed? If not, should the upper statistic be restricted to
   action choices (§4.4, condition 1)?
6. Does the explorer collect all the data, or a share of the episodes?

## 11. References

- PDC draft: `agent-docs/pseudo_distributional_critics.pdf` in the notes vault, §2 and §2.1 (Definition 2.1,
  Lemma 2.1).
- Kostrikov, Nair, Levine 2021, *Offline Reinforcement Learning with Implicit Q-Learning* (IQL),
  [arXiv:2110.06169](https://arxiv.org/abs/2110.06169): Eq. 5–7, Theorem 3, §4.2.
- Hansen-Estruch et al. 2023, *IDQL: Implicit Q-Learning as an Actor-Critic Method with Diffusion Policies*,
  [arXiv:2304.10573](https://arxiv.org/abs/2304.10573): Alg. 2, Eq. 13.
- Ciosek et al. 2019, *Better Exploration with Optimistic Actor-Critic* (OAC),
  [arXiv:1910.12807](https://arxiv.org/abs/1910.12807).
- Nauman et al. 2024, *Bigger, Regularized, Optimistic* (BRO), [arXiv:2405.16158](https://arxiv.org/abs/2405.16158).
- Mavrin et al. 2019, *Distributional Reinforcement Learning for Efficient Exploration* (DLTV),
  [arXiv:1905.06125](https://arxiv.org/abs/1905.06125).
- Rowland et al. 2019, *Statistics and Samples in Distributional Reinforcement Learning* (expectiles in distributional
  RL), [arXiv:1902.08102](https://arxiv.org/abs/1902.08102).
- OGPO code (read only): `ogpo/agents/ogpo.py` (`sample_actions_one_step_BON`), `ogpo/agents/dsrl_plus_expo.py`
  (`critic_loss` comment on best-of-N in targets), `ogpo/main.py` (one-step policy evaluation).
- Notes vault, note 09, *Where pseudo-distributional critics can help*, §8.8–§8.9.
