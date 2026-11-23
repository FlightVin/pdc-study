> **Archived experiment record.** This is the working record of report 01 as it stood when the study closed
> (2026-11-23), with run lists, decision history and audit trails. The research synthesis is
> `../01 — multi-task-atari.md`. Audits 4 and 5 refer to section numbers in this record.

# 01 — Multi-task Atari: classification, distributional and pseudo-distributional critics in one 26-game agent

**Status (2026-11-23 10:51 EST): complete. the H1 work and the owner's H6 diagnostics are complete and audited (audits 4 and 5).**
Done: build, canaries, audits 1–3, the learning-rate grid and selection (§7), 18 of 18 final runs (seeds 1–3; §8), the
per-head evaluation, horizon check and mechanism logs (§8.2–8.4), the diagnostic on 6 networks (§9), the
interpretation (§10), audit 4 (§11) and the H6 diagnostics (§12; audit 5). Extension: 6 extra-seed runs complete, 5
cancelled by the owner (§8); the value diagnostic on final networks done for 10 of 18 (pdc-hl-c51 s1–s3, c51 s1–s2,
hl s1–s2, pdc-mse-qr s1–s3; FINDINGS); the other 8 not run and cancelled with the owner's approval (2026-11-23 11:21). No study job runs. Final
scores: c51 (lr 3e-4) highest, pdc-mse-qr lowest.
**Owner amendment H6 (2026-11-22 20:00): §0 explains how training works and what each recipe trains; §12 diagnoses
why each recipe wins or loses.** Main points: (1) C51's lead over HL-Gauss comes from backing up the full next-state
distribution, not from its learning rate or its encoding (a two-hot control equals HL-Gauss; ≈ 3/4 of the lead remains
at the shared learning rate); the same backup compresses the shared features. (2) pdc-hl-c51 level heads choose single
actions as well as the base but fail over sequences of steps (L1 worst); dithering explains part of L1 only. (3) No
network ranks single actions well. (4) pdc-mse-qr's QR levels dominate the shared network (observation (b)).
**Deadline (Amendment H1): complete by Monday 2026-11-23, 11:00 EST.** The schedule is project.md §0.1 (M1–M9).
Initialised 2026-11-19 22:39 EST at the handoff; corrected 22:58. Phase 2 of 2 of study 2. Definition of the work:
[`research-artifacts/project.md`](research-artifacts/project.md) §6. Source sketch (read-only):
[`../2026-11-17-pdc-atari/next_pdc_multi_task_atari_sketch.md`](../2026-11-17-pdc-atari/next_pdc_multi_task_atari_sketch.md).

> **How this report is kept (project.md §8.2 step 6, §9).** Update it at every hourly review that brings new
> evidence. Add results only from harvested files or W&B runs, each with its source and the mark *final* or
> *partial*. Report every anchor and every pairwise comparison together; do not single out a comparison in advance
> (owner decision): the owner reads the patterns with you. Add every research decision to §10 with its date and
> reason. Do not mark the report complete while any Phase 2 job runs. At gate G2.8, add the audit summary and the
> certification statement (§11).

## 0. How training works, and what each recipe trains (read first)

This section explains the whole agent once, from the game screen to the final score. Every later result can be read
against it. It is written for a reader who knows machine learning but not Atari or deep reinforcement learning (RL).
Every recipe ("anchor") in this report uses the same agent, the same data pipeline and the same network body. Only
the critic's output head, its training target and its loss change.

Sources for every statement: the specification `research-artifacts/mta-spec.md`; the code (`src/pdc_mta/config.py`,
`envs.py`, `net.py`, `losses.py`, `train.py`); audit 3 (`research-artifacts/audits/2026-11-20-audit-3-protocol.md`,
which checked the agent against the BRC paper and the Dopamine DrQ(ε) configuration line by line); and the two papers
read in full for this section: BRC (Nauman et al. 2025, arXiv 2505.23150) and Stop Regressing (Farebrother et al.
2024, arXiv 2403.03950). Facts about the original DQN come from Mnih et al. (2015).

Contents: 0.1 Atari for the new reader · 0.2 DQN · 0.3 DrQ and DrQ(ε) · 0.4 BRC · 0.5 our agent, side by side with
DQN, DrQ(ε) and BRC · 0.6 how one multi-task run works, step by step · 0.7 evaluation and scores · 0.8 the recipes
compared · 0.9 comparing with BRC · 0.10 comparing with Stop Regressing.

### 0.1 Atari for the new reader

**The game.** The Arcade Learning Environment (ALE) emulates the Atari 2600 console. The emulator produces a colour
screen of 210 × 160 pixels 60 times per second. Each screen is a **frame**. The player presses one of 18 joystick
inputs (up, down, left, right, the four diagonals, each with or without the fire button, plus "fire" alone and
"no-op"). The game gives a **reward**: the change in the game's score since the last frame. A **game** (also called
an episode) ends when the player has lost all lives ("game over").

**What the agent sees: the observation.** The agent does not see every raw frame. The pipeline below turns frames
into one **observation** per decision:

```
emulator frames (210×160, colour, 60 per second)
   │  the agent decides once, then the same action is applied for 4 frames ("frame skip 4")
   │  max over the last 2 of those 4 frames, pixel by pixel (removes flicker: some games draw a sprite every 2nd frame)
   │  convert to grayscale, resize to 84×84
   ▼
one processed frame, 84×84, uint8 (values 0–255)
   │  keep the last 4 processed frames ("frame stack 4"); at the start of a game the missing ones are zeros
   ▼
observation = 84×84×4 uint8 array  ← the network's input; it spans 16 emulator frames ≈ 0.27 s of play
```

The stack of 4 lets the network see motion (for example, which way the ball moves). One **agent step** is one
decision and covers 4 emulator frames, so 1 agent step = 1/15 s of game time.

**Actions.** We use the **full action set** of 18 actions in every game, even where a game uses fewer (Pong needs
only 6). Unused actions act like "no-op" or a used action. The full set gives all 26 games the same output layout,
which a single multi-task network needs.

**Sticky actions.** At every emulator frame, with probability 0.25, the console repeats the previous frame's action
instead of the agent's new one (Machado et al. 2018). This makes the game random even when the agent is not. It
prevents the agent from memorising a fixed sequence of inputs. Each reset also starts with one no-op step.

**Rewards and lives.** Rewards are the raw score changes; they are **not clipped** (DQN clipped them to [−1, 1]). Game
scores differ hugely between games (Pong: −21 to +21 per game; Kangaroo: thousands), so the agent rescales them per
game (§0.4, §0.6). Many games give several lives. When a life is lost, we treat the transition as terminal for
learning (no value is bootstrapped past it), but the game continues and the frame stack is not reset. A game is cut
off ("truncated") after 27,000 agent steps (108,000 frames = 30 minutes of play).

**The "Atari 100k" budget.** The agent may take 100,000 agent steps in each game: 400,000 frames, about 1.85 hours of
play per game. Kaiser et al. (2020) introduced this small budget for 26 of the games; our 26 games are exactly that
set (also BRC's set, BRC App. E.1). For scale, DQN trained on 50 million frames per game, and Stop Regressing on
200 million: 125× and 500× more than ours.

**Scores.** The score of a game is its raw game score. To average over games, each score becomes a
**human-normalised score (HNS)**:

  HNS = (agent score − random-play score) / (human score − random-play score).

HNS 0 is random play; 1 is the reference human. We use the reference table of DQN Zoo (`atari_data.py`), the same
values as BRC's Table 5 (audit 3). Over 26 games we report the **interquartile mean (IQM)**: sort the HNS values,
drop the lowest 25 % and the highest 25 %, and average the rest (Agarwal et al. 2021). The IQM is less driven by a
few games with huge HNS than the mean, and less noisy than the median. BRC reports the plain **mean** HNS instead, so
§0.9 gives both.

### 0.2 DQN: the base algorithm

DQN (Mnih et al. 2015) is the first deep RL agent that learned to play many Atari games from pixels. Every agent in
this report is a descendant of it.

**What is learned.** The **action value** Q(s, a) is the expected sum of future rewards, discounted by γ per step, when
the agent takes action a in state s and then follows its policy. If Q is known, the best action is the one with the
largest Q. DQN trains a network Q_θ to predict Q(s, a) for all 18 actions at once and acts **greedily** on it: it
picks argmax_a Q_θ(s, a). There is no separate policy network ("actor"); the policy is implied by the values.

**How it learns: temporal-difference (TD) learning.** Q satisfies the Bellman equation Q(s, a) = E[r + γ max_a′ Q(s′, a′)].
DQN turns this into a regression. For a stored transition (s, a, r, s′), the **target** is y = r + γ max_a′ Q_θ⁻(s′, a′),
computed with a frozen copy θ⁻ of the network (the **target network**), and the loss is a Huber (clipped squared)
error between Q_θ(s, a) and y. The target uses the network's own prediction; this is called **bootstrapping**.

```mermaid
flowchart LR
  E[Atari game] -->|observation s| A["act: ε-greedy on Q_θ(s,·)"]
  A -->|action a| E
  E -->|"reward r, next obs s′"| R[("replay buffer<br/>(s, a, r, s′)")]
  R -->|random minibatch| L["loss: Huber(Q_θ(s,a) − y)<br/>y = r + γ·max Q_θ⁻(s′,·)"]
  L -->|gradient step| N[online network θ]
  N -->|copy every 10,000 updates| T[target network θ⁻]
  T --> L
  N --> A
```

**The four ingredients of DQN** (all from Mnih et al. 2015):
1. **Replay buffer**: the last 1 million transitions; each update samples a random minibatch of 32. Random sampling
   breaks the correlation between consecutive frames.
2. **Target network**: a copy of the weights, refreshed every 10,000 updates, so the target does not move with every
   step.
3. **ε-greedy exploration**: with probability ε take a random action. ε falls from 1.0 to 0.1 over the first 1 million
   frames; evaluation uses ε = 0.05.
4. **Preprocessing**: the frame pipeline of §0.1 (frame skip 4, max over 2 frames, grayscale 84×84, stack 4), rewards
   clipped to [−1, 1], a 3-layer convolutional network (32, 64, 64 filters) and one hidden layer of 512 units;
   optimiser RMSProp.

**Later DQN-family additions that this report's agent uses:**
- **Double Q-learning** (van Hasselt et al. 2016): the *online* network chooses the next action a′ = argmax Q_θ(s′, ·)
  and the *target* network values it, Q_θ⁻(s′, a′). This reduces the upward bias of "max of noisy estimates".
- **Dueling heads** (Wang et al. 2016): each head outputs a state value V(s) and an advantage A(s, a) per action and
  combines them as Q(s, a) = V(s) + A(s, a) − mean_a A(s, a).
- **n-step returns**: the target sums n real rewards before bootstrapping: y = r₀ + γ r₁ + … + γⁿ⁻¹ rₙ₋₁ + γⁿ Q(sₙ, a′).
  We use n = 3.
- **Distributional heads** (Bellemare et al. 2017, "C51"): predict the whole distribution of the return, not only its
  mean (§0.8).

### 0.3 DrQ and DrQ(ε): DQN for small data

**DrQ** ("Data-regularized Q", Kostrikov et al. 2021) adapts DQN to the 100k budget. Its key change is **image
augmentation**: every observation in a training batch is randomly shifted by a few pixels. The image is padded by 4
pixels on each side (repeating the edge pixels), then a random 84×84 window is cropped from the 92×92 result. The
game state has not changed, so the value should not change either; this teaches the network to ignore small
translations and reduces overfitting to the few frames seen. The shift is applied independently to the current
observation and to the bootstrap observation.

```
84×84 frame ──pad 4 (edge pixels)──▶ 92×92 ──random 84×84 crop──▶ shifted copy (−4…+4 px in x and in y)
```

**DrQ(ε)** is DrQ with the ε-greedy schedule that Agarwal et al. (2021) used when they re-ran the Atari-100k agents: ε
falls from 1.0 to 0.01 over 5,000 steps after 1,600 warm-up steps, and evaluation uses ε = 0.001. The Dopamine
configuration `DrQ_eps.gin` (checked line by line in audit 3) also sets: n-step 10, γ = 0.99, double Q-learning on,
batch 32, learning rate 1e-4, Adam with ε = 1.5e-4, the minimal action set, sticky actions off, and a small random brightness change (intensity noise 1 + 0.05·clip(N(0,1), ±2)) in
the augmentation. It uses the DQN network, one task per agent.

### 0.4 BRC: Bigger, Regularized, Categorical (Nauman et al. 2025)

BRC is a recipe for training **one value network on many tasks at once** (multi-task RL). The paper's own summary
(§3): "(1) using a scaled and regularized residual network architecture to represent the Q-values, (2) using
cross-entropy instead of MSE loss to train the critic, and (3) conditioning models on task embeddings which are
learned by backpropagating the temporal difference loss." It applies the recipe to SAC for continuous control
(robots: DeepMind Control, MetaWorld, HumanoidBench, ShadowHand) and to **DrQ-ε for Atari**.

1. **Bigger**: a wide network. For Atari (BRC Table 4, Fig. 14): the Impala encoder with (128, 256, 256) channels
   (much larger than DQN's), a LayerNorm after the encoder, one dense layer of width 512 with LayerNorm and ReLU, and
   dueling value/advantage outputs.
2. **Regularized**: AdamW with weight decay 1e-4 (weights shrink a little every step).
3. **Categorical**: the critic outputs probabilities on 101 fixed return values ("atoms") from −10 to +10 and is
   trained with cross-entropy, following Bellemare et al. 2017, i.e. C51 (BRC App. C.2: "We follow the categorical
   RL formulation as described in Bellemare et al.").
4. **Return normalisation** (BRC App. C.2, Eq. 2–4). A fixed range [−10, 10] cannot hold Pong's returns and
   Kangaroo's at the same time. So each task i keeps a scale Ḡᵢ = the largest absolute Monte-Carlo return seen so far
   in that task, and every sampled reward is rescaled: rᵢ ← rᵢ · V_max / (Ḡᵢ + λᵢ), with V_max = 10. The term λᵢ is an
   entropy correction for SAC's entropy bonus; it is zero for an ε-greedy agent. After this, every task's returns lie
   inside the atoms.
5. **Task embedding**: each task has a learned 32-number vector, concatenated to the encoder output, so the shared
   network knows which game it is looking at. BRC constrains its L1 norm to 1 (App. C.4).

Other Atari settings (BRC Table 4): batch 256, replay 100,000 transitions per task, UTD (updates per data step) 2, n-step
3, γ = 0.99, learning rate 1e-4, Polyak target update τ = 5e-3 after every update, ε from 1.0 to 0.01 over 5,000 steps,
data augmentation on, embedding size 32. **Result (BRC Table 5):** one multi-task network on the 26 Atari-100k games
reaches a **mean** HNS of 0.849, against 0.667 for single-task BRC networks and 0.465 for single-task DrQ.

**How BRC counts steps in multi-task training.** All tasks run in parallel; UTD is fixed at 2. BRC §4: "with 20 tasks,
the multi-task model performs 20 times fewer updates while performing the same number of environment steps." So
"100k steps" means 100k agent steps **in each game**, and the single network gets 2 updates per round of steps across
all games, not 2 per game.

### 0.5 Our agent, side by side with DQN, DrQ(ε) and BRC

Our agent is **DrQ(ε) + BRC for Atari**, the "DrQ+BRC" agent of BRC Table 4, with the differences marked ⚠.

| setting | DQN (2015) | DrQ(ε) (Dopamine gin) | BRC Atari (Table 4) | **this report** |
|---|---|---|---|---|
| tasks per network | 1 | 1 | 26 | **26** |
| frames per game | 50M | 400k | 100k "steps" per task | **400k (100k agent steps)** |
| observation | 84×84×4 gray | same | 84×84×4 | **same** (envpool: frame skip 4, max-pool last 2) |
| frame skip / "action repeat" | 4 | 4 | "Action repeat 1" ⚠ | **4** (we read BRC's 1 as "no extra repeat beyond the ALE frame skip"; DECISIONS 2026-11-20) |
| sticky actions | no | off (gin: "Atari 100K benchmark doesn't use sticky actions") | not stated | **0.25** ⚠ (owner choice) |
| action set | minimal per game | minimal | full, 18 | **full, 18** |
| reward clipping | [−1, 1] | yes (Dopamine default `clip_rewards=True`) | none stated; per-task rescale | **none; per-game rescale to ±8** ⚠ |
| life loss | terminal | terminal | "default episode lengths" | **terminal for bootstrapping; game continues** |
| encoder | 3 conv | DQN conv | Impala (128, 256, 256) | **Impala (128, 256, 256)** |
| torso | FC 512 | FC 512 | LN → Dense 512 → LN → ReLU | **same** |
| task conditioning | — | — | 32-d embedding, L1 norm 1 | **32-d embedding, L2 norm 1** ⚠ |
| output head | Q per action | Q per action, dueling | C51, 101 atoms, dueling | **per anchor (§0.8), dueling** |
| loss | Huber | Huber | cross-entropy (C51) | **per anchor (§0.8)** |
| n-step | 1 | 10 | 3 | **3** (PDC levels: 1) |
| double Q | no (2015) | yes | not stated | **yes** |
| target network | copy every 10k updates | not checked here | Polyak τ 5e-3 every update | **Polyak τ 5e-3 every update** |
| replay | 1M | 100k | 100k per task | **100k per game, uniform** |
| batch | 32 | 32 | 256 | **256, stratified over games** ⚠ (BRC does not say how) |
| updates per step | 1 per 4 steps | 1 | UTD 2 | **2 per joint step** |
| optimiser | RMSProp | Adam, ε 1.5e-4 | AdamW, wd 1e-4 | **AdamW, wd 1e-4, Adam ε 1.5e-4** |
| learning rate | 2.5e-4 | 1e-4 | 1e-4 | **tuned per anchor: 3e-5 / 1e-4 / 3e-4 (§7)** ⚠ |
| augmentation | none | shift + intensity | "True" | **shift only** ⚠ (audit 3 row 32) |
| ε (train) | 1 → 0.1 over 1M frames | 1 → 0.01 over 5k steps | same as DrQ(ε) | **same as DrQ(ε)** |
| ε (evaluation) | 0.05 | 0.001 | not stated | **0.001** |
| learning starts | 50k (random play first) | 1,600 steps | not stated | **1,600 joint steps** |

**The network, exactly** (`net.py`):

```
observation 84×84×4 uint8 ──÷255──▶ float
  │  Impala encoder, 3 stacks; each stack: conv 3×3 → max-pool 3×3 stride 2 → 2 residual blocks
  │      residual block: x + conv3×3(ReLU(conv3×3(ReLU(x))))
  │      channels 128 → 256 → 256; spatial size 84 → 42 → 21 → 11
  │  ReLU, flatten: 11 × 11 × 256 = 30,976 numbers
  ▼
concat( 30,976 image features , 32-d task embedding (unit L2 norm) )   = 31,008 numbers
  │  LayerNorm → Dense 512 → LayerNorm → ReLU
  ▼
torso output h: 512 numbers   ◀── shared by every head of the network
  │  one dueling head per output: V = Dense(m)(h); A = Dense(18·m)(h) reshaped 18 × m
  ▼
head output (18 actions × m numbers) = V + A − mean over actions of A, per atom / quantile
```

Parameter counts (from the layer sizes): encoder 6.2M; the Dense 512 layer 15.9M; one 101-atom dueling head 0.98M.
Totals: hl, c51, twohot, c51-precond ≈ 23.1M; qr ≈ 24.1M; pdc-hl-c51 (9 heads) ≈ 31.0M; pdc-mse-qr ≈ 37.7M.

### 0.6 How one multi-task run works, step by step

One run trains **one network on all 26 games at once** for 100,000 **joint steps**. A joint step is one action in every
game. The 26 games run as 26 separate emulators; they are stepped asynchronously but the agent acts in all of them
each joint step, in one batched forward pass.

```mermaid
flowchart TB
  subgraph envs["26 emulators (one per game)"]
    G1[Alien] ; G2[Amidar] ; G3["… 24 more"]
  end
  envs -->|"26 observations + task ids"| ACT["online network, acting head<br/>ε-greedy on the head's mean"]
  ACT -->|"26 actions"| envs
  envs -->|"26 transitions"| RB["26 replay buffers<br/>100,000 transitions each"]
  RB -->|"9 per game + 22 games ×1 = 256"| B[stratified batch]
  B --> AUG["random shift, each observation"]
  AUG --> UPD["2 updates per joint step:<br/>targets → loss → AdamW → Polyak"]
  UPD --> ACT
```

**One joint step, in order** (`train.py`):
1. For each game, build the observation (§0.1) and pass all 26 observations with their task ids through the online
   network. Each game's action = argmax over the 18 actions of the **acting head's mean**, or a random action with
   probability ε. ε is 1.0 for the first 1,600 joint steps, then falls linearly to 0.01 over 5,000 joint steps.
2. Step all 26 emulators. Store each transition (observation frames, action, raw reward, life-loss flag, game-over
   flag) in that game's replay buffer. Frames are stored once on the GPU; the 4-frame stack is rebuilt when sampled.
3. When a game's **segment** ends (life loss, game over or truncation), compute the discounted return-to-go of every
   step in the segment from the raw rewards and update that game's scale Ḡ = max(Ḡ, largest |return|).
4. After the first 1,600 joint steps, do **2 gradient updates**:
   a. **Sample a batch of 256**: 9 transitions from every game (234) plus 1 more from 22 games drawn without
      replacement. Each sample is a window of n + 1 consecutive steps that does not cross a truncation or reset.
   b. **Rescale rewards** of each sample with its game's current scale: r̃ = r · 8 / max(Ḡ, 1). Returns then lie in about
      ±8, inside the ±10 support; the margin of 2 absorbs Ḡ growing later.
   c. **Augment**: shift every observation in the batch independently (the current one and every bootstrap one).
   d. **Targets** (no gradient): at the bootstrap state, the online network's acting head picks a′ (double Q); the
      target network gives the value or distribution for a′; build each head's target (§0.8). An n-step sum stops at
      the first terminal step and then has no bootstrap term.
   e. **Loss**: the sum of every head's loss (weight 1 each), averaged over the batch. One backward pass through all
      heads, the torso, the embedding and the encoder.
   f. **AdamW** step (learning rate of the anchor, weight decay 1e-4, no gradient clipping), then **Polyak**: target ←
      0.995 · target + 0.005 · online.

**Bookkeeping for one run.** Updates: 2 × (100,000 − 1,600) = 196,800. Samples drawn: 196,800 × 256 ≈ 50.4M, about
1.94M per game. Each game's buffer holds at most 100,000 transitions, so each stored transition is used about 19 times
on average. All 26 games share every update. Hence the multi-task trade-off: a game's gradient signal competes
with 25 others for the same weights (BRC calls this gradient conflict).

### 0.7 Evaluation and scores

**Evaluation** (`envs.py: run_eval`). Every 25,000 joint steps (25k, 50k, 75k, 100k) training pauses. For each game the
agent plays **10 fresh games** in separate emulators with new seeds, with ε = 0.001 and sticky actions 0.25, acting
on the acting head's mean. Each game runs to game over (life losses do not stop it) or to 27,000 agent steps. Nothing
from evaluation enters the replay buffer. A game's score is the mean raw score of its 10 games; its HNS follows
(§0.1). For PDC networks at 100k, the evaluation is repeated once per level head acting (§8.2).

**Reported numbers.**
- **Evaluation HNS IQM** (§8, §12): per game, the mean of the 10 evaluation games; pooled over 26 games × 3 seeds = 78
  values; IQM drops 19 at each end. 95 % intervals: stratified bootstrap, resampling seeds within each game.
- **Training return** (selection, §7): the mean raw score of the training games that ended in the last 10 % of
  steps, as HNS, IQM over games.
- **Mean HNS**: the plain mean over games, for comparison with BRC (§0.9, §6).
- **Value bias** (§8.3): predicted Q of the action taken minus the discounted return that followed, in normalised
  units, from the evaluation games.

### 0.8 The recipes compared

All categorical supports have 101 points on [−10, 10]. The notation for one sampled window:
- r̃ᵢ are rescaled rewards, dᵢ = 1 after a terminal step;
- yₙ = Σ_{i<n} γⁱ r̃ᵢ + γⁿ (1 − d) m̄(sₙ, a′ₙ) is the **scalar n-step target**, where m̄ is the target network's mean of
  the bootstrapping head;
- every head **acts on its mean**: Σ p·z for probabilities, the average quantile for QR, the number itself for MSE.

| anchor | head output per action | target for the action taken | loss | what is learned about the return |
|---|---|---|---|---|
| **hl** (HL-Gauss) | 101 probabilities on bins (edges linspace(−10, 10, 102)) | the number y₃, smeared into a Gaussian of width σ = 0.75 bin = 0.149, integrated over each bin | cross-entropy | the mean only; the spread is fixed by σ |
| **c51** | 101 probabilities on atoms z = linspace(−10, 10, 101) | the target network's whole distribution at (s₃, a′₃), each atom moved to Σγⁱr̃ᵢ + γ³ z_j, then projected back onto the atoms | cross-entropy | the full return distribution |
| **twohot** (H6 control) | as c51 | the number y₃ placed on its two neighbouring atoms | cross-entropy | the mean only; same atoms and loss as c51, scalar target as hl |
| **qr** | 200 quantile values θ₁…θ₂₀₀ at levels τᵢ = (2i − 1)/400 | 200 samples Σγⁱr̃ᵢ + γ³ θ̄_j(s₃, a′₃) | quantile Huber, κ = 1 | the full return distribution |
| **c51-precond** | as c51 | as c51 | cross-entropy, with the gradient on the logits replaced by c_m·CᵀC(p − q) (C lower-triangular ones; Kastner et al. 2025) | the full return distribution |
| **pdc-hl-c51** | an HL-Gauss **base** head + 8 C51 **level** heads L1…L8 | base: as hl (n = 3). L1: two-hot of y₁ (one reward + the base's value). Lk: Π_C[r̃₀ + γ(1 − d₀) z] under L(k−1)'s target distribution at (s₁, a′₁) | sum of 9 cross-entropies | base: the mean. Lk: the distribution of k rewards followed by the base's value |
| **pdc-mse-qr** | a scalar **base** + 8 QR **level** heads | base: y₃. L1: the single sample y₁. Lk: samples r̃₀ + γ(1 − d₀) θ̄^{k−1}_j(s₁, a′₁) | ½ (q − y₃)² + 8 quantile Huber losses | as pdc-hl-c51, with quantiles |

**One target, three encodings.** Take y₃ = 1.07 on the 101-point support (atom spacing 0.2):

```
two-hot (twohot, PDC L1):   atom 1.0 ← 0.65   atom 1.2 ← 0.35            (linear split; nothing else)
HL-Gauss (hl, PDC base):    mass on ≈ 6 bins around 1.07, Gaussian σ = 0.149   ▁▃█▆▂▁
C51 (c51):                  no single number: the next state's whole histogram, e.g. a two-peaked one
                            ▁▁▃▇▃▁·····▁▂▅▂▁ , is shifted by the rewards, shrunk by γ³ = 0.970,
                            and each moved atom's mass is split between its two nearest atoms
```

The three differ in what they ask the network to output. two-hot and HL-Gauss encode **one number** (the mean of the
next state's prediction). C51 carries the **whole predicted distribution** forward. That is the only difference between
c51 and twohot: same atoms, same loss, same network, same learning rate in §12.3.

**The PDC level chain** (pdc-hl-c51): each level is one Bellman step further from the base.

```
L1(s,a)  ← two-hot of   r̃₀ + γ · mean_base(s₁, a′₁)            "1 reward, then the base's value"
L2(s,a)  ← projection of r̃₀ + γ · L1(s₁, a′₁)                     "2 rewards, then the base's value"
  ⋮
L8(s,a)  ← projection of r̃₀ + γ · L7(s₁, a′₁)                     "8 rewards, then the base's value"
a′₁ = argmax of the online base head's mean at s₁, for every level
```

Three facts follow and matter for the results:
1. **Every head acts on its mean.** The distribution changes the agent only through training: what the target asks
   for, and how the gradient shapes the shared torso.
2. **In a PDC network all heads estimate the same action values.** The level targets use the base head's greedy action
   at the next state and end in the base head's value. So base and levels all predict, in expectation, the return of
   the base head's greedy policy. Acting with a level head therefore tests how well that head **ranks actions** (§12.2).
3. **Levels are auxiliary training signals.** The agent acts with the base head. The level heads change the base only
   through their gradients on the shared torso; for pdc-mse-qr these gradients are 33–40× the base's (§8.3).

### 0.9 Comparing with BRC: what matches and what does not

Our c51 anchor at lr 1e-4 is the closest thing to BRC's own Atari agent: same games, encoder, torso, embedding size,
atoms, support, batch, replay, UTD, n-step, γ, target update, ε schedule and learning rate.

| | BRC "Ours (MT)" (Table 5) | our c51, lr 1e-4 (§12.3) | our c51, lr 3e-4 (§8) |
|---|---|---|---|
| mean HNS at 100k | 0.849 | 0.738 | 0.807 |
| IQM HNS at 100k | 0.392 (from Table 5, audit 4) | 0.441 | 0.493 |

Mean HNS here is the mean over games of the 3-seed mean; IQM pools games × seeds. The scores are close but not a
like-for-like test, for these reasons:
1. **Sticky actions.** We use 0.25; BRC does not state its setting (see item 8).
2. **Evaluation.** BRC states neither the number of evaluation games nor ε; we use 10 games, ε = 0.001.
3. **Embedding norm.** BRC: L1 norm 1. Ours: L2 norm 1 (owner decision).
4. **Augmentation.** BRC says "Data augmentation True"; DrQ(ε) adds intensity noise; ours is shift only.
5. **Batch.** BRC Table 4 says 256; its §4 says the batch is raised 4× for multi-task, which from DrQ(ε)'s 32 would be
   128 (audit 3 row 20). We follow the table.
6. **Normalisation details.** BRC bootstraps a truncated episode's tail with the critic; we do not. BRC rescales to
   V_max = 10; we rescale to 8.
7. **Seeds and aggregation.** BRC reports the sample mean over tasks with a bootstrap interval over seeds (BRC §4;
   its appendix states a minimum of 5 seeds per method). We have 3 seeds.
8. **Sticky actions vs DrQ(ε).** BRC builds on DrQ(ε), whose configuration turns sticky actions off; if BRC kept that,
   its games were deterministic given the agent's actions and ours are not, which makes ours harder.

### 0.10 Comparing with Stop Regressing: why the directions can differ

Stop Regressing (Farebrother et al. 2024) argues that training value functions by **classification** (cross-entropy)
scales better than regression, and finds HL-Gauss best. Our result (§12.3) ranks C51 above HL-Gauss. The papers'
settings differ in ways that matter, item by item (sources: its §4, §5.2, App. B):

| | Stop Regressing, online Atari | this report |
|---|---|---|
| agent | DQN + Adam (Dopamine), Nature DQN network (3 conv + 1 hidden) | DrQ(ε) + BRC, Impala (128, 256, 256), 23–38M parameters |
| tasks per network | 1 (60 games, one network each) | 26 games, one network |
| data | 200M frames per game | 400k frames per game (500× fewer) |
| n-step, batch, replay | 1, 32, 1M | 3, 256, 100k per game |
| target network | copy every 8,000 steps | Polyak every update |
| support | 51 locations on [−10, 10] (Table B.2) | 101 on [−10, 10] |
| rewards | Dopamine's Atari agents clip to [−1, 1] (not listed in the paper's tables) | not clipped; per-game rescale to ±8 |
| HL-Gauss width | σ/bin 0.75 (Table B.3) | σ/bin 0.75 |
| learning rate | DQN 6.25e-5; C51, Two-Hot (and HL-Gauss) 2.5e-4 (Tables B.1–B.3) | tuned per anchor; 1e-4 for hl, twohot and c51 in §12.3 |
| sticky actions | 0.25 | 0.25 |
| seeds | 5 per game | 3 |

What it found, and how our results relate:
1. **HL-Gauss > C51 > Two-Hot online** ("HL-Gauss substantially outperforms the Two-Hot and MSE losses";
   "HL-Gauss also improves upon categorical distributional RL (C51)"; Two-Hot "underperforms MSE" online). Ours, at
   100k: c51 > twohot ≈ hl. Our twohot and hl are equal, so we do not see its HL-Gauss advantage over Two-Hot either.
2. **Its reading of C51's gain**: "the loss (categorical cross-entropy) is perhaps the more crucial factor for C51, as
   compared to modelling the return distribution." Our two-hot control tests exactly this, at our budget: twohot has
   C51's loss and atoms but a scalar target, and it loses 0.150 [+0.094, +0.202] to c51 at 100k. So in our setting
   the distribution, not the loss alone, carries C51's gain.
3. **Its multi-task experiments are different from ours.** "Multi-task online" uses variants of one game (63 variants
   of Asteroids, 29 of Space Invaders) with an IMPALA actor-critic, compares HL-Gauss with MSE only, and trains for 15
   billion frames. "Multi-game offline" trains one network on 40 games from fixed datasets (CQL-style, one seed per
   configuration) and compares HL-Gauss with C51 and MSE at several network sizes. Neither is online multi-game
   training from scratch at 400k frames per game, and only the offline one includes C51.
4. **Its explanation of the HL-Gauss gain** points at noisy targets: with sticky actions off, HL-Gauss and MSE "perform
   comparably under deterministic dynamics while outperforming distributional C51." The benefit is "partly attributed to
   less overfitting to noisy targets". At 400k frames our agents are far from overfitting a stable target; their main
   difficulty is learning fast from little data, where a richer target can help.
5. **Representations.** It finds cross-entropy losses give better features under linear probing, best for HL-Gauss. We
   measure a different property (effective rank and dormant units, §12.4) and find the C51 torso more compressed than
   HL-Gauss's, with the better score. The two findings are not in conflict, because they measure different things.

So the two results do not contradict each other: they come from regimes that differ in data (500×), task count (1 vs
26), network, n-step, target update and reward handling. Our evidence holds for online multi-game training at the
Atari-100k budget.

## 1. Question

In one multi-task agent trained on 26 Atari games, how do a classification critic (HL-Gauss), distributional critics
(C51, QR, preconditioned C51) and pseudo-distributional critics (PDC) compare, each with its own tuned settings?

With it:
- **Horizon check:** PDC levels are trained only on 1-step backups. Does level 3 still learn the distribution of the
  3-step target?
- **Mechanism logs:** per-task loss and gradient spread, per-head gradient norms, per-task value bias, task-embedding
  clusters.
- **Diagnostic:** on trained networks (H1: the 6 grid networks of seed 0 at the selected learning rates), state by state, W1 and W2 between each head's predicted return distribution
  and a rollout ground truth (the professor's suggestion: "W1 and W2, state-conditioned, between GT and rollouts").

## 2. Verified context

| fact | source |
|---|---|
| First study (4 games, single-game DQN, 5M frames, 3 seeds): HL-Gauss beat MSE in 12/12 game–seed pairs at its own learning rate but in 5/12 at MSE's — the loss comparison depends on the learning rate | `../2026-11-17-pdc-atari/addendum-2026-11-18.md`; `research-artifacts/HANDOVER.md` there |
| First study: on an MSE base, C51 levels lowered the score in 24/24 pairs and inflated value on every game; QR levels raised it in 21/24; on an HL-Gauss base, C51 levels beat QR levels in 21/24; on Breakout, stopping the level gradients at the trunk removed the C51 harm | same |
| HL-Gauss, as the paper writes it, is biased inward near the support edge (mean 9.73 at y = 10 on ±10); hence returns are normalised to ±8 inside ±10 | first study `research-artifacts/STATE.md`; Atari sketch §3 item 1 |
| Unscaled, the preconditioner CᵀC amplifies a mean shift about 390× at 101 atoms; hence a fixed per-atom-count scale | Atari sketch §2 |
| The first study's audit found a wrong Asterix human reference score (7,127.7 instead of 8,503.3) | first study `report.md` |
| envpool resets with one no-op frame (`noop_max = 1`, its minimum); otherwise frames matched Dopamine preprocessing exactly or on ≥ 99.6 % of steps | first study `deviations.md` D3 |
| Tabular literature (each method against TD): QR beats TD whenever targets are noisy; C51 and preconditioned C51 help under reward noise and are about equal under random transitions; all lose when nothing is noisy. Atari with sticky actions sits mostly in the "random transitions" row, with mild reward-noise effects | `../2026-11-17-pdc-atari/distributional_td_regimes.md` |
| Phase 1 results that bear on this phase: at K = 100 rollouts the estimation error alone is W1 0.024–0.50 on the 1-D chain, as large as or larger than the learned heads' errors, so the diagnostic can only detect large shape errors; quantile Huber κ = 1 (the QR setting here) leaves QR heads far from the true law; learned levels show spread where the exact law has none | `00 — 1d-understanding.md` §6.2, §6.6, §7.1 (provisional) |

Verified since the handoff: the BRC protocol details against the paper (audit 3, 82 rows; the reference scores
52/52 against DQN Zoo); envpool and `ale-py` on all 26 games; W&B logging; throughput and memory (§6). Not
verified: BRC's exact Atari code (not public), so our agent is a rebuild from the paper.

## 3. Design (full specification: project.md §6)

### 3.1 Setting (fixed for every anchor)

- **Games:** the 26 Atari-100k games (Alien, Amidar, Assault, Asterix, BankHeist, BattleZone, Boxing, Breakout,
  ChopperCommand, CrazyClimber, DemonAttack, Freeway, Frostbite, Gopher, Hero, Jamesbond, Kangaroo, Krull,
  KungFuMaster, MsPacman, Pong, PrivateEye, Qbert, RoadRunner, Seaquest, UpNDown); to be checked against BRC.
- **Agent:** DrQ-ε + BRC, rebuilt from the BRC paper. Impala encoder (128, 256, 256) → 32-d L2-normalised task
  embedding → LayerNorm → dense 512 with LayerNorm → dueling output; shared by all games.
- **Training:** AdamW (weight decay 1e-4); 3-step returns (PDC levels 1-step); γ = 0.99 (default, implied by the
  sketch); ε 1.0 → 0.01 over 5,000 steps; random-shift augmentation; 18 actions; replay 100k per game; Polyak
  τ = 5e-3; batch 256; 2 updates per joint step of all 26 games; double Q-learning; BRC return normalisation (±8
  inside ±10); sticky actions 0.25.

### 3.2 Anchors

| # | anchor | acting head |
|---|---|---|
| 1 | HL-Gauss | the only head |
| 2 | C51 | the only head |
| 3 | QR | the only head |
| 4 | C51 + preconditioner (Kastner et al. 2025), scaled to C51's gradient size | the only head |
| 5 | PDC: HL-Gauss base (3-step) + L C51 levels (1-step) | base; final evaluation also acts with every head |
| 6 | PDC: MSE base (3-step) + L QR levels (1-step) | base; final evaluation also acts with every head |

Owner decisions: no MSE-alone anchor; every head has loss weight 1 and sends gradients to the shared encoder; the
gradient norm of each head is logged.

### 3.3 Stages

| stage | content | runs |
|---|---|---|
| build | storage step 0; code from scratch with slow reference tests; written spec `research-artifacts/mta-spec.md` | — |
| canary | one 1-hour run per anchor; throughput, memory, packing, checkpoint size | 6 |
| audits | code vs spec; tests; protocol vs BRC and Atari-100k; end to end vs BRC's C51 curve | 4 audit files |
| grid (H1 C5) | 100k steps, seed 0, learning rate 3e-5 / 1e-4 / 3e-4 per anchor; centre values 101 atoms, 200 quantiles, 8 levels, σ/bin 0.75. Upside: the 10 other settings of the sketch | 18 (+ edge runs; up to 28) |
| final (H1 C1, C8) | 100k steps, 6 anchors × 3 fresh seeds, each anchor released when its lr is selected, per-head PDC evaluation. Upside: seeds 4–5, a 200k target | 18 (up to 30) |
| diagnostic (H1 C3) | the 6 grid networks of seed 0 at the selected lr; 100 states per game, 100 rollouts each; W1/W2 per state for every head. Upside: final networks, 200 states | 6 networks × 26 games |

**Selection:** IQM of human-normalised score over 26 games, from the training return of the last 10 %. Tie rule:
keep the centre value unless another beats it by more than a margin fixed before the grid.
**Reporting:** IQM on the final seeds (3 under H1) with a stratified-bootstrap 95 % interval; per-game win counts; each
anchor's result at the shared lr 1e-4 from the grid.

## 4. Hypotheses and expectations

The owner decided not to single out any comparison in advance: every anchor and every pairwise comparison is
reported together. The sketch frames the following as questions with reading rules, not as directional predictions.
The analysis answers each one.

| id | question or rule (sketch wording) | source | status |
|---|---|---|---|
| Q-E1 | How distributional is each PDC level? Its W1 to the full-return GT is "expected to fall as k grows". | sketch §7 item 6 | answered (§9): not supported; W1 to the full GT changes little with k (pdc-hl-c51 0.84 → 0.81, −3 %; pdc-mse-qr 1.27 → 1.32, +4 %); caveat: the base head's mean shift (≥ 91 % of W1) dominates this W1 and could hide a fall with k |
| Q-E2 | Does level k learn the k-step target law although it is trained only on 1-step backups? Reading rules: PIT values near uniform (horizon check); "Read level 3 well if its W1 to its own GT is close to level 1's W1 to its own GT". | sketch §3 item 6, §7 item 6 | answered (§8.4, §9): partly; C51 levels closer to calibrated (KS 1.2–1.9× noise) than QR levels (3.2–5.8×), neither within noise; for both the error grows with k |
| Q-E3 | Value bias: does any anchor's bias grow, does it differ between games, and do the games with upward bias match the games with low scores? Rule: uneven or growing bias is the condition for adding pessimism later, not before. | sketch §3 item 4 | answered (§8.3): bias positive in 24–26 of 26 games per run (24.7–26 as seed means), not growing, uneven between games (no threshold fixed in advance), no evidence of a link to score (Spearman ρ −0.07 to +0.31) |

An identity used as a check, not a hypothesis: for a point prediction (anchor 6's base), W1 to the GT equals the mean
absolute deviation of the returns around the predicted value.

The agent may register further predictions in `state/DECISIONS.md` (mirrored to `research-artifacts/DECISIONS.md` at
each review) before the first grid result. They do not change what is reported.

Carried-over observations from the first study (context, not predictions). That setting differs: single-game DQN on
4 games, 1-step targets, 4-level PDCs on both MSE and HL-Gauss bases, no task embedding. There, the HL-Gauss advantage
depended on the learning rate; C51 levels harmed an MSE base through the trunk; QR levels helped an MSE base; on an
HL-Gauss base, C51 levels beat QR levels.

## 5. Plan and status

**Commit IDs.** On 2026-11-20 at 13:25 EST the git history was rewritten to remove a username from three files; every
commit from 2026-11-18 07:28 on has a new ID. IDs in this report from before the rewrite are the old ones; they stay
valid on Babel and in the job ledger. `research-artifacts/commit-id-map.tsv` maps each old ID to its new ID. For 99
of the 103 commits the file tree is byte-identical; the other 4 differ only in the three edited files.

| gate | condition | status |
|---|---|---|
| G1 | Phase 1 complete (`00 — 1d-understanding.md`); no longer gates this phase (H1) | passed 2026-11-20 09:10 (report 00 audited and certified) |
| G2.0 | storage step 0 done; `venv2` verified on a GPU job | passed 2026-11-19 23:40 |
| G2.1 | `mta-spec.md`; code and tests pass | passed by 2026-11-20 02:59 (audit 2 fixes; M1, due Fri 14:00) |
| G2.2 | six canaries read; throughput, memory, packing, checkpoint size recorded | passed 2026-11-20 02:25 |
| G2.3 | audits 1–3 written; findings fixed (the BRC check compares the C51 anchor's 100k score with BRC Table 5, so it runs after the grid) | audits 1–3 passed 02:59; BRC check done 2026-11-22 (§6) |
| G2.4 | tie-rule margin, storage threshold, W&B naming, selection script fixed; grid released | passed 2026-11-20 02:59 (M2, due Fri 20:00) |
| G2.5 | grid complete; selection recorded | passed 2026-11-21 05:59 (c51, the last anchor, selected after its edge run; §7) |
| G2.6 | final runs complete (18 under H1); per-head PDC evaluation | passed 2026-11-22 11:28 (18 of 18; per-head evaluation in all 6 PDC runs, §8.2); seeds 4–5 run as an extension |
| G2.7 | diagnostic complete or recorded as partial | passed 2026-11-22 05:20 (6 of 6 networks, §9); the diagnostic on the 18 final networks runs as an extension |
| G2.8 | report complete, audited, certified | passed 2026-11-23 10:51: audit 4 (74 rows) and audit 5 (§12, 37 rows) applied; certified (§11) |

**H1 due times:** G2.1 Fri 14:00 (M1); G2.2–G2.4 and grid release Fri 20:00 (M2); grid ends and selection
Sat 04:00–12:00 (M4); diagnostic Sun 24:00 (M6); finals Mon 06:00 (M7); report Mon 10:30 (M8); delivery Mon 11:00.

**Coverage (runs done / planned, H1 minimum):** canary 6 / 6; grid 18 / 18 complete + edge
runs 1 / 1 (c51 lr 1e-3, done Sat 05:56); selected 6 / 6 (c51: lr 3e-4; pdc-hl-c51, pdc-mse-qr, hl, qr, c51-precond:
lr 1e-4); final 18 / 18 (all six anchors, seeds 1–3; Sun 11:28); diagnostic 6 / 6 networks × 26 games (pdc-mse-qr done Sat 13:29, pdc-hl-c51 Sun 03:03, hl 03:11, qr 04:36, c51-precond 05:11, c51 05:20; 6 released).

**Forecast (measured, 2026-11-20 23:25).** A 100k-step run trains at 2.6–2.75 joint steps/s on L40S/6000Ada and
3.7–3.8 on A100 for anchors 1–4, and 2.0–2.09 for the PDC anchors; an evaluation takes 10–33 min (§6), 4 per run,
and the forecast counts 30 min each (an upper bound). Selection per anchor (no further preemption): pdc-hl-c51
done 18:26, pdc-mse-qr done 18:56, hl done 19:07, qr done 20:24, c51-precond done 22:35 (all Fri), and c51 done Sat 05:59 (after its edge run, which ended 05:56): c51's grid
put its best value at the edge (IQM HNS 0.540 at 3e-4 against 0.463 at 1e-4), so the §6.5 edge rule adds lr 1e-3
for c51, and that run takes the next `general` slot (DECISIONS 18:10). Any anchor whose best value is an edge adds
one such run. Six runs were preempted after
a checkpoint; each restarts from it (c51-precond-lr1e-4 at 15:24 and c51-lr3e-4 at 17:27, both on `general`); the
other four (hl-lr3e-5, qr-lr3e-4, qr-lr1e-4, c51-precond-lr3e-5) restarted on `general` at 17:38–18:10. Finals: the `preempt` partition gives this study no starts (640 jobs waiting at 16:27; Slurm
estimated Sun 19:35 or later for our waiting jobs), so the plan is the 8 `general` GPUs alone: about 255 GPU-h of
finals (a PDC final takes 16–19.5 h, because its last evaluation covers all 9 heads) plus the c51 edge run (≈ 12 h)
against about 470 GPU-h from Fri evening to Mon 06:00. The six PDC finals start first (all six run, started 18:47–21:55). Their first evaluation (step 25,000: the acting
head, value bias and the horizon check) took 8–33 min (all 6 runs; the evaluation row's `seconds_total`, 498–1,954 s;
checked 2026-11-21 01:27). *Corrected 2026-11-21 06:27: this sentence said "every head"; the code evaluates the level heads only
at the final point (`train.py` lines 737–743), so the last evaluation is 9 head evaluations.* Measured 06:27
(1.99–2.08 steps/s): the six reach step 100,000 at Sat ≈ 09:14–12:37 and end Sat ≈ 10:30–17:40 (9 head evaluations of
8–33 min each). hl seed 1 runs since 23:14. The last final
ends Sun ≈ 11:15–14:50 (slot order: seeds 1–2 of every anchor first; DECISIONS 2026-11-21 06:01). Diagnostic: on
`general` when the second wave frees slots (Sun ≈ 01:30–10:30; M6 is Sun 24:00).
No §0.1 fallback is triggered.

## 6. Results — build, canaries and audits (final)

**Build.** Code written from scratch with reference tests: `src/pdc_mta/` (anchors, heads, losses, network, replay,
environments, training loop, logging, checkpoints) and `src/pdc_mta/diag/` (the §9 diagnostic). Main commits: heads
47d3ae9, loop 9719612, diagnostic 83777c0 and 3fff4cf, audit fixes 91967f9 and 36ba683. The network has one
Dense-512 block after the embedding (audit 1). The analysis code for this report is `src/pdc_mta/report01.py`
(fbe7b88; 10 tests pass on Babel).

**Canaries** (6 runs, 6,000 steps, L40S; `slurm-agentic-engineering/results/pmt-canary-*`): anchors 1–4 train at
2.67–2.71 joint steps/s with 25.3 GB GPU peak; the PDC anchors at 2.0 joint steps/s with 31.6 GB. One run per GPU
(compute-bound; packing does not help). The diagnostic plays 7,403 agent steps/s with the real network.

**Audits 1–3** (`research-artifacts/audits/`): code against spec (80 rows), tests (66 rows), protocol against BRC
and Atari-100k (82 rows). No high-severity findings; every medium finding was fixed before the grid (91967f9,
36ba683).

**BRC check** (project.md R-P14; DECISIONS 2026-11-19 ≈23:33; called "audit 4" in earlier text, now named the BRC check
to keep it apart from audit 4 of this report). BRC publishes no C51 learning curve for Atari, so the comparison point
is BRC Table 5 (Atari-100k, mean HNS): "Ours (MT)" 0.849, DrQ 0.465. Our c51 finals (lr 3e-4, 100k steps) reach a mean
HNS of 0.749, 0.869 and 0.802 (seeds 1–3; mean 0.807; harvested `eval.jsonl`, recomputed by the audit and by us). This
is in BRC's range and well above DrQ. The match is approximate: sticky actions are on, and our C51 is not BRC's agent.

**Diagnostic canary** (pipeline check, not a result; `pmt-diag-canary`, job 11224087, commit 0a5d3cf). One game per
network at the full H1 size (100 states, 100 rollouts, horizon 500) on live grid checkpoints, L40S, 16 emulator
workers: PDC HL-Gauss + C51 (40k steps, Breakout) 9,074 agent steps/s; QR (30k steps, Seaquest) 9,385 agent
steps/s; 2–2.5 min per game. Rollouts end at the first life loss or game over, as the training targets do, so they
average 99 and 134 steps, not 500: about 1–4 h per network. Units check: the diagnostic's mean error for QR on
Seaquest (+4.41) matches the run's own evaluation value bias (+4.39) from a separate code path. The two use nearby but
different networks (the 30k checkpoint and the 25k evaluation), so this is a units check, not an identity.

**Analysis smoke** (`src/pdc_mta/report01.py` on the 18 live grid folders at 25k, read-only): it reads every run,
labels all 18 PARTIAL, and its recomputed HNS match the stored values within 4.4e-5. Three runs that restarted from
step 0 left no stale log rows (they were preempted before their first 10-minute flush); their `summary.json` shows
the aborted attempt until their next evaluation, which the selection ignores (it requires status done).

**Evaluation cost** (verification, not a result; cluster files of two running grid runs at 25k steps): one
evaluation takes 1,737–1,833 s. All 260 evaluation episodes run in lockstep until the longest ends, and in both runs
at least one episode reached the 27,000-step cap. Over all 18 grid runs (39 evaluations at 25k–75k, read
2026-11-20 12:25), the wall gap across an evaluation is 9.7–33.0 min: 24 take 26 min or more, 12 take under 20 min
(no episode reached the cap). The PDC horizon check adds 120 s. At 25k steps it has at least 20 kept windows in 21–26 of 26 games at every level (median
kept windows 2,000 at L1 to 36 at L8).

## 7. Results — grid and selection

**Selection complete (2026-11-21 06:01); not yet audited (audit 4 is due before certification).** 19 runs: the 18 grid runs
(seed 0, learning rates 3e-5 / 1e-4 / 3e-4) and the c51 edge run at 1e-3. All 19 end with status `done` at step
100,000. Metric: IQM of HNS over the 26 games of the training return in the last 10 % of training (project.md §6.4
item 4). A game with no episode ending in that window uses its last completed episode (`train_fallback`); 3 runs have
one such game (c51 1e-4, c51 1e-3, qr 3e-5). Selection: `scripts/study2/select_lr.py` (centre 1e-4, tie margin 0.0087
HNS, edge rule). The script recomputes each IQM from the per-game scores; all 19 agree with the run's stored value
within 5e-6 (the stored precision).

| anchor | 3e-5 | 1e-4 | 3e-4 | 1e-3 | selected | rule |
|---|---|---|---|---|---|---|
| hl | 0.3370 | 0.3337 | 0.3370 | — | 1e-4 | centre kept: best other value within the margin (+0.0032) |
| c51 | 0.3725 | 0.4628 | 0.5402 | 0.3181 | 3e-4 | beats the centre by 0.0774; the edge run at 1e-3 is lower |
| qr | 0.3698 | 0.3807 | 0.3241 | — | 1e-4 | centre best |
| c51-precond | 0.2898 | 0.3805 | 0.2834 | — | 1e-4 | centre best |
| pdc-hl-c51 | 0.3075 | 0.4221 | 0.3059 | — | 1e-4 | centre best |
| pdc-mse-qr | 0.2385 | 0.2622 | 0.1568 | — | 1e-4 | centre best |

What this shows, and what it does not:
1. Five anchors keep lr 1e-4. c51 takes 3e-4: its best grid value was at the edge (3e-4), so the §6.5 edge rule added
   one run at 1e-3 (DECISIONS 2026-11-20 18:10). That run scores 0.3181, lower than 3e-4, so the best c51 value lies
   inside the extended grid and no further run is needed (reading fixed before the run ended: log, review 30).
2. hl is flat over the grid (0.3337–0.3370, a spread of 0.0033, below the 0.0087 margin). One seed does not identify
   its learning rate; the tie rule keeps 1e-4.
3. Each value is one seed (seed 0) of the training return, used only for selection. It is not the reported
   comparison: §8 uses the final seeds 1–3, kept apart from the selection seed (project.md §6.6). Differences between
   anchors in this table are not evidence about the anchors.
4. Only the learning rate was varied (H1 C5). Atoms, quantiles, levels and σ stay at their centre values (§3). The
   selection assumes these settings interact weakly with the learning rate; this is not tested.
5. Result at the shared lr 1e-4 (project.md §6.5 asks for it): the 1e-4 column. c51 at 1e-4 scores 0.4628 against
   0.5402 at its selected 3e-4.

## 8. Results — final comparison (H1: 100k steps, 3 seeds; more under the upside rule)

**18 of 18 runs done (2026-11-22 11:28; M7 met). Comparison: §8.1.** An anchor enters the comparison only when its
seeds 1–3 are done (project.md §6.6).

Run status, from the harvested files (`slurm-agentic-engineering/results/pmt-final-<anchor>-s<seed>/`):

| run | job | ended | steps | evaluation HNS IQM at 100k | training return HNS IQM (last 10 %) |
|---|---|---|---|---|---|
| hl seed 1 | 11229008 | Sat 10:14, COMPLETED | 100,000 | 0.2625 | 0.2603 |
| hl seed 2 | 11229010 | Sat 17:26, COMPLETED | 100,000 | 0.3020 | 0.2935 |
| hl seed 3 | 11229012 | Sun 06:22, COMPLETED | 100,000 | 0.2903 | 0.2542 |
| qr seed 1 | 11229539 | Sat 21:54, COMPLETED | 100,000 | 0.2740 | 0.2661 |
| qr seed 2 | 11229540 | Sun 00:44, COMPLETED | 100,000 | 0.2794 | 0.3760 |
| qr seed 3 | 11229541 | Sun 05:13, COMPLETED | 100,000 | 0.2849 | 0.3573 |
| c51-precond seed 1 | 11230716 | Sun 00:59, COMPLETED | 100,000 | 0.3222 | 0.3544 |
| c51-precond seed 2 | 11230717 | Sun 01:05, COMPLETED | 100,000 | 0.3741 | 0.3512 |
| c51-precond seed 3 | 11230719 | Sun 09:15, COMPLETED | 100,000 | 0.3474 | 0.3366 |
| c51 seed 1 (lr 3e-4) | 11234009 | Sun 02:27, COMPLETED | 100,000 | 0.4520 | 0.4981 |
| c51 seed 2 (lr 3e-4) | 11234010 | Sun 03:41, COMPLETED | 100,000 | 0.5223 | 0.4928 |
| c51 seed 3 (lr 3e-4) | 11234014 | Sun 11:28, COMPLETED | 100,000 | 0.5242 | 0.4774 |
| pdc-hl-c51 seed 1 | 11228734 | Sat 12:49, COMPLETED | 100,000 | 0.3746 (base head) | 0.3345 |
| pdc-hl-c51 seed 2 | 11228735 | Sat 13:21, COMPLETED | 100,000 | 0.3439 (base head) | 0.3685 |
| pdc-hl-c51 seed 3 | 11228736 | Sat 13:11, COMPLETED | 100,000 | 0.4458 (base head) | 0.4174 |
| pdc-mse-qr seed 1 | 11228941 | Sat 14:54, COMPLETED | 100,000 | 0.2688 (base head) | 0.2534 |
| pdc-mse-qr seed 2 | 11228943 | Sat 16:27, COMPLETED | 100,000 | 0.2012 (base head) | 0.2469 |
| pdc-mse-qr seed 3 | 11228944 | Sat 17:11, COMPLETED | 100,000 | 0.2187 (base head) | 0.2756 |

**Extension: seeds 4–5 (upside item 3, DECISIONS 2026-11-22 03:27; partial, not in the 3-seed comparison of §8.1).**
Same recipes as seeds 1–3 except the seed. They enter the comparison only as a stated variant once all are done.

| run | job | ended | steps | evaluation HNS IQM at 100k | training return HNS IQM (last 10 %) |
|---|---|---|---|---|---|
| hl seed 4 | 11244344 | Sun 16:35, COMPLETED | 100,000 | 0.3194 | 0.3236 |
| c51-precond seed 4 | 11244349 | Sun 17:18, COMPLETED | 100,000 | 0.3059 | 0.3349 |
| qr seed 4 | 11244345 | Sun 17:26, COMPLETED | 100,000 | 0.3079 | 0.3102 |
| c51 seed 4 (lr 3e-4) | 11244351 | Sun 17:33, COMPLETED | 100,000 | 0.6172 | 0.5855 |
| hl seed 5 | 11245553 | Sun 19:44, COMPLETED (A100 80GB, 8.2 h) | 100,000 | 0.2749 | 0.2343 |
| pdc-hl-c51 seed 4 | 11244343 | Sun 23:20, COMPLETED (18.7 h, incl. 9-head final evaluation) | 100,000 | 0.3551 | 0.3437 |
| pdc-mse-qr seed 4; seed 5 of pdc-mse-qr, qr, c51-precond, c51 | 11244341, 11245243, 11246542, 11246543, 11247282 | CANCELLED Sun 20:03 (owner, H6: GPUs to the diagnostics) | — | — | — |

The extension ends here: 6 runs complete, 5 cancelled by the owner's H6 priority. It is not used in any comparison.

For reference only, the selection run of the same setting (hl, lr 1e-4, seed 0; §7) has 0.3819 and 0.3337. Seed 0 is
selection data and is not part of the comparison. The two configurations differ only in the seed and the commit; the
code changes between the two commits do not touch hl training (`git diff 36ba683 ad4d17f -- src/pdc_mta/train.py
src/pdc_mta/config.py`: restart log truncation and the PDC all-heads gate). Seed 1 is lower in 16 of 26 games (median
per-game difference −0.023 HNS); the largest drops are in 4 games (DemonAttack 0.77 → 0.13, Kangaroo 1.51 → 0.90,
Breakout 0.87 → 0.38, CrazyClimber 0.47 → 0.01; Boxing drops by a similar amount, −0.43). We read this as seed spread at 100k steps. Seeds 2–3 show its
size. For pdc-hl-c51 the selection run (seed 0) has 0.3930 and 0.4221; for pdc-mse-qr 0.3171 and 0.2623; for qr 0.2918 and 0.3807.

### 8.1 Scores (IQM with intervals; per-game wins; 100k readout)
**Result (2026-11-22, all 18 final runs: 6 anchors × seeds 1–3, 100k steps; none partial).** Main point: c51 at lr 3e-4
scores highest, with an interval clear of every other anchor; pdc-hl-c51 is second; pdc-mse-qr is lowest. c51 is the
only anchor selected at lr 3e-4, so part of its lead may come from the learning rate (item 2).

Source: `pdc_mta.report01` run on Babel over `results/pmt-final-*-s[123]` (analysis code unchanged since its acceptance,
c82e87a; bootstrap 5,000, seed 0). Tables and figures: `research-artifacts/results/report01-final/`. Check: the six
evaluation IQMs were recomputed on the laptop from the harvested `eval.jsonl` files (Python only, 25 % trimmed mean of the
78 game × seed scores); all six agree to 3 decimals.

| anchor | lr | IQM evaluation HNS [95 % CI] | IQM training-return HNS [95 % CI] | per-seed evaluation IQM (s1, s2, s3) |
|---|---|---|---|---|
| c51 | 3e-4 | **0.493** [0.439, 0.554] | 0.483 [0.448, 0.523] | 0.452, 0.522, 0.524 |
| pdc-hl-c51 (base head) | 1e-4 | 0.377 [0.337, 0.420] | 0.365 [0.326, 0.408] | 0.375, 0.344, 0.446 |
| c51-precond | 1e-4 | 0.334 [0.303, 0.370] | 0.336 [0.305, 0.366] | 0.322, 0.374, 0.347 |
| hl | 1e-4 | 0.276 [0.244, 0.306] | 0.259 [0.240, 0.283] | 0.263, 0.302, 0.290 |
| qr | 1e-4 | 0.270 [0.226, 0.323] | 0.326 [0.289, 0.366] | 0.274, 0.279, 0.285 |
| pdc-mse-qr (base head) | 1e-4 | 0.217 [0.174, 0.264] | 0.247 [0.210, 0.283] | 0.269, 0.201, 0.219 |

IQM over 26 games × 3 seeds; interval: stratified bootstrap, seeds resampled within each game. All 15 pairwise comparisons
(Δ IQM paired by game and seed, probability of improvement, per-game wins) are in the generated tables, §2. What they show
for the evaluation metric:
1. **c51 is above all five others.** Δ IQM +0.116 to +0.276, every interval above 0; it wins 17–21 of 26 games;
   P(c51 > other) 0.59–0.76.
2. **Learning-rate caveat.** At the shared lr 1e-4 (grid, seed 0, one run, no interval) c51 scores 0.458, still the
   highest, but c51-precond (0.408), pdc-hl-c51 (0.393) and hl (0.382) are close. The fixed-lr view has one seed, so it
   cannot say how much of c51's lead in the table is its learning rate.
3. **pdc-hl-c51 is above hl and qr:** Δ +0.101 [0.055, 0.150] (18 of 26 games) and +0.107 [0.049, 0.160] (16 of 26).
   Against c51-precond the interval includes 0 (+0.043 [−0.017, 0.100]).
4. **pdc-mse-qr is lowest.** It is below c51, pdc-hl-c51 and c51-precond (intervals exclude 0); against hl (−0.059
   [−0.119, 0.011]) and qr (−0.053 [−0.118, 0.005]) the intervals include 0. The study has no MSE-only anchor, so this
   table cannot say whether the QR levels help or hurt an MSE base.
5. **hl and qr are equal** (Δ +0.006 [−0.063, 0.063]; 13 / 13 games). c51-precond is above hl (+0.059 [0.008, 0.113]);
   against qr its interval includes 0.
6. **Training-return metric:** the same top (c51) and bottom (pdc-mse-qr, with hl); qr ranks higher on training return
   (0.326) than on evaluation (0.270).
7. **Selection effect, as expected.** The seed-0 grid run at each selected setting scores above the 3-seed IQM for all six
   anchors (evaluation: c51 0.595 vs 0.493; c51-precond 0.408 vs 0.334; hl 0.382 vs 0.276; pdc-mse-qr 0.317 vs 0.217;
   pdc-hl-c51 0.393 vs 0.377; qr 0.292 vs 0.270). Seed 0 chose the settings, so it is kept out of the comparison.

Limits: 3 seeds at 100k steps; the intervals reflect only seed and game resampling. 15 comparisons are reported without
a multiplicity correction, so read an interval that only just excludes 0 (hl vs c51-precond) as weak evidence. Seed 4 of
all six anchors (4 of 6 done, the two PDC runs end tonight) and seed 5 of five anchors (running, ends by Monday
morning) extend this as a stated variant (§8, extension table).

### 8.2 PDC per-head evaluation
**Complete: 6 of 6 PDC runs (seeds 1–3 of both PDC anchors; interval view at the end of this section).**
At step 100,000 each run acted once with the base head and once with each of the 8 C51 level heads (10 games per task,
ε = 0.001; `eval.jsonl` row 4, `heads`). In all three runs each level head scores below the base head:

| acting head | base | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 |
|---|---|---|---|---|---|---|---|---|---|
| seed 1, evaluation HNS IQM | 0.3746 | 0.1700 | 0.2228 | 0.1996 | 0.2025 | 0.2066 | 0.1705 | 0.2236 | 0.2120 |
| seed 2, evaluation HNS IQM | 0.3439 | 0.1970 | 0.2560 | 0.2758 | 0.3114 | 0.3185 | 0.3061 | 0.3080 | 0.3306 |
| seed 3, evaluation HNS IQM | 0.4458 | 0.2077 | 0.2903 | 0.2741 | 0.2887 | 0.2679 | 0.3215 | 0.3097 | 0.2830 |

The level heads lie in 0.170–0.224 (seed 1), 0.197–0.331 (seed 2) and 0.208–0.321 (seed 3); L1 is the lowest level head
in each seed; the order of the other levels differs between seeds. 24 of 24 level-head scores are below
the base head of the same run. The interval view is below.
The final evaluation took 12,870 s (seed 1; base head 699 s), 10,380 s (seed 2; 489 s) and 13,510 s (seed 3; 411 s),
so ≈ 20–27 min per level head.

**pdc-mse-qr (seeds 1–3, complete for this anchor; 2026-11-21 18:23).** Same procedure with the 8 QR level heads:

| acting head | base | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 |
|---|---|---|---|---|---|---|---|---|---|
| seed 1, evaluation HNS IQM | 0.2688 | 0.2504 | 0.2436 | 0.2349 | 0.2274 | 0.2408 | 0.2490 | 0.2621 | 0.2690 |
| seed 2, evaluation HNS IQM | 0.2012 | 0.1593 | 0.1446 | 0.1146 | 0.1255 | 0.1188 | 0.1462 | 0.1820 | 0.1814 |
| seed 3, evaluation HNS IQM | 0.2187 | 0.1704 | 0.1551 | 0.1561 | 0.1637 | 0.1777 | 0.1682 | 0.1652 | 0.1241 |

In seed 1 the level heads lie close to the base head (0.227–0.269): 7 are below it and L8 is above it by 0.0001
(stored values 0.26896 and 0.26882). In seeds 2 and 3 all 8 are below it (seed 2: 0.115–0.182; seed 3: 0.124–0.178). So 23
of 24 pdc-mse-qr level-head scores are below the base head of the same run; the one exception (seed 1, L8) is 0.0001
above it. With pdc-hl-c51 (24 of 24), 47 of 48 level-head scores of the PDC finals are below their base head. The final evaluation took 16,270 s, 17,690 s and 16,260 s (seeds 1–3).

**Interval view (2026-11-22, seeds 1–3; generated tables §4).** Pooled IQM over 26 games × 3 seeds, stratified bootstrap:

| acting head | pdc-hl-c51 (C51 levels) | pdc-mse-qr (QR levels) |
|---|---|---|
| base | **0.377** [0.337, 0.420] | **0.217** [0.175, 0.265] |
| best level | L7 0.272 [0.220, 0.324] | L7 0.193 [0.155, 0.242] |
| worst level | L1 0.185 [0.165, 0.207] | L3 0.162 [0.127, 0.209] |

For pdc-hl-c51 the base interval lies above every level's interval: acting with any C51 level head is worse than acting
with the HL-Gauss base. For pdc-mse-qr every level interval overlaps the base interval, but all 8 point values are lower.
The recomputed head IQMs match the stored ones (largest difference 4.9e-6).

### 8.3 Mechanism logs (value bias, gradient norms, task embeddings)
**Result (2026-11-22, seeds 1–3; generated tables §5, §7, §8).** Main point: every anchor over-estimates its value in
almost every game; the bias does not grow, it is uneven between games, and it is not linked to the game's score. In
pdc-mse-qr the QR levels supply almost all of the gradient that reaches the shared network.

**Value bias** (Q-E3). Bias = predicted Q − realised discounted return of the same policy in the evaluation games, in
normalised units (Ḡ differs per game, so compare games with care). Median over games, mean over seeds:

| anchor | 25k | 50k | 75k | 100k | games > 0 at 100k (mean over seeds) | sd over games at 100k | games where the bias rises over training |
|---|---|---|---|---|---|---|---|
| hl | 0.96 | 0.90 | 0.83 | 0.88 | 26.0 | 0.52 | 9 of 26 |
| c51 | 0.94 | 0.93 | 0.77 | 0.80 | 24.7 | 0.47 | 9 |
| qr | 2.18 | 1.81 | 1.54 | 1.32 | 26.0 | 0.66 | 4 |
| c51-precond | 3.38 | 2.61 | 2.13 | 1.86 | 25.7 | 0.57 | 0 |
| pdc-hl-c51 | 0.55 | 0.55 | 0.53 | 0.53 | 25.0 | 0.39 | 13 |
| pdc-mse-qr | 1.13 | 1.21 | 1.18 | 1.13 | 26.0 | 0.73 | 10 |

1. **Does any anchor's bias grow?** No. The median falls for the four single-head anchors (fastest for c51-precond and
   qr, whose bias starts highest) and stays flat for the two PDC anchors. In no anchor does the bias rise in more than
   half the games (least-squares slope per run and game, mean over seeds).
2. **Does it differ between games?** Yes. The sd over games (0.39–0.73) is 50–73 % of the median for five anchors and
   31 % for c51-precond.
3. **Do the over-estimated games match the low-scoring games?** No evidence. The Spearman correlation over games between
   final bias and final score (seed means) is −0.07 to +0.31, with p ≥ 0.128 for all six anchors.
4. **Reading rule.** The sketch makes "uneven or growing bias" the condition for adding pessimism later. The bias is
   uneven, not growing. Adding pessimism needs the owner's go-ahead (project.md §6.8); it is not proposed here.
5. **Same sign as the diagnostic.** §9 found over-estimation by a separate code path (rollouts from fixed states).

**Gradient norms** (per head, on the shared parameters; mean over the last 10 % of steps, mean over seeds, at 100k):

| anchor | base / main head | each level head | levels / base |
|---|---|---|---|
| pdc-hl-c51 | 1.13 | 1.83 (L1) falling to 0.34 (L8) | 1.6 (L1) to 0.3 (L8) |
| pdc-mse-qr | 0.38 | 12.8–15.2 (L1–L8) | 33–40 |

6. **In pdc-mse-qr the levels dominate the shared network.** Each QR level's gradient on the shared parameters is 33–40
   times the MSE base's. In pdc-hl-c51 the levels are of the same order as the base and shrink with k. This fits the
   low score of pdc-mse-qr (§8.1), but the study has no MSE-only anchor and no ablation, so it is an observation, not
   a tested cause. Gradient scale also depends on the loss (QR alone: 18.8 against hl 1.46 and c51 0.20).
7. **Per-task spread.** The acting-head loss differs between games by a factor of 1.6–2.5 (max/min) for hl, c51,
   c51-precond and pdc-hl-c51, by 191 for qr and by 5,837 for pdc-mse-qr. So the QR-based anchors weight the 26 games
   very unevenly in the shared update.
8. **Learning curves:** the training-return IQM still rises from 75 % to 100 % of the run in every anchor
   (`fig_train_return_iqm.png`), so 100k steps is not a plateau for any of them.

Not analysed: task-embedding clusters (logged; no analysis in the time box).

### 8.4 Horizon check
**Result (2026-11-22, seeds 1–3 at 100k; generated tables §6).** Main point (Q-E2): the C51 levels of pdc-hl-c51 are
closer to calibrated against their k-step targets than the QR levels of pdc-mse-qr, but not within sampling noise; the QR levels are clearly miscalibrated, and they over-estimate the
k-step target more as k grows.

Method (project.md §6.8): about 2,000 stored probe windows per game (the noise column assumes 2,000); a window is kept for level k when its stored actions
match the current greedy actions. For each kept window the level-k CDF is evaluated at the k-step target y_k (PIT
value). KS = distance of the PIT values from uniform (0 = calibrated). A (game, level) needs ≥ 20 kept windows. Median
over game × seed pairs at step 100,000:

| level | kept share | pdc-hl-c51: KS | mean(level − y_k) | pdc-mse-qr: KS | mean(level − y_k) | KS expected if calibrated (≈ 0.83 / √n) |
|---|---|---|---|---|---|---|
| L1 | 1.00 | 0.035 | +0.001 | 0.108 | −0.001 | 0.019 |
| L2 | 0.07–0.08 | 0.087 | +0.004 | 0.226 | +0.026 | 0.07 |
| L4 | 0.02–0.03 | 0.162 | +0.030 | 0.438 | +0.081 | 0.12 |
| L8 | 0.01 | 0.251 | +0.097 | 0.726 | +0.183 | 0.19 |

1. **The kept share falls fast with k** (1.0 at L1 to 0.01 at L8; median ≈ 20 windows at L8). At L5–L8, 12–37 of 78
   game × seed pairs have too few windows and are left out, so the high levels are read on fewer, likely easier games.
2. **pdc-hl-c51:** KS is 1.3–1.9 times the value expected from sampling noise alone at the same n at the four levels
   shown (1.2–1.9 over all 8 levels; last column; median of the KS statistic under uniform PIT values, approximate).
   At L1 (about 2,000 windows) 1.9× is a systematic departure, not noise. Its levels are closer to calibrated than the
   QR levels, with no threshold fixed in advance; the mean
   error grows from 0.00 (L1) to +0.10 (L8).
3. **pdc-mse-qr:** KS is 3.2–5.8 times the noise value at every level, and the level mean is above the target by up to
   +0.18 at L8. Its QR levels are miscalibrated and biased upward, more so as k grows.
4. **Agreement with §9.** The diagnostic also found the levels' error growing with k (W1 ratio to L1 up to 2.4–2.6), with
   seed-0 networks and a different method. The horizon check adds that the QR levels are the worse calibrated ones.

Limits: the targets y_k use the target network's base value, which is itself biased (§8.3), so "calibrated" means
calibrated against that target, not against the true k-step law. The noise column is an approximation for a
continuous PIT; categorical levels use a randomised PIT.

## 9. Results — diagnostic on trained networks (W1/W2 per state)

**Result (2026-11-22, all 6 networks; descriptive, one network per anchor).** Every network overestimates its value,
and for the acting heads the distance to the ground truth (GT) is almost all a mean shift. The PDC level heads track
their own level-k GT far better than the full return, but their error grows with k. For the C51 levels most of it is
excess spread; for the QR levels it is mostly a mean shift.

Setup: the selected grid network of seed 0 per anchor (100k steps), 100 states per game, K = 100 greedy rollouts per
state, horizon 500 (`exp/make_diag.sh`, §6 canary). Rollouts stop at the first life loss or game over, as the training
targets do (d = 1 at a life loss: `src/pdc_mta/envs.py`). Returns are in units of each run's per-game Ḡ, so raw values
compare only within one network; across networks the table uses ratios to the GT standard deviation (sd). Per game:
the mean over the 100 states; then the median and interquartile range (IQR) over the 26 games. Script:
`research-artifacts/scripts/diag_summary.py` (reads only the harvested `diag/table.csv`).

**Acting head against the full-return GT** (median [IQR] over 26 games):

| network | head (judged on) | W1 | mean error | GT sd | W1 / GT sd | games with mean error > 0 | sd error |
|---|---|---|---|---|---|---|---|
| pdc-hl-c51 | base, HL-Gauss (mean) | 0.823 [0.688, 1.146] | 0.550 [0.375, 0.792] | 0.295 | 2.65 [1.78, 7.15] | 25 / 26 | — |
| pdc-mse-qr | base, MSE (W1 = mean abs. deviation) | 1.282 [1.001, 1.610] | 1.182 [0.815, 1.361] | 0.552 | 2.64 [2.22, 11.71] | 26 / 26 | — |
| hl | HL-Gauss (mean) | 1.046 [0.831, 1.265] | 0.825 [0.670, 1.125] | 0.417 | 2.59 [1.69, 6.34] | 26 / 26 | −0.138 |
| qr | QR (law) | 1.692 [1.110, 2.193] | 1.540 [1.093, 2.099] | 0.403 | 4.08 [2.88, 13.32] | 26 / 26 | −0.062 |
| c51 | C51 (law) | 1.003 [0.830, 1.274] | 0.754 [0.546, 0.968] | 0.383 | 2.53 [1.91, 6.31] | 26 / 26 | +0.639 |
| c51-precond | C51 (law) | 1.884 [1.567, 2.125] | 1.846 [1.484, 2.078] | 0.535 | 3.78 [2.43, 11.23] | 26 / 26 | +0.736 |

Three network–game pairs have GT sd 0 (all 100 rollouts give the same return at every state: PrivateEye for
pdc-hl-c51 and c51-precond, Hero for pdc-mse-qr); they are left out of the ratio column only. What the table shows:
1. **Overestimation everywhere.** The mean error is positive in 25–26 of 26 games for every network. |mean error| is
   91–99 % of W1 (median over games of the per-game ratio), so the law's shape matters little next to the shift.
   The evaluation value bias of the seed-1 finals at 100k, from a separate code path, is also positive in 25–26 of
   26 games, with medians 0.55–1.99 (largest for c51-precond, 1.99); the canary matched the two paths on one game (§6).
2. **The shift is large against the GT spread:** 2.5–4.1 GT standard deviations (medians). The standard error of
   the GT mean at K = 100 (about GT sd / 10: 0.03–0.06) is far below these shifts, so the GT resolves the shift. It
   does not bound the W1 estimation error of the law's shape (Phase 1 rollout check: 0.024–0.50 at K = 100).
3. **Spread:** the two C51 networks predict too much spread (sd error +0.64, +0.74); HL-Gauss and QR slightly too little.
4. **Ordering, not a test.** By W1 / GT sd, c51, hl, pdc-mse-qr and pdc-hl-c51 sit near 2.5–2.7 and qr and c51-precond
   near 3.8–4.1, but the IQRs overlap widely and each anchor has one network. No comparison is claimed from this table.

**PDC level heads** (median [IQR] over 26 games; "own GT" = the k-step return plus γᵏ × the base head's value at the
state reached):

| level | pdc-hl-c51: W1 to own GT | W1 to full GT | W1(own) / W1(L1, own) | pdc-mse-qr: W1 to own GT | W1 to full GT | W1(own) / W1(L1, own) |
|---|---|---|---|---|---|---|
| L1 | 0.160 [0.123, 0.185] | 0.838 | 1.00 | 0.131 [0.078, 0.161] | 1.271 | 1.00 |
| L2 | 0.204 [0.164, 0.266] | 0.835 | 1.30 [1.23, 1.41] | 0.171 [0.100, 0.224] | 1.267 | 1.31 [1.23, 1.42] |
| L3 | 0.244 [0.191, 0.325] | 0.820 | 1.49 [1.45, 1.65] | 0.207 [0.122, 0.273] | 1.265 | 1.57 [1.47, 1.72] |
| L4 | 0.282 [0.211, 0.374] | 0.815 | 1.70 [1.65, 1.82] | 0.243 [0.144, 0.311] | 1.273 | 1.88 [1.63, 1.96] |
| L5 | 0.303 [0.242, 0.416] | 0.813 | 1.88 [1.81, 2.09] | 0.288 [0.170, 0.335] | 1.282 | 2.09 [1.85, 2.19] |
| L6 | 0.338 [0.264, 0.464] | 0.811 | 2.10 [1.97, 2.33] | 0.293 [0.186, 0.377] | 1.294 | 2.28 [1.93, 2.37] |
| L7 | 0.362 [0.285, 0.494] | 0.811 | 2.24 [2.08, 2.54] | 0.312 [0.207, 0.421] | 1.305 | 2.40 [2.12, 2.63] |
| L8 | 0.370 [0.295, 0.505] | 0.813 | 2.40 [2.20, 2.70] | 0.336 [0.215, 0.452] | 1.317 | 2.62 [2.28, 2.85] |

5. **Each level is 2.2–9.7 times closer to its own target than to the full return** (ratio of the medians), so the levels
   learn k-step targets, not the full return. Note that the own GT contains the base head's value, which is itself
   biased high (item 1); "close to its own GT" therefore does not mean "close to the true k-step law".
6. **The level-k target is learned less well as k grows.** The §6.7 criterion asks whether W1(Lk, own) is close to
   W1(L1, own). The ratio rises steadily from 1.3 at L2 to 2.4 (pdc-hl-c51) and 2.6 (pdc-mse-qr) at L8, and in every
   game it exceeds 1.2 from L4 on (except 1 game for pdc-mse-qr at L4–L6). "Close" has no threshold in the spec; 1.2 is
   our reading, stated here so the count can be checked.
7. **C51 levels: mostly excess spread; QR levels: mostly shift.** For pdc-hl-c51 (C51 levels) the median sd error is +0.17 (L1) to +0.40 (L8) and the mean
   shift is 49–63 % of W1; for pdc-mse-qr (QR levels) L1's error is mostly spread (+0.11; shift 70 % of W1) and L8's
   mostly shift (92 %); its sd error stays at +0.11 to +0.14. The own-GT sd is small (0.003–0.04), so a W1 of 0.13–0.37
   is 8–31 own-GT sds. The C51 pattern matches the Phase 1 finding that learned levels carry spread the exact law
   lacks (report 00, Part B).

**W2 and the spread over states** (project.md §6.7; same files; median [IQR] over 26 games; computed 2026-11-22 for
audit 4, finding A58). For the acting heads, W2 to the full GT is 0.89–2.01 and W2 / W1 is 1.03–1.20 (c51 highest,
1.20 [1.15, 1.27]): the error is close to a uniform shift, as W1 already showed. Over the 100 states of a game, W1 varies
with a coefficient of variation of 0.42–0.68 (median over games), and the 90th percentile state is 3.1–6.1 times the
10th: the per-game means hide a wide spread between states. For the levels, W2 / W1 to the own GT is 1.27–1.28 at L1
and 1.11–1.32 at L8.

Limits: one network per anchor (seed 0, the selection seed), 100k steps; the state sample is the greedy policy's,
not the training distribution; the GT of a level depends on the biased base head. Upside item 4 (final networks,
seeds 1–3) would test whether these patterns hold across seeds.

**Coverage (2026-11-22 05:22): 6 of 6 networks done; analysed above.** pmt-diag-pdc-mse-qr (job 11228945, `preempt`,
11:34–13:29, COMPLETED) wrote `diag/table.csv`: 442 rows = 26 games × (base head + 8 QR level heads × 2 references),
100 states per row, no NaN or infinite value, no negative W1 (checked with numpy on the harvested file). The
pmt-diag-pdc-hl-c51 (job 11228737, `general`, Sun 01:02–03:03, exit 0; Slurm recorded
PREEMPTED at completion, the requeued copy was cancelled) wrote the same 442-row table with the same columns: 100
states per row, no NaN or infinite value, no negative W1 (checked with Python csv on the harvested file). pmt-diag-hl (job 11229013, `general`, Sun
01:10–03:11, COMPLETED) has one head, so its table has 26 rows (one per game, reference full, 100 states), same columns,
0 non-finite, 0 negative W1. pmt-diag-qr (job 11229542, `general`, Sun 02:29–04:36, COMPLETED): the same 26-row form (one
quantile head), same columns, 0 non-finite, 0 negative W1. pmt-diag-c51-precond (job 11230722, `general`, Sun 03:04–05:11,
COMPLETED): the same 26-row form (one categorical head), same columns, 0 non-finite, 0 negative W1. pmt-diag-c51 (job 11234015, `general`, Sun 03:12–05:20, COMPLETED): the same
26-row form (one categorical head), same columns, 0 non-finite, 0 negative W1.

## 10. Interpretation, limitations and decisions

### 10.1 Interpretation
**Partial (2026-11-22): based on the 18 final runs (seeds 1–3, 100k steps) and the 6 diagnostics of seed 0.** Seeds 4–5
and the diagnostic on the final networks (upside items 3–4) are still running; they can change the intervals and §9's
one-network readings, not the evidence below. Each point names the section that holds its evidence.

1. **Scores: the tuned C51 critic scores highest; QR and HL-Gauss are equal and lower.** c51 is above every other
   anchor (§8.1 item 1), and c51-precond is above hl (item 5). Part of c51's lead may be its learning rate: it is the
   only anchor at 3e-4, and at the shared 1e-4 (one seed) three anchors lie within 0.08 of it (item 2). So the study
   shows that the tuned C51 critic scores highest. It does not show that the C51 loss alone causes the lead.
   **Resolved by H6 (§12.3, 2026-11-23):** c51 rerun at the shared lr 1e-4 (3 seeds, 100k) still leads hl by 0.166
   [+0.113, +0.216]; the higher lr adds 0.052 [−0.018, +0.125]. A two-hot control (C51 atoms and loss, scalar target)
   equals hl, so the lead comes from the distributional backup.
2. **C51 level heads help an HL-Gauss base.** hl and pdc-hl-c51 share the setting, the base loss and the learning rate.
   They differ only in the 8 C51 level heads, which send gradients to the shared encoder. The base of pdc-hl-c51 scores
   +0.101 [0.055, 0.150] above hl (18 of 26 games; §8.1 item 3). This is the design's only like-for-like PDC pair. The
   mechanism is not tested: the levels could act as an auxiliary task, or their gradients could change the encoder's
   effective step size (§8.3: the level gradients are 0.3–1.6× the base's). The evidence is 3 seeds; on the selection
   seed (seed 0, same lr) the two score about the same (hl 0.382, pdc-hl-c51 0.393; §8.1 item 7).
3. **pdc-mse-qr is the lowest anchor, and its QR levels dominate the shared gradient.** Its QR levels send 33–40× the
   base's gradient to the encoder. Its per-task loss is very uneven between games: max/min 5,837 for the MSE base head
   (§8.3 item 7) and 296–1,740 for the QR levels (audit 4, finding A30). This is
   a plausible cause of the low score, not a tested one. Without an MSE-alone anchor (owner decision), the study cannot
   say whether QR levels help or hurt an MSE base. The first study found that they helped; this study neither confirms
   nor refutes that.
4. **Level heads are worse policies than the base head.** 47 of 48 level-head scores are below their base head
   (§8.2); for pdc-hl-c51 the base interval lies above every level's interval. So PDC levels are useful, if at all,
   through training (point 2), not as alternative actors. Why the levels act worse is not tested.
5. **PDC levels learn their k-step targets, less well as k grows (Q-E1, Q-E2).** Each level is 2.2–9.7× closer to
   its own k-step target than to the full return (§9 items 5–6). W1 to the full return does not fall with k; but the
   base head's mean shift (≥ 91 % of W1) dominates that W1 and could hide a fall caused by shape. C51 levels are
   closer to calibrated in the horizon check (KS 1.2–1.9× noise) than QR levels (3.2–5.8×; §8.4). The error grows
   with k for both; for the C51 levels it is mostly too much spread, for the QR levels mostly a mean shift (§9 item 7).
   The C51 pattern matches Phase 1's excess spread in the 1-D setting (report 00, Part B).
6. **Every critic overestimates, and the diagnostic mostly measures that shift (Q-E3).** The value bias is positive in
   24–26 of 26 games in every run, does not grow, varies between games and shows no link to the score (§8.3). In
   the diagnostic, the mean shift is 91–99 % of W1 and 2.5–4.1 GT standard deviations (§9 items 1–2). At 100k steps, a
   state-wise W1 therefore ranks critics by bias more than by the shape of the return law.
7. **The sketch's condition for pessimism is met; the decision is the owner's.** The reading rule says that uneven or
   growing bias is the condition for adding pessimism later. The bias is uneven (sd 50–73 % of the median for five
   anchors) but not growing. "Uneven" has no threshold fixed in advance, and the bias is in per-game normalised units
   that compare between games only approximately (§8.3). Adding pessimism is new work and needs the owner's go-ahead
   (project.md §6.8).
8. **Against Stop Regressing (Farebrother et al. 2024): opposite direction, settings too different to call it a
   contradiction.** That paper ranks HL-Gauss above C51: online DQN, 60 games, 200M frames, sticky actions, 5 seeds
   (IQM 1.55 [1.50, 1.60] against 1.39 [1.37, 1.42]); and offline multi-game Atari, 40 games, 1 seed, at 79M parameters
   (≈ 1.35 against ≈ 1.14; at 31M HL-Gauss is the lowest of four arms). Here C51 is above HL-Gauss: 0.493 against 0.276
   on seeds 1–3 (lr not matched, point 1), and 0.458 against 0.382 at the shared lr 1e-4 (seed 0 only). The settings
   differ in training length (100k agent steps ≈ 400k frames, 500× fewer), agent (DrQ-ε + BRC, one network for 26
   games, trained online), and lr tuning (per anchor here). The paper has no online multi-task comparison with C51,
   the setting closest to this one. Shared: sticky actions 0.25 and σ/bin 0.75. Consistent with the paper: HL-Gauss is
   insensitive to the lr (hl spans 0.334–0.337 over the grid, §7; c51 spans 0.318–0.540). Figures from the paper are
   read from its plots (±0.01).

Questions this study leaves open for the owner: whether c51's lead survives a learning-rate-matched comparison (running
under owner amendment H5: c51 at lr 1e-4, seeds 1–3, ends after the deadline; reported as an addendum); an
MSE-alone anchor to isolate the effect of QR levels; pessimism (point 7); training beyond 100k steps (the curves still
rise at 100k, §8.3).

### 10.2 Limitations (known before any run; items found during the runs follow the list)

- Under H1 the final comparison is at 100k steps with 3 seeds (the sketch: 500k, 5 seeds), unless the upside rule
  restores seeds or steps. Intervals are wider, and nothing is learned about longer training.
- Under H1 only the learning rate is tuned (unless the upside rule adds the other settings); atoms, quantiles, levels
  and σ keep their centre values.
- Under H1 the diagnostic uses one network per anchor (the grid's seed 0 at the selected lr), not the final seeds.
- The grid uses 1 seed per point and changes one setting at a time; it assumes weak interactions between settings.
- The tie-rule margin comes from the first study's seed spread, a different setting.
- The BRC agent is rebuilt from the paper without its Atari code. Sticky actions (owner decision) may differ from
  BRC's protocol; comparisons with BRC's published scores are then approximate.
- There is no MSE-alone anchor (owner decision), so the effect of QR levels on an MSE base is not isolated.
- The diagnostic's GT comes from 100 rollouts per state (error about 1/√K), truncated at 500 steps (γ⁵⁰⁰ ≈ 0.007),
  under the network's own greedy policy. HL-Gauss is judged on its mean only.
- hl-lr1e-4 completed at 2026-11-20 17:24 (step 100,000, final evaluation, DONE), but Slurm recorded the attempt as
  PREEMPTED and requeued the job on `general` (cause unknown). The requeued job was cancelled before it restarted, so
  its ledger state is CANCELLED; its results are complete (IMPLEMENTATION-LOG 17:29). The same happened to hl-lr3e-5
  (19:04), qr-lr1e-4 (19:18), qr-lr3e-4 (20:23), c51-precond-lr3e-5 (21:52) and c51-precond-lr1e-4 (22:33): six of the
  seven grid runs that moved from `preempt` and finished on `general` (IMPLEMENTATION-LOG 19:08, 19:21, 21:55, 22:36).
- Checkpoints are deleted during the study; the permanent record is W&B plus the harvested distillates.
- Two grid runs on `preempt` were interrupted before their first checkpoint and restarted from step 0; the grid
  runs' log readers drop the rows of an aborted attempt (code before b362505 appended them).
- Six grid runs were preempted after they wrote a checkpoint (replay included) in the grace window:
  c51-precond-lr1e-4 at step 42,996 (2026-11-20 10:15), qr-lr3e-4 at step 83,227 (12:09), c51-precond-lr3e-5 at step
  74,786 (14:29), hl-lr3e-5 at step 91,037 (14:39), c51-lr3e-4 at step 95,444 (16:26) and qr-lr1e-4 at step 93,779
  (16:29). Each restarts from its checkpoint (c51-precond-lr1e-4 resumed on `general` at 15:24 at step 42,996 with its replay buffer). qr-lr3e-4 may finish on an L40 or A6000 GPU (DECISIONS 12:28); the
  GPU type is in its log: it resumed on an L40S (`general`, 2026-11-20 18:08); its first attempt ran on an A100 80GB.

Found during the runs:
- c51 is the only anchor selected at lr 3e-4; the comparison of the tuned anchors mixes the loss with the learning
  rate (§8.1 item 2). Addressed by the H6 control at lr 1e-4 (§12.3).
- 15 pairwise comparisons are reported without a multiplicity correction (§8.1, limits).
- Seed 0 selected the settings and scores above the 3-seed IQM for all six anchors (§8.1 item 7); it is kept out of the
  comparison.
- The learning curves still rise at 100k (§8.3); the ranking at 100k may not hold for longer training.
- The horizon check's noise band assumes about 2,000 windows per level; at L5–L8, 12–37 of 78 game × seed pairs have
  fewer than 20 kept windows and are left out (§8.4).
- The level heads' GT contains the base head's value, which is biased high (§9 item 5).
- Task-embedding clusters were logged but not analysed (§8.3).

### 10.3 Decisions and changes

| date (EST) | decision or change | reason |
|---|---|---|
| 2026-11-19 22:58 | Report initialised at the handoff; defaults R-P1–R-P16 of project.md §11 apply until changed here | owner instruction H0 |
| 2026-11-19 23:14 | Amendment H1: deadline Monday 11:00; build in parallel with Phase 1; learning-rate grid (18), finals at 100k × 3 seeds, diagnostic on the 6 grid networks; `preempt` GPUs and spare speed go to the upside list | owner instruction H1 (project.md §0.1) |
| 2026-11-20 00:34 | Measured update cost (L40S, shared GPU, upper bounds): 178–192 ms for anchors 1–4, 333 ms for anchor 5, 510 ms for anchor 6, i.e. ≈ 10 / 18.5 / 28 h per 100k-step run; the network is compute-bound, so packing runs on one GPU will not help. H1 fallback applied provisionally: grid at 50k steps, finals at 100k (the canary confirms). TF32 kept; bf16 not adopted | DECISIONS 00:34 |
| 2026-11-19 23:42 | Tie-rule margin 0.0087 HNS (first-study Step 2 seed spread); storage threshold 400 GB | DECISIONS 23:42 |
| 2026-11-20 02:25 | Grid released at 100k steps, not 50k (the provisional fallback of 00:34): the canaries measured 10–15 h per 100k run, and the grid was released before Fri 12:00; the 50k selection stays computable from the same runs | DECISIONS 02:25 |
| 2026-11-20 03:01 | Grid and finals may run on L40S, RTX 6000 Ada or A100 80 GB (not L40 or A6000: about half the TF32 rate) | DECISIONS 03:01 |
| 2026-11-20 03:10 | PDC finals evaluate every level head at the final evaluation point only (project.md §6.6: "the final networks") | an evaluation at every point would add hours per run |
| 2026-11-20 05:14 | A fresh restart truncates the run's log files (b362505); the finals use it, the grid runs keep their commits; training is unchanged | DECISIONS 05:14 |
| 2026-11-20 06:11 | PDC finals' wall time 22 h → 30 h | 12 evaluations × ≈ 30 min plus 13.5–15 h of training left too little margin |
| 2026-11-20 08:38 | Diagnostic plan: one `preempt` job per anchor on the selected seed-0 grid network, released when that anchor is selected (`exp/make_diag.sh`) | H1 scope; the canary (08:28) checked the code on live checkpoints |
| 2026-11-20 18:10 | c51's best grid lr (3e-4) lay at the grid's edge, so one edge run at lr 1e-3 was added before selecting c51 | a best value at the edge does not show a peak |
| 2026-11-20 18:28 – 2026-11-21 05:59 | Selected: pdc-hl-c51, pdc-mse-qr, hl (tie rule), qr, c51-precond at lr 1e-4; c51 at 3e-4 (after the edge run). Each anchor's finals and diagnostic were released at its selection | select_lr.py, §7; DECISIONS 18:28, 18:57, 19:08, 20:26, 22:35, 05:59 |
| 2026-11-21 06:01 | Finals slot order: seeds 1–2 of every anchor first, then seed 3 | the §0.1 fallback reports only completed seeds, so a slip should cost only third seeds (DECISIONS 06:01) |
| 2026-11-22 03:27 | Upside item 3: seed 4 for all six anchors; seed 5 slot by slot, only where it ends before Mon 06:00 (pdc-mse-qr, hl, qr, c51-precond, c51; not pdc-hl-c51) | spare `general` GPUs; the 3-seed comparison stays the main readout, seeds 4–5 an extension (DECISIONS 03:27–12:26) |
| 2026-11-22 12:27 | Upside item 4: the diagnostic on the 18 final networks (seeds 1–3), one canary first | tests whether §9's one-network readings hold across seeds (DECISIONS 12:27) |

## 11. Audit and certification

**Audit 4 (2026-11-22; `research-artifacts/audits/2026-11-22-audit-4-report01.md`; brief `research-artifacts/briefs/pmt-audit-4.md`).**
An independent sub-agent that did not write the analysis audited this report at commit 3df8381. It recomputed more
than 300 numbers with its own code (no project analysis code): every IQM point estimate matches, and every bootstrap
bound agrees within 0.003; every job ID, end time and state matches the ledger and Slurm. 74 rows: 67 verified,
2 claimed, 3 claimed (cluster-only), 2 unknown; 3 high, 9 medium, 19 low, 43 without a finding.

| finding | severity | fix |
|---|---|---|
| A30: §10.1 gave the base head's loss spread (5,837) to the QR levels | high | point 3 now gives both (base 5,837; levels 296–1,740) |
| A44: "mostly excess spread" stated for both PDC anchors; true for C51 levels only | high | §9 lead, item 7 and §10.1 point 5 corrected (QR levels: mostly shift) |
| A50: gate statuses G2.5–G2.8 stale | high | §5 gate table updated |
| A27: "25–26 of 26 games" holds for seed means only | medium | 24–26 per run (24.7–26 as seed means) in §4 and §10.1 |
| A34: "near calibrated" had no threshold | medium | "closer to calibrated than the QR levels, not within noise" (§4, §8.4, §10.1) |
| A45: competing explanation for Q-E1 not stated | medium | the base's mean shift could hide a fall with k (§4, §10.1) |
| A63: "uneven" has no threshold; wrong section cited | medium | stated in §10.1 point 7; cites project.md §6.8 |
| A57: BRC check (R-P14) absent | medium | done in §6: c51 mean HNS 0.807 against BRC 0.849 (MT), DrQ 0.465 |
| A58: W2 and the spread over states not reported | medium | §9 paragraph added |
| A19, A35, A53 | medium | §8.1 limits, §10.2 horizon item, "six" grid runs corrected |

Low findings fixed: A09, A26, A33, A39, A40, A49, A56, A59, A60, A61, A65. Low findings left as they are (wording or
history, no number affected): A29, A41, A48, A51, A54, A64 (applied in §4 only), A66, A71.

**Certification (partial, 2026-11-22).** Audit 4 checked the report's numbers, statuses, IDs and interpretation
against the harvested files, Slurm and git, as listed above. It did not check cluster-only files (checkpoints, raw
diagnostic arrays, full logs), the canary throughput, the tie margin, or the Phase 1 context in §2. The orchestrator
fixed every high and medium finding and re-checked each fix against the source. Open items: the extension (seeds 4–5,
the diagnostic on the final networks) is still running and is not covered by this audit; it will be checked before
the report is called complete. The audit does not guarantee the absence of all errors.

**Certification (final, 2026-11-23 10:51 EST).** Audit 5 (`research-artifacts/audits/2026-11-23-audit-5-report01-s12.md`)
recomputed every number in §12 from the harvested files with independent code; its one method defect (bootstrap
independence in `h6_scores.py`) and its text findings were fixed, and the numbers added after it (two-hot seed 3, the
two-hot and c51 lr 1e-4 torso checks, the pdc-mse-qr diagnostics) were re-checked against their files. The extension is
closed (§8). No study job runs (Slurm, 10:51). Not covered: cluster-only raw arrays and checkpoints. The audits do not
guarantee the absence of all errors.

## 12. Why each recipe wins or loses (owner amendment H6, 2026-11-22 20:00)
**Status: final for its scope (Q1 and Q2 answered with 3 seeds each; audit 5 applied).** 
Sources: FINDINGS 2026-11-22 21:42 to 2026-11-23 09:16; DECISIONS 2026-11-22 20:07, 22:30, 22:46 and 2026-11-23 00:09,
03:13 (readings fixed before each result). Code: `pdc_mta.diag.run_qa`, `qa_noise`, `run_follow` (commits 9967524,
d91798e, 1194057, 2e0c869); analysis `scripts/h6_scores.py`, `scripts/h6_qa.py`. Audit: `research-artifacts/audits/
2026-11-23-audit-5-report01-s12.md` (37 rows; fixes applied).

### 12.1 Main points
1. **Level heads of pdc-hl-c51 do not choose worse single actions than the base. They fail over sequences of steps.**
   At states the base visits, a level's one-step choice is as good as the base's (3 seeds). When a level controls
   the whole rollout from the same states, it loses return and loses lives sooner; L1 loses most (3 seeds). This
   500-step check reproduces the order of the full evaluation (Spearman 0.76 over the 24 level heads).
2. **No network ranks the 18 actions of a single state well**, the best one (c51) included. Single-step ranking
   therefore does not separate strong from weak recipes in this setting.
3. **Dithering explains part of L1's weakness only.** L1 changes action ~10–15 % more often than the base; L6–L8 lose
   return without switching more.
4. **Q1: yes. C51's lead comes from backing up the full next-state distribution (final, 3 seeds).** At 100k and the
   shared lr 1e-4, c51 leads hl by 0.166 [+0.113, +0.216] (20 / 26 games). Two-hot keeps C51's atoms and loss but
   trains on the scalar target; it equals hl (+0.015 [−0.032, +0.065]) and lies 0.150 [+0.094, +0.202] below c51. The
   same holds at 50k and 75k. c51's own higher lr (3e-4) adds only 0.052 [−0.018, +0.125]. So about three quarters of
   c51's lead over hl (0.217) comes from the distributional backup; neither the learning rate nor the C51 encoding
   explains it.
5. **The distributional backup also changes the shared features.** c51's torso uses fewer effective dimensions and
   has 6–16 % dormant units at both learning rates; hl and two-hot (same atoms and loss as c51, scalar target) have
   neither (§12.4). The feature change goes with the score gain; whether it causes it is not tested.
6. **pdc-mse-qr: the QR levels take over the shared network** (observation (b), §12.5).

### 12.2 Q2 — why pdc-hl-c51 level heads act poorly
**What is tested.** All heads of a PDC network estimate the same action values, Q of the base's greedy policy (§0.8,
fact 2). So a level head can act worse for three reasons: (a) it ranks actions worse at a state; (b) its error grows
with k; (c) its small errors add up over many steps (for example by reaching states where it chooses badly, or by
changing its action more often). Three checks separate them.

**Check 1: one-step choices (`run_qa`).** For 30 base-visited states per game, every one of the 18 actions is taken
first, then the base policy continues (6 rollouts per action, horizon 500 or first life loss). This gives the true
Q(s, a). Medians over 26 games; mean over seeds 1–3:

| head | agrees with the base's action | regret vs the base's choice | advantage over a random action, per seed | rank correlation with true Q | predicted gap, best − 2nd action | value offset |
|---|---|---|---|---|---|---|
| base | 100 % | 0 | +0.006 / −0.001 / +0.032 | 0.037 | 0.016 | +0.44 |
| L1 | 28 % | +0.001 | +0.048 / +0.000 / +0.047 | 0.023 | 0.010 | +0.49 |
| L2–L8 | 32–39 % | −0.006 to −0.000 | −0.010 to +0.055 | 0.019–0.035 | 0.009–0.010 | +0.49 to +0.52 |

Regret has a standard error of 0.04–0.06 per head (seed 1). A random action falls 0.45 below the best one (0.42–0.47
by seed; this gap includes rollout noise). Measurement check (`qa_noise`, seed 1): 69 % of the measured spread of Q
over actions is real signal, and two independent halves of the rollouts agree on the ranking at 0.27. So the rollouts can rank actions;
the heads cannot (0.02–0.04). **Reading: (a) is rejected.** Levels disagree with the base in about 2 of 3 states, but
their choices are not worse.

**(b) is rejected as the cause.** L1 has the smallest error against its own target (median W1 0.17, against 0.29–0.30
for L4 and 0.40–0.43 for L8; §9 and the seed 1–3 diagnostics), yet L1 acts worst.

**Check 2: each head acts for the whole rollout (`run_follow`).** Same states; 8 rollouts per head; horizon 500 or
first life loss. Return difference to the base, paired by state (median over games; games below the base):

| head | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| L1 | −0.23 (22 / 26) | −0.23 (21 / 26) | −0.25 (22 / 26) |
| L2 | −0.19 (19) | −0.09 (18) | −0.07 (17) |
| L3–L8 | −0.15 to −0.02 (14–18) | −0.05 to −0.01 (13–16) | −0.03 to +0.01 (13–15) |

Base median return: 1.38, 1.03, 1.55. Under L1 rollouts are shortest in seeds 1–2 and tie with L2 in seed 3 (174–207
steps against 222–234 for the base): lives are lost sooner. Every level's mean difference is negative in every seed.
Over the 24 level heads, the mean loss here tracks the head's evaluation gap (§8.2): Spearman 0.76, Pearson 0.78. **Reading: (c) is supported.** The weakness builds up
over several steps, starting from the base's own states.

**Check 3: does the head change action more often? (seed 1).** The base changes action in 31.7 % of steps. L1: +3.2
points (higher in 21 / 26 games); L2: +1.5 (21 / 26); L3–L5: +0.7 to +1.4 (15–16 / 26); L6–L8: −0.4 to −0.2
(11–12 / 26). **Reading:** dithering is part of L1's and L2's weakness. It does not explain L6–L8, which lose return
without switching more; L3–L5 switch slightly more (+0.7 to +1.4 points).

**Not explained.** Why small differences in action choice add up to lost lives for some heads. A likely route is
that a level, acting on its own, reaches states the base rarely visits. All heads learn only from the base's data,
so those states are poorly trained for every head. This is not tested. Why L1 is the worst is also open: its target
is the shortest (one reward and the base's mean).

### 12.3 Q1 — does C51's distributional target give a richer training signal?
**Final: 50k, 75k and 100k, 3 seeds each.** Design (DECISIONS 20:07): at the shared lr 1e-4, seeds 1–3,
compare hl (Gaussian-smoothed target on bins) | two-hot (C51 atoms and loss, target = the scalar 3-step return,
two-hot encoded; new anchor 7) | c51 (the full projected next-state distribution). Readings fixed before the runs:
two-hot ≈ c51 > hl → the gain is the sharper encoding, not the distribution; two-hot ≈ hl < c51 → the distributional
backup helps; c51(1e-4) ≈ hl → the lead was the learning rate.

| evaluation HNS IQM, per seed | 25k | 50k |
|---|---|---|
| c51, lr 1e-4 (new) | 0.102, 0.091, 0.115 | 0.238, 0.247, 0.289 |
| two-hot, lr 1e-4 (new) | 0.082, 0.114, 0.113 | 0.147, 0.161, 0.186 |
| hl, lr 1e-4 (finals) | 0.103, 0.100, 0.114 | 0.192, 0.164, 0.181 |
| c51, lr 3e-4 (finals) | 0.163, 0.157, 0.078 | 0.317, 0.227, 0.316 |
| pdc-hl-c51, lr 1e-4 (finals) | 0.089, 0.084, 0.076 | 0.233, 0.167, 0.209 |

At 50k, pooled IQM over 26 games × seeds (25 % trimmed: 19 of 78 values cut at each end) with stratified-bootstrap 95 %
intervals (`scripts/h6_scores.py`; each recipe resampled independently, corrected 2026-11-23 after the §12 audit;
source: the runs' `eval.jsonl`):

| recipe | IQM [95 % CI] |
|---|---|
| c51, lr 3e-4 | 0.265 [0.232, 0.306] |
| c51, lr 1e-4 | 0.251 [0.220, 0.286] |
| pdc-hl-c51 | 0.193 [0.171, 0.221] |
| hl | 0.174 [0.157, 0.191] |
| two-hot | 0.161 [0.148, 0.178] |

| difference | Δ IQM [95 % CI] | games A > B |
|---|---|---|
| c51 (3e-4) − c51 (1e-4) | +0.013 [−0.033, +0.067] | 12 / 26 |
| c51 (1e-4) − hl | +0.078 [+0.042, +0.115] | 19 / 26 |
| c51 (1e-4) − two-hot | +0.091 [+0.055, +0.128] | 19 / 26 |
| two-hot − hl | −0.013 [−0.034, +0.010] | 13 / 26 |

At 75k (3 seeds each; same method):

| recipe | IQM [95 % CI] | per seed |
|---|---|---|
| c51, lr 3e-4 | 0.421 [0.369, 0.482] | 0.393, 0.423, 0.462 |
| c51, lr 1e-4 | 0.349 [0.314, 0.389] | 0.422, 0.323, 0.329 |
| pdc-hl-c51 | 0.288 [0.257, 0.323] | 0.290, 0.325, 0.283 |
| two-hot | 0.225 [0.200, 0.256] | 0.219, 0.236, 0.242 |
| hl | 0.216 [0.190, 0.245] | 0.231, 0.238, 0.204 |

| difference | Δ IQM [95 % CI] | games A > B |
|---|---|---|
| c51 (3e-4) − c51 (1e-4) | +0.072 [+0.007, +0.143] | 16 / 26 |
| c51 (1e-4) − hl | +0.133 [+0.087, +0.181] | 19 / 26 |
| c51 (1e-4) − two-hot | +0.124 [+0.078, +0.172] | 22 / 26 |
| two-hot − hl | +0.009 [−0.030, +0.049] | 15 / 26 |

At 100k (all recipes final, 3 seeds each; same method):

| recipe | IQM [95 % CI] | per seed |
|---|---|---|
| c51, lr 3e-4 | 0.493 [0.436, 0.554] | 0.452, 0.522, 0.524 |
| c51, lr 1e-4 | 0.441 [0.399, 0.480] | 0.475, 0.402, 0.461 |
| pdc-hl-c51 | 0.377 [0.335, 0.421] | 0.375, 0.344, 0.446 |
| two-hot | 0.291 [0.255, 0.331] | 0.260, 0.275, 0.359 |
| hl | 0.276 [0.245, 0.306] | 0.263, 0.302, 0.290 |

| difference | Δ IQM [95 % CI] | games A > B |
|---|---|---|
| c51 (3e-4) − c51 (1e-4) | +0.052 [−0.018, +0.125] | 13 / 26 |
| c51 (1e-4) − hl | +0.166 [+0.113, +0.216] | 20 / 26 |
| c51 (1e-4) − pdc-hl-c51 | +0.064 [+0.005, +0.123] | 15 / 26 |
| c51 (1e-4) − two-hot | +0.150 [+0.094, +0.202] | 21 / 26 |
| two-hot − hl | +0.015 [−0.032, +0.065] | 12 / 26 |

**Reading at 50k, 75k and 100k: two-hot ≈ hl < c51, so the distributional backup helps.** The higher learning rate
of the c51 finals adds 0.072 at 75k and 0.052 at 100k (interval includes 0). Learning rate and target encoding do not
explain c51's lead. How the distributional target helps (for example through the torso features or the size of the
gradient) is not tested directly; §12.4 rules out "more active feature dimensions".

### 12.4 Representation of the shared torso
Measures on the 512 torso features (100 states per game, pooled over 26 games): effective rank (srank, δ 0.01); dormant
units (mean |activation| ≤ 2.5 % of the layer mean); mean feature norm. Source: the action-value checks (`run_qa`).

| network (seeds) | score at 100k | srank | dormant units | feature norm |
|---|---|---|---|---|
| c51, lr 3e-4 (s1–s3) | 0.493 | 451–456 | 6.1–7.0 % | 7.0–7.1 |
| c51, lr 1e-4 (s1–s3) | 0.441 | 432–438 | 14.8–15.8 % | 12.7–12.9 |
| pdc-hl-c51 (s1–s3) | 0.377 | 489–490 | 0.2–0.4 % | 12.9–13.0 |
| two-hot (s1–s3) | 0.291 | 496 | 0.0 % | 14.4–14.6 |
| hl (s1–s3) | 0.276 | 496–497 | 0.0 % | 14.2–14.6 |

1. **The distributional backup compresses the torso.** Both c51 networks use fewer effective dimensions and have 6–16 %
   dormant units. Two-hot has C51's atoms and loss but not the distributional backup, and its torso is the same as
   hl's. So the compression comes with the distributional backup, like the score gain (reading fixed in DECISIONS
   03:13). Whether the compression causes the gain is not tested.
2. **The halved feature norm of the c51 finals comes from their higher learning rate.** At lr 1e-4 c51's norm is
   close to hl's.
3. **"A richer representation" in the sense of more active dimensions does not explain c51's lead:** the best networks
   have the lowest rank.
4. **Single-action ranking is equally poor in every network** (seeds 1–3): advantage over a random action +0.005 to
   +0.018 (c51), −0.000 to +0.014 (hl), −0.018 to +0.031 (two-hot); rank correlation with the true Q ≤ 0.06 (median over games, per seed).

### 12.5 Observation (b): pdc-mse-qr is weak because its QR levels take over the shared network
Evidence (§8.3): each QR level's gradient on the shared parameters is 33–40 times the MSE base's (12.8–15.2 against
0.38); in pdc-hl-c51 the levels are of the same order as the base (1.6× for L1, falling to 0.3× for L8). The QR loss
also weights the 26 games very unevenly (acting-head loss differs between games by a factor of 5,837, against 1.6–2.5
for hl, c51 and pdc-hl-c51). The base head, the one that acts, therefore receives a shared torso shaped almost only by
eight quantile losses. pdc-mse-qr scores lowest of all anchors (0.217, §8.1). The value diagnostic on the seed 1
final networks fits this (FINDINGS 2026-11-23 09:16–10:51): relative to the spread of the true return (the
scale-free measure; raw W1 depends on each run's return scale), the MSE base has the largest error of every network
measured: median W1 / GT sd 4.15, 3.79 and 4.60 (seeds 1–3), against 2.2–2.5 for the pdc-hl-c51 base and 2.8–3.0 for hl and
c51 (descriptive).
Limit: the study has no MSE-only anchor and no run with reweighted levels, so this is an observation consistent with
the low score, not a tested cause.
