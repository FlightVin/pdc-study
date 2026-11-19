# PROJECT — pdc-study: distributional and pseudo-distributional critics on Atari

This file defines the project. Read all of it before any other work. It states the question, the four
required steps, the exact arms, the compute budget, the schedule, and what the report must contain.
It also answers the harness's first-run questions, so you do not ask the owner anything at start.

Written 16 November 2026, 21:45 EST. Amended 22:40 EST with the owner's corrections (Amendment A1).
All times below are **EST (UTC−5)**. Take the clock from `date`.

---

## 0. Deadlines and budget (non-negotiable)

| Item | Value |
|---|---|
| **Interim report** | **10:00, 17 November 2026.** It may mark results as partial. It must exist and be honest. |
| **Final certified report** | **14:00, 17 November 2026.** Plan the work so that every step is complete by then. |
| General pool (`general`, QOS `normal`) | **at most 2 GPUs** at any time, standby included |
| Preempt pool (`preempt`, QOS `preempt_qos`) | **at most 6 GPUs** at any time, standby included |
| CPU pool (`preempt_cpu_qos`) | **at most 10 CPU cores** in total at any time, standby included |

- The account's Slurm limits are higher (24 / 8 GPUs). Another agent uses the rest. `ae submit` does **not**
  enforce the project budget: a job above it starts as soon as Slurm has room. You enforce it.
- Rule: the GPUs of all this project's jobs that are RUNNING or PENDING-and-not-held never exceed 6 on
  `preempt` and 2 on `general`. Organise the work in **8 lanes** (6 preempt, 2 general). One lane holds one
  running job. Queue further work in a lane with `--after`, or submit it held and release it when the lane
  frees. Check `ae slurm squeue` before every submission.
- CPU cores that a GPU job requests with `cpus=` do not count against the 10. Request enough of them (§6).
- Do not extend a deadline. Do not exceed the budget. Give every job a `time=` that ends before 13:00 on
  17 November.

---

## 1. Objective

Find out whether a distributional critic (DC) or a pseudo-distributional critic (PDC) improves value-based and
actor–critic agents on Atari, and whether a gain comes from **better features**.

The owner's earlier study (the vault notes, §3) worked on small tasks. It found that a critic's loss changes
learning mainly through optimisation, and that PDC levels gave no reliable gain in expected return. Atari is
the first test at scale. Do not assume either outcome.

**Success criteria**
1. Each of the four steps in §4 has a complete result, with coverage stated (runs done / runs planned).
2. Each claim in the report rests on runs that the audit traced to files (§10).
3. The report says plainly where our reduced-scale replication agrees and disagrees with the paper's Figure 4.
4. The report answers the feature question of Step 4 with measurements, or says that the data cannot decide.

**Standing rules from the owner (verbatim from the earlier study; they still apply)**
- "never present proposed or unexecuted work as results"
- "Do not force a positive result"
- "Do not claim that the audit guarantees the absence of all errors."

---

## 2. First-run answers (owner-approved; do not ask)

The harness is **certified. Do not run the self-tests** (`ae-smoke*`), and skip first-run step 8. Do the other
first-run steps of `agent.md` with these values. Where `agent.md` says "stop and report" on a failure, first
diagnose and try to resolve it (§12); stop only for the cases listed there.

| Question | Answer |
|---|---|
| Project repo | `~/Desktop/Research/pdc-study` (empty; remote `git@github.com:FlightVin/pdc-study.git`) |
| `AE_BRANCH` | `main`. Make the first commit and push it. If the remote repo does not exist, create it **private**. |
| `AE_REMOTE_REPO` | `'$HOME/projects/pdc-study'` |
| `AE_REMOTE_ROOT` | `'$HOME/ae-pdc'` (another project owns `~/ae-dc-ogpo`; never use it) |
| `AE_INV_PREFIX` | `pdc-inv` |
| Standby names | `ae-pdc-dbg-cpu`, `ae-pdc-dbg`, `ae-pdc-dbg-gen` |
| Standby sizes | CPU pool 1 (4 cores); preempt GPU pool 0; general pool 1 while you develop, then 0 |
| Expid prefix | `pdc-` on every experiment |
| `PROJ_DATA` | `/data/user_data/$USER/pdc-study` (datasets, checkpoints, the Python environment) |
| Pool preference | develop and run canaries on `general`; production on both pools (§6) |
| Limits check | one `sacctmgr`/`scontrol` call to fill the card; do not spend more than 10 minutes on step 9 |

Another agent runs the OGPO project on the same account (job names `ae-dcogpo-*`, `dco-*`, `tg-*`).
**Never cancel, hold, update or inspect-and-act on a job that is not in this project's ledger.**

Dated node facts from that project's card (claims; excluding a node costs nothing, so start with them):
exclude `babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32`.
`babel-u9-20` made JAX fall back to CPU without an error: **assert that a GPU device is in use at job start.**
On 29 October the preemption share per job was 1.4–2.9 % on A6000, A100 and L40S, and 7.9 % on RTX_PRO_6000.
A `general` 1-GPU job started within minutes; `preempt_cpu_qos` once waited over 4 hours. Re-measure once.

---

## 3. Read first (Step 1 of the owner's instruction)

**3.1 The vault (read-only).** Folder:
`~/Documents/Obsidian-notes/<notes-vault>/01 — Research/RL/Distributional critics/`

Read the top-level notes in this order. The first two are mandatory in full.

| Order | Note | Why |
|---|---|---|
| 1 | `13 — Interim report (16 November 2026) — …` | Self-contained synthesis. §2 defines the four kinds of critic and holds the equations. The collapsed note "How the heads of a pseudo-distributional critic are trained and bootstrapped" is the training rule. §4 states what PDC is. §6 and §7 give the mechanism and the memory results. §9.3 lists predictions that failed. |
| 2 | `08 — Pseudo-distributional critics — Formulation, properties, and learnability` | The definition and the theory of the levels |
| 3 | `09 — Where pseudo-distributional critics can help` | Where a level could matter; the flow-policy study (§8.9) |
| 4 | `12 — Actor–critic interactions — …` | Which critic worked with which actor; value-reading against gradient-reading actors |
| 5 | `06 — Partial observability, memory, and active information gathering` | Needed for Step 4 |
| 6 | `10 — … 15-minute research synthesis`, then `01`–`05`, `07` | Skim; grep them when a question needs them |

Reference code, read-only: `11 — Amendment 1 experiments assets/acx.py` (heads, `make_targets`, `qloss`,
head choice for the actor), `flowpol.py` (a small flow policy), `rac.py` (recurrent agents).
`agent-docs/pseudo_distributional_critics.pdf` is the draft that the notes examine.
Do not write, move or delete anything in the vault. Do not run its code.

**3.2 The paper.** Farebrother et al., "Stop Regressing: Training Value Functions via Classification for
Scalable Deep RL", arXiv 2403.03950. A copy is in `context/2403.03950-stop-regressing.pdf`. Read §3, §4.1,
Figure 4, §5.2, Appendix A (HL-Gauss reference code) and Appendix B.1 (Tables B.1–B.3).

**3.3 OGPO (read-only).** `~/Desktop/Research/OGPO`. Read only what shows how it trains and
evaluates a flow policy: `ogpo/agents/modules/pg_helper.py` (`sample_flow_actions_sde`,
`compute_flow_log_prob`, `compute_ppo_loss`, `compute_ogpo_advantages`), `ogpo/agents/ogpo.py` (`actor_loss`,
`get_td_loss`, `_update`, `sample_actions_BON`, `pi_slow_update`), `ogpo/configs/algos/ogpo.yaml`.
Its `pyproject.toml` shows a JAX and CUDA pairing that works on Babel. Do not run, change or commit anything
there. `ogpo/dc_critics/` and `ogpo/dc/` belong to the other project; you do not need them.

**3.4 Gate before any code.** Write `context/pdc-spec.md` (at most 80 lines): every head, target and loss of
§5 as equations for Atari, the mapping from the notes' symbols, and each point where the notes leave a choice
open. Every implementation brief and every code review cites this file. Record your predictions for Steps 2–4
in `state/DECISIONS.md` **before** the first production result exists (§4.4 lists candidates).

---

## 4. The four steps

### 4.1 Step 2 — replicate Figure 4, and add quantile and PDC critics

**What the paper did** (read from the paper; verify before you rely on it).

| | Online (Figure 4, left) | Offline (Figure 4, right) |
|---|---|---|
| Agent | DQN with Adam, Dopamine JAX; **squared-error** TD loss, not Huber | CQL on the same DQN |
| Data | 60 games, 200M frames, 5 seeds | 10 % DQN replay dataset (Agarwal et al. 2020), 17 games (Kumar et al. 2021), 3 seeds, 6.25M gradient steps |
| Arms | MSE, Two-Hot, HL-Gauss, C51 | the same |
| Metric | IQM and optimality gap of human-normalised score, 95 % stratified bootstrap intervals | IQM of behaviour-policy-normalised score against gradient steps |
| Finding | HL-Gauss > C51 > MSE > Two-Hot | HL-Gauss ≥ C51 > MSE; MSE degrades with long training, cross-entropy stays stable |

Table B.1 (DQN+Adam): γ 0.99; 1-step; replay 1,000,000; minimum history 20,000 agent steps; update every 4
agent steps; target update every 8,000 agent steps; ε 0.01 after decay over 250,000 agent steps; Adam, learning
rate 6.25e-5, ε 1.5e-4; sticky actions 0.25; at most 27,000 agent steps per episode; batch 32; Nature CNN.
Table B.2 (C51, Two-Hot): 51 locations on [−10, 10]; learning rate 2.5e-4; Adam ε 3.125e-4.
Table B.3 (HL-Gauss): as C51, with σ/ς = 0.75.

**What you run.** The same agent and hyperparameters, at a reduced scale that you choose by measurement (§6).
Call it a *reduced-scale replication* everywhere. Compare with the paper by the **order of the arms** and by the
early part of its curves, not by absolute scores.

**Arms.** 13 required. Every arm uses the same network trunk, replay, exploration and schedule.

| id | Critic | Notes |
|---|---|---|
| `mse` | scalar, squared error | the paper's baseline |
| `twohot` | 51-atom histogram, two-hot target | paper |
| `hlgauss` | 51-atom histogram, Gaussian-smoothed target, σ/ς 0.75 | paper |
| `c51` | categorical distributional | paper |
| `qr` | quantile regression (QR-DQN) | new. Use the published QR-DQN-1 settings; record them. |
| `pdc-{mse,hlg}-{c51,qr}-{base,rand}` | PDC, 8 arms | new. See §5. |

The three PDC factors are the owner's:
- **base head loss**: `mse` or `hlg` (the "first head using MSE vs HL-gauss");
- **level-head loss**: `c51` (categorical projection, cross-entropy) or `qr` (quantile loss);
- **head that acts**: `base` (only the first head) or `rand` (a random head).

**Offline.** Add the CQL term to each arm's loss as the paper does. Take α and every other offline setting from
the paper and from Kumar et al.; where the paper is silent, record the assumption. Evaluate by rollouts in the
environment at fixed gradient-step intervals, so that the result is a curve like Figure 4 (right).

### 4.2 Step 3 — the same critics with an OGPO-style flow policy

The owner's constraint: **"we check out SDE performance with PPO."** The design below is the owner's delegate's
judgement. You may refine it. Record each change and its reason.

In Step 2 the critic is the policy: the agent takes `argmax_a Q(s,a)`. In Step 3 a separate **flow policy** acts.
The critic never selects an action. It only supplies **values** that weight a PPO update. The flow policy's
return under **SDE sampling, one sample per step (SDE-N1)** is therefore a test of the critic's values alone.

**Design A (primary): an OGPO-style actor–critic.**
- *Critic.* The Step 2 network and heads, for each of the 13 arms. The bootstrap uses the actor's action, not
  the maximum: `a' ~ π̄(·|s')` from a slowly updated actor copy, one sample, as OGPO does.
- *Actor.* A flow policy over a latent `x ∈ R^{|A|}`. `x_0 ~ N(0, I)`; `K` Euler steps of a velocity network
  `v(f, x, t)`; the action is `argmax_i x_K[i]`. The input `f` is the critic's penultimate feature vector with
  **stop-gradient**. Only the critic's loss trains the convolutional trunk. This is what makes SDE performance
  depend on the critic's features.
- *SDE sampling.* Add Gaussian noise at each step, as `sample_flow_actions_sde` does. Each step is then a
  Gaussian transition with a known log-probability. OGPO's noise (0.005) and clip (0.01) suit fine-tuning from
  demonstrations. From scratch you need more noise and a larger clip. Tune them once on the canary game.
- *Actor update (PPO).* For each replay state, draw `G` chains from a reference actor. Compute advantages
  `A_i = Q_h(s, a_i) − mean_j Q_h(s, a_j)`. Minimise the clipped surrogate on the ratio of chain
  log-probabilities, current actor over reference actor. `h` is the head that the arm names (`base` or `rand`).
  For the five non-PDC arms `h` is the critic's mean.
- *Acting during training.* SDE-N1 from the current actor, with the same ε floor as Step 2.
- *Evaluation.* Four reads at every evaluation point, same episodes budget each:
  **SDE-N1 (primary)**, ODE (no injected noise), BO8 (the critic picks the best of 8 SDE samples), and greedy-Q
  (`argmax_a Q`, the Step 2 read, as a reference).
- *Offline.* Pre-train the flow by flow matching on the dataset's actions (one-hot code), then apply the same
  updates on the dataset with a behaviour-cloning term (`bc_coeff` in OGPO) and the CQL term on the critic.

**Gate.** By **03:30**, Design A must clearly beat a random policy on the canary game (Pong) and on Breakout with
the `mse` critic at SDE-N1. If it does not, switch the primary to Design B and say so in the report.

**Design B (fallback, and a useful control if capacity remains): a passenger actor.** The Step 2 learner is
unchanged (maximum backup, ε-greedy acting by the critic). A flow actor is trained beside it by the same PPO
rule on the critic's values and detached features. It never acts during training and never enters a target.
Its SDE-N1 return measures how much a value-only reader can extract from a critic that is identical to Step 2.

**Control for the feature channel.** On a reduced arm set, give the actor its **own** convolutional trunk. Then
only the critic's values reach the actor, not its features. Compare with the default.

**First-order comparison (extension, the delegate's suggestion).** Train the same flow actor by differentiating
through the critic instead of by PPO: maximise `Σ_a softmax(x_K / τ)_a · Q_h(s, a)` by back-propagation through
the ODE chain (OGPO's `bptt.py` shows the pattern). Run it on a reduced arm set and evaluate it with ODE
sampling. It gives a first-order actor and a zeroth-order actor on the same critic. See §4.3 for the terms.

### 4.3 Step 4 — Atari as a POMDP, and whether DC or PDC learn better features

The owner's words:

> Think critically about atari's POMDP nature, and whether DC or PDC lead to better features for learning the
> critic. For 3, SDE performance is important because then we can justify if PDC learns better features because
> its 0th order effects are better; in step 2, better features would correspond to 1st order effects.

**The two terms, as the owner defined them (Amendment A1).** They describe how the **actor learns from the
critic**.
- **Zeroth-order:** the actor uses only the critic's **values** at sampled actions. PPO in OGPO style is
  zeroth-order. This is Step 3.
- **First-order:** the actor **differentiates through the critic**. It follows the gradient of Q with respect
  to the action, as a pathwise actor does.

How the terms apply here:
- Step 3 is zeroth-order by construction. The actor sees values and detached features, never a gradient of the
  critic. A gain at SDE-N1 is therefore evidence that the critic's values, and the features behind them, are
  better. This is the owner's reason for making SDE performance the primary read.
- The owner places Step 2 on the first-order side ("in step 2, better features would correspond to 1st order
  effects"). Atari actions are discrete, so no actor in Step 2 takes a gradient through the critic. The greedy
  `argmax` is the discrete counterpart: on the action probabilities `p`, the gradient of `Σ_a p_a Q(s,a)` is
  the vector `Q(s,·)`, and the `argmax` is the point that a first-order actor climbs to. State this link in
  the report as a link, not as an identity.
- Consequence for the analysis: a gain in Step 2 can come from a better shape of Q across actions without
  better features. Compare the order of the arms at greedy-Q with their order at SDE-N1. The optional
  first-order flow actor of §4.2 makes the same comparison with one actor architecture.

**(a) Written analysis (half a page in the report).** State where standard Atari is not Markov given four
stacked frames, and for which of your games it matters. Cover at least: velocity and the frame stack; sticky
actions (the executed action can differ from the chosen one and is not observed); flicker and frame pooling;
hidden timers and off-screen state; the 27,000-step limit; reward clipping. Then apply the vault's result
(note 13 §7): a critic's loss can change what an agent knows only when the loss trains a memory. With a fixed
four-frame input there is no learned memory. Say what that predicts here.

**(b) Feature measurements.** Run them on saved checkpoints of Steps 2 and 3, on one fixed probe set of states
per game that is the same for every arm.

| id | Measurement | What it speaks to |
|---|---|---|
| F1 | Linear probe from frozen penultimate features to the discounted clipped return of a common reference policy (held-out R²) | features |
| F2 | Linear probes for hidden or semi-hidden variables: the action the emulator executed at the last step under sticky actions, reward and termination k steps ahead, and RAM state if you can obtain it | features, partial observability |
| F3 | Feature health: effective rank, share of inactive units, feature norm | features |
| F4 | Value accuracy: each head's `Q(s_t, a_t)` against the realised discounted clipped return on the learner's own evaluation episodes | what a zeroth-order actor reads |
| F5 | Action ranking: action-gap statistics; if time allows, Monte-Carlo `Q(s,a)` for all actions from restored emulator states on a small state sample (CPU pool) | what the greedy read and a first-order actor read |

**(c) Controls that isolate features.** `pdc-mse-*-base` and `mse` share the base loss and the acting rule.
They differ only in the level heads that shape the trunk. That comparison is the cleanest feature test in Step 2.
- *Unit test, required:* with stop-gradient between the level heads and the trunk, and `base` acting, the
  base head must follow the `mse` learner step for step with the same seed.
- *Production arms, if capacity remains:* `pdc-mse-c51-base-sg` (stop-gradient) and `pdc-mse-c51-base-l1x4`
  (four copies of level 1 in place of levels 1–4; the notes used this control).

**(d) One observability manipulation** on a reduced arm set
(`mse`, `hlgauss`, `c51`, `qr`, `pdc-mse-c51-base`, `pdc-hlg-c51-base`), two games:
frame stack 1 with sticky actions, and frame stack 4 without sticky actions, against the standard setting.
The paper's Figure 15 reports that HL-Gauss loses its lead over MSE without sticky actions. A recurrent encoder
is the proper test of a learned memory. Treat it as a stretch item; do not start it before every minimum is done.

### 4.4 Candidate predictions to register (write your own after reading the notes)
- Order of the paper's four arms at our scale.
- `qr` against `c51` and `hlgauss`.
- Each PDC factor: base loss, level loss, acting head. The notes found no reliable gain from levels on small
  tasks, and a gain from auxiliary law heads only for a learned memory under one-step targets with noise.
- Whether `pdc-mse-*-base` beats `mse` on return and on F1–F3.
- Whether any critic's advantage grows under frame stack 1, and shrinks without sticky actions.
- Whether the order of arms at SDE-N1 matches the order at greedy-Q.

---

## 5. PDC on Atari: the exact rule

Take the definition from note 13 (the collapsed note in §2) and note 08. Summary for a Q-network with `|A|`
actions, a shared trunk, a base head `q⁰` and `L = 4` level heads `p¹…p⁴`. A bar marks the target network.

| Trained head at `(s,a)` | Target | Loss |
|---|---|---|
| base `q⁰`, `mse` | `y = r + γ q̄⁰(s', a')` | squared error |
| base `q⁰`, `hlg` | the same `y`, encoded by HL-Gauss on the 51 atoms; `q⁰` is the head's mean | cross-entropy |
| level 1 | the same `y`: two-hot on the atoms (`c51`), or the sample `y` (`qr`) | cross-entropy, or quantile loss |
| level `k ≥ 2` | the one-step distributional backup of the **target level `k−1`** at `(s', a')`: projected onto the atoms (`c51`), or the samples `r + γ θ̄ᵏ⁻¹_j(s',a')` (`qr`) | cross-entropy, or quantile loss |

- Each level is fitted to the level below it. Only the base bootstraps from itself.
- One optimiser minimises the sum of all head losses, weight 1 each. Gradients of every head reach the trunk.
- **Acting head, Step 2.** `a'` in every target and the acting action are `argmax_a` of one head's mean.
  `base`: always the base. `rand`: a head drawn uniformly from the base and the four levels. Draw one head per
  update for the targets (the notes' default) and one head per episode for acting. Record this in the spec.
- **Acting head, Step 3.** The same choice selects the head that supplies advantages to the actor.
- Atoms: 51 on [−10, 10] for every categorical head. Quantile heads: the QR-DQN count and Huber κ.
- Optimiser settings: `mse`-base arms use Table B.1; `hlg`-base arms use Table B.2. This ties the learning rate
  to the base loss, as in the paper. State it as a confound. Check it with one sensitivity run if capacity remains.
- `pdc-hlg-c51-*`: the base and level 1 then differ only in label smoothing. Note it; do not change it.

---

## 6. Engineering: fast and correct

**Speed comes from packing, never from changing the algorithm.**
- One job trains many learners on one GPU: stack the arms (and seeds) of one game and update them in one
  compiled, vectorised call. Step all their environments in one batched call. JAX with `vmap` and `envpool` is
  the recommended route; choose otherwise only with a measured reason.
- Each learner keeps its **own** environment stream and replay. Online arms cannot share data.
  Offline arms of one game share one dataset in memory.
- The emulator is the bottleneck. Request CPU cores per GPU job by measurement (try 8, 16, 24).
- **Replay memory limits packing.** One million 84×84 frames are 7.06 GB as `uint8`. Thirteen learners need
  92 GB. Keep replay in host RAM and set `mem=` to match, or reduce the capacity. The capacity must be the same
  for every arm. A capacity below 1,000,000 is a deviation: record it.
- Choose the scale from a **canary**: run all 13 arms on Pong for 15 minutes, read steps per second, then fix
  the frame budget. Ladder for the online frame budget: 5M, 10M, 20M, 40M. Take the largest rung whose
  forecast completes P1 by 08:30 and every minimum of §7 by 12:00. Seeds: 3. Never fewer than 2.
- **Depth before breadth** (owner, A1: "4 games but do them well"). Use the same four games in every step.
  Spend spare capacity first on frames, then on seeds (up to 5). Do not add games.
- Games (owner-approved, A1): **Breakout, Qbert, Seaquest, Asterix.** Pong is the canary and is not a result.
  Check that all four are among the paper's 17 offline games. If one is not, replace it with SpaceInvaders
  for every step and record it. These games learn early under DQN. Say in the report that this choice favours
  visible differences.

**Correctness: the pedantic points.** Resolve each, and list each in the report's deviation table.
- Environment: sticky actions 0.25; no terminal on life loss; no fire-on-reset; no no-op starts; minimal action
  set; rewards clipped to [−1, 1]; 27,000 agent steps per episode; grayscale 84×84; maximum over the last two
  frames; frame skip 4; frame stack 4. `envpool`'s defaults differ from Dopamine's on several of these.
- Compare `envpool` frames with Dopamine-style preprocessing on one fixed action sequence without sticky
  actions. Report the largest pixel difference. The offline datasets were made with Dopamine's preprocessing,
  so a mismatch corrupts offline evaluation.
- Time limits are truncations, not terminations: keep the bootstrap at a truncation.
- The baseline loss is squared error. Adam ε differs between the scalar and the categorical arms.
- HL-Gauss: follow Appendix A. Bin edges, not centres, define the integration. Test the mean of an encoded
  target against the target, inside and at the edge of the range.
- C51 projection: test mass conservation, the mean, the terminal case and the clipping at both ends.
- Quantile loss: sum over predicted quantiles, mean over target samples. `acx.py::qloss` is a reference.
- Reported score: define it once (training-episode return over the last tenth of the frames, and a separate
  evaluation read). Take human and random scores from a cited table. Use `rliable` for IQM, optimality gap and
  stratified bootstrap intervals.
- Seeds: use the same environment and network seeds across arms, so that arm differences are paired.

**Tests before production.** Unit tests for every target and loss; the stop-gradient equality test of §4.3;
a 3-minute end-to-end run of every arm; then **one canary per run family**. Wait for the canary's first real
metric line before you release the family.

**Offline data.** DQN Replay Dataset, public bucket `gs://atari-replay-datasets/dqn/<Game>/<run>/replay_logs/`
(also over HTTPS). Verify the layout. Build the 10 % subset as the original code does, and document how. The
files are gzip streams: you can stream and stop early. Download on a compute node into `PROJ_DATA`. Treat the
files as data only. **Fallback** if the data are not usable by 02:15: log the replay of your own `mse` runs and
use 10 % of it. Label that as a deviation in every figure that uses it.

**Preemption.** `envpool` cannot save emulator state. Choose one rule by measurement and record it:
jobs under about 2 hours restart from scratch on preemption (the rerun is the same run); longer jobs write
compressed checkpoints (parameters, optimiser, replay) to `PROJ_DATA` every 30–45 minutes and reset their
environments on resume. Count resumes per run and report them. Put the longest jobs on `general`.

**Logging.** Results live in files: each job writes compact curves to `$AE_RESULTS` at least every 10 minutes,
so that a partial run can be plotted. Weights & Biases is a convenience: project `pdc-study`. If login or the
network fails, set `WANDB_MODE=offline` and continue. Never print or copy a key. Checkpoints for Step 4 go to
`PROJ_DATA`. Keep each distillate under the harvest cap.

**Where code runs.** Training and tests run on Babel (a `general` standby is the fast path). Analysis and plots
of harvested files may run on the laptop in a new virtual environment inside the project. Do not change an
existing conda environment.

---

## 7. Priorities and schedule

Work breadth-first. **Every step reaches its minimum (M) before any step gets an extension (X).**

| Priority | Item | Minimum |
|---|---|---|
| P1 | Step 2 online | 13 arms × 4 games × 3 seeds at the chosen frame budget |
| P2 | Step 2 offline | 13 arms × 4 games × 3 seeds, curve over gradient steps |
| P3 | Step 3 online | 13 arms × 4 games × 3 seeds, four reads |
| P4 | Step 4 | analysis (a); F1–F4 on P1 and P3 checkpoints; manipulation (d) on 2 games |
| P5 | Step 3 offline | 13 arms × 4 games × 2 seeds |
| X | Extensions | more frames or seeds; control arms of §4.3(c); Design B as a control; the first-order flow actor of §4.2; F5; recurrent encoder |

| Time (EST) | Milestone |
|---|---|
| start + 45 min | config, first commit, Babel clone, environment build started, `context/pdc-spec.md` written |
| 00:45 | Step 2 online code passes its tests; canary measured; frame budget fixed and recorded |
| 01:15 | P1 fleet released |
| 02:15 | offline data ready, or the fallback chosen; P2 released |
| 03:30 | Step 3 gate decided (Design A or B); P3 queued |
| 05:30 | feasibility audit: forecast each minimum; cut by priority order, never by dropping arms silently |
| 08:30 | start the interim report from whatever is complete; probes (P4) running |
| **10:00** | **interim report delivered** |
| 12:30 | launch nothing new |
| 13:00 | freeze results; cancel this project's remaining jobs; final harvest |
| 13:00–13:45 | closing audit (§10) |
| **14:00** | **final certified report delivered** |

If you start a milestone late, do it at once and re-forecast. A cut is a recorded decision with its reason.

---

## 8. Hourly review

Schedule a recurring review every hour, and one-shot alarms at 08:30, 09:45, 12:30 and 13:00. Each review
takes at most 10 minutes. Write its result under a dated heading in `log/2026-11.md`.

1. `date`. `ae status`. Compare with the schedule in §7. State the slip in minutes for each open milestone.
2. **Reflect on direction.** Is the current work the highest open priority? Does any result so far change the
   plan? Is any run family producing numbers that look wrong (a flat curve, an arm identical to another, a
   score outside the game's range)? Investigate a surprise before you launch more of the same.
3. Check the budget: GPUs running and pending per pool, CPU cores in use. Fix any excess at once.
4. Re-forecast each minimum from measured throughput. Decide cuts by §7.
5. Update `state/STATE.md` and `state/CHECKLIST.md`. Every checklist item names its evidence (a file, a job
   ID, a test output) and its owner (you or a named sub-agent). Add the work that the hour revealed.
6. Commit and push the project repo.

---

## 9. The report

Path: `reports/2026-11-17-pdc-atari/report.md` in the project repo, with figures in `figures/` beside it.
Commit and push it. Give the owner the path and a five-line summary in your reply.

**Brief:** at most 1,200 words of main text and 8 figures. One sentence under each figure says what it shows.

| Figure | Content |
|---|---|
| 1 | Step 2 online: IQM and optimality gap with intervals for all arms (the layout of Figure 4, left) |
| 2 | Step 2 offline: IQM against gradient steps (Figure 4, right) |
| 3 | PDC factor effects: paired differences for base loss, level loss, acting head, with intervals |
| 4 | Step 3: SDE-N1, ODE, BO8 and greedy-Q by arm |
| 5 | Feature probes F1–F3 by arm |
| 6 | Value accuracy and action ranking (F4, F5 if run) |
| 7 | Observability manipulation |
| 8 | Learning curves per game (small multiples) |

Sections: 1 Answer in five sentences. 2 What was run (one table: step, games, seeds, frames or steps, runs
done / planned). 3 Step 2. 4 Step 3. 5 Step 4. 6 Agreement with the paper and with the vault notes.
7 Limits. Appendix files: `deviations.md` (every departure from the paper, with its reason), `manifest.csv`
(one row per run: arm, game, seed, job ID, commit, status, resumes), `audit.md`.

The interim report uses the same skeleton. It marks each number as final or partial and shows the coverage.
State uncertainty with intervals. Report negative results with the same weight as positive ones.

---

## 10. Certification

Before 14:00, audit the report as `agent.md` "Auditing claims" prescribes, and write `audit.md`.
1. Trace every number and every figure to result files. Label each verified, claimed or unknown.
2. Recompute a sample of numbers with code that does not import the project's analysis code.
3. Check the manifest against Slurm (`sacct`) and the ledger: run counts, seeds, commits, resumes.
4. Check every deviation is listed. Check every figure caption against its data.
5. End the report with a certification statement: what the audit checked, what it did not, and the open
   items. Do not claim that the audit guarantees the absence of all errors.

A sub-agent that did not write the analysis should do steps 1–2.

---

## 11. Working method

- **Sub-agents are allowed** for speed: parallel implementation, an independent code review of the losses
  against `context/pdc-spec.md`, data preparation, analysis. Give each a written brief with a scope, a
  **Do NOT** list and an exact success command. You verify every result yourself before it enters the
  checklist. The checklist stays complete and current at all times.
- You make every scientific decision. A sub-agent or a script never changes a hyperparameter on its own.
- Keep `state/DECISIONS.md` current: scale choice, replay capacity, preemption rule, Design A or B, every cut.
- Commit regularly. A fresh orchestrator must be able to continue from STATE, CHECKLIST, the card and this file.

## 12. Blockers: resolve them, and when to stop

Use sound judgement. Diagnose first. Resolve ordinary blockers yourself and record what you did in
`state/IMPLEMENTATION-LOG.md`. You are authorised to:
- switch Weights & Biases to offline mode;
- cancel, hold, release, requeue or resubmit **this project's** jobs;
- read the vault folder and the OGPO repo (read-only, as §3 states);
- create and delete files under `PROJ_DATA`, `~/ae-pdc` and `~/projects/pdc-study` on Babel;
- download public datasets, papers and packages on Babel compute nodes;
- push to `FlightVin/pdc-study`, and create that repo as private if it is missing;
- give one recorded retry to a transient infrastructure error; move work between the two pools within budget.

Stop and ask the owner only when: ssh or GitHub authentication needs a human; an action would exceed the
budget, touch another project's jobs or files, or delete data outside this project; or a harness guard would
have to be weakened. In every other case decide, record, and continue.

Never send the owner's name, email address or project details to an external service beyond what a `git push`
and a Weights & Biases run of this project require.

---

## 13. Writing standard (the owner's; applies to every document and message)

> I have been consistently frustrated by your previous answers. Your writing often feels poorly organized,
> overly technical, excessively detailed yet lacking in substance, and unnecessarily difficult to read or
> follow. Correct this. Write with clarity, substance, precision, and logical flow. Follow approximately 70%
> of the style principles of ASD-STE100 (Simplified Technical English): use familiar words, short and direct
> sentences, active voice, consistent terminology, and clear sentence structure. Keep enough flexibility for
> natural, fluent explanations and necessary technical depth. Make each point build logically on the previous
> one. Explain what matters and why, without burying the main ideas under excessive detail. Preserve technical
> rigor, completeness, and nuance, but eliminate jargon, repetition, vague claims, and unnecessary complexity.
> After drafting your response, critically reread it from the perspective of a human reader. Identify exactly
> where the writing becomes confusing, disjointed, verbose, or hard to follow, and rewrite it to fix those
> problems without losing important information. Do not describe this review process. Output only the revised
> answer. No fluff.

Define every term where you first use it. Do not use internal shorthand in the report.

---

## Amendments

## Amendment A0 (owner, 2026-11-16) — the founding instruction, verbatim

> We now have compute — out of which, the research agent which would use the harness is allowed to use only 2
> general GPUs, 6 pre-empt GPUs and 10 pre-empt CPU qos. It may also assume that the harness is certified and
> that it doesn't need to run any self tests.
>
> 1. Ask the agent to read the top level documents from ~/Documents/Obsidian-notes/<notes-vault>/01 — Research/RL/Distributional critics, and deeply understand what PDC is and how it is trained.
> 2. Checkout https://arxiv.org/pdf/2403.03950's "Figure 4 | Regression vs cross-entropy losses for (Left) Online RL and (Right) Offline RL", and replicate the experiments. It may download datasets for this if required. Within this, also test out quantile distributional critics as well as PDC (variants such as the first head using MSE vs HL-gauss, choosing only the first head for actor learning vs choosing a random head, and training distributional heads using C51 vs quantile). Ask it to deal with pedantics of implementation, but ensure that the experiments run really quick without sacrificing on any correctness (such as multiple experiments on the same GPU). Train DQN like the paper has done.
> 3. Repeat step 2 but with flow policies in OGPO style. I'm leaving it to your expert judgement to think about how this would work, with the constraint being that we check out SDE performance with PPO.
> 4. Think critically about atari's POMDP nature, and whether DC or PDC lead to better features for learning the critic. For 3, SDE performance is important because then we can justify if PDC learns better features because its 0th order effects are better; in step 2, better features would correspond to 1st order effects.
>
> These 4 steps are extremely important and the agent must do them properly and submit a report by 9AM tomorrow morning, which can be interim if things are still running. However, try to be optimized to ensure that we get everything by 2PM, and certify the report. Ensure that the report has visualizations and that it is brief.
>
> Give the agent an hourly review instruction where it reflects on its directions, and keeps its state and checklist current, like you've been doing. It may use agents to ensure fast execution as long as it ensures that its checklist is profound.

## Amendment A1 (owner, 2026-11-16, 22:35 EST) — corrections to the first draft of this file

The body above already applies A1. Where A1 and A0 differ, A1 holds.

1. Interim report time. Supersedes "9AM" in A0.
   > Update interim report to be due 1t 10AM.
2. CPU budget. The draft read "10 pre-empt CPU qos" as 10 CPU cores and asked whether 10 jobs was meant.
   > Yes, that is what I meant.

   This file keeps **10 CPU cores in total**. That limit is safe under either reading.
3. The two orders (§4.3).
   > 0th and 1st are based on how the actor learns from the critic. 0th order is right but 1st order is one
   > that differentiates through the critic.
4. Scale (§6, §7).
   > Let's just do 4 games but do them well. These are good choices.
5. OGPO access: read-only, flow-policy files only; `ogpo/dc_critics/` and `ogpo/dc/` are not needed.
   > That's correct.
6. GitHub: first commit, push `main`, create the repo as private if it is missing.
   > That is also correct.

The Step 3 design (§4.2) remains the delegate's judgement, as A0 allows.

## Amendment A2 (owner, 2026-11-16, 22:49 EST) — online learning only

Recorded verbatim. Where A2 differs from the body, A0 or A1, A2 holds. The text arrived with a few
garbled words; they are kept as received, and the reading applied follows the quote.

> Focus only on online learning. Disregard offline learning for now.
>
> What this changes:
> 1. Offline work is deferred, not cancelled for good. This covers Step 2 offline (P2), Step 3 offline (P5),
>    the DQN Replay Dataset download, the CQL term, and the replay-logging fallback.
> 2. Stop it now. Cancel or hold your own offline jobs and downloads. Do not write or test more offline code.
>    Keep what already exists (code, data under PROJ_DATA, results); delete nothing.
> 3. Give the freed GPU lanes andne work, in this order:
>    Step 2 online (P1), Step 3 online (P3), Step 4 (P4), then the extensions of §7.         Spend spare capacity on fram6 says. Do not add games.
> 4. The report covers online results only. Drop the offline figure (Figure 2 of §9). Statin one sentence
>    in "What was run" and in "Limits" that offline learning was deferred on the owner's  instruction and
>    was not run. If any offline run already finished, list it in the manifest and do not report it as a result.
> 5. Everything else stands: the budget, the 10:00 interim and 14:00 final deadlines, the hourly review,
>    the audit and the certification.
> Update state/CHECKLIST.md (mark the offline items "deferred — A2", do not delete them), state/STATE.md and
> state/DECISIONS.md, re-forecast the online minima with the freed capacity, then continue without waiting
> for a reply.

**Reading applied.** Item 3: give the freed GPU lanes to the online work, in the order P1, P3, P4, then the
§7 extensions; spend spare capacity on frames, then seeds, as §6 says; do not add games. Item 4: state in
one sentence, in "What was run" and in "Limits", that offline learning was deferred on the owner's
instruction and was not run. At the time of A2 no offline job, download or offline code existed, so nothing
was cancelled. Superseded by A2: §4.1 "Offline", the offline parts of §4.2, §6 "Offline data", P2 and P5 of
§7, the 02:15 milestone, and Figure 2 of §9. The Step 2 game check against the paper's 17 offline games no
longer constrains the choice; the four games stay as A1 set them.

## Amendment A3 (owner, 2026-11-16, 23:18 EST) — larger budget from 01:00, two interim reports, lead game first

Recorded verbatim as received. Several words arrived garbled or cut; they are kept as received. The reading
applied follows the quote, and `log/2026-11.md` (entry 2026-11-16 23:18) records the reflection A3 asks for.

> Before you act on this amendment, reflect on it deeply. Reread PROJECT.md with Amendments A0–A2 and
> this one. Then write a dated entry in log/2026-11.md that states: what A3 changes, every line of
> PROJECT.md that it supersedes, any conflict you see between the instructions, your revised plan, and
> its main risks. Only then continue.
>
> 1. Budget. From 01:00 EST on 17et of this project becomes:
>    4 GPUs on `general`, 20 GPUs on `preempt`, 30 CPU cores on `preempt_cpu_qos`, standby included.
>    Before 01:00 the old budget holds (2 / 6 / 10). This supersedes the budget table in from 01:00.
>                                                                                        2. Reports. The 10:00 and the 1r are now BOTH interim reports.
>    - Each uses the report skeleton of §9, marks every number as final or partial, showscoverage
>      (runs done / planned), and gives a forecast of when the remaining runs finish.       - Do not stop at 14:00. Keepruns are complete (Step 2 online, Step 3                                                                                      online, Step 4). Then write audit of §10, and certify it.
>    - There is no fixed time for the final report. State your forecast for it in each   interim report
>      and update it at each hourly review. Tell me when it is delivered.                   - This supersedes: "final ce§0, §7, §9, §10), "launch nothing new" at                                                                                     12:30, the freeze and canc rule that every job's `time=`ends before                                                                                 13:00. Set job time limits margin. Renew standbys beforethey lapse.                                                                               - The certification applies For the 14:00 interim, check that every                                                                                       figure and number traces that the full audit is still tocome.                                                                                     - Keep the hourly review runt is delivered.
>                                                                                        3. One lead game first. Get comvalue game before you spreadcapacity over                                                                             the other three.
>    - Suggested lead game: Breakout. It has dense reward and learns earliest under DQN, differences
>      between critics show soonest. It has 4 actions, which is the easiest case for the flow actor.
>      Ball velocity is visible only across frames, so it is the most informative game fothe
>      frame-stack manipulation. You may choose another lead game; record the reason.       - "Complete" for the lead gath all 13 arms and 3 seeds; Step3 online                                                                                    with all 13 arms, 3 seeds ep 4 probes F1–F4 on itscheckpoints; and                                                                            the observability manipula
>    - Scheduling rule: a lead-game job never waits behind a job of another game. Give itthe first
>      free lane at every stage, on `general`. Release Step 3 for the lead game as soon athe gate of
>      §4.2 passes, even if Step 2 of other games is still queued.                          - The other three games fille same settings. Do not changethe                                                                                         algorithm, the arms or thes.
>    - Each interim report shows the lead game's results first, as its own section, then      aggregate over the games tresent a one-game result as anaggregate.                                                                                - When the lead game is compacity goes to the other gamesfirst, then                                                                                 to frames and seeds as §6
>                                                                                        4. Planning. Plan against `gene:00. Preempt has long waitstonight; do not                                                                           depend on it. Choose the fra game is complete for the 10:00interim and                                                                               Step 2 is complete on all foerim, on those 4 lanes.Re-measure                                                                                throughput in the canary bef re-forecast at each hourlyreview.                                                                                
> 5. Preempt is a bonus. Use every preempt GPU that starts for the remaining games and thfor
>    extensions. Never run the same run in both pools. If a preempt copy of a queued run starts first,
>    cancel the general copy before it starts, and the reverse.
>
> 6. The other project's jobs are still not yours after 01:00. Do not cancel, hold or change
> them.
>
> 7. Everything else stands: onlies, the hard limits, the standing rules
>    ("never present proposed or ", "Do not force a positiveresult").
>
> Update state/CHECKLIST.md, state/STATE.md and state/DECISIONS.md to match (lanes, lead game, report
> schedule, superseded items marked as such), then continue without waiting for a reply.

**Reading applied** (each garbled span reconstructed from its surviving words; a reconstruction is marked R).
1. Budget: until 01:00 EST on 17 Nov, 2 `general` / 6 `preempt` GPUs / 10 CPU cores. From 01:00: **4 / 20 / 30**,
   standby included. Supersedes the §0 budget table (and the 8-lane rule of §0) from 01:00: 24 lanes (4 + 20).
2. Reports: 10:00 and 14:00 are both **interim** reports (§9 skeleton, final/partial marks, coverage, forecast of
   remaining runs). Work continues past 14:00 until Step 2 online, Step 3 online and Step 4 are complete; then the
   final report, the §10 audit and the certification (R). No fixed time for the final report; forecast it in each
   interim report and at each hourly review; tell the owner when it is delivered. Superseded (R): the 14:00 "final
   certified report" (§0, §7, §9, §10), "launch nothing new" at 12:30, the 13:00 freeze and cancellation, and the
   rule that every `time=` ends before 13:00. Set job time limits with a margin (R). Renew standbys before they
   lapse. Certification applies to the final report (R). For the 14:00 interim, check that every figure and number
   traces to result files, and state that the full audit is still to come (R). Keep the hourly review running
   until the final report is delivered (R).
3. Lead game first (R): complete one game before spreading capacity over the other three. Suggested: Breakout.
   "Complete" for the lead game (R): Step 2 online with all 13 arms and 3 seeds; Step 3 online with all 13 arms
   and 3 seeds; Step 4 probes F1–F4 on its checkpoints; and the observability manipulation. A lead-game job never
   waits behind another game's job; it gets the first free `general` lane at every stage; its Step 3 is released
   as soon as the §4.2 gate passes. The other three games follow with the same settings; the algorithm, arms and
   settings do not change (R). Interim reports show the lead game first in its own section, then the aggregate
   over the games present; a one-game result is never presented as an aggregate (R). When the lead game is
   complete, capacity goes to the other games first, then to frames and seeds as §6 says (R).
4. Planning (R): plan against `general` alone (4 lanes from 01:00); preempt has long waits tonight. Choose the
   frame budget so that the lead game is complete for the 10:00 interim and Step 2 is complete on all four games
   for the 14:00 interim, on those 4 lanes. Re-measure throughput in the canary before fixing it, and re-forecast
   at each hourly review.
5. Preempt is a bonus for the remaining games and the extensions. Never run one run in both pools; if a copy
   starts in one pool, cancel the queued copy in the other before it starts.
6. Other projects' jobs stay untouchable. 7. Everything else stands: online only (A2), the other hard limits,
   the standing rules.

## Amendment A4 (owner, 2026-11-18, ≈16:55 EST) — report revision: task section, figure layout, explanations
Verbatim (final form of the request): "Please add a section before "3. Step 2 — critic arms" that clearly explains the
task setting and training details for every task. In this, have visualizations of what each task is, accompanied
with state, reward and action spaces, what the neural net is, and how it was trained. Also comment on the MDP nature
of the task in this section. Please ensure that you write well.
Please also explain what IQM and optimality are for "Figure 1. IQM and optimality gap of HNS over 4 games × 3 seeds,
95 % stratified bootstrap intervals.". In general, assume that I'm not familiar with the atari benchmark and how
things are evaluated within it.
Dense figures that should be updated are "Figure 2. Paired differences in HNS (same game and seed) for each PDC
factor, per game, 95 % bootstrap intervals.", along with explanation of what HNS is. "Figure 4. Step 3 evaluation
reads per arm — flow actor SDE-N1 (primary), ODE, best-of-8, and the critic's greedy action — mean of 3 seeds, 5
episodes each." should perhaps have 2 plots per row.
Please also subsume "reports/2026-11-17-pdc-atari/pomdp-analysis.md" into "5. Step 4 — partial observability and
features" and do not treat it as a separate document.
Commit and push after your changes."
Earlier in the same exchange: hourly reviews cancelled; every game as a separate row in Figure 2.
Reading applied: new §2.1 (keeps the section numbers that the addendum and the audit cite); game images rendered from
the training environment on Babel; Figure 2 one game per row; Figure 4 two games per row; pomdp-analysis.md merged
into §5 and removed. The added material exceeds the §9 limits (8 figures, 1,200 words); the owner's request takes
precedence and the report says so. Changed parts get an independent audit before push.

## Amendment A5 (owner, 2026-11-19, 12:48 EST) — budget: all general and preempt GPUs
Verbatim: "Your budget presently is to use all of my general GPUs as well as pre-empt GPUs. Please update accordingly."

Reading applied:
1. GPUs: the project may use up to the account's Slurm limits: **8 GPUs on `general`** (QOS `normal`, MaxTRESPU)
   and **24 GPUs on `preempt`** (`preempt_qos`), standby included. Supersedes the A3 GPU budget (4 / 20) and the
   §0 table. Lanes: 32 (8 + 24).
2. These limits are per Unix account, so the other agent's jobs count against them too. The usable number is what
   is free. Never cancel, hold or change another project's job to make room; Slurm queues the excess.
3. CPU: A5 does not mention it, so A3's 30 cores on `preempt_cpu_qos` stays.
4. `maxlab*` QOSes stay excluded. Everything else stands: other projects untouchable, vault and OGPO repo read-only,
   standing rules, privacy. New work still needs the owner's go-ahead; A5 changes capacity, not scope.
