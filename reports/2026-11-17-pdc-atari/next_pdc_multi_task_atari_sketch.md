# Next steps (sketch): multi-task Atari, 26 games

Status: rough plan agreed with the owner on 2026-11-19. Not started; no code, no runs.

Question: in one multi-task agent trained on 26 Atari games, how do a classification critic (HL-Gauss), distributional
critics (C51, QR, preconditioned C51) and pseudo-distributional critics (PDC) compare, each with its own tuned
settings?

## References

| short name | paper | link |
|---|---|---|
| BRC | Nauman et al. 2025, *Bigger, Regularized, Categorical: High-Capacity Value Functions are Efficient Multi-Task Learners* | [arXiv:2505.23150](https://arxiv.org/abs/2505.23150), [code](https://github.com/naumix/BiggerRegularizedCategorical) |
| BRO | Nauman et al. 2024, *Bigger, Regularized, Optimistic: scaling for compute and sample-efficient continuous control* | [arXiv:2405.16158](https://arxiv.org/abs/2405.16158), [code](https://github.com/naumix/BiggerRegularizedOptimistic) |
| Stop Regressing | Farebrother et al. 2024, *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL* (HL-Gauss) | [arXiv:2403.03950](https://arxiv.org/abs/2403.03950) |
| Wang et al. | Wang, Zhou, Wu, Kallus, Sun 2023, *The Benefits of Being Distributional: Small-Loss Bounds for Reinforcement Learning* | [arXiv:2305.15703](https://arxiv.org/abs/2305.15703) |
| Rowland et al. | Rowland, Tang, Lyle, Munos, Bellemare, Dabney 2023, *The Statistical Benefits of Quantile Temporal-Difference Learning for Value Estimation* | [arXiv:2305.18388](https://arxiv.org/abs/2305.18388) |
| Kastner et al. | Kastner, Rowland, Tang, Erdogdu, Farahmand 2025 (ICML), *Categorical Distributional Reinforcement Learning with Kullback-Leibler Divergence* (preconditioned C51) | [PMLR v267](https://proceedings.mlr.press/v267/kastner25a.html) |
| C51 | Bellemare, Dabney, Munos 2017, *A Distributional Perspective on Reinforcement Learning* | [arXiv:1707.06887](https://arxiv.org/abs/1707.06887) |
| QR-DQN | Dabney, Rowland, Bellemare, Munos 2018, *Distributional Reinforcement Learning with Quantile Regression* | [arXiv:1710.10044](https://arxiv.org/abs/1710.10044) |
| DrQ-ε | Agarwal et al. 2021, *Deep Reinforcement Learning at the Edge of the Statistical Precipice* (also the IQM and stratified bootstrap) | [arXiv:2108.13264](https://arxiv.org/abs/2108.13264) |
| BBF | Schwarzer et al. 2023, *Bigger, Better, Faster: Human-level Atari with human-level efficiency* | [arXiv:2305.19452](https://arxiv.org/abs/2305.19452) |
| first study | our report on PDC in single-game Atari | [report.md](report.md) |

## 1. Setting (fixed for every anchor)

- Games: the 26 Atari-100k games (BRC's multi-task set; includes Breakout, Qbert, Seaquest, Asterix).
- Agent: DrQ-ε + BRC, rebuilt from the BRC paper (App. C, Table 4). BRC publishes no Atari code.
- Network (owner decision): BRC's Atari network, not BroNet.
  Impala encoder (128, 256, 256) → 32-d learned task embedding (L2-normalised, owner decision) concatenated →
  LayerNorm → dense 512 with LayerNorm → dueling output. The encoder is shared by all games.
- Training: AdamW, weight decay 1e-4; 3-step returns (PDC levels: 1-step, §2); ε 1.0 → 0.01 over 5,000 steps; random-shift augmentation;
  full 18-action set; replay 100k transitions per game; Polyak target update τ = 5e-3 every step; batch 256.
  UTD 2 = 2 updates per joint step of all 26 games (each stored transition is sampled about 2 × 256 / 26 ≈ 20
  times).
- Double Q-learning (owner decision), every anchor: the online network chooses a′ (argmax of its mean value), the
  target network evaluates it. Distributional heads take the target distribution at that a′. PDC: one a′ per
  update, from the online base head, used by every head.
- Return normalisation as in BRC (App. C, Eq. 2–3), for every anchor: per game, Ḡᵢ = the largest absolute
  Monte Carlo return seen so far; sampled rewards are scaled by 8 / Ḡᵢ (±8 inside the ±10 support, §3 item 1).
  BRC's entropy term λᵢ is 0 here (DrQ-ε has no entropy bonus). Whether rewards are also clipped is settled in the
  build brief.
- Sticky actions on, 0.25 (owner decision). BRC's protocol may differ; if so, comparisons with BRC's published
  scores are approximate.
- Details the paper leaves open (LayerNorm position, critic depth, action repeat, bootstrap action) are settled in
  the build brief from the DrQ-ε reference code, and recorded there.

## 2. Anchors

| # | anchor | heads | acting head |
|---|---|---|---|
| 1 | HL-Gauss | 1 | the only head |
| 2 | C51 | 1 | the only head |
| 3 | QR | 1 | the only head |
| 4 | C51 + preconditioner (Kastner et al. 2025) | 1 | the only head |
| 5 | PDC: HL-Gauss base + C51 levels | base + L levels | base; final evaluation also acts with every head |
| 6 | PDC: MSE base + QR levels | base + L levels | base; final evaluation also acts with every head |

- All anchors share the encoder, task embedding, optimiser and data pipeline. Only the heads and losses differ.
- L = 8 levels unless the grid chooses 4.
- **PDC return horizon.**
  - Levels: 1-step (owner decision, 2026-11-19). Level k is fitted to r + γ × (target net's level k − 1 at s′, a′),
    so level k spans exactly k transitions, as in the draft. Level k is never trained on a k-step return. The
    horizon check (§3 item 6) tests whether level 3 still learns the distribution of the 3-step target.
  - Base: 3-step, like every other anchor (owner decision, 2026-11-19). The acting head of PDC then differs from
    the other anchors only in its heads, not in its return horizon.
- **PDC losses** (owner decision, 2026-11-19): weight 1 for every head; all head gradients reach the shared encoder,
  as in the draft and the first study. Log the gradient norm of each head (§3 item 4). Reason: the first study
  found that C51 levels can harm an MSE base through the encoder; the logs show whether that recurs.
- **No MSE-alone anchor** (owner decision, 2026-11-19). The question is whether PDC helps in general, read from both
  PDC anchors against all single-head anchors. So anchor 6's base is not run alone, and "do QR levels help an MSE
  base" is not a question of this study.
- The preconditioner is scaled by a fixed constant per atom count, so its gradient size matches plain C51. Then
  the same lr grid applies (unscaled, CᵀC amplifies a mean shift ~390× at 101 atoms).

## 3. Before any run (agreed)

1. Support edge: normalise returns to ±8 inside the ±10 support, for every anchor (HL-Gauss is biased inward at
   the edge: mean 9.73 at y = 10).
2. Selection metric: IQM of human-normalised score over 26 games, last 10 % of training return, grid runs.
3. Reported metric: IQM on fresh seeds with a stratified-bootstrap 95 % CI; per-game win counts; each anchor's
   result at the shared lr 1e-4, read from the grid runs. Report every anchor and every pairwise comparison
   together; no comparison is singled out in advance (owner decision, 2026-11-19). The owner and the orchestrator
   read the patterns together.
4. Mechanism logs: per-task loss and gradient-norm spread, per-head gradient norm (PDC), per-task value bias,
   task-embedding clusters.
   Value bias (owner decision): predicted value minus the realised discounted return of the same policy, in
   normalised units, per game, logged throughout training (not only at the end).
   In the analysis: (a) does any anchor's bias grow over training; (b) does it differ between games; (c) do the
   games where an anchor is biased upward match the games where it scores low. Uneven or growing bias is the
   condition for adding pessimism later, not before.
5. Checkpoint and requeue built in (preempt GPUs; 2-day wall on general). Storage rules: §9.
6. **PDC horizon check, during training** (owner request, 2026-11-19). Does level k learn the distribution of the
   k-step target, although it is trained only on 1-step backups? Level 3 matters most: its law is the distribution
   of the 3-step target r₀ + γr₁ + γ²r₂ + γ³·Q⁰(s₃, a₃).
   - Probe set: per game, a fixed set of about 2,000 stored windows of L + 1 steps, drawn once from replay.
   - At each evaluation, keep the windows whose stored actions after the first equal the current greedy actions
     (on-policy windows), and record their share.
   - For each kept window and each k ≤ L, compute the realised k-step target
     y_k = Σ_(j<k) γʲ r_j + γᵏ · Q⁰_target(s_k, a_k).
   - Evaluate level k's predicted CDF at y_k (randomised for the categorical levels). If level k has learned the
     k-step law, these values are uniform on [0, 1] (the probability integral transform, PIT).
   - Log per game and level: the KS distance of the PIT values from uniform, and the mean of (level-k mean − y_k).
   - Limit: one realisation per state, so this checks calibration across states, not each state's shape. §7 checks
     shape state by state.

## 4. Build (from scratch, fast), then four audits

0. **Free storage (a planned step; do not carry it out before the build starts).** Delete the first study's
   checkpoints under `/data/user_data/$USER/pdc-study` with a CPU job. Before deleting, record the folder's size
   and file count. After deleting, update the first study's `research-artifacts/HANDOVER.md`, which says the
   checkpoints remain there.
1. Write all code from scratch in a new package. Do not import or adapt `src/pdc_initial/` or its tests; the
   old tests are not maintained. JAX, one jit-compiled update, all 26 games stepped as one envpool batch. Built
   for speed from the start (§8).
2. New unit tests: every target and loss against the slow reference implementation (§8); the preconditioned
   gradient equals CᵀC(p − q) up to the fixed scale; closed-form cases (for example, a point-mass target).
3. Canary: one 1-hour run per anchor; measure time per update and GPU memory.
4. Four audits before any grid run, each by a separate agent, each written to a dated file:
   1. code against the written spec (every equation);
   2. tests: coverage, and the fast path against the reference implementation;
   3. protocol against BRC Table 4 and the Atari-100k protocol (actions, sticky actions, frame skip, resets);
   4. end to end: a short C51 run against BRC's published learning curve.
   Fix every finding and re-verify before the grid.

## 5. Grid (100k steps, 1 seed, one wave)

Centre point: lr 1e-4, 101 atoms, 200 quantiles, 8 levels, HL-Gauss σ/bin 0.75. Each run changes one setting from
the centre, so all runs are independent and start together.

| setting | values | anchors | runs |
|---|---|---|---|
| lr | 3e-5, 1e-4, 3e-4 | all 6 | 18 (includes the centre) |
| atoms | 51 (vs 101) | HL-Gauss, C51, C51 + preconditioner, PDC HL-Gauss/C51 | 4 |
| quantiles | 32 (vs 200) | QR, PDC MSE/QR | 2 |
| levels | 4 (vs 8) | both PDC anchors | 2 |
| σ/bin | 0.5, 1.0 (vs 0.75) | HL-Gauss; the chosen σ also applies to the PDC base | 2 |

- Total 28 runs. If the best lr is at an edge, add one lr further out for that anchor (a small second wave).
- Each anchor takes the best value of each setting. This assumes the settings interact weakly; it is not tested.
- Tie rule (owner decision, 2026-11-19), because each grid point has 1 seed: keep the centre value unless another
  value beats it by more than a margin. Fix the margin before the grid starts, from the seed spread of the first
  study, and record it.
- Why these values: 101 atoms is BRC's setting, 51 is C51's and our first study's. 200 quantiles is QR-DQN's
  setting; 32 is cheaper, and Rowland et al. found 16 quantiles about as good as 128 (tabular).

## 6. Final comparison (500k steps)

- 6 anchors × 5 fresh seeds at the chosen settings = 30 runs.
- Each run also records its score at 100k steps. That point is the same as a 100k run, so it gives the 100k
  comparison and the check against BRC's published C51 scores at no extra cost.
- PDC anchors: evaluate the final networks once per head (acting with the base, then each level).

## 7. Diagnostic on the final checkpoints: predicted vs true return distributions

Run once on the final 500k networks (all anchors, all 5 seeds). It asks: does each head learn the return
distribution it is supposed to learn, state by state? Suggested by the owner's professor ("W1 and W2,
state-conditioned, between GT and rollouts"); this is our reading of it.

1. **States.** For each game, a fixed set of about 200 states visited by the greedy policy. Save the emulator
   state and the last 4 frames at each (`ale_py` `cloneState`/`restoreState`; envpool cannot do this).
2. **Ground truth (GT) by rollouts.** From each state, K = 100 rollouts with the network's own greedy policy
   (base head for PDC), sticky actions on, a new random seed per rollout, truncated at 500 steps (γ⁵⁰⁰ ≈ 0.007).
   Record the discounted normalised return. The first action is the greedy one (optionally each of the 18).
3. **Predictions.** At each state: the C51/HL-Gauss histograms, the QR quantiles, the MSE point value, and every
   PDC head.
4. **GT for PDC level k.** The same rollouts, cut after k steps, plus γᵏ × the base head's value at the state
   reached. This is the distribution level k is defined to learn.
5. **Measures, per state** (returns are 1-d, so all have closed forms; F, G are CDFs):
   - W1 = ∫|F − G| dx; W2 = (∫₀¹ (F⁻¹(u) − G⁻¹(u))² du)^½;
   - mean, standard deviation and the 10/50/90 % quantiles of each side.
   W1 ≥ |mean error| (the value bias); W2² ≥ mean error² + standard-deviation error². So the distances split into
   a bias part and a shape part.
6. **Report.** Mean and spread over states, per game and anchor:
   - each head against the full-return GT;
   - each PDC level against its own level-k GT (did it learn its target?) and against the full-return GT (how
     distributional is it? expected to fall as k grows). Because levels use 1-step backups (§2), level k's GT is
     exactly k steps, and level 3's GT is the distribution of the 3-step target. This is the state-by-state form of
     the horizon check (§3 item 6). Read level 3 well if its W1 to its own GT is close to level 1's W1 to its own
     GT (little is lost by composing three backups).
   HL-Gauss is judged on its mean only: its fixed blur is not meant to be a return distribution. MSE has no shape,
   so its W1 equals the mean absolute deviation of the returns around its value.
7. **Cost.** About 200 states × 100 rollouts × 500 steps = 10M emulator steps per game per network; CPU jobs.
   Estimation error of the distances is roughly 1/√K.

The same diagnostic can run first on the single-game checkpoints of the first study (C51, QR and PDC heads, four
games) to debug it.

## 8. Speed (owner requirement: as fast as possible, with no regressions)

Measure before optimising: the canary profiles one run (time per update, time in env stepping, GPU utilisation,
memory). Speed-ups are taken in this order:

1. **Exact speed-ups (results unchanged).**
   - One jit-compiled step: action selection, n-step targets, replay sampling, augmentation and both updates
     (`lax.scan`); no host round trips; donated buffers.
   - Replay on the GPU: 100k transitions per game, frames stored once, about 18 GB in uint8.
   - Asynchronous envpool stepping, overlapped with the update.
2. **Several runs per GPU (exact per run).** Pack K runs with `vmap`, as in the first study's packed learner. Only
   runs with the same shapes can share a process (same anchor, atoms, quantiles, levels; lr and seed may differ).
   This pays off only if one run leaves the GPU partly idle. The canary measures total throughput at K = 1, 2, 4.
   Memory limits K: replay takes about 18 GB per run, so K = 2 on a 48 GB GPU unless replay moves to host RAM.
3. **Numerics-changing speed-ups.** bf16 convolutions (tensor cores; often 2× or more). Adopt only if an
   equivalence check passes: same seeds, several games, learning curves and value estimates within the seed
   spread of the fp32 runs. Otherwise stay in fp32.

Regression guards:
- A slow reference implementation of every target and loss (plain code, no optimisation). Tests require the fast
  path to match it within tolerance.
- A test that K packed runs give the same results as K single runs.
- Each audit in §4 also reviews every speed-up against these guards.

## 9. Storage, checkpoints and logging (owner decisions, 2026-11-19)

**Log everything of value to wandb. This is imperative.** Checkpoints are deleted during the study (below), so
wandb and the harvested distillates are the permanent record. Log, per run: the full configuration and commit SHA;
per-game training and evaluation returns; losses and gradient norms per head and per game; value bias; the horizon
check (§3 item 6); throughput and memory. Read the wandb API key from the environment on Babel; never write it into
a recipe, a log or a file in git.

**Sizes.** The replay buffer is the bulk of a checkpoint: about 18 GB per run. The network weights are small. At 32
concurrent runs, one replay checkpoint each is about 590 GB, above the 500 GB of `/data/user_data`. So:

1. **Replay checkpoints only where a run can be stopped:** runs on `preempt`, and runs longer than the 2-day wall on
   `general`. Grid runs on `general` (6–12 h) write none. Compress the frames; the canary measures the compressed
   size.
2. **Only the latest checkpoint per run.** Delete the older one as soon as the new one is written and verified.
3. **Log the data size every few hours:** a small CPU job records the usage of `/data/user_data/$USER` (only compute
   nodes mount it).
4. **When usage passes a threshold** (to fix before the grid, for example 400 GB), delete checkpoints of runs that
   are finished and evaluated.
5. **Grid runs:** delete all their checkpoints once the grid's evaluation is complete.
6. **Final 500k runs:** delete the replay checkpoints when each run ends. Keeping the final network weights is
   desirable but not required. Note: the §7 diagnostic needs them, so keep them until §7 has run, if space allows.

## 10. Cost (arithmetic, not measured; the canary replaces it)

Per run on one GPU: 6–12 h at 100k steps, 30–60 h at 500k steps. The account allows 8 `general` and 24
`preempt` GPUs. Preempt jobs can be stopped and requeued, which adds delay.

| scenario | run slots | grid (28 runs) | final (30 runs) | total after the build |
|---|---|---|---|---|
| all GPUs (8 general + 24 preempt) | 32 | 1 wave: ~0.5 day | 1 wave: 1.5–2.5 days | ~2–3 days |
| general only, 1 run per GPU | 8 | 4 waves: 1–2 days | 4 waves: 5–10 days | ~6–12 days |
| general only, 2 runs per GPU, if packing gives 1.5× throughput | 16 | 2 waves: ~0.7–1.3 days | 2 waves: ~3.3–6.7 days | ~4–8 days |

- With 2 runs per GPU at 1.5× total throughput, each run takes 1.33× longer, but twice as many run at once.
- Final runs at 30–60 h pass the 2-day wall on `general`: checkpoint and requeue (§3 item 5).
- Edge runs in the grid add up to one more grid wave.
