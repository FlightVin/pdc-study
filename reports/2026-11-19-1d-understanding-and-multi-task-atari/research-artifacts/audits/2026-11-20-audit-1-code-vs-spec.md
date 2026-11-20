# Audit 1 — Phase 2 code against the written spec (2026-11-20)

Purpose: check every equation and setting of the Phase 2 code against the written spec before any grid run
(project.md §6.3 step 4; H1 C6). The auditor did not write the code.

- **Spec:** `research-artifacts/mta-spec.md` (every line), project.md §6.1–§6.2, §6.8, §11 R-P1…R-P16, and DECISIONS
  for later changes.
- **Code:** `src/pdc_mta/{config,envs,replay,train,logging_utils,net,heads,losses,anchors}.py` (plus `atari_refs.py`
  for the score formula), at commit `9719612` on `main`.
- **Method:** line-by-line reading. One check script ran on the `general` standby through
  `scripts/study2/devrun.sh audit1` (JAX on CPU). It printed the envpool configuration that `make_pool` creates, the
  truncation unit, the six anchors built from the real `Config`, c_m, the optimiser state, per-run learning rates
  under `vmap`, the ε schedule, the evaluation points, the batch composition and the normalisation scale. The
  script was passed inline; no file was written to the repository.
- **Status:** verified = the code does what the spec says; mismatch = the code (or its text) contradicts the spec;
  cannot verify = not checkable by reading or by a short script. **Severity:** high = wrong result or crash;
  medium = deviation from the spec not recorded; low = wording or robustness; — = nothing to do.

## Findings

| # | item | where (file:line) | status | evidence (spec ↔ code) | severity | suggested fix |
|---|---|---|---|---|---|---|
| 1 | Games and task order | config.py:16–20; atari_refs.py:9–13 | verified | Spec §1 l.9–11 lists the 26 games, "Task id t ∈ {0..25} in this order". Both `GAMES` tuples hold the same 26 names in the same order. | — | — |
| 2 | envpool settings | envs.py:39–49 | verified | Spec l.12–14: `frame_skip=4, gray_scale=True, 84×84, stack_num=1, noop_max=1, repeat_action_probability=0.25, full_action_space=True, use_fire_reset=False, episodic_life=False, reward_clip=False, max_episode_steps=27000`. Babel check of `pool.config`: the same values for all 12 keyword arguments; also `zero_discount_on_life_loss False`, `use_inter_area_resize True`. | — | — |
| 3 | Max-pool of the last 2 frames | envs.py:44–49 | cannot verify | Spec l.14: "max-pool of the last 2 frames is envpool's default". The envpool config has no max-pool key; the behaviour is inside envpool. | low | Confirm with the ale-py frame comparison of project.md §6.7 item 2. |
| 4 | Full 18-action set | envs.py:48, 90–91 | verified | `full_action_space=True`; `assert all(p.action_space.n == 18 ...)`. | — | — |
| 5 | Frame stack of 4, zero-padded at game start, uint8 (84, 84, 4) | envs.py:52–61, 120, 165–168 | verified | Spec l.15. `push_frame` drops channel 0 and writes the newest frame to channel 3; `reset_stack` zeros the stack and writes the reset frame to channel 3. | — | — |
| 6 | Stack not reset on a life loss | envs.py:153–168 | verified | Spec l.16–17 "the stack is NOT reset". Only `finished` games (game over or truncation) call `reset_stack`. | — | — |
| 7 | Life loss is terminal (d = 1), game continues | envs.py:147, 164 | verified | `life_loss = (lives < self.lives) and not go`; `done = game_over \| life_loss`; no reset on a life loss. | — | — |
| 8 | Game over: d = 1 and reset | envs.py:144–163 | verified | `go = te`; finished games get the envpool reset step at once (`elapsed_step == 0` asserted). | — | — |
| 9 | Time limit: 27,000 agent steps, d = 0, reset | envs.py:146, 153–164; config.py:75 | verified | `trunc = tr and not go` is not part of `done`. Babel check: Breakout, NOOP only, `max_episode_steps=100` → truncated at step 100, `terminated False`, `elapsed_step 100`. The limit counts agent steps. | — | — |
| 10 | Truncation "bootstrap kept" | envs.py:156–163; replay.py:17–21, 80–84 | mismatch | Spec l.17–18: "a truncation, d = 0, bootstrap kept, then reset". Code: the final frame of a truncated game is overwritten by the reset frame, and `valid` rejects every window that crosses the truncation ("the last n transitions before them are never sampled"). The last 3 transitions of a truncated game are never trained on. No wrong bootstrap occurs. Not in DECISIONS. Effect: at most 3 of ≥ 27,000 transitions per truncated game. | medium | Record in DECISIONS and mta-spec §1: "windows that cross a truncation are not sampled". |
| 11 | One agent step = 4 frames; "100k steps" = joint steps | config.py:72, 78; train.py:947, 992 | verified | `frame_skip 4`; `steps` counts joint steps; each joint step steps every game once. | — | — |
| 12 | Scores: raw score of complete games (game over or truncation) | envs.py:150–154 | verified | `ep_return += rr` (raw); `ended` holds games that ended "over" or "trunc". | — | — |
| 13 | No reward clipping | envs.py:49; train.py:975 | verified | `reward_clip=False`; raw `out.reward` stored. | — | — |
| 14 | Training and evaluation seeds | envs.py:29–36 | verified | Training pool seed `1000·seed + task (+ 1,000,003·start_step)`; evaluation pools use a separate seed range. | — | — |
| 15 | Impala encoder (128, 256, 256) | net.py:43–73 | verified | Spec l.24–25. Per stack: conv3×3 → `max_pool (3,3) strides (2,2)` → 2 × ResidualBlock (ReLU–conv–ReLU–conv + skip); final ReLU; flatten; input `/255`. | — | — |
| 16 | Task embedding 26 × 32, unit L2 norm | net.py:89, 101–105 | verified | `nn.Embed(26, 32)`; `e / max(‖e‖₂, 1e-12)`. | — | — |
| 17 | Torso | net.py:90–99 | verified | Spec l.27. `concat → ln_in → [Dense 512 → LayerNorm → ReLU] × depth`, `depth = 2`. | — | — |
| 18 | Dueling output per head, per atom/quantile | net.py:108–137 | verified | Spec l.28–29. `V[:, None, :] + A − mean_a A`; one `DuelingHead` per head spec. | — | — |
| 19 | AdamW: weight decay 1e-4, Adam ε 1.5e-4, no clipping | train.py:93–96, 315–316 | verified | Spec l.30. Babel check of the optimiser state: `eps 1.5e-4, weight_decay 1e-4, b1 0.9, b2 0.999`. No clipping transform in the chain. | — | — |
| 20 | Learning rate per packed run | train.py:280, 457, 315 | verified | One `tx` for all runs; each run's state is made with its own lr. Babel check: `vmap(tx.update)` over states made with lr 3e-5 and 3e-4 gives first-step updates −2.9994e-5 and −2.9994e-4 (ratio 10.0). | — | — |
| 21 | Polyak τ = 5e-3 after every gradient update | train.py:89–90, 317 | verified | Spec l.31, R-P15. `polyak(target, params, cfg.tau)` inside the `lax.scan` body, after each `apply_updates`. | — | — |
| 22 | Sum of head losses, weight 1; all head gradients reach the shared trunk | anchors.py:197–203 | verified | Spec l.52; project.md §6.2. `total += mean(r["opt"])` per head; no stop-gradient on `h0`. | — | — |
| 23 | Replay: 100k per game, uint8 frames once on the GPU, stacks rebuilt at sample time | replay.py:38–69, 130–146; train.py:461–465 | verified | Spec l.34. Frames `(K, G, N, 84, 84)` uint8, one per time index; stacks built by `_stacks` at sample time. | — | — |
| 24 | Rebuilt stack equals the acting stack (order, padding) | replay.py:130–137; envs.py:52–61 | verified | Channel c is (3 − c) steps back; it is zeroed when that exceeds the state's `tig`. Same layout as the environment stack. | — | — |
| 25 | Uniform sampling among valid starts | replay.py:113–127 | verified | The first valid of 8 i.i.d. uniform candidates is uniform over valid starts. A row with no valid candidate keeps an invalid start; it is counted in `replay/n_invalid`. Probability ≈ (3/1,600)⁸ at learning start. | — | — |
| 26 | Stratified batch 9 × 26 + 22 | replay.py:104–110; config.py:57–58, 100–101 | verified | Spec l.35, R-P9. Babel check: per-game counts {9, 10}, sum 256, 22 games with 10. | — | — |
| 27 | UTD 2 | train.py:324–325; config.py:59 | verified | `jax.random.split(key, cfg.utd)` → 2 scanned updates per joint step. | — | — |
| 28 | Learning starts after 1,600 joint steps | train.py:954; config.py:60 | verified | `learning = self.count >= 1600`. The updates of step t use transitions 0..t−1. | — | — |
| 29 | ε schedule | config.py:117–122 | verified | Spec l.37. Babel check: ε(1,599) = 1.0, ε(1,600) = 1.0, ε(4,100) = 0.505, ε(6,600) = 0.01. | — | — |
| 30 | Evaluation ε = 0.001 | train.py:395; config.py:65 | verified | `uniform < cfg.eps_eval` → random action. | — | — |
| 31 | Augmentation | anchors.py:103–115, 149–155 | verified | Spec l.38–39. Edge padding 4, offsets uniform on {0..8}², per observation; independent keys for s_t, s_1, s_3. The online and target networks see the same shifted bootstrap state. | — | — |
| 32 | γ = 0.99; n = 3 main/base, n = 1 levels | config.py:55; losses.py:67, 88 | verified | Spec l.40. `nstep(..., 3)` for main heads and the base; `nstep(..., 1)` for levels. | — | — |
| 33 | n-step sum stops at the first d = 1 | losses.py:23–30; replay.py:149–158 | verified | Spec l.41. Rewards after the first d are zeroed; `boot = γⁿ·alive_n`; the reward of the terminating step is kept. | — | — |
| 34 | Ḡ: running max over completed segments of \|discounted return-to-go\| | train.py:678–682, 979–984; logging_utils.py:60–77 | verified | Spec l.42–44. Per run and game; a segment ends at d = 1 or truncation; max over every step, raw rewards, γ = 0.99, no bootstrap at the end. | — | — |
| 35 | Ḡ = 1 before the first completed segment | train.py:476–481; config.py:68 | verified | `np.where(gbar_seen, gbar_max, gbar_init)`, `gbar_init = 1.0`. | — | — |
| 36 | Floor in r̃ = r · 8 / max(Ḡ, ·) | config.py:67; replay.py:157 | mismatch | Spec l.44: "r̃ = r · 8 / max(Ḡ_t, 1e-3)". Code: `reward_scale / jnp.maximum(gbar[g], gbar_floor)`, `gbar_floor = 1.0`. Babel check: Ḡ = 0, 0.5, 1 → r̃ = 8 for r = 1 (spec: 8,000, 16, 8). `config.py:67` cites "DECISIONS 2026-11-20 01:1x"; DECISIONS has no such entry. Effect: the two differ only while Ḡ = 0, because Atari rewards are integers and any rewarded segment gives Ḡ ≥ 1. The code removes the 8,000× transient. | medium | Add the DECISIONS entry; change mta-spec §3 l.44 to `max(Ḡ_t, 1)`. |
| 37 | Normalisation at sample time with the current Ḡ | train.py:955–959; replay.py:177 | verified | Spec l.45. Ḡ is read from the host each joint step and passed into the jitted update. | — | — |
| 38 | Entropy term λ = 0 | losses.py:55–128 | verified | No entropy term in any target or loss. | — | — |
| 39 | Double Q | losses.py:68–70, 89–91; anchors.py:157–176 | verified | Spec l.46–47, R-P1. a′₃ = argmax of the online acting-head mean at s_3; a′₁ = argmax of the online base mean at s_1; the target network evaluates both. | — | — |
| 40 | Anchor 1: HL-Gauss target and σ | losses.py:72–76; heads.py:31–44, 75–83 | verified | Spec l.55, l.61. `enc_HL(clip(y₃, −10, 10))` with the erf formula and normaliser of l.61; σ = 0.75 · 20/m (Babel: 0.148515 at m = 101). | — | — |
| 41 | Anchor 2: C51 target | losses.py:77–79; heads.py:55–67 | verified | Spec l.56. Positions G₃ + γ³(1−d)z_j, weights softmax of the target logits at (s_3, a′₃); Π_C clips to [−10, 10] and splits mass with a triangular kernel. | — | — |
| 42 | Anchor 3: QR target and loss | losses.py:80–81; heads.py:47–49, 107–119 | verified | Spec l.57. Samples G₃ + γ³(1−d)θ̄_j; ρ^κ_τ(u) = \|τ − 1{u<0}\|·L_κ(u)/κ; Σ_i mean_j; κ = 1; τ_i = (2i−1)/(2M). | — | — |
| 43 | Anchor 4: preconditioned gradient | heads.py:125–167; losses.py:120 | verified | Spec l.58, l.64–65. C_ij = 1 if i ≥ j; surrogate Σ stop_grad(c_m CᵀC(p − q))·logits at the chosen action. | — | — |
| 44 | c_m rule | heads.py:137–150 | verified | Spec l.64–65: "10⁴ pairs p, q ~ Dirichlet(1_m), numpy seed 0". Code: `default_rng(0)`, all p first, then all q (SPEC-QUESTION in code, not in DECISIONS). Babel: c₁₀₁ = 0.006494014067705454, c₅₁ = 0.017997589472064805, identical on recomputation. | low | Record the generator and draw order with O10 in DECISIONS. |
| 45 | Anchor 5: PDC HL-Gauss base + C51 levels | losses.py:72–76, 87–100; anchors.py:94–96 | verified | Spec l.59, l.63; project.md §6.2. Base as anchor 1; L1 = two-hot(y₁), y₁ with the target base mean at (s_1, a′₁); Lk = Π_C[r̃₀ + γ(1−d₀)z] under the target level k−1 at (s_1, a′₁). | — | — |
| 46 | Anchor 6: PDC MSE base + QR levels | losses.py:82–83, 101–105, 125–127 | verified | Spec l.60. Base y₃ with q̄⁰, loss ½(q⁰ − y₃)²; L1 = the single sample y₁; Lk = samples r̃₀ + γ(1−d₀)θ̄^{k−1}_j(s_1, a′₁); quantile Huber. | — | — |
| 47 | Head means | losses.py:43–52; heads.py:89–96 | verified | Spec l.62. Σ p z (atoms), Σ p c (bins), mean θ, scalar q. | — | — |
| 48 | Acting head | anchors.py:86–100, 143–146 | verified | Spec l.62. Babel check: `specs[0]` is `main` (anchors 1–4) or `base` (5–6). | — | — |
| 49 | Centre settings; real `Config` → anchor | config.py:30–35, 50; anchors.py:73–82 | verified | Spec l.66. Babel check: `Config(anchor=…)` builds all 6 anchors; m = 101/51, M = 200, L = 8 (9 heads for PDC), γ 0.99, κ 1, augment True, pad 4, lr 1e-4. | — | — |
| 50 | Support bounds are two copies | config.py:36–37; heads.py:19–20; train.py:120–125 | verified | Both are ±10 today. `Config.vmin/vmax` feed only the horizon-check PIT; the learning core uses `heads.VMIN/VMAX`. A change to one copy would silently desynchronise them. | low | Assert `cfg.vmin == H.VMIN` and `cfg.vmax == H.VMAX` at start, or drop the Config fields. |
| 51 | n is two copies | config.py:56; replay.py:169–176; losses.py:67 | verified | `Config.n_step = 3` sets `obs3`; `compute_targets` hard-codes n = 3. Consistent at the default only. | low | Assert `cfg.n_step == 3`. |
| 52 | Score of a run (training return, last 10 %) | logging_utils.py:117–140; train.py:884–897 | verified | Spec l.70. Mean raw score of games that ended at steps ≥ 0.9·steps, per game; HNS; IQM. When no game of a task ends in the window, the code uses that task's last completed game (`train_fallback` flag). The spec does not define that case. At 50k steps the window is 5,000 joint steps. | low | State the fallback rule in DECISIONS with the selection script (project.md §6.4 item 4). |
| 53 | IQM | logging_utils.py:51–57 | verified | `scipy.stats.trim_mean(x, 0.25)`. | — | — |
| 54 | HNS formula | atari_refs.py:49–52 | verified | Spec l.72. `(score − random)/(human − random)`; Asterix human 8503.3. Reference values are audit 3's scope. | — | — |
| 55 | Evaluation protocol | train.py:735–755; envs.py:200–283; config.py:79–81 | verified | Spec l.71. 10 envs per task, each counts only its first game; ε 0.001; sticky actions 0.25; cap 27,000 agent steps. Babel check: evaluation points [50,000, 100,000] at 100k steps, [50,000] at 50k steps. | — | — |
| 56 | PDC finals act with each level head | train.py:738–740; config.py:82 | verified | Spec l.74. Implemented behind `--eval-all-heads` (default False); the canary recipes do not set it. | low | Set `--eval-all-heads` in the final-run recipes of anchors 5–6. |
| 57 | W&B project, group, run name, config + commit, offline fallback | train.py:636–671; logging_utils.py:254–315 | verified | Spec §6; project.md §6.8. Project `pdc-study`; group from `--group`; name `<expid>-<anchor>-<setting>-s<seed>`; commit from `AE_SHA` or git; offline on init failure. | — | — |
| 58 | `$AE_RESULTS` curves every ≤ 10 min | train.py:1010–1012; logging_utils.py:207–213 | verified | A curve line every 1,000 joint steps or 600 s. The time check runs only between joint steps, so no curve line is written during an evaluation or horizon check. Every append is flushed. | low | Measure evaluation time in the canary; add a flush inside the evaluation if it exceeds 10 min. |
| 59 | Per-game training and evaluation returns, Ḡ | train.py:700–715, 830–849, 877 | verified | Per bin: mean return of games that ended, count, Ḡ per game; per evaluation: 10 scores per game. | — | — |
| 60 | Losses per head | anchors.py:201–212; train.py:318–319, 699 | verified | `loss/<head>` per head. For anchor 4, `loss` and `loss/total` hold the surrogate value, which is not a loss; the CE is in `loss/main`. | low | Label the anchor-4 surrogate in W&B and in report 01. |
| 61 | Per-head gradient norms every 1,000 updates | train.py:370–384, 1004–1009; config.py:86 | verified | DECISIONS 2026-11-20 00:41. Every 500 joint steps (UTD 2): norm w.r.t. the torso output and w.r.t. all shared parameters, per head. | — | — |
| 62 | Per-game spread of loss and gradient norm | train.py:348–366, 1001–1003 | verified | Every 1,000 joint steps: per task, the loss of each head and the total gradient norm. Per-head × per-game gradient norms are not logged; spec l.77 is ambiguous on this. | low | Accept, or add per-head norms to `diag_one` if report 01 needs them. |
| 63 | Value-bias formula | logging_utils.py:80–114; envs.py:249–266; train.py:386–398 | verified | Spec l.78. Q(s_t, a_t) of the acting head at the action taken, minus the discounted return-to-go of r·8/max(Ḡ, 1), cut at d (life loss or game over), per game, from evaluation games. | — | — |
| 64 | Value bias near the step cap | logging_utils.py:90–107 | verified | Spec silent. States within 459 steps (γ⁴⁵⁹ ≈ 0.01) of the cap in a truncated evaluation game are excluded (SPEC-QUESTION in code). | low | Record in DECISIONS. |
| 65 | Value bias "throughout training" | config.py:79; train.py:817–849 | mismatch | project.md §6.8: "per-task value bias … per game, throughout training"; analysis: "does any anchor's bias grow". Code (as mta-spec l.71): only at evaluation points, 50k and the end. With the grid at 50k (DECISIONS 00:34), a grid run has one value-bias point and a 100k final run two. Growth cannot be measured from the grid. Not in DECISIONS. | medium | Run with e.g. `--eval-every 10000` (fewer evaluation games if cost matters), or add a value-bias estimate from training games per bin; or record the reduction in DECISIONS. |
| 66 | Horizon check: y_k | train.py:411–430 | verified | project.md §6.8: y_k = Σ_{j<k} γʲ r̃_j + γᵏ Q⁰_target(s_k, a_k), a_k online-greedy, r̃ at the current Ḡ (R-P13). Code matches and also stops the sum at the first d (as training targets do). | — | — |
| 67 | Horizon check: probe set | replay.py:191–216; train.py:757–774; config.py:83 | verified | 2,000 windows of L + 1 states per game, drawn once (first evaluation point), seeded; overwritten windows masked. | — | — |
| 68 | Horizon check: on-policy filter | train.py:431–434, 805–808 | mismatch | project.md §6.8: "keep the windows whose stored actions after the first equal the current greedy actions; record their share". Code: level k keeps windows with a_j = greedy(s_j) for j = 1..k−1 only, so level 1 keeps every window and the share is per level. Marked SPEC-QUESTION in code; not in DECISIONS. The per-level rule is the one that makes y_k on-policy for level k. | medium | Record the per-level rule in DECISIONS and in report 01. |
| 69 | Horizon check: categorical PIT | train.py:128–146 | verified | "randomised for categorical levels": y clipped and rounded to one of two atoms with two-hot weights; PIT = F(z_{j−1}) + V·p_j. | — | — |
| 70 | Horizon check: quantile PIT | train.py:149–159 | verified | Spec silent on the CDF of a quantile head. Code interpolates linearly between sorted quantiles at τ_i and randomises uniformly in the tails. | low | Record in DECISIONS. |
| 71 | Horizon check: KS and mean(level-k mean − y_k) | logging_utils.py:41–48; train.py:795–814 | verified | KS distance from Uniform(0, 1) and mean difference per game and level, over kept windows. | — | — |
| 72 | Task-embedding vectors at every evaluation | train.py:823–876 | verified | The unit-norm 26 × 32 table goes to `eval.jsonl` and a W&B table. | — | — |
| 73 | Throughput, GPU and host memory | train.py:693–719, 889–894 | verified | `sps`, `gpu` (in use, peak, limit), `rss`, `host_peak_gb`. | — | — |
| 74 | Checkpoint contents | train.py:484–553 | verified | Learner (params, target params, optimiser state), step, replay count, Ḡ (max and seen flags), episodes, evaluations done, W&B ids, seeds, lrs, config, probe windows; replay optional and compressed. RNG needs no state: keys are `fold_in(seed, purpose, step)`. | — | — |
| 75 | Only the latest checkpoint; verify before switch | train.py:527–551 | verified | project.md §6.8 item 2. CRC of every file and leaf-by-leaf equality, then `LATEST` switch, then old checkpoints and unused frame chunks deleted. | — | — |
| 76 | Resume compatibility check | train.py:571–577 | verified | Checks `STATE_FIELDS` (shapes), seeds and lrs. A resume with a different γ, σ/bin, κ, τ, `gbar_floor`, ε schedule or `per_game` is accepted silently. | low | Compare the full config except run-length and logging fields. |
| 77 | Resume drops unfinished segments and games | train.py:27–29, 932–935 | verified | Spec silent. The environment restarts every game after a resume; Ḡ ignores the unfinished segments and the scores ignore the unfinished games (code docstring). | low | Record in DECISIONS. |
| 78 | Preemption: save and exit 143 | train.py:626–634, 1023–1033, 1127–1128 | verified | SIGUSR1 or `$AE_PREEMPT_FLAG` → `Preempted` → checkpoint → exit 143; an evaluation point cut by preemption is redone on resume. | — | — |
| 79 | Stale text about the 1e-3 floor | replay.py:23; logging_utils.py:85; train.py:478–480; config.py:66–67 | mismatch | Texts say "max(Gbar, 1e-3)" and "r~ = r * 8 / 1e-3 = 8000 r"; the code uses floor 1.0. `config.py:67` cites a DECISIONS entry that does not exist. | low | Update the four texts together with row 36. |
| 80 | Environment stepping overlapped with the update | train.py:13–19, 957–969; config.py:92 | mismatch | project.md §6.3 step 1: pools "stepped asynchronously and overlapped with the update". Default `fused` runs the env step after the update (no overlap); `--mode overlap` exists. SPEC-QUESTION in code, not in DECISIONS. Speed only; same results. | low | Record the default and the canary measurement of both modes in DECISIONS. |

## Row counts (script)

Counted with a Python script that parses the table rows (7 cells each, numbered 1–80 without gaps):

| status | rows | | severity | rows |
|---|---|---|---|---|
| verified | 73 | | high | 0 |
| mismatch | 6 | | medium | 4 (rows 10, 36, 65, 68) |
| cannot verify | 1 | | low | 15 |
| **total** | **80** | | — (nothing to do) | 61 |

## Summary

The learning core matches the spec exactly. Every target, loss, network shape, optimiser setting, schedule and
batch rule in mta-spec §2–§4 agrees with the code. The Babel check confirms the envpool settings, the truncation
unit, the six anchors built from the real `Config`, c_m, the per-run learning rate in packed runs, the ε schedule
and the batch composition. No finding gives a wrong result or a crash (0 high).

Four medium findings are deviations that DECISIONS does not record. Each needs a record, and one needs a setting:

1. **Row 36:** the normalisation floor is 1.0, not the spec's 1e-3. The two differ only while Ḡ = 0, so the change
   is benign. `config.py` cites a DECISIONS entry that does not exist. Row 79 lists the four stale texts.
2. **Row 10:** windows that cross a truncation are never sampled, so "bootstrap kept" does not hold for the last
   3 transitions of a truncated game. The effect is negligible.
3. **Row 68:** the horizon check filters on-policy windows per level, not once for all levels. This is the
   correct rule for y_k, but it differs from the literal text.
4. **Row 65:** value bias exists only at evaluation points. A 50k grid run gets one point, so "does any anchor's
   bias grow" cannot be answered from the grid. Choose an `--eval-every` (or a training-game estimate) before the
   grid, or record the reduction.

The 15 low findings are spec-silent choices to record, latent wiring risks and logging clarity. Row 3 (envpool's
internal max-pool) cannot be verified by reading; the ale-py equivalence check of project.md §6.7 covers it.
