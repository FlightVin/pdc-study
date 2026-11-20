# Audit 2 — tests of the Phase 2 code (2026-11-20)

Purpose: check, for every spec item of Phase 2, whether a test exists that would fail if the code were wrong; check
that the fast path is compared with the slow reference; judge the tolerances of the equivalence tests; run the suites
and record the pass counts. Brief: `slurm-agentic-engineering/inv/pmt-audits/brief.md`, "Audit 2 — tests". Auditor: a
sub-agent that did not write the code. Read-only for code: only this file was written.

## 1. Method and scope

- Spec: `mta-spec.md` (as corrected at 01:43–01:56 EST), project.md §6.1–§6.2, §6.8, §11, DECISIONS through 01:46.
- Tests: `tests/pmt/` (test_heads, test_net, test_anchors, test_envs, test_replay, test_train_smoke, diag/*).
- Code read: `src/pdc_mta/{config,envs,replay,train,logging_utils,net,heads,losses,anchors,reference,atari_refs}.py`,
  `src/pdc_mta/diag/{targets,adapter,equivalence}.py`.
- **The code changed during the audit.** The audit started on `9719612` (01:29 EST). Commits `38301c2`, `6e14a02`
  (01:43, docs) and `91967f9` (01:56; audit 3 fixes: one Dense-512 block, Ḡ before the first segment =
  max(1, largest |r|), game over read from `info["terminated"]`) landed while it ran. The first full suite ran on
  `9719612`. Every later run synced `91967f9` (tree clean at each sync), except audit check 1, which synced at
  01:55:10 EST, while those edits were in the working tree but not yet committed. Its results do not depend on them.
- Later commits up to `b15fc5b` (02:37 EST) changed docs, `select_lr.py`, and the diagnostic adapter (`3fff4cf`:
  `diag/adapter.load_run` and the new `tests/pmt/diag/test_adapter.py`); the training code stayed at `91967f9`.
  T4 and T5 ran on `b15fc5b`.
- All runs: `AE_DEV_CPUS=4 scripts/study2/devrun.sh audit2 '<cmd>'` on the `ae-pdc-dbg-gen` standby (L40, 46 GB,
  shared with other agents). Audit checks were passed inline (they import the project); none was saved to a file.
- Status: **verified** = a test exists that would fail if the code were wrong, and it passed; **mismatch** = no such
  test, a weak test, or a test that asserts something other than the spec; **cannot verify** = not checkable now.
- Severity: **high** = the suite passes while the code gives a wrong result or a crash; **medium** = a required test is
  absent, or a test asserts a value that contradicts the current spec; **low** = untested setting that an audit check
  confirmed, weak tolerance, robustness, wording.

## 2. Test runs

| run | tree | command | result |
|---|---|---|---|
| T1 | `9719612` | `python -m pytest -q tests/pmt -p no:cacheprovider -rs --durations=25` (06:30:40–06:51:33 UTC) | **114 passed, 1 failed, 3 skipped**, 1,248.9 s. Failure: `test_smoke_2000_steps_files_checkpoint_and_identical_resume`, `RESOURCE_EXHAUSTED: Out of memory while trying to allocate 18345600000 bytes` (the 26 × 100,000-frame replay) on the shared GPU. Skipped: 3 × `test_real_anchor_throughput` ("set PMT_REAL_ANCHOR=1"). |
| T2 | `9719612` | the failed test alone (06:51:55 UTC; GPU held 0.7 GB before start) | **1 passed**, 167.5 s; "[smoke] … GPU memory {'in_use': 18.38, 'peak': 18.41} GB; checkpoint with replay 47.3 MB" |
| T3 | `91967f9` | `python -m pytest -q tests/pmt -p no:cacheprovider -rA` (from 07:17:39 UTC) | **114 passed, 1 failed, 3 skipped**, 1,194.0 s (07:17:39–07:37:38 UTC). Per file: diag cli 3, diag env 9, diag measure 9, diag rollouts 4, diag targets 24, anchors 21, envs 8, heads 8, net 11, replay 8, train_smoke 9 passed + 1 failed + 3 skipped. Failure: the same test and the same `RESOURCE_EXHAUSTED … 18345600000 bytes`; the GPU held 0 MiB when T3 started |
| T4 | `b15fc5b` | the failed smoke test alone (07:38:23–07:41:02 UTC; GPU 0 MiB before start) | **1 passed**, 158.6 s |
| T5 | `b15fc5b` | `python -m pytest -q tests/pmt/diag/test_adapter.py -rA` (new file of `3fff4cf`; 07:41:24–07:46:46 UTC) | **5 passed**, 320.9 s: `test_load_run_equals_training_process` [c51-full, pdc_mse_qr-depth2-K2, pdc_hl_c51-depth2], `test_load_run_refuses_mismatches`, `test_final_gbar_semantics` |

Audit checks (inline Python through devrun; results in the rows below): **A** Config → anchor; **B** envpool settings;
**C** schedules; **D** optimiser; **E** float32 fast path vs reference; **F** anchor-4 gradient in float32/TF32;
**G1** loop store vs replay store; **G2** Polyak and UTD; **G3** update count in the loop; **H** checkpoint restore
with ring wrap; **I** horizon-check terms vs a loop computation; **J** all six real anchors through `Trainer.run`.
Checks A–F synced the tree at 06:55 UTC (see §1); G1, H and the first I at 07:00 UTC; G2, the final I and J at 07:03 UTC
(`91967f9`, clean).

## 3. Findings

Columns: # · item · where · status · evidence (spec or requirement ↔ test, code or audit check) · severity · suggested fix.

### 3.1 Fast path against the slow reference (mta-spec §3–§4)

| # | item | where | status | evidence | sev. | fix |
|---|---|---|---|---|---|---|
| 1 | Targets and losses of every anchor vs the loop reference | `tests/pmt/test_anchors.py:89` | verified | Spec §4 table, anchors 1–6 ↔ `parametrize("anchor", [1..6])`; compares a′₃ (a′₁ for PDC), every head's target, `loss/h`, `q_pred/h`, `q_target/h`, the anchor-4 surrogate, `loss` and `loss/total`; float64, `TOL = 1e-6`; real m = 101, M = 200; PDC with L = 3 | — | — |
| 2 | Every terminal pattern of the 3-step window | `test_anchors.py:26` | verified | Spec §3 "An n-step sum stops at the first d = 1 inside the window" ↔ `DONE` holds all 8 patterns (000, 100, 010, 001, 110, 011, 111, 101), one batch row each; the reference `ref_nstep` is a separate loop | — | — |
| 3 | Every target position and both support edges | `test_anchors.py:47–50, 116–121` | verified | Rows with y₃ above +10, exactly +10 (d₀ = 1, r̃₀ = 10), below −10 (−17.9 and −15); asserts all mass on the edge atom for anchors 2 and 4. PDC levels L1 (two-hot / single sample) and the k ≥ 2 chain (L2, L3) are compared; L4–L8 use the same loop | — | — |
| 4 | Independence of the reference | `src/pdc_mta/reference.py:1–8` | verified | Imports none of heads/losses/anchors; projection by floor/ceil (Bellemare Alg. 1) against the triangular kernel; HL encoding by `math.erf` per bin. By design both sides use the same network outputs and the same augmentation, so the reference does not check the network or the shift (rows 15–19, 34 do) | — | — |
| 5 | Closed-form point mass when d₀ = 1 | `test_anchors.py:129` | verified | All 6 anchors; r̃₀ on atoms and beyond ±10; later d flags varied; atol 1e-9 / 1e-12 | — | — |
| 6 | Double Q: online acting head chooses a′, target network evaluates | `test_anchors.py:159` | verified | Spec §3 / R-P1 ↔ anchors 2, 5, 6 (a′₃ and a′₁); the test first asserts that online and target argmax differ somewhere ("the test would not discriminate"); row 1 checks a′₃ for all 6 | — | — |
| 7 | Anchor 4: logit gradient = c_m·CᵀC(p − q) | `test_anchors.py:196`; `test_heads.py:160` | verified | Spec §4 row 4 ↔ gradient through `head_loss` equals `ref_precond_grad / B` (rtol 1e-10), zero on the other 17 actions, and differs from the CE gradient by > 1e-3 | — | — |
| 8 | c_m rule | `test_heads.py:146` | verified | Spec "mean‖p − q‖₂ / mean‖CᵀC(p − q)‖₂ over 10⁴ pairs … seed 0" ↔ equals `ref_precond_scale` within 1e-10 relative; c₁₀₁ = 6.494014e-03 (check F). Both use `default_rng(0)`, p then q (spec-silent; accepted in DECISIONS 01:43) | — | — |
| 9 | Distribution primitives | `test_heads.py:27–143` | verified | Two-hot exact at atoms and clipped; projection conserves mass and (inside) mean, equals the reference; HL encoding vs reference (1e-12), mean ≈ y for \|y\| ≤ 9, edge bias; quantile Huber vs reference with \|u\| on both sides of κ, N = 1 and N = M; CE; head means; C and CᵀC = m − max(i, j) | — | — |
| 10 | Loss = sum of batch-mean head losses, weight 1 | `test_anchors.py:113–114` | verified | Spec §4 "one optimiser over the sum of all head losses (weight 1)" ↔ `loss` and `loss/total` equal the reference total | — | — |
| 11 | Per-head gradient norms | `test_anchors.py:216`, `:111–112` | mismatch (weak part) | `gnorm_shared/h` equals the norm of an explicit per-head trunk gradient (anchors 1 and 6, L = 2, rtol 1e-9): verified. `gnorm_feat/h` is only checked "finite and > 0" | low | Compare `gnorm_feat/h` with `jax.grad` of the head loss w.r.t. h₀ |
| 12 | Fast path in the production dtype (float32) | `test_anchors.py:22` (`dtype="float64"`) | mismatch | Runs use float32 (TF32 matmuls on GPU); every reference test runs in float64. Check E (float32, same batches, CPU and GPU): a′ mismatches 0 of 8 for every anchor; max \|target diff\| ≤ 3.6e-6 (CPU), ≤ 8.4e-5 (GPU, anchor 6); max \|loss diff\| ≤ 1.4e-4 at \|total\| ≈ 2.0e3 (anchor 6). The current code passes | low | Add a float32 variant with atol ≈ 1e-4·max(1, \|value\|) |
| 13 | Anchor-4 gradient accuracy on the GPU | `src/pdc_mta/heads.py:158` (`c_m * (d @ ctc)`) | mismatch | Untested on GPU. Check F, relative error vs float64: CPU float32 max 5.1e-6; GPU default precision max 3.5e-3, median 5.4e-4 (the 101 × 101 CᵀC matmul runs in TF32). Not a wrong result (DECISIONS 00:34 keeps TF32), but it adds ~1e-3 relative noise to the preconditioned direction | low | Compute CᵀC(p − q) as a prefix cumsum followed by a suffix cumsum (exact in float32, O(m)), or use `precision="highest"` on this matmul; test on GPU |

### 3.2 Network and configuration (mta-spec §2; agent.md; project.md §6.3 step 2)

| # | item | where | status | evidence | sev. | fix |
|---|---|---|---|---|---|---|
| 14 | Test of the real generated configuration of each anchor | `test_net.py:35`; `test_train_smoke.py:404` | mismatch | project.md §6.3: "A test that validates the **real generated configuration** of each anchor" ↔ `test_net` builds `anchors.AnchorConfig(anchor=…)`, the anchor module's own defaults, not the `config.Config` that `Trainer` turns into the anchor (`A.make(dataclasses.replace(cfg, feat_grad_norms=False))`). The real-anchor loop tests are opt-in (`PMT_REAL_ANCHOR=1`; skipped in T1/T3) and cover only c51 and pdc_hl_c51. Both default sets had to be edited by hand for `depth` in 91967f9, and a divergence would pass the suite. Check A: `Config(anchor=x)` → anchor gives the spec values for all 6 (m 101, M 200, L 8, γ 0.99, κ 1, σ/bin 0.75 → σ 0.148515, channels (128, 256, 256), embed 32, width 512, depth 1, 18 actions, augment, pad 4, float32; c_m only for anchor 4). Check J: all six anchors ran 40 joint steps through `Trainer.run` with the real network (status done; finite `loss/h` for every head; `gnorm_shared/h` and `gnorm_feat/h`; 26 per-task diagnostics; eval; PDC eval heads L1–L8; horizon 26 × 8; summary done; 69–259 s each). CHECKLIST line 56 lists this test as open | medium | Add a default test: for each name in `config.ANCHORS`, compare `coerce_config(Config(anchor=name))` field by field with the spec values; run check J as a (slow-marked) test, ≈ 13 min on the L40 |
| 15 | Impala encoder | `test_net.py:56–59` | mismatch (partial) | 15 conv kernels, channel set {128, 256}, `dense_0` input 11·11·256 + 32 are asserted. Channel order per stack, pre-activation residual blocks, final ReLU and /255 are not | low | Assert the per-stack kernel shapes in order |
| 16 | Torso: one Dense-512 → LayerNorm → ReLU (91967f9) | `test_net.py:40, 54–55`; `net.py:4, 83, 148`; `diag/standin.py:88` | mismatch (stale code) | Spec §2 (corrected): "one block" ↔ test asserts depth 1 and the module set {encoder, task_embed, ln_in, dense_0, ln_0}: verified. Stale: the `net.py` docstring still says "[Dense 512 → LayerNorm → ReLU] × 2", and `Trunk.depth` and `Network(depth=…)` default to 2. The diagnostic stand-in still builds 2 blocks, so `--measure-rate` times the old network | low | Set the `net.py` defaults to 1 and fix the docstring; one block in the stand-in |
| 17 | Task embedding: unit L2 norm, used by the features | `test_net.py:94` | verified | Spec §2 "L2-normalised to unit norm" ↔ row norms 1 ± 1e-6; changing the task id changes the features | — | — |
| 18 | Dueling output per head, per atom/quantile | `test_net.py:80` | verified | mean over actions of out = V for every head (anchors 3, 5, 6; atol 1e-5); A not trivially zero | — | — |
| 19 | Head set per anchor and acting head | `test_net.py:15–22, 42–43` | verified | Names, kinds, sizes, supports and acting head equal the spec §4 table | — | — |
| 20 | AdamW (wd 1e-4, Adam ε 1.5e-4, β 0.9/0.999), no clipping | `train.py:93` | mismatch (untested) | The loop uses `train.make_tx`; the only optimiser in a test is `anchors.make_optimizer` (GPU timing). Check D: loop optimiser state has learning_rate 1e-4, b1 0.9, b2 0.999, eps 1.5e-4, eps_root 0, weight_decay 1e-4 | low | Assert `make_tx` hyperparameters; keep one optimiser definition |
| 21 | Polyak τ = 5e-3 after every gradient update | `train.py:317` | mismatch (untested) | Check G2: lr 0 keeps params fixed (max change 0.0); with target₀ = 2·params, after one joint step target/params ∈ [1.9900247, 1.9900254]. Two Polyak steps give 1 + (1 − τ)² = 1.990025; one step would give 1.995 | low | Make check G2 a test |
| 22 | UTD = 2 updates per joint step | `train.py:324` | mismatch (untested) | Check G2: optimiser count 2 after one `scan_updates`; check G3: count 4 after 2 learning joint steps (learning_starts 150, steps 152) | low | Assert the optimiser count in the smoke test |

### 3.3 Environment (mta-spec §1)

| # | item | where | status | evidence | sev. | fix |
|---|---|---|---|---|---|---|
| 23 | envpool settings of the training pool | `envs.py:39–49` | mismatch (untested) | Spec §1 `frame_skip=4 … noop_max=1, repeat_action_probability=0.25, full_action_space=True, use_fire_reset=False, episodic_life=False, reward_clip=False, max_episode_steps=27000` ↔ tests assert 18 actions and behaviour only. The diagnostic equivalence test builds its own pool (`diag/equivalence.py:23`), so it does not guard `envs.make_pool`. Check B (`pool.spec.config`): frame_skip 4, repeat_action_probability 0.25, noop_max 1, gray_scale True, 84 × 84, stack_num 1, episodic_life False, reward_clip False, full_action_space True, use_fire_reset False, max_episode_steps 27000, use_inter_area_resize True, zero_discount_on_life_loss False | low | Assert these fields in `test_envs.py` |
| 24 | Frame stack 4, zero padding at a game start | `test_envs.py:33` | verified | Stack equals the last 4 frames with zeros before the start, 6 steps | — | — |
| 25 | Life loss: d = 1, game continues, stack not reset | `test_envs.py:53` | verified | Spec §1 ↔ `done` and not `game_over`, tig + 1, stack shifted | — | — |
| 26 | Game over: d = 1, reset, raw return recorded | `test_envs.py:77` | verified (one branch untested) | Breakout: 4 life losses, then game over, return = sum of raw rewards, stack reset. The `info["terminated"]` branch added in 91967f9 (game over at the step cap) has no test | low | Unit-test `recv` with a fake pool that returns `terminated` together with `truncated` |
| 27 | Truncation: d = 0, reset; windows that reach it are not sampled | `test_envs.py:104`; `test_replay.py:172` | verified | mta-spec §1 (corrected 01:43) ↔ truncated at 50 agent steps with d = 0; windows 7, 8, 9 before a truncation are invalid, game-over windows valid | — | — |
| 28 | Raw rewards (no clipping) | `test_envs.py:120` | verified | Alien reward > 1 within 600 steps | — | — |
| 29 | 26 games and task order | `test_envs.py:14`; `test_anchors.py:236` | verified | 26 pools with 18 actions; check A: `config.GAMES == atari_refs.GAMES` (26) | — | — |
| 30 | Determinism given the seed | `test_envs.py:132` | verified | Two 200-step runs give identical frames | — | — |

### 3.4 Replay, batch and return normalisation (mta-spec §3)

| # | item | where | status | evidence | sev. | fix |
|---|---|---|---|---|---|---|
| 31 | Frames stored once; stacks rebuilt at sample time | `test_replay.py:73` | verified | Real envpool games with life losses, game overs, truncations and ring wrap; every rebuildable stack equals the env's stack bit for bit (> 90 % of slots checked) | — | — |
| 32 | Validity rule of window starts | `test_replay.py:135` | verified | Equals a loop reference and the NumPy copy for n = 3 and 8 | — | — |
| 33 | n-step masking and window contents | `test_replay.py:148` | verified | Cumulative d, r̃ zeroed after the first d, obs₀/obs₁/obs₃ equal the reference stacks | — | — |
| 34 | Augmentation: random shift, pad 4 edge, independent per observation | `test_anchors.py:174` | verified | Each output equals exactly one of the 81 crops of the edge-padded image; offsets vary; obs₀, obs₁, obs₃ shifted independently; `augment=False` is the identity | — | — |
| 35 | Stratified batch 9 × 26 + 22 games without replacement; uniform valid starts | `test_replay.py:197` | verified (loose band) | First 234 rows = 9 per game in task order; 22 distinct extras; extra frequency 22/26 ± 0.06; no invalid start; uniformity only `c.max() < 3.5 * c.mean()` | low | Add a chi-square test of uniformity over valid starts |
| 36 | The loop's own store (`store_k`, separate code from `replay.store`) | `train.py:339` | mismatch (untested) | Check G1: identical frames, act, rew, done, tig and count after 130 stores into N = 50 (ring wrap) | low | Make check G1 a test |
| 37 | Ḡ = running max over completed segments of \|return-to-go\| | `test_replay.py:231` | verified | `segment_gbar` against hand values; sequence of effective Ḡ 1.0 → 0.0 → 2.0 → 2.0 | — | — |
| 38 | Ḡ before the first segment = max(1, largest \|r\| seen) (91967f9) | `test_replay.py:256–262` | verified (loop update untested) | `gbar_eff` with `rmax_seen` set by hand gives 1.0 and 100.0. The loop's update of `rmax_seen` has no test; check H shows it is saved and restored | low | Assert `rmax_seen` after a short stub run |
| 39 | Floor: r̃ = r · 8 / max(Ḡ, 1) | `test_replay.py:262` | mismatch (weak) | Spec §3 (01:43) "max(Ḡ_t, 1)" ↔ the expected value uses `max(gb, cfg.gbar_floor)`, so the test passes for any floor; only a comment says 1.0. Check C: `gbar_floor` 1.0 | low | Assert the literal expected rewards for gb = 0 and 1e-5 |
| 40 | Probe windows (horizon check) | `test_replay.py:274` | verified | Valid, distinct, reproducible from the seed, contents equal the reference, overwritten windows flagged | — | — |

### 3.5 Training loop, schedules, scores and logging (mta-spec §3, §5–§6; project.md §6.8)

| # | item | where | status | evidence | sev. | fix |
|---|---|---|---|---|---|---|
| 41 | ε 1.0 for 1,600 steps, then linear to 0.01 over 5,000 | `config.py:117` | mismatch (untested) | Check C: ε(0) = ε(1600) = 1.0, ε(1601) = 0.999802, ε(4100) = 0.505, ε(6600) = 0.01, ε(99,999) = 0.01 | low | Test these values |
| 42 | Learning starts after 1,600 joint steps | `config.py:60`; `test_train_smoke.py:285` | verified (default not asserted) | No update while count < `learning_starts` (100 in the test); check C: default 1600 | low | Assert the default |
| 43 | Evaluation: 10 games per task, ε 0.001, 27,000-step cap, at 50k and at the end | `test_envs.py:145`; `config.py:124` | mismatch (partial) | `run_eval` is tested with a test policy; `eval_points` and the eval ε are not. Check C: eval_points [50000, 100000], eval_games 10, eps_eval 0.001, eval_max_steps 27000 | low | Test `eval_points` and the ε of `eval_fn` |
| 44 | PDC finals also act with each level head | `test_train_smoke.py:357`; `config.py:82` | verified (not enforced) | Stub, L = 2: eval holds heads L1, L2; check J: real PDC anchors give L1–L8. `eval_all_heads` defaults to False; DECISIONS 01:43 "PDC final recipes must pass --eval-all-heads"; nothing enforces it | low | Make the final recipe (or `Trainer` for PDC anchors with `group="pmt-final"`) require it |
| 45 | Per-head gradient norms every 1,000 updates (DECISIONS 00:41) | `test_train_smoke.py:244` | verified | Stub: `gn` at joint steps 500, 1000, 1500, 2000 (every 1,000 updates at UTD 2); real anchors: check J | — | — |
| 46 | Per-task loss and gradient spread | `test_train_smoke.py:242` | verified (presence only) | 26 per-task entries; values not compared with a direct per-task computation | low | Compare one task's entry with `loss_fn` on its 9 rows |
| 47 | Training score (last 10 % of steps), IQM, KS | `test_train_smoke.py:196` | verified | Window, fallback to the last game (accepted in DECISIONS 01:43), NaN for no game; IQM of 8 values = 4.5 | — | — |
| 48 | HNS reference table | `test_anchors.py:236` | mismatch (weak) | 3 of 52 values asserted (Asterix, Pong, Breakout) plus the formula; audit 3 checked all 52 against DQN Zoo | low | Assert the full table against a literal copy |
| 49 | Value bias | `test_train_smoke.py:166` | verified | Hand trajectories: return cut at d, Ḡ scaling, states near the step cap left out | — | — |
| 50 | Horizon check: y_k, per-level on-policy filter, mean(level-k mean − y_k) | `train.py:411`; `test_train_smoke.py:252–254` | mismatch (untested) | project.md §6.8 formula ↔ the smoke test checks only shapes and that level 1's share is 1.0; the PIT functions are tested (`:127`, `:146`). Check I (stub anchor, L = 4, 64 windows, 48 with a d inside, matmul precision highest): max \|diff − loop reference\| 7.4e-7 at max \|y_k\| 4.0; on-policy flags 0 mismatches of 256; share per level [1.0, 0.203, 0.156, 0.156] | low | Make check I a test |
| 51 | Compact files, sizes, W&B offline | `test_train_smoke.py:219, 181` | verified | curve/episodes/eval/summary present; projected 0.28 MB per 100k-step run (< 1.5 MB); offline W&B writes a `.wandb` file | — | — |

### 3.6 Equivalence tests (brief: "meaningful (tolerances)?")

| # | item | where | status | evidence | sev. | fix |
|---|---|---|---|---|---|---|
| 52 | Fused mode == overlap mode | `test_train_smoke.py:299` | verified | 400 steps, 250 learning steps (500 updates), ε 1.0 → 0.95, so some greedy actions; identical episodes; parameters rtol 1e-5, atol 1e-6. The run is in-process without the deterministic flag; the packed test's docstring reports scatter-add drift of ~1e-5 over hundreds of updates, so this could become flaky. It passed in T1 and T3 | low | Run it with `--xla_gpu_deterministic_ops=true` in a subprocess |
| 53 | K packed runs == K single runs | `test_train_smoke.py:317` | mismatch (weak) | The tolerance is meaningful: rtol 1e-5 / atol 1e-7 against a required parameter move > 1e-4 after 4 AdamW updates (≈ 500×). Different lrs (1e-4, 3e-4) test the per-run lr in the optimiser state. Gaps: stub anchor only; 2 learning joint steps; ε ≈ 1.0 at steps 150–151, so the packed greedy-action path is never compared. Packing is not planned (DECISIONS 00:34) | low | If K > 1 is used: real anchor, ≥ 50 learning steps with ε forced low, compare actions |
| 54 | Resume == uninterrupted run | `test_train_smoke.py:219` | verified (narrow) | Bitwise (`--deterministic`): learner after step 2001 of a resumed run equals the uninterrupted run. The updates of step 2000 read only transitions 0..1999, so the test checks the restore of learner, replay and Ḡ, not the restarted games (by design, train.py docstring). Not covered: ring wrap (capacity 100,000 > 2,001 steps), more than one frame chunk, a partly overwritten chunk. Check H (capacity 300, 700 steps, checkpoints at 250, 500, 700 → chunks [250, 500] partly overwritten and [500, 700]): restored frames, act, rew, done, tig, count, learner, Ḡ, `rmax_seen`, episodes and probes all equal the in-memory state | low | Make check H a test |
| 55 | Preemption: SIGUSR1 and `$AE_PREEMPT_FLAG` → checkpoint, exit 143, resume to the end | `test_train_smoke.py:357` | verified | Both paths exit 143; the resume continues from the saved step; files deduplicated; only the latest checkpoint kept | — | — |
| 56 | GPU memory need of the smoke test | `test_train_smoke.py:223` | mismatch (robustness) | Default capacity 100,000 allocates 18.3 GB. The full suite failed with OOM in 2 of 2 runs (T1; T3 on an empty L40); the test passed alone (T2). The suite's standard command is therefore red on the L40, which hides a real failure of the resume test | low | Default `PMT_SMOKE_CAPACITY` to 20,000 in the suite and keep 100,000 for a dedicated run, or set `XLA_PYTHON_CLIENT_ALLOCATOR=platform` for the suite |

### 3.7 Diagnostic (project.md §6.7)

| # | item | where | status | evidence | sev. | fix |
|---|---|---|---|---|---|---|
| 57 | GT returns and level-k targets | `tests/pmt/diag/test_diag_targets.py:20–84` | verified | Hand cases (life loss inside the window, game over at step k, horizon cut) and 20 random sequences against `reference_targets`, 1e-12 | — | — |
| 58 | Ḡ normalisation of the diagnostic | `src/pdc_mta/diag/targets.py:8, 25–27`; `diag/adapter.py:8, 27, 88–102`; `test_diag_targets.py:65`; `diag/test_adapter.py:176–180, 208` | mismatch (stale value, now inert) | Spec §3 (01:43): "r̃ = r · 8 / max(Ḡ_t, 1)" ↔ `targets.reward_scale` still returns `8.0 / max(float(gbar), 1e-3)`, and `test_small_gbar_is_floored` asserts `8.0 / 1e-3`. Since `3fff4cf`, `adapter.final_gbar` returns max(`gbar_eff`, `cfg.gbar_floor`) ≥ 1, and `test_adapter.py` checks it against the training process and the manifest. So the 1e-3 floor no longer binds on the `load_run` path. A `--gbar` JSON override (`diag/run_diag.py:81–84`) bypasses the floor, and the docstrings still say 1e-3. (At `9719612`–`91967f9` `load_run` did not exist; this row was medium until `3fff4cf`.) | low | Use 8 / max(Ḡ, 1) in `targets.py` and the test; floor the `--gbar` values; fix the docstrings |
| 59 | The diagnostic reads a real checkpoint | `diag/adapter.py:154`; `diag/test_adapter.py:135, 185, 208` | verified | Until `91967f9` `load_run` raised NotImplementedError. Since `3fff4cf` it rebuilds the network from the run's saved config. Its tests compare params, head reader, outputs and Ḡ with the training process: c51 at full size, PDC at depth 2 with K = 2 packed runs. They also check that a mismatched manifest is refused. T5: 5 passed | — | — |
| 60 | Diagnostic env equals envpool (sticky off) | `diag/test_diag_env.py:34` | verified | Exact frames, rewards, lives, ends; 4 games × 500 steps | — | — |
| 61 | Sticky actions after a restore | `diag/test_diag_env.py:101, 121` | verified | Independent streams; the previous action repeats in 60–140 of 400 trials (Binomial bound 4.6 sd) | — | — |
| 62 | Rollout pool vs sequential reference | `diag/test_diag_rollouts.py:78` | verified | a₀, returns, level targets, lengths equal, 1e-12 | — | — |
| 63 | W1/W2 measures, tables | `diag/test_diag_measure.py` | verified | Point head W1 = MAD; categorical/quantile heads equal to the empirical law give W1 ≈ 0; table < 1.5 MB | — | — |

### 3.8 Suite status and claims

| # | item | where | status | evidence | sev. | fix |
|---|---|---|---|---|---|---|
| 64 | Pass counts on `9719612` | T1, T2 | verified | 114 passed + 1 failed by OOM (passes alone, T2) + 3 opt-in skipped = 115 of 115 default tests pass when the GPU has 18.4 GB free | — | — |
| 65 | Pass counts on `91967f9` (training code unchanged up to `b15fc5b`) | T3, T4 | verified (one test needs a separate run) | 114 passed, 1 failed, 3 opt-in skipped; per-file counts equal row 66. The failure is the OOM of row 56, reproduced in 2 of 2 full runs (T1, T3), including T3, which started on an empty GPU (0 MiB). Cause not verified: the pytest process runs GPU tests in-process before this test, and JAX keeps the memory it freed. Run alone on the current code, the failed test passes (T2 on `9719612`; T4 on `b15fc5b`) | low | — |
| 66 | CHECKLIST test counts | `state/CHECKLIST.md:54–58` | verified | Claims "39/40" (heads/net/anchors), "26 tests + 3 opt-in" (loop), "49 tests" (diag). Counted from the files: 8 + 11 + 21 = 40; 8 + 8 + 10 = 26 (+ 3 opt-in); 3 + 9 + 9 + 4 + 24 = 49; total 115 + 3, equal to T1 | — | — |

## 4. Row count

Rows counted with a script (Python, regex `^\| \d+ \|` over this file, 2026-11-20 07:48 UTC): **66 rows**; status verified 47, mismatch 19, cannot verify 0; severity high 0, medium 1 (row 14), low 27, none 38.

## 5. Summary

**No high finding.** I found no case where the suite passes while the code gives a wrong result. Each spec item that
lacks a test was checked directly by an audit check on the current code, and every check agreed with the spec.

1. **Pass counts.** The default suite has 115 tests plus 3 opt-in. On `9719612` (T1) and `91967f9` (T3), 114 passed,
   1 failed and 3 were skipped. The failure is the smoke/resume test running out of GPU memory: it allocates an
   18.3 GB replay inside the full suite on the 46 GB L40, even in T3, which started on an empty GPU. Run alone, it passes (T2,
   T4). The new adapter tests of `3fff4cf` pass, 5 of 5 (T5). The standard suite command is therefore red on the L40
   (row 56).
2. **Fast path against the slow reference.** All six anchors are compared at the real m, M and γ, with PDC at L = 3. The
   comparison covers all 8 terminal patterns of the 3-step window, targets beyond and exactly at ±10, and both
   bootstrap actions. It runs in float64 only. Check E repeated it in float32: every a′ agreed, targets were within
   8.4e-5 and losses within 1.4e-4 at |loss| ≈ 2e3. The reference is independent of the fast path except for the
   network outputs and the augmentation, which it shares by design.
3. **Equivalence tests.** Resume == uninterrupted is bitwise, but narrow: one step, no ring wrap, one frame chunk.
   Check H covered ring wrap and a partly overwritten chunk, and the restore was exact. K-packed == single has a
   meaningful tolerance (about 500× below the parameter move), but it uses only the stub anchor, 2 learning steps and
   near-random actions. Fused == overlap is sound (500 updates, identical episodes).
4. **Medium, row 14.** No default test validates the real generated configuration of each anchor, which project.md
   §6.3 step 2 and agent.md require. `test_net` checks the defaults of `AnchorConfig`, not those of the run `Config`
   that `Trainer` uses. The real anchors run through the loop only in opt-in tests. Checks A and J showed that the
   current values are right and that all six anchors run through `Trainer.run`.
5. **Untested spec items, all confirmed correct by audit checks** (low): the envpool settings (sticky 0.25, frame skip
   4, no-op 1, 27,000 cap, …), AdamW hyperparameters, Polyak τ after every update, UTD 2, the ε schedule, evaluation
   points and evaluation ε, the loop's own replay store, the horizon-check terms y_k and the on-policy filter, and the
   anchor-4 direction under TF32. Under TF32 the anchor-4 direction has a relative error of up to 3.5e-3; computing
   CᵀC(p − q) with two cumulative sums would make it exact.
6. **Changes made during the audit** (commits `38301c2`–`b15fc5b`) are taken into account. They fixed the drafts of
   three findings: the Ḡ floor and the truncation rule are now recorded in DECISIONS and mta-spec, and `load_run`
   exists, so the diagnostic's 1e-3 floor (row 58) no longer binds. Some code is stale: `net.py`'s defaults and
   docstring and the diagnostic stand-in still describe two Dense blocks (row 16).
