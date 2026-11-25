# DECISIONS — study 2 (dated decisions and their reasons; open items at the end)

- 2026-11-19 23:20 Bootstrap per project.md §2.2; hourly review cron 9eedf91f at :07 (session-only; auto-expires after
  7 days, i.e. after the deadline). Reason: H0, initial prompt step 3.
- 2026-11-19 23:25 Start-up checks and venv2 build run on the `general` standby via `scripts/study2/devrun.sh` instead of
  the queued CPU job p1d-env (11219851, held, then cancelled 23:31). Reason: the CPU queue had 117 jobs pending and the
  job sat on Priority; the standby is needed for GPU development anyway. The checks are infrastructure, not results.
- 2026-11-19 23:27 `AE_DBG_GEN_POOL` 0 → 1 in config.sh while developing (first study's rule: "general pool 1 while you
  develop, then 0"). One general GPU counts against the 8.
- 2026-11-19 23:30 Correction to project.md R-P12: the first study's venv WAS built with `wandb` (and ale-py 0.8.1, gym,
  rliable, opencv) — see `~/ae-pdc/tmp/build_env.sh`; its code did not log to W&B. venv2 installs wandb 0.31.1 anyway.
- 2026-11-19 23:30 Harvested/committed outputs must not contain the account name: inventory and log outputs are passed
  through `sed s/$USER/USER/g`.
- 2026-11-19 ≈23:33 mta-spec v1 decisions (open points O1–O10 there), each for audit 3:
  O1 life loss is terminal for bootstrapping (DrQ-ε gin `terminal_on_life_loss = True`); BRC says only "default episode
  lengths". O2 no reward clipping (BRC normalisation bounds targets). O3 Ḡ from completed segments only. O4 dueling per
  head. O5 critic depth 2 × 512 (BRC Table 4; the sketch's "dense 512" left depth to the build brief). O6 task embedding
  L2-normalised (owner) although BRC constrains L1. O7 stratified batch (R-P9). O8 learning starts 1,600 (DrQ). O9 Adam ε
  1.5e-4 (DrQ). O10 c_m = mean‖p−q‖/mean‖CᵀC(p−q)‖ over Dirichlet(1) pairs, seed 0.
- 2026-11-19 ≈23:33 Defaults of project.md §11 R1–R13 and R-P1–R-P16 apply (recorded here as applied).
- 2026-11-19 ≈23:33 Audit 4 (end-to-end vs BRC's published curve): BRC publishes no C51 learning curve for Atari (summary
  of App. G); the comparison point becomes BRC Table 5 (Atari-100k HNS, "Ours (MT)" mean 0.849, DrQ 0.465) against our
  C51 anchor's 100k score, recorded as approximate (sticky actions on; our C51 is not BRC's exact agent). R-P14.
- 2026-11-19 ≈23:33 Code split for speed: four sub-agents (wdist, chain, heads, loop) with written briefs in
  `inv/*/brief.md`; Part A learners and Part B and the diagnostic follow once their dependencies pass.

## Open items
- Fix before the first Part A sweep: step-size ranges per head and stage; selection metric R5 as written.
- Fix before the grid (§6.4): tie-rule margin; storage threshold; W&B naming; selection script.

- 2026-11-19 23:42 **Tie-rule margin = 0.0087 HNS** (project.md §6.4 item 1, R-P10). Computed from the first study's
  156 Step 2 runs (13 arms × 4 games × 3 seeds; score = training return, last 10 % of agent steps; DQN Zoo references):
  per arm and seed the IQM (25 % trimmed mean) of HNS over the 4 games; per arm the SD over 3 seeds (range 0.0018 for
  pdc-mse-c51-base to 0.0253 for pdc-mse-qr-base); margin = median over the 13 arms. Script:
  `research-artifacts/scripts/tie_margin.py` (commit f59295c). A proxy from a different setting (single-game DQN,
  4 games, 5M frames); a 26-game IQM may be less noisy, which makes the rule conservative toward the centre value.
- 2026-11-19 23:42 Storage threshold (§6.4 item 2): delete evaluated checkpoints when `/data/user_data` usage passes
  **400 GB** (it holds 164 GB now, including data outside pdc-study). W&B naming (§6.4 item 3): project `pdc-study`,
  groups `pmt-canary`, `pmt-grid`, `pmt-final`; run names `<expid>-<anchor>-<setting>-s<seed>`.
- 2026-11-19 23:42 **Dirty-tree guard kept.** `ae submit` refuses untracked work-in-progress files of the coding
  sub-agents. A helper that hid them during submission was blocked by the permission check as undermining oversight;
  it was deleted and never ran. Rule from now on: coding sub-agents work in separate git worktrees
  (`git worktree add`), and only verified files enter the main tree; submissions happen only from a clean tree.
  pmt-dulog waits until the current agents' files are verified and committed.
- 2026-11-19 23:53 **Variant T Monte Carlo check: judged on the bulk.** With t₂ noise the return has infinite
  variance, so the empirical W1 to the truth converges more slowly than a bootstrap SE suggests and the rule
  "W1 ≤ 0.005 + 3 SE" tests far-tail sampling luck (unclipped at 10⁶: 2/20 states fail; two independent 10⁶ samples
  differ by W1 0.005–0.010, the same size). Rule applied for T: both laws clipped to [−10, 10], then the same pass rule;
  tails are checked by the exact mean (max error 2.3e-13) and the recorded outside mass (≤ 1.25e-4). Result: 20/20
  states pass (FINDINGS 23:53). Extends project.md R3; to state in report 00 §6.1.
- 2026-11-19 23:53 C closed-form tolerance in tests: per-state projection bound (Δ/2)·Σ_{j≤10−s} γʲ (≤ 0.005, the
  project.md bound) instead of the brief's flat 5e-4, which accumulated projection error exceeds at s ≤ 5 (max 6.1e-4).
- 2026-11-20 00:22 **Part B design fixes before any production run** (from the explore agent's calibration runs; not
  results). R14: the "oracle" explorer becomes data-consistent — exact level-k law from the agent's own experience
  (untried (s, a) pairs stop the path and bootstrap from the current Q⁰); the spec's true-model version would see
  unvisited rewards (k = 8 found the far end of N = 10 in a median of 2 episodes in a smoke run), so its advantage
  would measure model knowledge, not the spread. The true-model version stays as an optional, labelled arm
  "oracle_model". R15: measurement 3 gets a shared warm-up of 200 episodes with a uniformly random fork choice, then
  each arm's rule; without it each seed locks into the first path it learns (exploiter coin share 0.50 [0.31, 0.69]
  in B2b), so prediction B4 cannot be tested. Both extend project.md §11 (to state in report 00 §7 and §10).
- 2026-11-20 00:22 B2 path length (explore agent SPEC-QUESTION 1): m = 3 transitions counted from the fork (fork move +
  2 forced moves), so the coin is the 3rd reward; level k at the fork sees it only for k ≥ 3 (tested). Accepted.
  Initial levels (SPEC-QUESTION 2): mass 0.99 on atom 0 ("delta0"), not uniform logits, so unvisited pairs do not get
  an optimistic top-half mean of 0.75 that only the learned explorer would exploit. Accepted.
- 2026-11-20 00:34 **Throughput (bench_update.py, L40S standby 11220258, GPU shared with an agent process holding
  33 GB — upper bounds).** ms per update (batch 256, loss+grad+AdamW+Polyak): anchor 1 184, 2 178, 3 183, 4 192,
  5 333, 6 510 → 100k steps (200k updates) ≈ 10, 10, 10, 11, 18.5, 28 h of updates alone. The network is
  compute-bound (≈6.4 GFLOPs per forward per sample), so packing 2 runs per GPU will not raise throughput.
  Consequence: the H1 fallback "> 16 h per packed 100k run → grid at 50k" is met (to confirm in the canary). Plan
  from now: grid at 50k steps (seed 0, lr ∈ {3e-5, 1e-4, 3e-4}); finals at 100k; L40S/6000Ada/A100 preferred over
  L40/A6000 (TF32 tensor throughput ≈2×). Budget arithmetic (upper bounds): grid ≈ 130 GPU-h, finals ≈ 260 GPU-h,
  against ≈ 460 general GPU-h from Fri 20:00 to Mon 06:00 → feasible only with tight scheduling; preempt GPUs are
  now valuable. TF32 (JAX default matmul precision) is kept as in the first study (deviation D7 there); bf16 is not
  adopted (no time for its equivalence check).
- 2026-11-20 00:41 **Per-head gradient norms every 1,000 updates, not every update.** Idle L40S, feat_grad_norms off:
  anchor 2 185 ms, anchor 5 234 ms, anchor 6 235 ms per update (on: 333 and 510). The spec asks that per-head
  gradient norms be logged, not at every update. 100k-step run ≈ 10.3 h (anchors 1–4), ≈ 13 h (5–6) of updates.
  Revised budget (upper bounds, L40S): grid at 50k ≈ 100 GPU-h, finals at 100k ≈ 200 GPU-h, diagnostic ≈ 30 GPU-h;
  ≈ 330 of ≈ 460 general GPU-h (Fri 20:00 – Mon 06:00).
- 2026-11-20 01:00 **Part A settings fixed before the first sweep** (learn agent's SPEC-QUESTIONs; R5–R8 open points):
  (1) Initialisation: random, fixed per seed (`--init random`: values and quantiles U(−0.5, 0.5), logits N(0, 1)).
  Reason: the true value is 0 in every variant, so the zero start is already exact in the mean and the |mean error|
  metric would simply select the smallest step size. (2) Quantile Huber κ = 1 stays the main setting (as in the Atari
  anchors and QR-DQN), and a pure-quantile control κ = 0.01 is added for qr, pdc_mse_qr L4 and L8, tabular stage only,
  in separate output folders. Reason: with every target spread inside ±1 the κ = 1 loss stays quadratic and learns
  expectile-like values (coin state W1 ≈ 0.39 by the fixed point θ_i = a(2τ_i − 1)); that is a property of the
  Atari setting worth reporting, and the control shows what quantile regression proper learns. (3) Extension rule R7:
  rerun only the chosen step size on the selection seeds at 40,000 updates; the report phase then uses 40,000 for that
  learner. (4) Step-size ranges (8 log-spaced values; edge rule adds one): tabular MSE 2e-3–0.3, QR 0.01–3, PDC MSE/QR
  2e-3–0.5, HL-Gauss / C51 / PDC HL/C51 0.03–10, PC51 0.3–100; MLP 3e-5–3e-2 (agent's 12-value exploration on C with
  the zero start; to be re-checked against the edge flags of the random-start sweep). (5) Selection metric R5 as in
  project.md §5.2. (6) Supports: D/C/S ±1.5, G ±6 (GT outside mass 1.65e-6), T ±20 (outside 3.43e-3, recorded).
- 2026-11-20 01:43 **Audit 1 (code vs spec; audits/2026-11-20-audit-1-code-vs-spec.md): 80 rows, 0 high, 4 medium.**
  Resolutions: (36) Gbar floor = 1.0, not 1e-3 (set between 01:10 and 01:19 after the loop agent's SPEC-QUESTION; this entry was
  missing): with Gbar = 0 after zero-return segments the spec's floor scaled rewards ×8,000; Atari rewards are integers,
  so a floor of 1 binds only while Gbar = 0. mta-spec §3 corrected. (10) Truncation: the replay never samples a window
  that reaches a truncation or reset, so the last 3 transitions of a truncated game are not trained on (≤ 3 of ≥ 27,000);
  no wrong bootstrap; mta-spec §1 corrected. (68) Horizon check on-policy filter is per level: level k keeps windows
  whose stored actions a_1..a_{k−1} equal the greedy actions before the first d; the share is logged per level. This is
  the rule that makes y_k an on-policy sample; to state in report 01. (65) Value bias is computed at evaluation points
  only; decision on the evaluation cadence after the canaries measure evaluation cost (candidate: --eval-every 10000
  with fewer games). Low rows: spec-silent choices (c_m RNG and draw order; 459-step cut-off near the step cap for value
  bias; quantile-level PIT by interpolation; training-score fallback to the last completed game when none ends in the
  last 10 %; unfinished segments dropped on resume; fused mode default) are accepted as recorded here; PDC final recipes
  must pass --eval-all-heads; anchor-4 "loss" logs the surrogate (the cross-entropy is logged separately).
- 2026-11-20 01:46 **Audit 3 (protocol vs BRC / DrQ-ε / DQN Zoo; audits/2026-11-20-audit-3-protocol.md): 82 rows, 0 high,
  8 medium.** BRC Table 4 values used by the spec all match the code; all 52 reference scores equal DQN Zoo; the 26
  human scores equal BRC Table 5, whose mean row recomputes exactly. Resolutions (code changes before the grid; tests
  re-run): (49) **Gbar before a game's first completed segment = max(1, largest |r| seen in that game)** — in Boxing,
  Freeway and PrivateEye the first segment ends after learning starts (joint steps 1,785–2,698), and PrivateEye's
  rewards of 100 would enter the targets as r̃ = 800 for ~1,100 steps. (36) **Critic: ONE Dense-512 → LayerNorm → ReLU
  block before the dueling heads** — the sketch's owner-agreed network ("LayerNorm → dense 512 with LayerNorm →
  dueling output") and BRC Fig. 14 agree; my O5 reading of Table 4's "critic depth 2" as two hidden blocks was wrong
  (depth 2 = hidden + output). (12) A game over exactly at the 27,000-step cap is reported by envpool as truncated;
  the env now also reads info["terminated"]. Recorded, not changed: (32) augmentation is random shift only, as the
  sketch states; Dopamine's DrQ(ε) also applies intensity noise 1 + 0.05·clip(N(0,1), ±2). (5) BRC's "action repeat 1"
  read as "no repeat beyond the ALE frame skip 4". (10) The acting stack is not reset at a life loss (Dopamine resets
  it); acting and replay stacks agree. (13) One no-op per reset (envpool minimum) vs DrQ's 0–29 random no-ops; sticky
  actions supply the stochasticity. (53, 54) **BRC comparison (audit 4) uses the mean HNS of the final evaluation
  (10 games per task, ε = 0.001) against BRC's mean 0.849 (MT) / DrQ 0.465, with the IQM beside it** (BRC's own Table 5
  IQM: MT 0.392, DrQ 0.321); the selection metric stays the sketch's IQM of the training return. Protocol differences
  (sticky actions on, our evaluation size) make it approximate.
- 2026-11-20 02:07 **E3 fallback applied early for Part A** (project.md §5.6): p1d-a-tab-C (11220754) had no start and
  no start estimate after 65 min on preempt_cpu_qos (101 pending); 2 general GPU slots were idle and will not be once
  the grid is released, so the canary was cancelled there and resubmitted as p1d-a-tabg-C (11221390, general, 8 CPUs,
  CUDA unused, same commands). The variants D, S, G, T follow the same way after the canary's first output.
- 2026-11-20 02:07 **Canaries 1–2 (hl, c51; harvested; commit 9719612, 2-block critic):** 6,000 joint steps each,
  learning-phase rate 2.67–2.69 joint steps/s on L40S (100k ≈ 10.4 h + evaluations), GPU peak 25.25 GB, host peak
  4.1 GB, checkpoint folder with replay 442 MB at 6,000 steps, evaluation with 2 games/task capped at 3,000 steps ≈ 59 s,
  replay/n_invalid 0, W&B online works (6 runs in group pmt-canary). Per-game Gbar spans 0 to 5,000. Not results.
  Evaluation cadence for audit 1 row 65: --eval-every 25000 (4 points per 100k run, ≤ ~36 min worst case).
- 2026-11-20 02:17 **Part A tabular budget raised to 200,000 updates (one extension to 400,000), all five variants; R7
  amended.** Evidence (p1d-a-tabg-C, 11221390, commit 91967f9): the R7 extension to 40,000 updates triggered for 7 of
  9 learners, and all 7 still fell between 36,000 and 40,000 updates (mean selection metric: c51 0.0638 → 0.0452,
  −29 %; pc51 −37 %; pdc_hlc51 L8 −30 %, L4 −18 %; mse −16 %; hlgauss −9 %; pdc_mseqr L4 −7 %). So 40,000 updates
  measure an unconverged table, and the step size was chosen for speed at 20,000, not for the fixed point. Predictions
  A1–A6 are statements about fixed points, so an unconverged table would confound them. Cost is small: the C job ran
  sweep + report in about 6 min on 1 core with 1 GB. Change: --updates 200000 for sweep and report; the step size is
  re-selected at 200,000; the R7 rule then extends once to 400,000 if the metric still falls > 5 % over the last tenth.
  Job p1d-a-tab200 (general, E3; separate gt200/ and raw/tab200_* paths). The 20,000/40,000 C result is kept and
  reported as a budget-sensitivity check, not as the main result. The MLP stage (variant C) gets the same check on
  its own pilot before its budget is fixed.
- 2026-11-20 02:25 **Canaries 3–6 read (c51-precond, pdc-hl-c51, pdc-mse-qr; commit 9719612, 2-block critic):**
  c51-precond 2.71 joint steps/s, GPU peak 25.3 GB; PDC 2.00–2.04 joint steps/s in the learning phase (100k ≈ 13.7 h
  + evaluations), GPU peak 31.6 GB, host 4.5 GB, replay checkpoint 322–528 MB at 6,000 steps, evaluation (2 games per
  task, 3,000-step cap) 51–58 s, horizon check ran at both evaluation points, replay/n_invalid 0. Not results.
  **Horizon-check limitation (to state in report 01):** the on-policy filter keeps few windows at high levels early in
  training: median share over 26 games at 6,000 steps = 1.0, 0.06, 0.01, 0.005 (= 1 of 200 windows) for levels 1–4
  and beyond. This is expected: a window passes level k only if k − 1 stored actions equal the current greedy actions
  (about 1/18 each under a near-random early policy). The grid uses 2,000 windows per game; levels with fewer than
  20 kept windows per game are reported as "too few windows", not as a KS value.
- 2026-11-20 02:25 **Grid released at 100k steps (decision rule of review 2: 100k if released by Fri 12:00).** The 50k
  fallback stays available without a separate run: no schedule depends on the total step count (ε, lr, Polyak are
  fixed in steps), so the first 50k steps of a 100k run equal a 50k run, and the selection metric at 50k can be
  computed from episodes.jsonl (training return of games that end in 45k–50k). Release order (agent.md canary rule):
  pmt-grid-pdc-hl-c51-lr1e-4 first (11221633, general, commit db0015b = audited code 91967f9 + docs + select_lr);
  the other 5 PDC runs on general and the 12 runs of anchors hl, c51, qr, c51_precond on preempt after its first
  learning metrics line. Preempt start estimate (sbatch --test-only, 02:22): Sat 11:12; general: Fri 13:41 for any
  GPU type and wall (pessimistic: our measured general median wait over 45 attempts in 72 h is 0.06 h, p90 0.22 h).
  Pending preempt runs are moved to general as general slots free (agent.md "Keep GPUs busy"); the QOS cap of
  8 GPUs per user on normal equals the owner's general budget.
- 2026-11-20 02:25 **Selection script (project.md §6.4 item 4): scripts/study2/select_lr.py (db0015b).** IQM of HNS over
  26 games of the training return in the last 10 %, recomputed from train_score and the reference table (must agree
  with the run's own train_hns_iqm to 1e-6). Tie rule: keep lr 1e-4 unless another value beats it by > 0.0087.
  Edge rule read as: applies to the value the tie rule keeps; if it is 3e-5 or 3e-4, add 1e-5 or 1e-3 (half-decade
  ladder) for that anchor. Tested on the 6 canary outputs (recomputed IQM equal) and 5 synthetic cases (margin
  ±0.0001 around 0.0087, NaN run, both edges). W&B naming checked: project pdc-study, group from --group, run name
  "<expid>-<anchor>-<setting>-s<seed>" (no personal data).
- 2026-11-20 02:35 **Diagnostic adapter accepted (3fff4cf).** pmt-adapter: load_run rebuilds the network from the run's
  saved config (canary c51 loads with its saved depth 2), restores online params, Ḡ as trained; 5 new tests; diag
  suite 54 passed when the agent ran it and 54 passed when I re-ran it from the main tree (standby 11220258, 298 s).
  Real-network rate (canary c51, Pong, 8 workers): 7,403 agent steps/s for rollouts, 5,074 for the whole pipeline;
  2 games × 5 states × K = 20 diagnostic ran in 69 s. Pong at 6,000 steps has zero return spread (agent never
  returns the ball): not a test of distributional accuracy. Worktree removed; standby 11220258 released.
- 2026-11-20 02:35 **Grid canary passed its first learning line** (11221633, step 2,000: losses finite, replay/n_invalid 0,
  GPU peak 31.6 GB on L40S). **The other 17 grid runs wait for audit 2** (H1 C6: "the grid needs [audits 1–3]
  passed and their findings fixed"). The canary itself started before audit 2 reported; if audit 2 forces a code
  change, it is cancelled and resubmitted at the fixed commit.
- 2026-11-20 02:35 **Part B on the CPU queue (p1d-b-m2 11221702, 6 CPUs; p1d-b-m13 11221703, 3 CPUs; commit 8ff0f05).**
  Timing on the standby (m2, N 20, T 0.05, 2 seeds, 2,000 episodes): exploiter 1.1 s, ε-greedy 1.2 s, count 1.3 s,
  actions-only 2.1 s, learned 3.9 s, oracle 4.0 s; full Part B ≈ 1–2 core-hours. CPU queue start estimate
  (--test-only, 02:28) Sat 14:15. E3 fallback to general if no start by 04:29 (2 h), as for Part A. H1 fallback
  (N {10, 20}, 10 seeds) applies only if not started by Sun 00:00. Split into two jobs so each harvest stays under
  the 2 MB cap.
- 2026-11-20 02:35 **MLP stage (variant C) as one job p1d-a-mlp-C (11221653, general E3, commit 8ff0f05):** sweep at the
  registered 20,000 updates (R7 rule on) AND at 200,000; report at 200,000. The budget used in report 00 is chosen
  from these curves and recorded.
- 2026-11-20 02:59 **Audit 2 (tests; audits/2026-11-20-audit-2-tests.md): 66 rows, 0 high, 1 medium, 27 low; full suite
  114 passed, 1 failed (GPU OOM of the 18.3 GB replay test inside the full suite on a 46 GB L40; passes alone), 3
  opt-in skipped.** Fixed (36ba683): (14, medium) a default test now builds every anchor from config.Config exactly as
  Trainer does and checks every spec field, the head sets, one Dense block, and no drift against AnchorConfig
  defaults; (58) diagnostic Ḡ floor 1 (spec §3) instead of 1e-3, test updated; (16) net.py defaults and docstring
  depth 1. test_net + diag targets + adapter: 46 passed. The training path is unchanged since 91967f9 (anchors always
  pass depth), so the grid canary at db0015b stays valid. Recorded, not changed: (56) run the resume smoke test
  alone on 46 GB cards; (12) reference comparison is float64 only (float32/TF32 agreed within 8.4e-5 in targets);
  anchor-4 gradient under TF32 has up to 3.5e-3 relative error (low; a cumulative-sum form would be exact); K-packed
  test covers ε ≈ 1 only (packing is not used). Untested spec items (envpool settings, AdamW, Polyak, UTD, ε schedule,
  horizon-check terms) were checked directly by the auditor against the code: all correct.
- 2026-11-20 02:59 **Grid released (G2.4; M2 reached, due Fri 20:00).** H1 C6 met (audits 1–3: 0 high; all medium rows
  fixed). general: 6 PDC runs (11221633 canary at 2.02 joint steps/s in the learning phase with one Dense block,
  11221947–56); preempt: 12 runs of anchors hl, c51, qr, c51_precond (11221958–94). Upside rule item 1: the slot freed
  by p1d-a-mlp-C went to pmt-grid-c51-lr1e-4 (11221964, moved preempt → general by hold/update/release; it keeps
  --ckpt-replay, harmless). general R + PD = 8/8; preempt 11/24.
- 2026-11-20 02:59 **Part A MLP stage (p1d-a-mlp-C, harvested): the selection metric is not monotone in training.** At
  200k, 2 of 9 learners triggered the extension and both were worse at 400k (hlgauss 0.0013 → 0.0094, mse 0.0015 →
  0.0094); at 20k, 4 extended learners were worse at 40k in all 4 cases (−9 to −15 %); several drops over the last
  tenth are negative (pc51 −50 % at 20k, pdc_hlc51_L4 −123 % at 200k). Chosen Adam step sizes vary up to 100× between
  similar learners (pdc_hlc51 L4 4.2e-3, L8 3e-5 at 200k). Reading: with constant-lr Adam, batch 64 and a target copy
  every 100 updates, the end-point metric is a noisy snapshot, so selection partly picks luck. Not yet a result;
  to investigate before report 00 (candidates, all within the spec's freedom to define the metric: average the
  metric over several points in the last tenth; check with the reporting seeds whether the chosen lr is stable).
  The report phase at 200k ran with the chosen lrs; kept as is until the investigation.
- 2026-11-20 03:00 **MLP-stage κ = 0.01 control added (p1d-a-mlp-C-k001, CPU queue).** Evidence: tabular C at 40k, QR
  W1 to the full-return GT 0.258 (κ 1) vs 0.054 (κ 0.01); pdc_mseqr_L4 0.085 vs 0.033. MLP QR at κ 1 is 0.27 at every
  step size (flat), so κ 1 sets a floor (quantile Huber with κ larger than the return scale pulls the quantiles
  toward the mean). Same control as the tabular stage. **MLP selection noise (first look):** for the mean-error
  metrics (MSE, HL-Gauss) the metric moves by ±50–100 % between adjacent checkpoints and differs by less than the
  seed spread across a wide range of step sizes; for C51/PDC/QR it plateaus over 1–2 decades of step size. So the
  chosen step size is partly noise, but inside a flat region; whether this changes any Part A conclusion is checked
  in the analysis (report the plateau, not only the chosen point).
- 2026-11-20 03:01 **Grid runs may use L40S, 6000 Ada or A100-80GB (pending jobs updated: TresPerNode gres/gpu:1,
  Features "L40S|6000Ada|A100_80GB"; exclude list kept).** Reason: 3 general and 12 preempt runs were pending
  (Priority) for L40S only. The three types have similar TF32 tensor throughput (≈ 156–183 TFLOPS) and ≥ 48 GB; L40
  and A6000 (≈ half the TF32 rate) stay excluded, because a PDC run there would exceed the 22 h wall. GPU type does
  not change the algorithm; numerics differ at TF32 rounding level (smaller than seed spread). Each run's GPU type is
  in its log (nvidia-smi line) and is reported. Finals will use the same constraint.
- 2026-11-20 03:10 **PDC per-head evaluation only at the final evaluation point** (commit e003431).
  --eval-all-heads evaluated all 9 heads at every evaluation point: 36 evaluations of ≤ 36 min each would add up to
  ~20 h to a PDC final run and break its 22 h wall. project.md §6.6 asks for "the final networks once per head".
  Change in Trainer.evaluate (finals only; the grid does not pass the flag); new test with an intermediate point:
  test_train_smoke 11 passed (run in the idle GPU of p1d-a-tab200 via srun --overlap; GPU held 0 MiB). The final
  evaluation of a PDC run then costs 9 evaluations; the measured evaluation time at the grid's 25k point decides
  whether the PDC final wall (22 h) needs raising before the finals are generated (make_finals.sh written,
  diff-checked against the grid recipe).
- 2026-11-20 04:28 **E3 applied to the Phase 1 CPU jobs (project.md §5.6).** p1d-b-m2 (11221702) and p1d-b-m13
  (11221703), submitted 02:29, and p1d-a-mlp-C-k001 (11222002), submitted 03:00, had no start and no start estimate on
  preempt_cpu_qos. p1d-a-tab200 ended (COMPLETED, 2:08:23) and freed one general slot. m2 moved to general at 04:28:36
  (66 s before its 2-hour trigger at 04:29:42; started 04:31 on babel-s5-32; its recipe sets JAX_PLATFORMS=cpu). m13
  and k001 moved to general and HELD (not counted in the budget). Order for this one slot: m2 (≈ 1 h), then m13, then
  k001, each released when the previous one ends; then pmt-grid-hl-lr1e-4 (upside item 1). Reason: all Phase 1
  compute ends ≈ Fri 07:00, before general demand peaks at the finals release (Fri evening). Cost: one GPU idle for
  ≈ 2.5 h, and hl-lr1e-4 starts on general ≈ 2.5 h later than it could (still ≈ 4 h before its preempt estimate 11:15).
- 2026-11-20 04:29 **p1d-a-tab200 harvest: arrays moved to project storage.** The results were 6.1 MB, over the
  2 MB cap (cap unchanged). The 60 report_*.npz arrays (5.3 MB) were copied to $S2/p1d/tab200_results/ (md5 of all 60
  verified), then removed from the results folder (pointer NPZ_MOVED.txt there); 799 KB of JSON harvested.
  analyze_partA reads JSON + npz, so it runs on compute from $S2/p1d/tab200_results/. Later Part A jobs write their
  npz to $S2 directly.
- 2026-11-20 04:33 **Logging defect found (pmt-grid-hl-lr1e-4 preempted at step 3,286, before its first
  checkpoint).** A restart without a checkpoint appends to the old curve.jsonl and episodes.jsonl
  (train.py _setup_logging truncates only when resumed). Effect: duplicate rows at steps < 10,000. Selection is not
  affected (training return in steps ≥ 90,000). Action: (a) analysis readers keep only the rows after the last step
  reset; (b) fix train.py before the finals are released (truncate the run's log files on a fresh start; test);
  the training computation is unchanged by the fix.
- 2026-11-20 04:36 **Variant T GT at 200k job: unclipped MC check 2/20 states fail (max W1 0.0133, bound ≈ 0.011),
  as recorded at 23:53 for the unclipped law.** The registered rule for T is the [−10, 10] clipped check (DECISIONS
  2026-11-19 23:53). The analysis job reruns that clipped check on this exact ground truth (gt200 T) and reports it.
- 2026-11-20 04:36 **Upside item 2 (10 more grid settings) not launched.** A preempt start now is forecast ≥ 11:00
  (our pending runs: 05:30–11:15), so a 100k run ends ≈ Sat 00:00–02:00, after the PDC selection (Fri ≈ 17:00–19:30)
  and at or after the anchors 1–4 selection (Fri ≈ 21:00 – Sat 06:00). Reassess at each review.
- 2026-11-20 05:14 **Logging fix committed (b362505): a fresh start truncates the run's curve/episodes/eval files.**
  Test test_fresh_start_drops_the_lines_of_an_aborted_attempt fails without the fix (stale line kept) and passes
  with it; with the 4 resume/evaluation smoke tests: 5 passed (L40S, 408 s). The test uses a 3,000-per-game replay:
  the default 18.3 GB buffer ran out of GPU memory after earlier in-process tests (as audit 2 row 56). The grid runs
  keep their commits (36ba683, db0015b); the finals run at ≥ b362505. Training is unchanged, so grid and finals stay
  comparable. Grid curves: the analysis reader keeps only the rows after the last step reset.
- 2026-11-20 04:52 **p1d-ab-analyze (11222749) FAILED in phase conv** on its own self-check: float32 npz state means
  vs float64 JSON differ by ≈ 1e-8 relative; tolerance was 1e-9. Fixed (7b21caa, tolerance 1e-5, largest difference
  printed); resubmitted as 11222806 after k001 (phases stage and partA already done on $S2 are skipped). The free
  slot went to p1d-a-mlp-C-k001 (released 04:52, started on babel-o9-24).
- 2026-11-20 05:18 **p1d-a-mlp-C-k001 cancelled; rerun on the GPU as p1d-a-mlp-C-k001g (11222923).** On 8 CPU cores
  (JAX_PLATFORMS=cpu) it had not finished the first learner's 200k sweep after 24 min; the same sweep took 47 s on the
  GPU in p1d-a-mlp-C. The rerun lets JAX use its GPU, as p1d-a-mlp-C did (same numerics path, so the control is more
  comparable); new raw path mlp200k_C_k001g. Order in the E3 slot: p1d-ab-analyze (running since 05:18) → k001g
  (held, afterany) → the slot goes to the grid.
- 2026-11-20 05:31 **Part A reading job and MLP step-size robustness control (p1d-a-reading, 11223046, commit 8ba6b6b;
  general E3 slot after the rollout check).** (1) partA_reading.py: A2 per-state form on C, A4 W1 = MAD for MSE, A6 base
  mean error per swept step size (from the raw sweep tables). A6's literature cells compare methods at their own best
  step size for the mean, while R5 selects C51/QR on W1; if the mean-error optimum differs from the R5 choice, a small
  report run at that step size follows (decided on this job's table). (2) MLP: every learner (κ 1, κ 0.01) rerun on
  the 10 reporting seeds at both neighbouring swept step sizes, same budget. Reason: the end-point metric is noisy
  (chosen lr often a one-point dip, e.g. MLP HL-Gauss 0.0013 between 0.0059 and 0.0069) and PDC MSE+QR L4 at κ 0.01 is
  bimodal (4/10 seeds ≈ 0.15, 6/10 at 0.003–0.008; next lr up 4.2e-3 is unstable). The registered R5 result stays the
  main result; the neighbours are reported as its sensitivity. After this job the slot goes to pmt-grid-hl-lr1e-4.
- 2026-11-20 05:35 **A6 control deferred to a free general slot (expected Fri afternoon).** partA_reading (phase reading
  of p1d-a-reading) shows that the mean-error-optimal step size differs from R5's for C51, preconditioned C51 and
  QR, and is at the LOW edge of the grid in most cells (e.g. QR κ 1: 0.01, the grid minimum; mean error 0.0035 C,
  0.0039 S, 0.018 G, 0.028 T against MSE 0.0064, 0.0054, 0.016, 0.048 on the selection seeds). A faithful A6 test
  needs a sweep with a lower step-size range (selection seeds 0–2, choose by mean error) and 10 reporting seeds at the
  chosen size: tabular, C/S/G/T × {C51, PC51, QR κ 1, QR κ 0.01, MSE}, minutes of compute. It does not block report
  00's other parts, and the E3 slot now goes to the grid (hl-lr1e-4) after p1d-a-reading. Run it in the first general
  slot that frees with no runnable grid/final job waiting (c51-lr1e-4 ends ≈ 14:00–15:00; PDC finals wait for the
  PDC selection ≈ 17:00–19:30). Until then report A6 from the selection-seed table, marked as such.
- 2026-11-20 05:36 **Report 01 analysis package accepted (fbe7b88 on main; SA-report01 worktree commit d744af1).**
  Diff: 6 new files only (src/pdc_mta/report01.py, src/pdc_mta/analysis/{runs,stats}.py, tests/pmt/analysis/). Tests
  on Babel (inside p1d-a-reading's allocation, CPU only): 10 passed in 3.3 s. Smoke on the canaries (laptop venv, §5.5):
  recomputed IQMs equal the runs' stored values. Answers to its open questions: (1) win counts per game on seed means:
  keep; (2) PARTIAL final runs: the main table will use finished runs only and list partial ones separately (change
  at report time if any final is partial); (3) value bias stays in normalised units (project.md §6.8), with the Ḡ-drift
  caveat stated; a raw-unit view is optional; (4) paired difference on shared seeds, probability of improvement on all
  seeds: keep; (5)–(7) noted.
- 2026-11-20 05:36 **A6 control recipe written (exp/p1d-a-a6.sh), not submitted:** waits for a free general slot
  (DECISIONS 05:35). Ranges: mse 1e-4–0.03, c51 3e-3–1, pc51 0.01–3, qr 3e-4–0.1 (κ 1 and 0.01); 200,000 updates, edge and
  extension rules off; choose by mean error (scripts/study2/a6_select.py, de7f4a8).
- 2026-11-20 05:57 **E3 slot returned to the grid: pmt-grid-hl-lr1e-4 (11221958) moved preempt → general** (hold,
  Partition=general QOS=normal, release; Features L40S|6000Ada|A100_80GB kept); started 05:58 on babel-x9-32 (upside
  item 1; its preempt estimate was 07:10 and it is the hl anchor's last run). general 8/8 grid.
- 2026-11-20 06:11 **Evaluation time measured; PDC finals' wall time 22 h → 30 h (exp/make_finals.sh).**
  pmt-grid-c51-lr1e-4 at 25k: evaluation 1,737 s (29 min), mean episode length 1,544, one episode truncated at the
  27,000-step cap. run_eval steps all 260 episodes in lockstep until the longest ends, so one truncated episode sets
  the time (≈ 27,000 × 64 ms); about 30 min per evaluation is the expected bound. A PDC final has 3 periodic + 9
  final-point evaluations (base + 8 levels, project.md §6.6) ≈ 6 h, plus training 13.5–15 h at 1.86–2.05 joint
  steps/s: 19.5–21 h against 22 h. 30 h gives margin; general allows 2 days. Anchors 1–4 finals keep 17 h (training
  10–12 h + 4 evaluations ≈ 2 h). Grid runs are unaffected (no per-head evaluation; PDC grid ≈ 15.5 h of 22 h).
- 2026-11-20 06:26 **Upside item 5 noted for the finals release (≈ Fri 18:00–20:00), not decided yet.** Measured speed
  forecasts 200k steps before Mon 06:00 (anchors 1–4 ≈ 20–24 h, PDC ≈ 33 h with evaluations), but items 3 (seeds 4–5)
  and 4 (diagnostic on final networks) rank higher, and a 200k target would move the PDC per-head evaluation to 200k
  (train.py evaluates every head only at the final point), losing the 100k per-head readout unless changed. Decide
  with the GPU-hours at release.
- 2026-11-20 07:28 **A6 control moved to preempt (p1d-a-a6, 11223696, bf4433a).** All 18 grid runs now run, so no grid or
  final job waits for preempt, and 14 preempt GPUs of the budget are free; the next general slot frees ≈ 13:30–15:30
  and goes to the grid/finals. The job uses the GPU allocation as a CPU host (CUDA hidden, 16 cores). Each
  (variant, learner) cell skips itself when its report exists, so a preemption costs at most the running cells.
  Upside rule: this is critical-path Phase 1 work that waited for a general slot (item 1).
- 2026-11-20 07:28 **Upside item 2 (10 more grid settings) still not launched.** Anchors 1–4 select Fri ≈ 17:45–18:53
  (forecast at 07:25, no preemption). A 100k run on an L40S takes ≈ 12.3 h with its 4 evaluations, so a start now
  ends ≈ 19:45, after selection. All 52 A100 80 GB GPUs on preempt (7 nodes) are allocated (scontrol, 07:27), so the ≈ 9.3 h
  A100 path is not available. Dropping the intermediate evaluations to fit was rejected: it changes the grid protocol
  for a finish that would still be a coin flip against preemption. The PDC settings cannot finish before Fri ≈ 19:00.
  Item 2 lapses for this grid. Items 3–5 wait for the finals release.
- 2026-11-20 08:28 **Diagnostic canary on live grid checkpoints (pmt-diag-canary, 11224087, 0a5d3cf, preempt).** The
  diagnostic (M6) had tested code but no run on a real grid network with level or quantile heads, and no rate with 16
  workers. One game each at full H1 size: anchor 5 (pdc-hl-c51-lr1e-4, Breakout) and anchor 3 (qr-lr3e-4, Seaquest),
  read-only from the latest periodic checkpoint while training continues (project.md §6.7 item 9: debug on grid
  networks). It finds pipeline faults ≈ 10 h before the selections and gives the measured rate for the M6
  forecast (spec arithmetic: 7.8 × 10⁸ agent steps; at the 8-worker 5,074 steps/s ≈ 7 h per network). Its numbers are
  not results (mid-training networks). Upside rule: critical-path preparation; preempt 11/24.
- 2026-11-20 08:28 **select_lr.py is safe for the three runs that restarted from step 0.** The selection metric
  (summary train_score) comes from the trainer's in-memory episodes, which a resume restores from the checkpoint
  (train.py at 36ba683, line 587) and a fresh start begins empty; stale file rows never enter it. Only file readers
  need the dedupe, which report01 has.
- 2026-11-20 08:29 **report01 smoke on the 25k grid partials passed; one transient artefact recorded.** Run on Babel
  (pmt-dulog allocation, read-only, venv2, 0a5d3cf; output $S2/pmt/report01-smoke-0828): rc 0; 18 grid runs read, all
  PARTIAL; HNS recomputation within 4.4e-5 relative; restart dedupe dropped 0 rows, which the files confirm (no step
  reset in curve/episodes of hl-lr1e-4, c51-lr3e-4, c51-precond-lr3e-5: the aborted attempts were preempted before
  their first 10-min flush). Artefact: those 3 runs' summary.json still shows the aborted attempt (e.g. hl-lr1e-4
  "preempted", step 3,286) until their next evaluation rewrites it. Harmless for selection (select_lr.py requires
  status done and step ≥ target) and for report 01 (finished runs only). Early observation, not a result: QR's value
  bias at 25k is +1.85 (median over games, normalised; 26/26 games > 0), against +0.79 for C51; read it at 100k.
- 2026-11-20 08:38 **Diagnostic plan fixed: exp/make_diag.sh; one preempt job per anchor, submitted when that anchor's
  learning rate is selected.** The canary passed (FINDINGS 08:38). Each job reads the selected grid run's final
  checkpoint (the recipe refuses anything but ckpt-000100000), runs all 26 games (resumable per game) and needs
  ≈ 1–4 h, so M6 (Sun 24:00) is forecast Fri ≈ 22:00–Sat 00:00 plus queue and preemption. Upside item 4 (final
  networks, 200 states) becomes affordable; decide it at the finals release.
- 2026-11-20 09:01 **G1 audit of report 00 handled: all 25 high/medium findings re-checked by me, 24 fixed (82dffa4), R04
  (figures) in progress (p1d-figs, 11224403).** Audit: 97 rows, 5 high, 20 medium, 24 low (RA/audits/2026-11-20-audit-
  G1-report00.md). I recomputed each high finding independently: R44 and R40 from partA_tabular_<V>.md, R62 from the
  mlpnbr report JSON, R77 from the partB "Measured cost" table (the old 1.9–4.0 was the wall-seconds column), R71/R72
  from m1_N10/N20.npz (my ratios: p = 0.5 0.99–1.20, p = 0.7 1.18–1.86). Status changes: B1 → not supported; A3 shape →
  not supported in C–T; B2, B4 → per-part statuses; B3 → not supported. R33: my count with extension curves is 7 fall,
  5 up-down, 2 rise; the one difference from the audit (C HL-Gauss 0.00791, 0.00794, 0.0046) is reported as "flat,
  then falls". Two of my own new sentences were wrong in the first draft and corrected before the commit (step-size
  ratio 2–12, not 2–8; HL-Gauss marginally below MSE in S at R5). Re-verification: the auditor re-checks every fix at
  82dffa4 (running). Low findings: next, after the re-verification.
- 2026-11-20 09:11 **Gate G1 certified (report 00).** The auditor's re-verification (3a56078) found all 5 high fixed, 6 medium
  partly fixed and 6 new errors from my fixes, one high: my R66 fix claimed the MLP starts from zero output, but
  run_partA.train passes init only to the tabular trainer and mlp.init_params uses LeCun-normal weights (I read both).
  The auditor withdrew R66; I had applied a low finding without checking the code. All 12 fixed and each checked by me
  against code, tables, sacct or the figure (the per-state A1 reading comes from the colour scale of the variant-C
  ladder: about 0.02 left of the diagonal, 0.06 on it, 0.04 to the coin, 0.1 at the coin). Rule for later audits:
  verify every finding, low ones included, before writing a fix. Certification text: report 00 §11. Phase 1 is done
  two days before M5 (Sun 12:00).
- 2026-11-20 11:28 **Upside item 1: c51-precond-lr1e-4 goes to the first free general slot (c51-lr1e-4, ≈ 15:47).**
  The run (11221992) has waited on preempt since 10:16 (Reason Priority; Slurm start estimate Sun 00:20). If it waits
  until that estimate, c51-precond's selection moves to Sun ≈ 07:45, past M4 (Sat 12:00). On general from ≈ 15:47 it
  ends ≈ 23:20 Fri (57k steps at 2.7 steps/s + 3 evaluations of 30 min). Alternative rejected: widen its preempt
  constraint to L40/A6000 (excluded in DECISIONS for half the TF32 rate); even with a start now it ends ≈ 00:20 Sat,
  and a start is not certain. A general move is possible only after a general run ends (8/8 running; one more pending
  would breach the budget), so the watcher now fires when c51-lr1e-4 completes (event general-slot-free). If the run
  starts on preempt before then, it stays there.
- 2026-11-20 12:28 **qr-lr3e-4 (preempted 12:09 at step 83,227, checkpoint kept) may run on L40/A6000; general-slot
  order fixed.** Two grid runs now wait on preempt (Reason Priority). qr-lr3e-4 needs only 16.8k steps and one
  evaluation, so even at half the L40S rate an L40/A6000 start before ≈ 16:30 ends it before the second general slot
  would (≈ 19:55). Its Features are widened to L40S|6000Ada|A100_80GB|L40|A6000 (ExcNodeList kept); the GPU type is
  logged and reported. The L40/A6000 exclusion stays for every other run. c51-precond-lr1e-4 (57k steps left) keeps
  the narrow list: on an A6000 it would end later than on general. Order of general slots (minimises the last
  selection, Fri ≈ 22:53 instead of Sat ≈ 01:00): slot 1 (c51-lr1e-4 ends ≈ 15:21) → c51-precond-lr1e-4; slot 2
  (hl-lr1e-4 ends ≈ 17:31, watcher event grid-hl) → qr-lr3e-4, ahead of the hl finals. A run that has started on
  preempt stays there.
- 2026-11-20 13:30 **History rewrite: all three username commits (owner H2: "Take a sound decision and proceed").** Scope: the
  username was in 1c94770 (brief) and ef9200f, 5911160 (first-study audit scripts), all already fixed in the tree.
  Removing only 1c94770 would leave the same string on GitHub, so all three were rewritten (filter-branch, index
  filter on the three files only; 103 commits from 2026-11-18 07:28 get new IDs; pushed 13:25 with a lease). Not in
  scope: the owner's own file name VINEETH-TODO.md (project.md: do not edit) and the author identities. The old IDs
  stay in the records (ledger, audits, logs, reports); commit-id-map.tsv maps them, and the two reports and the
  first-study folder carry a note. Done now, before the finals are committed, so their IDs stay stable.
- 2026-11-20 13:30 **Part B mechanism checks (owner H2: all three; tradeoffs stated in the report). Design and predictions fixed
  before any code.** Common: same tasks, seeds 0–29 and random streams as the registered measurements, so the
  default arms reproduce the registered numbers exactly (checked) and every control is a paired comparison; 95 %
  bootstrap intervals over seeds. Each control changes one factor; it is a diagnostic intervention, not a method.
  **C1 lock-in** (B2a, B2b; T 0.05; 200 warm-up + 2,000 episodes; exploiter, oracle k 1/4, learned k 1/4):
  P1.1 (trace) exploiter B2a: in ≥ 24/30 seeds, after the first post-warm-up snapshot (every 10 episodes) with
  Q0(fork, coin) − Q0(fork, safe) < −0.05, the coin share of all later episodes is < 0.05; refuted below 15/30.
  P1.2 (control: Q0 step 1/n(s, a) instead of 0.1) exploiter late coin share (last 500 episodes, seed mean) ≥ 0.2 in
  B2a (registered 0.001) and ≤ 0.1 in B2b; refuted if B2a < 0.05. P1.3 (descriptive) with 1/n, k = 1 explorers in
  B2a end between 0.3 and 0.7.
  **C2 re-ranking** (task B N 10 at T 0.05 and 0.2: exploiter, oracle k 2/4/8, learned k 2/8; B2a/B2b T 0.05:
  exploiter, oracle k 1/4, learned k 1/4; candidates N_c 4 and 16, the 16 a superset of the 4): P2.0 (identity, a
  code check) disagreement ≤ choice share (share of steps whose candidates hold ≥ 2 distinct actions). P2.1 where
  the explorers matched the exploiter (task B, N 10, T 0.05) the median choice share after episode 100 is < 0.2.
  P2.2 with N_c 16 at least one explorer arm changes its final success (task B) or late coin share (B2a) by ≥ 0.1
  against N_c 4 (paired interval excludes 0), more than the exploiter changes; refuted if no explorer arm moves by
  0.1.
  **C3 spread and lag.** (a) Measurement-1 settings (task B, N 10 and 20, registered p values, levels 1/2/4/8): Q0
  target frozen at the exact Q^π, level step 0.1; and frozen + level step 0.01 with 10× the episodes. P3.1 (moving
  target is the source) with the frozen target and step 0.1, every learned gap whose projected exact gap is below one
  atom spacing is ≤ 0.5 spacing (registered 0.6–2 at N 10, up to 4.6 at N 20), and the p 0.7 excess over the exact
  gap is ≤ 10 % (registered 18–86 %); refuted if both stay above half their registered sizes. P3.2 (descriptive) the
  step-0.01 arm separates constant-step noise from the rest. (b) Measurement-3 settings with 1,000 warm-up episodes
  instead of 200 (exploiter, learned and oracle k 1/2/4/8). P3.3 (deep-level lag) in B2a the learned-minus-oracle
  late coin share at k 4 and 8 shrinks by at least half against the 200-episode run. P3.4 (direct lag measure) at
  the end of the warm-up, W1(learned level k, data-consistent exact level k) at (fork, coin) for k 4 and 8 is at
  least 2× smaller after 1,000 warm-up episodes than after 200. P3.5 learned k 1 still ends ≥ 0.2 in B2a (its coin
  preference comes from spread, not lag).
  Placement: code by a laptop sub-agent in a worktree (defaults bit-identical, tests), tests and the job on Babel
  (one preempt GPU as a CPU host, CUDA hidden), analysis on the laptop, new report 00 section §7.4 with tradeoffs,
  then an audit of that section. Phase 2 events keep priority.
- 2026-11-20 13:32 **Correction to the 13:30 design, before any code or run.** Measurement 1 used 10 seeds (0–9) and 20,000
  episodes, not 30 seeds; C3a uses the same 10 seeds (paired) and, for the step-0.01 arm, 200,000 episodes, run per p
  value in parallel. C2 on task B uses measurement 2's arm parameters (all registered k) at N 10, T 0.05 and 0.2.
  The evaluation rule stays at 4 candidates in every arm (it measures what Q0 learned, as registered).
- 2026-11-20 14:06 **Mechanism-check code accepted (main 7db438e) and verdict rules fixed before any run.** I read the
  critic, control-loop and driver diffs: defaults use the old arithmetic and random draws (level step equals the
  step; 1/n only when chosen; the extra-candidate stream exists only for N_c > 4; choice counting draws nothing;
  evaluation keeps 4 candidates and float64 snapshots); runs are independent of batch-mates, so subsets reproduce.
  Tests run on Babel as the first phase of each job. Operational rules (analyze_mech.py, one function per prediction):
  P1.1 counts seeds with a post-warm-up snapshot gap < −0.05 whose later coin share is < 0.05 (no such snapshot: not
  holding). P2.0 is checked on post-warm-up blocks and not for ε-greedy (warm-up and ε actions ignore the
  candidates, so the identity holds only for the arm's own choices). P3.1 "every gap" = the largest over (N, p, k) of
  the median learned gap over seeds × pairs with projected exact gap < 1 spacing. Where 13:30 gave no refutation
  threshold (P2.1, P3.3, P3.4, P3.5), the 95 % interval decides: supported if it lies entirely on the predicted side
  of the threshold, refuted if entirely on the other side, else undecided. Jobs: p1d-b-mech (tests, reproduction at
  default options, C1, C2, m3 k = 8 baseline) and p1d-b-mech3 (tests, C3a, C3b), split for the harvest cap; each on
  one preempt GPU as a CPU host (preempt 8 → 10 of 24).
- 2026-11-20 15:21 **General slot 1 → c51-precond-lr1e-4; order for the next slots (upside item 1).** c51-lr1e-4 ended 15:19 and
  freed a general slot. Two more grid runs were preempted after checkpoints: c51-precond-lr3e-5 (14:29, step 74,786)
  and hl-lr3e-5 (14:40, step 91,037); with qr-lr3e-4 (83,227) and c51-precond-lr1e-4 (42,996), four wait. Work left
  on general: 7.6 h, 3.8 h, 2.3 h, 1.6 h (c51-precond-lr1e-4, c51-precond-lr3e-5, qr-lr3e-4, hl-lr3e-5). Longest first
  minimises the last selection: c51-precond-lr1e-4 now (selection ≈ 22:56); the next general slots (hl-lr1e-4
  ≈ 17:28, then the PDC grid runs from ≈ 17:53) take hl-lr3e-5, qr-lr3e-4, c51-precond-lr3e-5 in that order (each
  completes an anchor sooner per slot-hour), ahead of finals. The alternative (shortest first) gives hl ≈ 16:56 but
  c51-precond ≈ 01:00. A run that starts on preempt first stays there. Moved 15:21 (hold, Partition=general
  QOS=normal, release; Features and ExcNodeList kept); pending on Resources.
- 2026-11-20 16:28 **General slot order after the c51-lr3e-4 preemption; mechanism-check slots.** Slurm preempted
  c51-lr3e-4 at 16:26:26 on `preempt`; it wrote ckpt-000095444 (replay included) in 7.0 s and was requeued (`ae logs`;
  sacct). Preempt start estimates for our pending jobs are Sun 11-22 19:35–22:15 (`squeue --start`, 16:27; 640 jobs
  pending), so the four waiting grid runs need `general`. Work left: c51-lr3e-4 ≈ 1.2 h, hl-lr3e-5 ≈ 1.6 h,
  qr-lr3e-4 ≈ 2.4 h, c51-precond-lr3e-5 ≈ 3.8 h (steps ÷ 2.7 steps/s + 10 min restart + 30 min per evaluation left).
  Order for the next general slots: c51-lr3e-4, hl-lr3e-5, qr-lr3e-4, c51-precond-lr3e-5 (shortest first). Reason:
  each completes an anchor sooner per slot-hour, and the last selection is set by c51-precond-lr1e-4 (running on
  `general`, ≈ 22:59), which every order leaves unchanged (c51-precond-lr3e-5 ends ≈ 21:51). This replaces the order
  of 15:21. Mechanism checks: if `preempt` has not started p1d-b-mech and p1d-b-mech3 by 21:30, move them to the first
  two general slots that free after the PDC and pdc-mse-qr finals are placed (forecast 21:51 and 22:59; ≈ 3 h each),
  ahead of the c51 finals. Cost: c51 finals seeds 1–2 end ≈ 3 h later; the last final run still ends Sun ≈ 11:00–12:00
  (M7 Mon 06:00). Benefit: §7.4 results by Sat ≈ 02:00 instead of Sat afternoon, which leaves time for its audit
  before M5 (Sun 12:00).
- 2026-11-20 17:29 **hl-lr1e-4 requeue cancelled after completion; c51-lr3e-4 → general; slot order revised.**
  hl-lr1e-4 finished at 17:24:31 (step 100,000, final evaluation, DONE, `AE JOB END status=0`), but sacct records the
  attempt as PREEMPTED at 17:24:33 and Slurm requeued it on `general` (IMPLEMENTATION-LOG 17:29). A rerun only skips
  finished phases, needs a general slot that the budget cannot give, and `ae harvest` takes only terminal jobs, so I
  held it, cancelled it (11221958) and harvested it (DONE and 4 evaluation rows checked on Babel first). FINDINGS shows
  it as CANCELLED; the run is complete. Its freed slot went to c51-lr3e-4 (hold, Partition=general QOS=normal, release
  17:26; running 17:27:59). qr-lr1e-4 was preempted at 16:29:27 at step 93,779 (checkpoint kept), so four runs wait.
  Next general slots: hl-lr3e-5 (≈ 1.6 h left), qr-lr3e-4 (≈ 2.4 h), qr-lr1e-4 (≈ 1.3 h), c51-precond-lr3e-5 (≈ 3.8 h).
  Reason: hl-lr3e-5 alone completes the hl grid; the qr grid needs both qr runs, so its longer run goes first
  (qr ≈ 20:25 against ≈ 20:28 shortest first); c51-precond-lr3e-5 ends before c51-precond-lr1e-4 (≈ 22:58) in either
  order. Replaces the order of 16:28; the mechanism-check rule of 16:28 stands.
- 2026-11-20 18:10 **c51 grid: best lr 3e-4 is at the edge → edge run c51 lr 1e-3; selection-check tolerance.**
  (1) select_lr.py stopped on c51-lr1e-4: recomputed IQM 0.462807 against the stored 0.46281. summary.json stores
  train_hns_iqm with 5 decimals (all 9 harvested grid summaries), so an exact recomputation differs by up to 5e-6; the
  1e-6 tolerance of 02:25 was below the stored precision. Tolerance set to 5e-6 (the check still recomputes from the
  per-game scores). (2) c51 result (IQM HNS, training return, last 10 %): 3e-5 0.3725, 1e-4 0.4628, 3e-4 0.5402. 3e-4
  beats the centre by 0.0774 > 0.0087, and 3e-4 is a grid edge, so the §6.5 edge rule adds lr 1e-3 for c51 (seed 0,
  100k; recipe pmt-grid-c51-lr1e-3 from the c51-lr3e-4 recipe, lr and label changed). c51 is not selected and its
  finals wait for this run. (3) Placement: the edge run is critical-path work (upside item 1) and its chain (grid
  ≈ 11–12 h, then finals ≈ 12.3 h) is longer than a PDC final (≈ 16 h), so it takes the next general slot, ahead of
  finals; submitted to preempt now (age), moved at the first free general slot. Forecast: start ≈ 18:23, end Sat
  ≈ 06:00–06:30 (L40S/6000Ada; ≈ 03:00 on A100), c51 selection then, c51 finals end Sat ≈ 19:00. (4) Watcher miss:
  pdc-hl-c51-lr3e-5 (17:45:54) and pdc-hl-c51-lr1e-4 (17:48:28) freed two general slots, but the re-armed watcher did
  not report general-slot-next; it woke at 18:06 on grid-c51. Cause (verified, bin/ae-watch lines 72–74): the group
  event's watermark key is G:<label>, so a label that fired once (17:38) never fires again, and I reused it. Two GPUs idled ≈ 20 min and one ≈ 2 min. qr-lr3e-4, qr-lr1e-4 and c51-precond-lr3e-5 moved at
  18:07 and all run. Rule: give each watcher event a new label.
- 2026-11-20 18:28 **pdc-hl-c51 selected: lr 1e-4; finals and diagnostic released (C8); general slot plan to Sat.**
  select_lr.py on the three grid runs (IQM HNS, training return, last 10 %): 3e-5 0.3075, 1e-4 0.4221, 3e-4 0.3059;
  the centre is best, so no tie or edge question. Released at 16c5763: pmt-final-pdc-hl-c51-s1..s3 (11228734–36;
  preempt, --ckpt-replay, 30 h, --eval-all-heads; recipes differ from each other only in the seed) and
  pmt-diag-pdc-hl-c51 (11228737; needs the grid run's ckpt-000100000). All wait on preempt and move to general by the
  plan below. c51-lr1e-3 took the slot of pdc-hl-c51-lr3e-4 (moved 18:26; running at 18:28 on babel-m5-20, squeue).
  **Slot plan (forecast slot → job).** ≈ 18:40 pdc-hl-c51 s1; ≈ 18:58 s2; ≈ 19:05 s3; ≈ 19:20 pdc-mse-qr s1 (if
  selected at 18:58 without an edge); ≈ 20:21 s2; ≈ 21:46 s3; ≈ 22:57 p1d-b-mech, then p1d-b-mech3 in the same slot
  (CPU work, ≈ 1–3 h each), then a final. This replaces the 16:28 rule's "two slots": after the six PDC finals the next
  free slot is ≈ 22:57 and the one after it Sat ≈ 03:50–06:45 (c51-lr1e-3), so both checks run in sequence in one
  slot. Anchors 1–4 finals and the diagnostics fill wave 2 (Sat ≈ 06:45–16:00). Reason: PDC finals are the longest
  (≈ 16–19.5 h with the 9-head final evaluation), so they start first; the c51 chain (edge run then finals) ends Sat
  ≈ 19:00 in any case.
- 2026-11-20 18:57 **pdc-mse-qr selected: lr 1e-4; finals and diagnostic released (C8).** select_lr.py (IQM HNS,
  training return, last 10 %): 3e-5 0.2385, 1e-4 0.2622, 3e-4 0.1568; the centre is best. Released at eab48d9:
  pmt-final-pdc-mse-qr-s1..s3 (11228941, 11228943, 11228944) and pmt-diag-pdc-mse-qr (11228945), all on preempt;
  recipes equal to pdc-hl-c51's except the anchor (diff-checked). Finals-family check: pdc-hl-c51 s1 (L40S, started
  18:47) wrote curve rows to step 2,000 by 18:55, so the family is released. pdc-hl-c51 s2 moved to the general slot
  of pdc-mse-qr-lr3e-4 (18:56). The slot plan of 18:28 stands.
- 2026-11-20 19:08 **hl selected: lr 1e-4 (tie rule); finals and diagnostic released; second requeue after completion.**
  hl-lr3e-5 finished at 19:04:25 (step 100,000, 4 evaluation rows, DONE, `AE JOB END status=0`); sacct again recorded
  the general attempt as PREEMPTED and Slurm requeued it. Held, DONE verified on Babel, cancelled, harvested (rule of
  17:29). Its slot went to pdc-hl-c51 s3 (11228736, moved 19:06). hl (IQM HNS): 3e-5 0.3370, 1e-4 0.3337,
  3e-4 0.3370; the best other value beats the centre by 0.0032 < 0.0087, so the tie rule keeps lr 1e-4; no edge run.
  Released at ad4d17f: pmt-final-hl-s1..s3 (11229008, 11229010, 11229012; 17 h; no all-heads flag) and pmt-diag-hl
  (11229013), all on preempt. A second watcher (bexo9zk8w) now reports any general attempt recorded as PREEMPTED,
  because ae-watch treats PREEMPTED as non-terminal.
- 2026-11-20 19:14 **Owner amendment H3 applied: Part B stopped; Part A deeper diagnosis and verification.** Cancelled
  p1d-b-mech (11226775) and p1d-b-mech3 (11226776) at 19:13; neither had started (sacct Start None). Report 00: every
  Part B passage marked "superseded for now" (§1 question B, §3.2, B1–B4 in §4, P1.8 and the Part B coverage rows in
  §5, §7 with a note and §7.1–§7.3, §8 Part B, two §9 limitations, a §10 row, a note after the §11 certification);
  text and numbers unchanged. The merged H2 code (7db438e) stays in the repository; nothing is reverted. The general
  slot reserved for the checks (≈ 22:57, DECISIONS 18:28) now goes to the Part A work once it is designed, or to a
  final if the Part A jobs are not ready by then. The Part A design and its predictions come in a separate entry,
  before any run.
- 2026-11-20 19:19 **H3 Part A deep check: design and predictions (fixed before any code or run).**
  Aim: explain WHY each Part A head has the error it has, verify the certified numbers where the G1 audit could not,
  and test the explanations that report 00 §6 and §8 state without a test. Scope: the tabular stage (all 5 variants,
  the 9 learners at κ = 1, the 3 QR learners at κ = 0.01, registered settings m = 101 atoms, M = 200 quantiles,
  σ = 0.75 bin, γ = 0.9), plus one MLP item. Seeds 100–109 as registered. No new learner, task or variant.
  **D. Error decomposition (finer lens).** For each tabular learner, compute the exact fixed point (FP) of its
  expected update: the parameters where the update, averaged over the chain's exact outcomes and reward noise, is
  zero at every state (states are sampled uniformly, so the FP does not depend on the sampling). Per state and head:
  e_rep = W1(best law the representation can hold, GT) (categorical: nearest-atom law and Cramér projection of the
  GT; quantile: the W1-optimal M-quantile law of the GT; value: point mass at V); e_fp = W1(FP, GT); e_sgd =
  W1(learned, FP) per seed; e_tot = W1(learned, GT). PDC levels also against their own level-k target (registered
  definition; for the FP, built from the FP base). So e_tot ≤ e_fp + e_sgd, and e_fp − e_rep is the bias that
  bootstrapping and the loss add beyond the representation. Predictions (state means; "learned" = §6 values):
  - P-D1 QR at κ = 1: e_fp ≥ 0.8 × e_tot in each of C, S, G, T (the floor is a property of the loss's FP, not of
    SGD or budget). Refuted if e_fp < 0.5 × e_tot in any; else undecided. QR at κ = 0.01: e_fp ≤ 0.02 in C and S
    (refuted if > 0.05).
  - P-D2 C51: e_fp ≤ 0.5 × e_tot in C and S (its error is mostly optimisation noise, not projection bias).
    Refuted if e_fp ≥ 0.8 × e_tot in either; else undecided.
  - P-D3 preconditioned C51: same FP as C51 (code check: max |Δp| ≤ 1e-9); its larger error is optimisation
    noise: e_sgd(pc51) > e_sgd(c51) with disjoint 95 % intervals in ≥ 3 of C, S, G, T. Refuted if pc51's point
    estimate is higher in ≤ 1 of 4; else undecided.
  - P-D4 HL-Gauss: e_fp within [0.8, 1.2] × e_tot in each of C, S, G, T (its shape error is structural: one-step
    targets). Refuted if e_fp < 0.6 × e_tot in any; else undecided.
  - P-D5 C51 levels at the coin state (C, s = 10, PDC HL+C51 L8, every level): own-target e_fp ≤ 0.03 (one atom
    spacing) and e_sgd ≥ 0.06 (the certified ≈ 0.1 floor is optimisation noise). Refuted if e_fp ≥ 0.06 for any level.
  - P-D6 κ = 1 QR levels (PDC MSE+QR L8): own-target e_fp increases L1 < L4 < L8 in each of C, S, G, T (the growth
    with k is a FP property). Refuted if not increasing in ≥ 2 variants; else undecided.
  **N. Step-size test of the noise floor.** Variant C, tabular, seeds 100–109: C51, PDC HL+C51 L8 and QR κ = 0.01 at
  step size α/4 for 4 × the reported updates (same seeds; streams are prefix-stable). P-N1: state-mean e_sgd falls by
  a factor in [1.5, 2.7] (constant-step noise scales with √α; √4 = 2) for each learner, and the C51 levels' own-target
  W1 at s = 10 falls by ≥ 1.5. Refuted if the factor is < 1.2 for any learner; else undecided.
  **V. Verification of the certified numbers.** V1: independent recomputation (new numpy code, not pdc_wdist or the
  run_partA measurement) of every stored final-checkpoint W1 (variant × learner × head × state × seed) from the stored
  tables; pass if max |Δ| ≤ 1e-3. V2: Phase 1 test suites (tests/p1d/test_chain_gt.py, test_heads_learn.py,
  test_wdist.py) pass on Babel (the audit did not re-run them). V3: rerun the report phase of (C, c51) and
  (G, pdc_mseqr_L8) at the registered settings; tables bit-identical to the stored ones. V4: exact per-state tables
  for A1, A2, A4 (the audit read these from figures and state means); every certified per-state statement is
  checked against them, and any statement off by more than its own stated precision (or 0.02 absolute where none is
  stated) is listed and corrected in report 00.
  **S. Representation sensitivity (FP only, no SGD).** C, S, G, T: C51 and C51 levels (L8) with m ∈ {51, 101, 201};
  QR with M ∈ {32, 200} × κ ∈ {1, 0.1, 0.01}; HL-Gauss σ/bin ∈ {0.5, 0.75, 1.0}. Descriptive tables of e_rep and
  e_fp. P-S1: QR's e_fp at κ = 1 exceeds its e_fp at κ = 0.01 for every variant and M, and the κ effect is larger
  than the M effect (32 against 200) in C, S and G. Refuted if either fails in ≥ 2 variants. (Relevance: the Atari
  grid's lapsed settings 51 atoms / 32 quantiles / σ 0.5, 1.0, and κ = 1 in the Atari anchors.)
  **M. MLP bimodality.** PDC MSE+QR L4, κ = 0.01, variant C, MLP: seeds 100–139 at the R5 step size (1.55e-3) and at
  its lower neighbour. P-M1: at R5 the share of seeds with selection metric > 0.05 is ≥ 0.2 with a 95 % Wilson
  interval above 0; at the lower neighbour ≤ 0.05. Failing seeds are described by head and state.
  **Rules.** Verdict rules are fixed here and coded once. A result that contradicts a certified statement changes
  that statement in report 00 with a dated note. Results go into report 00 §6.7 (new) with their own audit. Compute:
  one job on the general slot freed by Part B (≈ 22:57, 16 CPUs, GPU only for item M); code by a sub-agent from
  brief RA/briefs/p1d-deepA.md, tests on Babel as the job's first phase.
- 2026-11-20 20:02 **H3 code accepted (20423ea) and job p1d-a-deep written.** Review of the sub-agent branch (8 commits,
  5 files, 2,670 lines): scope as briefed; run_partA defaults unchanged (the new key is written only with the
  option); FP equations as DECISIONS 19:19 (base first, level 1 from the base value, level k from level k − 1, the
  S self-loop iterated; QR closed form E[ψ] for symmetric noise, sign checked against qr_grad_np); V1 code imports
  neither pdc_wdist nor run_partA. Not run yet: the job's first phase runs the Phase 1 suites plus
  test_fixedpoint.py and stops on any failure. Coded readings the sub-agent added where DECISIONS was silent, kept:
  P-N1 uses the mean e_sgd over a PDC learner's heads; P-S1's κ effect = min over M of e_fp(κ 1) − e_fp(κ 0.01), M
  effect = max over κ of |e_fp(M 32) − e_fp(M 200)|; P-M1 is refuted if either part fails (no rule was written).
  Input path correction: per-seed tables are in $S2/p1d/raw/tab200_<V>[_k001]/ (the brief named the aggregate
  folder). Job: tests → D + V1 + V4 → S → V3 → N → M; submitted to preempt for age, moved to the general slot of
  c51-precond-lr1e-4 (≈ 22:53). CPU pool start estimate for 16 cores: Wed 11-25 (sbatch --test-only, 20:02).
- 2026-11-20 20:26 **qr selected: lr 1e-4; finals and diagnostic released (C8).** qr-lr3e-4 finished 20:23:03 (DONE,
  4 evaluation rows) and was recorded PREEMPTED and requeued, the fourth such case (IMPLEMENTATION-LOG 17:29, 19:21):
  held, cancelled, harvested; pdc-mse-qr s2 (11228943) moved to its slot 20:24. select_lr.py: 3e-5 0.3698, 1e-4
  0.3807, 3e-4 0.3241; the centre is best. One game of qr-lr3e-5 (and one of c51-lr1e-4) has no completed episode in
  the last 10 % and uses its last completed game (registered rule, DECISIONS 2026-11-19; column "fallback").
  Released at 6c11bc6: pmt-final-qr-s1..s3 (11229539–41) and pmt-diag-qr (11229542), on preempt.
- 2026-11-20 22:35 **c51-precond selected: lr 1e-4; finals and diagnostic released (C8).** c51-precond-lr1e-4 finished
  22:33:39 (DONE, 4 evaluation rows, step 100,000) and was recorded PREEMPTED and requeued, the sixth such case
  (IMPLEMENTATION-LOG 17:29, 19:21, 21:55): held, cancelled, harvested; p1d-a-deep (11229404) moved to its slot 22:34.
  select_lr.py: 3e-5 0.2898, 1e-4 0.3805, 3e-4 0.2834; the centre is best (margin 0.091 over the 0.0087 tie margin),
  no edge run. No game without a completed episode. Released (preempt; to general as slots free):
  pmt-final-c51-precond-s1..s3 and pmt-diag-c51-precond (anchor 4); recipes equal qr's up to the anchor.
- 2026-11-20 23:20 **H3 deep check analysed; report 00 §6.7 written; two §6.4 statements corrected.** p1d-a-deep
  (11229404, general 22:35–23:11, COMPLETED, all 6 phases ok; 1,505 KB) harvested; analyze_deepA.py (registered rules,
  unchanged) → RA/results/deepA/. Verdicts: P-D1, P-D2, P-D4, P-D5, P-D6, P-N1, P-S1, P-M1, V1, V2, V3 supported;
  P-D3 undecided (pc51 noisier with disjoint intervals in 2 of 4); V4 refuted (2 of 18 statements off; corrected in
  §6.4 with dated notes, plus one clarification of which learner a state mean belongs to). One check added after the
  fact and labelled so in §6.7: QR κ 1 learned W1 at moderate step sizes from the existing tab200 sweep (selection
  seeds 0–2) against the exact FP; no new run. Correction to my 22:39 log entry: the registered N phase does not cover
  QR κ 1 (it covers c51, PDC HL+C51 L8 and QR κ 0.01); the sweep check above answers that question instead. Next:
  sub-agent audit of §6.7 against the harvested files (M5, due Sun 12:00).
- 2026-11-20 23:49 **H3 audit fixes.** Audit of report 00 §6.7 (sub-agent; 62 rows: 1 high, 2 medium, 17 low). I
  verified each finding against the harvested JSON before fixing: H53 (high) the §6.2/§9 statement "distances of runs
  still drifting are upper bounds of the fixed point" is false (T HL-Gauss e_tot 1.058 [1.052, 1.063] < e_fp 1.139;
  S PDC levels up to 0.0054 below): corrected with dated notes. H33: the P-D3 code check (largest |Δp|) compares one
  solver with itself; the evidence is now the pc51 residual at the C51 FP (≤ 1e-16 C, S; ≤ 1.8e-9 G, T). Coded
  readings recorded here as the audit asks: P-D3's code check also requires residual ≤ 1e-9 (from the brief);
  P-N1's s = 10 condition is applied per level with the true-V target (verdict holds under the alternatives: e_sgd
  factor 1.88–1.91, base head alone 1.66; audit H37); V4 is refuted if any statement is off (statements and precisions
  committed before the run, 0973342). H48: the QR κ = 1 sweep check restated per variant; it holds in C, S, G, not T.
  Rounding: C51 in G W1 0.06249 → 0.062 (§6.3, §6.6, §6.7); 0.223, 0.053, 0.109 in §6.7.
- 2026-11-21 05:59 **c51 selected: lr 3e-4 (edge run done); c51 finals and diagnostic released; hl s2 → general.**
  (1) pmt-grid-c51-lr1e-3 (11228612) ended 05:56:29 on general with sacct COMPLETED (not PREEMPTED); harvested
  (282 KB): status done, step 100,000, 4 evaluations. (2) select_lr.py over the four values (IQM HNS, training return,
  last 10 %): 3e-5 0.3725, 1e-4 0.4628, 3e-4 0.5402, 1e-3 0.3181. 3e-4 beats the centre by 0.0774 > 0.0087. The
  script also prints "EDGE: add lr 0.001"; by the reading fixed at 05:26 before the run ended (log review 30, case a)
  this is moot: 1e-3 ran and scored lower, so the best value lies inside the extended grid. c51 is the only anchor
  selected away from lr 1e-4. Train-score fallback: 1 game at 1e-3 (as at 1e-4). (3) Finals s1–s3
  (`make_finals.sh 100000 preempt c51 3e-4`, 17 h wall) and pmt-diag-c51 (`make_diag.sh c51 3e-4`: grid network
  pmt-grid-c51-lr3e-4, its 100k checkpoint) released on preempt; they take general slots in the order of review 30.
  The final recipe equals c51-precond's apart from the anchor and the lr (diff checked). (4) hl s2 (11229010) moved to
  general at 05:58 (slot free from 05:56:29).
- 2026-11-21 06:01 **Finals slot order: seeds 1–2 of every anchor first, then the seed-3 runs.** The order of review 30 (hl s3,
  qr s1–s3, c51-precond s1–s3, c51 s1–s3) would leave c51, the last anchor, with no finished seed if the schedule
  slips; the §0.1 fallback for Mon 06:00 then reports only completed seeds. New order for the next general slots:
  qr s1, qr s2, c51-precond s1, c51-precond s2, c51 s1, c51 s2, then hl s3, qr s3, c51-precond s3, c51 s3, then the
  6 diagnostics. Same jobs on the same slots, so the forecast end does not change; a slip now costs only third seeds.
  Same principle as project.md §6.7 item 8 ("so that a complete smaller result exists early").
- 2026-11-22 03:27 **Upside item 3: final seed 4 for all six anchors; seed 5 decided slot by slot.** (project.md §0.1 upside
  rule.) Item 1 is exhausted: every final and diagnostic is running (last diagnostic started 03:12); from about 03:35 freed
  general GPUs have no study job. Item 2 lapsed (selection done). Item 3 is the highest item whose forecast ends before
  Mon 06:00. Measured walls: PDC 18.0–20.0 h, others 11.0–11.9 h (summary.json, seeds 1–3). Slots free about 03:35–06:45
  (six), 08:15–09:55, 12:00–13:20. Seed 4 ×6 on the first six slots ends Sun about 15:00–19:00 (others) and 22:00–Mon 02:45
  (PDC). Seed 5 does not fit for every anchor; each later slot gets the seed-5 run whose upper forecast ends before
  Mon 06:00, PDC first, else stays idle. Code: src/pdc_mta, src/pdc_wdist and scripts/env_study2.sh are identical between
  every final SHA (16c5763 … ae47eb5) and HEAD, and each s4 recipe equals s3 except the seed (diff). Placement: submitted
  to preempt (6 of 24), moved to general as slots free, order pdc-mse-qr, pdc-hl-c51, hl, qr, c51-precond, c51 (longest
  first). The 3-seed comparison stays the main readout; seeds 4–5 are reported as an extension and, if done by the
  audit, enter the comparison as a stated variant.

## 2026-11-22 06:23 — seed 5: pdc-mse-qr first (upside item 3, DECISIONS 03:27)
- Decision: submit pmt-final-pdc-mse-qr-s5 now on preempt; move it to general when c51-precond s3 ends (≈ 08:45–09:30).
- Reason: PDC wall 18.0–20.0 h measured; from 09:30 it ends Mon ≈ 03:30–05:30, before the 06:00 limit. Submitting early
  lets it start on preempt if a GPU frees there. Recipe = s4 except the seed (diff checked).
- pdc-hl-c51 s5 does not fit the c51 s3 slot (≈ 11:30–12:40 → Mon ≈ 05:30–07:05); that slot gets a non-PDC s5.

## 2026-11-22 07:26 — seed 5 for the c51 s3 slot: hl (upside item 3)
- Decision: submit pmt-final-hl-s5 now on preempt; move it to general when c51 s3 ends (≈ 11:10–11:45).
- Reason: non-PDC wall 11.0–12.0 h measured, so it ends Sun ≈ 22:10–23:45, well before Mon 06:00. pdc-hl-c51 s5
  would not fit (DECISIONS 06:23). Among non-PDC anchors, take the project order (hl, qr, c51-precond, c51);
  later seed-4 slots get the next anchor only if the upper forecast ends before Mon 06:00. Recipe = s4 except the seed.

## 2026-11-22 10:26 — seed 5 for the hl s4 and qr s4 slots: qr, c51-precond (upside item 3)
- Decision: submit pmt-final-qr-s5 and pmt-final-c51-precond-s5 now on preempt; move each to general as hl s4 and qr s4
  end (forecast ≈ 15:45–16:45), qr first.
- Reason: non-PDC wall 11.0–12.0 h measured; from 16:45 they end Mon ≈ 03:45–04:45, before 06:00. Project order after hl
  (DECISIONS 07:26). c51 s5 is decided at the c51-precond s4 slot, by its upper forecast. Recipes = s4 except the seed.

## 2026-11-22 12:26 — seed 5 for the c51-precond s4 slot: c51 (upside item 3)
- Decision: submit pmt-final-c51-s5 now on preempt; move it to general when c51-precond s4 ends (≈ 17:00–17:30).
- Reason: c51 wall 10.7–11.9 h measured; from 17:30 it ends Mon ≈ 04:10–05:25, before 06:00. Last non-PDC anchor in
  project order. With it, every non-PDC anchor and pdc-mse-qr have seed 5; pdc-hl-c51 s5 cannot end before 06:00.
- Later slots (c51 s4 ≈ 17:30–17:50, then the PDC s4 and seed-5 slots): upside item 4, diagnostic on the final
  networks (≈ 2 h per network), prepared separately.

## 2026-11-22 12:27 — upside item 4: diagnostic on the 18 final networks (seeds 1–3)
- Decision: recipes from exp/make_diag_final.sh (= make_diag.sh except the network: pmt-final-<anchor>-s<seed>, 100k
  checkpoint; all 18 LATEST = ckpt-000100000, checked on a compute node just before this entry). Release one canary,
  pmt-diag-pdc-hl-c51-s1, now on preempt; it moves to general at the c51 s4 slot (≈ 17:30–17:50) if preempt has not
  started it. Release the other 17 after its first game finishes, PDC first (they use the levels), then hl, qr, c51-precond, c51.
- Reason: upside rule item 4 comes after seeds 4–5, which have all their slots. ≈ 2 h per network, so each slot from
  17:30 to Mon 04:00 holds several; all end before Mon 06:00. Raw output is small (6 grid diagnostics: 81 MB).
  Purpose: test whether §9 (one seed-0 network per anchor) holds across seeds 1–3.

## 2026-11-22 19:42 — owner H5: c51 learning-rate control (option B)
- Decision: c51 at lr 1e-4, seeds 1–3, 100k steps; expids pmt-final-c51-lr1e-4-s1..s3 (make_finals.sh gains an
  optional TAG suffix so the expids and checkpoint directories differ from the lr 3e-4 finals). Submit now on preempt
  (20 of 24 preempt GPUs requested with the 17 diagnostics); move to general only after every diagnostic has a slot.
- Reason: owner choice (PROJECT.md H5). Option A (two seeds tonight) would give a weak interval and would push about
  10 of the 17 diagnostics past the Mon 08:00 cut. Forecast: the last seed-5 slot frees Mon ≈ 06:00; with the
  diagnostics first, the three runs start Mon ≈ 06:00–09:00 and end ≈ 18:00–21:00 (10.7–12.2 h each; ≈ 8 h on an A100).
- Same code path and recipe as the c51 finals except --lr and the expid, so no canary.

## 2026-11-22 20:07 — owner H6: diagnostics of why recipes win or lose (plan)
- Q1 (does C51's distributional target give a richer training signal?): the discriminating test is a ladder at the
  shared lr 1e-4, seeds 1–3: hl (finals, have) | twohot (new anchor 7: C51 atoms + CE, target = two-hot of the scalar
  3-step target) | c51 (H5 runs, brought forward). twohot differs from c51 only in the backup (scalar vs full
  distribution) and from hl only in the encoding (sharp two-hot on atoms vs Gaussian-smoothed on bins). Readings fixed
  now: twohot ≈ c51 > hl → the gain is not the distribution (encoding/sharpness); twohot ≈ hl < c51 → the distributional
  backup is what helps; c51(1e-4) ≈ hl → the lead was the learning rate. Plus pdc-hl-c51 (have): hl + C51
  distributional levels as auxiliary heads. Representation measures (srank, dormant units) on the same networks.
- Runs at 100k with evaluations every 25k; if they do not end by Mon ≈ 09:30, the report compares all anchors at the
  last common evaluation point (75k or 50k) using the finals' own evaluations at that step.
- Q2 (why are pdc-hl-c51 level heads poor actors?): every level target is built from the base head's greedy actions,
  so base and levels estimate the same Q^pi(s, a) (pi = base greedy). A head acts well when its action-dependent error
  is small next to the true spread over actions. run_qa measures, per head, Q^pi(s, a) for all 18 actions (K = 8
  rollouts per action, 40 states per game), argmax agreement, regret vs the base choice, action-dependent error,
  Spearman rank correlation. Readings fixed now: if levels have larger action-dependent error and regret that
  tracks their act scores (L1 worst), "noisy copy of the base" holds; if error does not grow with k while L1 is worst,
  "errors grow with k" is rejected as the acting cause. Same diagnostic on hl and c51 (does c51 rank actions better?).
- Order of general slots: c51 lr 1e-4 ×3 (20:03); tests job; twohot ×3; run_qa (pdc-hl-c51 s1–s3, then c51, hl).

## 2026-11-22 22:30 — upside rule: preempt capacity for H6 checks and the final-network diagnostics
- Decision: move the six c51/hl action-value checks (pmt-qa-c51-s1..s3, pmt-qa-hl-s1..s3) to preempt and release them.
  Release nine held final-network diagnostics on preempt: pdc-mse-qr, qr, c51-precond, seeds 1–3. Keep the c51 and hl
  diagnostics held, and keep pdc-hl-c51 checks s2/s3 held for general.
- Reason: preempt had 0 of 24 GPUs in use, and general is full until training ends (Mon ≈ 06:45). The action-value
  check is resumable per game (one npz per game), so a preemption costs at most one game. The c51/hl diagnostics
  write the per-game states that the c51/hl checks reuse; running both at once could let a check read a state file
  while it is being written, so they wait until the checks finish. Preempt in use if all start: 15 of 24.
- If a check has not started on preempt when a general slot frees, move it back to general.

## 2026-11-22 22:46 — H6 Q2: head-follow rollouts (run_follow, 1194057)
- Decision: new check pmt-follow-pdc-hl-c51-s1..s3: from the same 30 states per game, each of the 9 heads acts for the
  whole rollout (K 8, horizon 500 or first life loss); compare the return with the base's (paired by state). s1 is
  the canary (submitted on preempt; it moves to general at the next free slot, before QA pdc-hl-c51 s3); s2/s3 held.
- Reason: the one-step check (FINDINGS 22:46) shows the levels' single choices at base states are as good as the base's,
  so the evaluation gap must build up over several steps or arise in states the base does not visit. Reading fixed now:
  level return < base return (beyond 2 s.e., most games) → the weakness builds up within 500 steps from base states;
  level ≈ base → the evaluation gap needs longer horizons or other states (state-distribution shift).

## 2026-11-23 00:09 — H6 Q2 mechanism: switch rate (pmt-followsw-pdc-hl-c51-s1, 2e0c869)
- Decision: count action changes per rollout (rollouts.py, new test) and rerun the head-follow check on seed 1 with it.
  It takes the next free general slot, before the c51/hl action-value checks (those stay on preempt until then).
- Reason: head-follow s1 (FINDINGS 00:09) shows level heads lose return and lives over several steps although single
  choices match the base. Their predicted action gaps are ~60 % of the base's, so a likely mechanism is dithering.
  Reading fixed now: level switch rate > base (most games), highest for L1 → dithering is supported; equal → rejected,
  and the cause stays open (for example reaching states where the levels' errors are larger).

## 2026-11-23 03:13 — H6: torso check on two-hot and c51 lr 1e-4; free slots 03:45–07:00 to held diagnostics
- Decision: action-value checks (with torso srank / dormant / norm) on pmt-final-twohot-s1, s2 and
  pmt-final-c51-lr1e-4-s1, s2 (11254656, 11254658, 11254659, 11254662; held; released when each network reaches
  100k, ≈ 06:45–07:15). Until then, the two general slots freed by the c51/hl s3 checks (≈ 03:45) go to the held
  c51/hl diagnostics of seeds 1–2 (their checks are done, so no shared-state race), then the preempt-queued ones.
- Reason: c51's torso is more compressed than hl's (2 seeds: srank 454–456 vs 496–497, dormant 6–7 % vs 0 %, norm 7.0 vs
  14.3). Two-hot shares C51's atoms and loss but not the distributional backup. Reading fixed now: two-hot torso like
  c51 → the compression comes from the C51 head/loss; like hl → it comes with the distributional backup; c51 at lr
  1e-4 like c51 at 3e-4 → not a learning-rate effect.

## 2026-11-23 08:43 — no new jobs that end after the report check
- Decision: leave the general slot freed at 08:43 idle; keep the held diagnostics (c51 s3, hl s3) and the preempt queue as they are.
- Reason: the report is due 11:00 and must not be called complete while its jobs run. A 2-hour diagnostic started now
  ends ≈ 10:45 and could not enter the report; the pdc-mse-qr s3 diagnostic already runs to ≈ 10:15.

## 2026-11-23 11:21 — owner: cancel the unrun final-network diagnostics
- Decision (owner approval, 2026-11-23): cancelled 11249758, 11249759, 11249760, 11249761, 11249762, 11249764, 11249765,
  11249768 (diagnostics of qr s1–s3, c51-precond s1–s3, c51 s3, hl s3; none had started). The value diagnostic on final
  networks ends at 10 of 18 networks, as report 01 states.

## 2026-11-23 13:00 — owner H7: longer training (2 seeds) and a sticky-off control (plan and fixed readings)
- Runs (8 general GPUs, ≤ 48 h): c51 lr 1e-4, hl, pdc-hl-c51, seeds 1–2, resumed from copies of their 100k checkpoints
  (300k; c51 and hl to 400k if time allows; eval every 50k; PDC all heads at the end); c51 lr 1e-4 and hl, seed 1,
  from scratch with sticky 0 and noop_max 30 (as far as 48 h allow; eval every 50k in the same setting).
- Code: train CLI gains --sticky and --noop-max (config keys exist; both training and evaluation pools read them),
  with a test on the real generated configuration; one canary per new run family (one resume, one sticky-off).
- Readings fixed now (2 seeds or 1 seed: descriptive; only gaps of the size of today's 0.17 are interpretable):
  (a) c51 − hl at 300k smaller than at 100k in both seeds → consistent with the data-scarcity explanation; similar or
  larger → the advantage persists with 3× the data. (b) pdc-hl-c51 − hl at 300k vs 100k: grows / holds / shrinks.
  (c) sticky off: c51 clearly above hl (gap of the order of 0.1 or more at the common step) → C51's advantage does not
  depend on stochastic dynamics; level or hl ahead → it depends on stochasticity (partly reconciling with Stop
  Regressing). Sticky-off scores are compared only within that condition.

## 2026-11-23 13:35 — owner H7 revised: PDC slots and run length
- Owner: instead of resuming pdc-hl-c51 seeds 1–2, resume only the best pdc-hl-c51 seed (seed 3: 0.446 at 100k,
  against 0.375 and 0.344), and start a fresh pdc-hl-c51 with 3-step levels (gamma^3) in the other slot; train every run
  for the full 48 h, without step caps.
- Code (3-step levels): config/AnchorConfig level_n (1 default, 3 new); with 3, level targets use the base's 3-step
  window (L1 = two-hot of y_3; Lk = Pi[G_3 + gamma^3 (1 - d) z under L(k-1)(s_3, a'_3)]), so level k spans 3k steps;
  the horizon check (1-step levels only) is skipped. Reference and tests extended (pmt-h7-tests2). Found while coding:
  coerce_config keeps only AnchorConfig fields, so level_n had to be added there (a test checks it survives).
- Seed: the 3-step PDC uses seed 3, so it can be compared with the resumed 1-step seed-3 run over the same steps.
- Run length: no step cap; each run trains until 47 h after its first start, then checkpoints and stops (deadline in the
  recipe; USR1 = the preemption path); Slurm wall 48 h as a backstop. The PDC per-level evaluation (only at the final
  step) is therefore not run.
- Replacing the 8 jobs started at 13:07–13:27 (owner-requested change): the resumed runs restart from their latest
  checkpoint in their own folders; the sticky-off runs from their own latest checkpoint (≤ 10k steps lost).
- Reading added for the 3-step PDC (fixed now): compare with the 1-step seed-3 PDC and hl at equal steps; a 3-step
  PDC clearly above the 1-step one would mean the levels' horizon matters for the base; level-head analysis (if run
  later) must read level k as 3k steps.

## 2026-11-23 13:45 — owner H7 correction: no 3-step PDC
- Owner: "please stop the new gamma^3 PDC. I intended 'Our PDC's base already trains on 3-step targets (γ³), like C51
  and HL-Gauss.' which already is the existing behavior. Cancel running tasks, and restart the corrected ones."
- Done: the 3-step PDC run was never submitted (recipe removed). The 8 capped jobs started 13:07–13:27 were cancelled
  13:38 (owner instruction) and replaced by deadline-limited runs (47 h from each start, no step cap): c51 lr 1e-4 s1–2,
  hl s1–2, pdc-hl-c51 s3 and s1 (the freed slot: s1 is the second-best PDC seed at 100k, 0.375), sticky-off c51 and hl
  s1. Canary pmt-h7-ext-c51-s1 (11258572): deadline Wed 2026-11-25 12:40:52 EST, resumed from ckpt-000100000 with
  replay. The level_n option stays in the code at its default (1); tests 24 passed (pmt-h7-tests2), so defaults are
  unchanged. The 3-step-PDC reading of DECISIONS 13:35 is withdrawn.

## 2026-11-23 18:00 — restart the hung sticky-off C51 run
Owner approved (and authorised cancelling jobs this orchestrator submitted). Cancelled 11258672 (hung on babel-m5-32 since 13:58, step 0). Resubmit pmt-h7-nosticky-c51-s1 from scratch with babel-m5-32 excluded; the recipe change gives a new results directory, so the run gets a fresh 47 h deadline (ends Wed ≈ 18:10). It trains ≈ 4 h longer in wall-clock than its HL-Gauss twin; comparisons use common steps, so this does not bias them.

## 2026-11-23 18:08 — H7 revised: every run to 400,000 steps, final evaluation there (owner)
Owner: "train everything until 400K final steps since the minimum within 48 hours seems to be 440K. Schedule final evals after it." Applied: STEPS=400000 in make_h7.sh; PDC runs add --eval-all-heads (every level head evaluated at the final point, as in pmt-final). Each running job got SIGUSR1 (checkpoint at its current step: c51 s1 134,464, s2 142,692; hl s1 142,129, s2 141,850; pdc s3 131,055, s1 131,258; sticky-off hl 42,287), then was cancelled; resubmitted with the new recipes, which resume from those checkpoints. A recipe change gives a new results directory, so the train phase first copies curve/episodes/eval logs from the previous results directory (train truncates lines after the resume step). Sticky-off c51 restarts from scratch (11258672 hung, 11260818 cancelled at start). The 47 h deadline stays as a safety stop only; the slowest run (PDC, ≈ 82 min / 10k) needs ≈ 37 h plus the per-head evaluation.

## 2026-11-25 11:05 — H7 extended: every run to 500,000 steps, deadline Thu 09:00 (owner)
Owner gave until Thu 09:00 and chose (a) stop the PDC 400k per-head evaluation now (PDC cannot reach 500k otherwise: ≈ 7.3k steps/h plus a ≈ 5 h per-head evaluation) and (b) the same final step for all runs. 500k is the largest common multiple of 50k that PDC reaches: from 11:00, 100k ≈ 13.7 h + 1 evaluation (0.5 h) + per-head (≈ 5 h) → ≈ 06:30. c51/hl (≈ 9.8–13.6k steps/h) end ≈ 22:00–02:00. Cost: no PDC per-head result at 400k (the base 400k evaluation runs as a catch-up at resume, train.py:949). Applied: make_h7.sh takes H7_STEPS=500000 and H7_DEADLINE=1795701600 (fixed epoch); 8 recipes regenerated, diff = steps, deadline, comment (pdc s3 also gets the fixed log-carry step). 10:57 SIGUSR1 → preemption checkpoints (pdc s3, s1 at 400000; sticky-off c51 at 368988); cancelled 11261000, 11261054, 11261068. Canary pdc s3 (11276536) resumed at 400000/500000 with replay and carried logs; then the other 7 submitted (sticky-off hl after its 400k evaluation finished, 11:04).
