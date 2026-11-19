# DECISIONS — dated decisions and registered predictions

## Registered predictions (written 2026-11-16 23:10 EST, before any production result exists)
Basis: note 13 (small tasks: levels gave no gain; loss acts through optimisation and memory), the paper's Figure 4,
and the reduced scale (≤ 10M frames, 4 early-learning games, 3 seeds). Each is testable in the report.
- R1 (paper order, Step 2 online). HL-Gauss ≥ C51 > MSE at our scale on IQM; Two-Hot ≤ MSE. Confidence moderate:
  at ≤ 10M frames the gaps are small and intervals over 4 games × 3 seeds will overlap. I expect HL-Gauss and C51 to
  lead early mainly through their larger learning rate (2.5e-4 vs 6.25e-5).
- R2 (qr). QR ≈ C51 (within interval); QR < HL-Gauss. QR's lr (5e-5) is the smallest; it may start slowest.
- R3 (PDC base loss). `hlg`-base arms > `mse`-base arms, by about the HL-Gauss − MSE gap (confound C1: lr tied).
- R4 (PDC level loss). No reliable difference between `c51` and `qr` levels (interval includes 0).
- R5 (PDC acting head). `rand` ≤ `base`; random heads add bootstrap noise; small effect.
- R6 (feature test). `pdc-mse-*-base` ≈ `mse` in return (interval includes 0). If they differ, the gain is in F1–F3
  (auxiliary-loss feature effect), not in the base's value accuracy. Weak prior for a small gain on Atari,
  because auxiliary losses on a shared CNN trunk are known to help representation in pixel RL; the notes found none
  on small feed-forward tasks.
- R7 (observability). Without sticky actions the HL-Gauss lead over MSE shrinks (paper Fig. 15). Under frame stack 1
  no critic gains relative to MSE (no learned memory → note 13 §7.1 case 2: no critic repairs a missing input).
- R8 (Step 3 vs Step 2 order). The order of arms at SDE-N1 differs from greedy-Q: critics tie more closely at
  SDE-N1 (value-reading actors were insensitive to critic form in note 13 §6.6). If PDC leads at SDE-N1 but not at
  greedy-Q, that is evidence for better values/features (zeroth order).

## Decisions
- 2026-11-16 22:45 First-run values from PROJECT.md §2 applied to config.sh; standby times 13:00:00 (end before
  13:00 on 17 Nov); general standby 16 CPUs for builds and the canary. Self-tests skipped (PROJECT §2).
- 2026-11-16 22:49 Owner A2: online only. P2 and P5 deferred; no offline job, download or code existed.
  Freed capacity goes to P1 → P3 → P4 → extensions (frames first, then seeds).
- 2026-11-16 23:05 Spec v1 (`context/pdc-spec.md`): `rand` draws from base + 4 levels (PROJECT §5 over acx.py);
  HL-Gauss uses the paper's edge-defined bins (O1); QR-DQN-1 settings M = 200, κ = 1, lr 5e-5, ε 3.125e-4, 1-step.
- 2026-11-16 23:05 Packing: one job = one game × 13 arms × S seeds, all learners updated in one compiled call
  (arms grouped by head structure, vmapped). Replay in host RAM (uint8 frames, 1M per learner).
- 2026-11-16 23:25 A3 applied. Lead game **Breakout** (owner's suggestion, accepted: dense reward and early
  learning under DQN, 4 actions for the flow actor, velocity visible only across frames for the frame-stack
  manipulation). Budget 2/6/10 until 01:00, then 4/20/30 (24 GPU lanes). Reports: 10:00 and 14:00 interim; final
  report after all online runs, with audit and certification. Frame budget chosen so that Breakout is complete
  by 10:00 and Step 2 on all four games by 14:00 on 4 `general` lanes (A3 item 4). Superseded items marked [S]
  in CHECKLIST. Reflection: log/2026-11.md 23:18.
- 2026-11-16 23:25 Tests: GPU default matmul precision (TF32) kept for training; the stop-gradient equality test
  runs at full float32 precision (TF32 rounding is amplified by Adam on near-zero gradients).
- 2026-11-16 23:25 HL-Gauss target clipped to [−10, 10] before encoding (deviation table O8).
- 2026-11-17 00:20 **Scale (A3 item 4).** Frame budget **5M frames** (1.25M agent steps) per learner, 3 seeds, the lowest rung
  of §6. Reason: measured throughput. Old code: 76 agent steps/s for 13 learners (canary 11182083, 1M replay, L40S);
  after the speed work (2 head-superset families, patch-matmul convolutions, GPU frame stacking): 1 process ≈ 91 sps
  and 2 processes on one GPU ≈ 70 + 70 sps in 3-min windows including compilation (standby, 2026-11-17 00:10).
  At ~100 sps per process a 5M-frame process takes ~3.5 h; Breakout S2 + S3 + manipulation then fits before 10:00 on
  4 general lanes, and S2 on all games before 14:00. 10M frames does not fit.
- 2026-11-17 00:20 **Packing.** One job = one GPU running 2 training processes (13 learners each, or 18 for the
  manipulation: 6 arms × 3 seeds in one process). mem = 7.3 GB × learners + 12 GB per process; cpus = learners + 3
  per process. Generator: `exp/gen.py`.
- 2026-11-17 00:20 **Preemption rule.** Jobs are 3–4.5 h. On `general` (not preemptible) no checkpoint. On `preempt`
  a preempted job requeues and restarts its unfinished processes from scratch (the rerun is the same run; finished
  processes are skipped by their DONE marker). Resumes are counted from `sacct` restarts.
- 2026-11-17 00:20 **Lanes until 01:00:** general = standby + `pdc-s2-breakout-a` (seeds 0,1); preempt = `pdc-s3-gate`.
  At 01:00: `pdc-s2-breakout-b` (Breakout seed 2 + manipulation stack 1/sticky) and `pdc-s4m-breakout-ns`
  (manipulation stack 4/no sticky + Qbert seed 0) on general; other games' Step 2 on preempt as bonus after the
  Breakout canary's first metric line.
- 2026-11-17 00:20 **Step 3 gate design.** One job, 4 single-learner processes with the `mse` critic: Pong σ ∈ {0.1, 0.3,
  1.0}, Breakout σ = 0.3; PPO clip 0.2, actor lr 1e-4, G = 8, K = 10, τ_actor 0.05; 150 min each. Gate: SDE-N1 return
  clearly above random on Pong and Breakout. σ chosen from the Pong runs (O2).
- 2026-11-17 00:30 envpool vs Dopamine preprocessing (results/pdc-envcheck/preproc.json): one no-op frame at reset
  (envpool minimum, noop_max=1) is a recorded deviation; otherwise frames match exactly (Seaquest, Asterix) or on
  ≥ 99.6 % of steps (Breakout, Qbert; largest single-step difference 58 and 45 grey levels). Accepted for online runs.
- 2026-11-17 00:32 Breakout canary (`pdc-s2-breakout-a`, 11182546, babel-w5-32, L40) first metric line 00:29: both
  processes ~107 sps (incl. warm-up), all 13 arms 142–158 episodes, finite losses, returns 1.6–2.2 (random level 1.7).
  Family released: other games' Step 2 on preempt (bonus): qbert-b (11182669), seaquest-a (11182671), asterix-a
  (11182672), sqax-c (11182673, Seaquest s2 + Asterix s2), commit 7eedb0f (training code identical to d4591eb).
  Qbert s0 rides with the no-sticky manipulation job on general at 01:00. Budget now: general 2/2, preempt 5/6.
- 2026-11-17 00:36 **Lanes re-planned.** The Step 3 gate decides when Breakout Step 3 (the lead game's long pole) can
  start, and it was pending on preempt. General standby 11181678 cancelled (tests done; probes and dev run as short
  jobs; AE_DBG_GEN_POOL=0) and preempt gate 11182547 cancelled before it started; the same gate is now
  `pdc-s3-gate-g` (11182680, general, commit 8d0355b, training code identical to d4591eb). General: Breakout A + gate =
  2/2 until 01:00; at 01:00 Breakout B and the no-sticky manipulation job take lanes 3–4.
- 2026-11-17 01:04 **Step 3 design refinement (Design A).** Gate run 11182680 showed the flow actor collapsing: mean
  |advantage| 0.0128 at t = 21k, exactly 0 from t = 29k in all 4 processes (Pong σ 0.1/0.3/1.0, Breakout σ 0.3); returns
  at random level. Cause: unbounded latent and a deterministic last Euler step let the velocity field make every chain
  at a state pick one action; then all advantages and gradients are 0 and the actor cannot recover. Change (recorded
  as deviation D-flow1 from OGPO): mean of every step clipped to [−1, 1] (as OGPO clips intermediate actions) and noise
  on every step including the last; log-prob over all K steps, normalised by K·A. With the mean saturated, σ = 1 keeps
  ~20 % non-greedy actions for 4 actions (test). New metric: chain agreement (share of the G chains on the modal action).
  Gate v2 `pdc-s3-gate2` (11182986, general, 3043ca5): Pong σ 0.5/1.0, Breakout σ 0.5/1.0, mse critic, 150 min; flow tests
  run first inside the job. Gate decision slips to ~03:45 (+15 min); an early read at ~03:00 from the curves.
- 2026-11-17 01:04 **Breakout re-forecast.** Steady rate of Breakout A = 68 agent steps/s per process with 2 processes
  per GPU (20,412 steps in 5 min, 00:56–01:01) → 5.1 h per 5M-frame process; A finishes ≈ 05:30. Breakout B (seed 2 +
  stack-1 manipulation, 11182981) and the no-sticky manipulation + Qbert s0 (11182982) submitted 01:05 on general;
  TimeLimit raised 7:30 → 10:00 while pending (18-learner process ≈ 6.7 h). Breakout Step 3 at ~5 h per process,
  started after the gate (~03:45), ends ≈ 09:00–10:00: the lead game's 10:00 target is at risk. Mitigation: Breakout
  Step 3 gets the first free lanes (A3), one process per GPU where lanes allow (faster per process), preempt as bonus.
- 2026-11-17 01:28 Extension queued on preempt (bonus, behind the other games' Step 2): `pdc-x-ctrl-breakout`
  (pdc-mse-c51-base-sg, pdc-mse-c51-base-l1x4 × seeds 0,1,2; paired with Step 2 by seed). Reason: the 01:22 base-Q
  inflation of pdc-mse-c51-base; -sg separates the trunk-shaping effect of the levels.

## 2026-11-17 02:35 Gate v2 read: Design A fails; primary switches to Design B (pre-registered rule, PROJECT §4.2)
Evidence (`pdc-s3-gate2`, 11182986, mse critic, SDE-N1 training return, 50k-step bins, t ≈ 1.22–1.25M steps, 70 min):
| game | σ | bins (every 2nd) | random | actor at end |
|---|---|---|---|---|
| Breakout | 0.5 | 1.7 0.9 1.9 5.1 3.7 3.4 3.6 3.5 … 3.5 (flat from ~0.5M) | 1.7 | ratio_dev 0.0, |adv| 0.003, chain agreement 0.64 |
| Breakout | 1.0 | 1.6 0.3 0.1 … 0.1 (below random) | 1.7 | ratio_dev 0.0, |adv| 0.0006 |
| Pong | 0.5 | −20.3 … −20.5 (no change) | −20.7 | ratio_dev 0.0 |
| Pong | 1.0 | −20.2 … −20.3 (no change) | −20.7 | ratio_dev 0.0 |
Rule: Design A must clearly beat random on Pong and Breakout at SDE-N1. Pong: no at both σ. → switch the primary
to Design B (passenger actor; the Step 2 learner unchanged). The report says so.
Likely cause (not yet verified): the hard clip of the latent mean, mu = clip(x + v·dt, −1, 1). When every coordinate
sits at the bound, the chain log-probability no longer depends on the actor's parameters, so the PPO gradient is
exactly 0 and the actor freezes (ratio_dev 0.0 at every σ). Design B uses the same actor, so it needs a fix:
keep the clip in the forward pass and add a bound loss β·mean(relu(|x + v·dt| − 1)²) (the rl_games "bounds loss"
pattern), which pulls the pre-clip mean back inside the bound, where the PPO gradient is alive. Log the fraction
of clipped coordinates (`sat`) so the cause can be checked. σ = 0.5 (σ 1.0 went below random on Breakout).
Design A with the fix becomes an extension control (X), not the primary.

## 2026-11-17 02:55 Design B code, gate2 cancelled, Step 3 Breakout submitted, small canary on preempt
- Code 9054027: `--algo passenger` (critic update identical to Packed; actor PPO beside it), bound loss
  (`--bound-coef` 1.0), `sat` in the actor log; tests in tests/test_flow.py (run as the jobs' first step).
- gate2 (11182986) cancelled 02:50 to free its lane for Breakout Step 3; curves harvested. Its end-of-run params
  (to verify the freeze cause) are lost; the mechanism is shown by test_bound_loss_gives_gradient_where_clip_kills_it.
- `pdc-s3-breakout-a` (11183807, general, 12 h): passenger, Breakout s0 and s1, 13 arms, σ 0.5, 5M frames.
- Mistake, recorded: the freed lane did not come back. `general` is full (no idle node, 210 PD); Slurm estimates
  06:30 for s4m (pending since 01:05). Rule: on a full `general`, never release a running lane before its
  successor is in place; a lane is lost when its job ends.
- Canary for the new run family: `pdc-s3-canary-b` (11183809, preempt, 1 h, 2 learners mse + pdc-hlg-c51-rand,
  30 min). Small and short, so backfill can start it early. Release s2 (and the next Step 3 jobs) after its first
  actor line shows sat < 1 and ratio deviation > 0.
- Lane plan from now: bundle remaining work into fewer, longer jobs so each lane, once held, does more work.

## 2026-11-17 08:22 Probe robustness check on a second probe-state set (pdc-p-breakout3, CPU pool)
The v2 probes (FINDINGS 05:58) use states of the mse s0 policy (return 12–19), so states that high scorers reach are
missing; interim 1 lists this as a limit. v3 builds the same probe set from the hlgauss s0 policy and evaluates the
same 4 checkpoints. Why now: the CPU pool is idle and starts fast, the GPU minimums wait for `general` and do not
compete with it, and the check bears on the Step 4 feature answer for the lead game. Not an extension: it tests a
reported result. Budget: CPU 16/30. Output `probeset-hlg-s2.json`, outside the analysis glob, so the v2 figures stay.

## 2026-11-17 08:44 Step 3 family released; seed 2 packed with Seaquest s2 on `general`; qbert-b held behind it
- Canary read: s3-breakout-a (11183807) acts as the passenger-family canary (the separate canary 11183809 never
  started). test_flow 7/7 passed in the job (08:35). First actor line, actor step 29,000, s0, 13 arms: ratio dev
  0.009–0.083 (> 0), sat 0.0001–0.0037 (< 1), clipfrac 0–0.012, chain agreement 0.45–0.87. Criterion met → release.
- Step 3 Breakout s2 alone would fill one of two process slots on a GPU (packing 1.54×, DECISIONS 00:20). Packed it
  with Step 2 Seaquest s2 (`pdc-s3-breakout-b`, 11186420, general, 12 h, 33f1e9a). Seaquest s2 was in sqax-c
  (11182673, preempt, never started): cancelled; Asterix s2 resubmitted alone as `pdc-s2-asterix-c` (11186421,
  preempt). The dqn code path is unchanged from 7eedb0f to 33f1e9a (diff only in flow/passenger branches), so
  Seaquest s2 runs the same algorithm as its other seeds.
- Canary 11183809 cancelled: redundant with s3-breakout-a.
- qbert-b (11182669) moved preempt → general, then HELD: its age priority would rank it above 11186420 (A3: a
  lead-game job never waits behind another game). Release when 11186420 starts (watcher bdho8d94u).

## 2026-11-17 22:45 P4 minimum gap found; second-game manipulation on Asterix; probes on the other games
- Gap: PROJECT §6 sets the P4 minimum as "F1–F4 on P1 and P3 checkpoints; manipulation (d) on 2 games". I had
  listed the second-game manipulation as optional and planned no probes for Qbert, Seaquest, Asterix. Both are
  minimum work. Corrected in CHECKLIST.
- Second game = Asterix. Reasons: Step 2 shows a clear hlgauss > mse lead (3/3 seeds; eval gap 177), so a change of
  the lead under the manipulation is measurable; Asterix runs fastest of the three (62–108 sps vs Seaquest 57–62).
  Seaquest has the larger lead but is slower and its scores are near the floor (HNS ≤ 0.054).
- Same 6 arms and 2 conditions as Breakout; recipe pdc-s4m-asterix (1 GPU, 2 processes × 18 learners, mem 300G
  from Breakout-b RSS 221 GB for 31 learners). Submitted on the lane freed by s3-asterix-b.
- Probes: pdc-p-others-s2 (CPU, preempt_cpu_qos, 16 cores) with the Breakout protocol unchanged. Step 3 probes for
  the other games follow when their Step 3 runs end.
- x-ctrl stays held: it is an extension (X) and P4 minimum work is still open.

## 2026-11-18 00:24 Probe job moved to `general`
- pdc-p-others-s2 (11195810) moved from `preempt_cpu_qos` to `general` (gres/gpu:1, GPU unused). Reasons: 100 min at
  Priority with no start estimate; it is P4 minimum work on the final-report path; two `general` lanes were idle
  (budget 3/4 after the move). The recipe forces CPU, so results do not depend on the pool. Authority: A3 "move work
  between pools". exp/pdc-p-others-s3.sh will go to `general` for the same reason.

## 2026-11-18 03:41 Manipulation reported on training return, eval read beside it
Decision: the report states the manipulation on both games with the training return (last 10 %), the report's
primary score (§2), and shows the eval read in the same figure. Reason: on Asterix the 5-episode eval read gives
per-seed HL-Gauss − MSE gaps from −500 to +570, so no condition passes the decision rule on eval. On Breakout both
scores agree (3/3 in every condition), so Breakout's direction does not depend on this choice. Asterix's
direction under no sticky is the same on both scores (means −175.9 training, −70.0 eval).

## 2026-11-18 03:44 Release pdc-x-ctrl-breakout (11183210, preempt, 1 GPU)
Every PROJECT §6 minimum is met (P4 completed 03:38), so the extension may run (§6: minimums before extensions).
The hold existed only for that rule; the owner question of 01:15 asked about an EARLY release and is now moot.
Budget after release: preempt 1/20, general 0/4. The final report does not wait for it; its result will be a
dated addendum, and the report states only that the control was not run before the report.

## 2026-11-18 04:23 Move pdc-x-ctrl-breakout (11183210) from preempt to general
preempt: 1,040 jobs pending, no start estimate for 11183210 after 38 min. general: 0 of 4 budget GPUs in use, and
Slurm estimates the start at 04:23 after the move. A3: plan against general. One copy only (hold → update
Partition=general QOS=normal → release; same job ID). Budget after: general 1/4, preempt 0/20, CPU 0/30.

## 2026-11-18 05:25 Run the learning-rate swap control for confound C1 (pdc-x-lr-breakout, general, 1 GPU)
Why: the report's base-loss factor (HL-Gauss base vs MSE base) mixes the loss with the learning rate (D10). Every
minimum is met (§6), so an extension may run; general has 3 of 4 budget GPUs free. Lead game only (Breakout).
What: two new arms with no new code path; only lr and eps change. `mse-tb2` = mse with Tab. B.2 lr 2.5e-4, eps
3.125e-4. `hlgauss-tb1` = hlgauss with Tab. B.1 lr 6.25e-5, eps 1.5e-4. Seeds 0–2, stack 4, sticky 0.25, 5M frames,
same recipe as pdc-x-ctrl-breakout. A test of the real packed config runs in the job before training. The job is
the canary of this run family and the whole family (one job); read its first progress line before trusting it.
Pre-registered reading (training return, last 10 %, and eval, paired by seed with the Step 2 runs; decision rule
3/3 seeds):
- loss explains the gap if hlgauss-tb1 > mse 3/3 AND hlgauss > mse-tb2 3/3;
- lr explains the gap if mse-tb2 > mse 3/3 AND hlgauss > hlgauss-tb1 3/3 AND neither cross comparison holds;
- anything else: "mixed / no clear attribution". One game: no aggregate claim.
Comparison runs come from other commits (Step 2 at d4591eb/7eedb0f/8d0355b); the dqn path is checked unchanged
before the result is used (as E2).

## 2026-11-18 07:24 Run the learning-rate swap control on Qbert, Seaquest and Asterix (3 jobs, general)
Why: on Breakout most of the reported HL-Gauss − MSE gap comes from the learning rate (FINDINGS 07:22). Report §1
item 1 is a four-game claim (12/12 pairs); a one-game control cannot qualify it. No new code path: same commit
8dc18cf, same arms (config test passed in 11198573), same recipe with the game changed. Budget after submit:
general 3/4, preempt 0/20, CPU 0/30.
Reading, fixed now: per game, the 05:25 rule (3/3 seeds). Across the four games (12 pairs per comparison, rule
10/12): "loss gain at equal lr" holds if hlgauss-tb1 > mse AND hlgauss > mse-tb2 in ≥ 10/12 pairs each; the share of
the reported gap left at each equal lr is stated per game, not averaged across games with different score scales.
Training return is primary; eval is shown beside it (as in the report).

## 2026-11-18 09:23 Learning-rate swap control for the PDC base factor (report §1 item 2), four games
Why: the swap control on hlgauss vs mse showed the 12/12 win depends on the lr (FINDINGS 09:06). Report §1 item 2
(HL-Gauss base beats MSE base, 12/12 on Breakout and Seaquest) uses the same lr pairing (D10). All minimums are met;
general has 4 of 4 budget GPUs free.
What: four new arms, base acting only (the -rand arms are left out to fit one GPU per game): pdc-mse-{c51,qr}-base-tb2
(MSE base at lr 2.5e-4, eps 3.125e-4) and pdc-hlg-{c51,qr}-base-tb1 (HL-Gauss base at lr 6.25e-5, eps 1.5e-4). No new
code path: only lr and eps change (in-job config test test_lr_swap_pdc_arms_config). 12 learners per game, one GPU
per game, seeds 0–2, Step 2 setting. Breakout first as the canary of the new arms; the other three after its first
progress line.
Reading, fixed now (training return primary, eval beside; paired by seed and level type with Step 2):
- per game, 6 pairs (2 level types × 3 seeds), rule 5/6; four games, 24 pairs, rule 20/24;
- "base-loss gain at equal lr" holds if pdc-hlg-L-base-tb1 > pdc-mse-L-base AND pdc-hlg-L-base > pdc-mse-L-base-tb2,
  each at the rule's count; otherwise "the base-loss gain depends on the lr" if only one holds, or "no clear effect";
- also stated: per game, the share of the reported base gap (pdc-hlg-L-base − pdc-mse-L-base) left at each lr.

- 2026-11-19 12:48 **Budget raised (owner amendment A5).** GPUs: up to the account's Slurm limits, 8 `general` and
  24 `preempt` (was 4 / 20, A3). Reason: owner instruction. The limits are shared with the other agent on this
  account, so planning uses what is free at submit time; their jobs are never touched. CPU stays 30 cores (A5 is
  silent on it). No job submitted; new work waits for the owner's go-ahead.
