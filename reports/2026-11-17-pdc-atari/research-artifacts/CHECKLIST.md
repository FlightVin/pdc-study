# CHECKLIST — live plan (pdc-study). Updated 2026-11-17 23:25 EST (review 24).
Marks: [x] done · [~] active · [!] blocked · [ ] pending · [D] deferred (A2) · [S] superseded (A3).
Every item names its evidence (→) and its owner (O: orch = me; named sub-agent otherwise).

## 0. Owner instructions — NON-NEGOTIABLE
- [x] A4 (16:54; pushed 003961c 17:26): report §2.1 task setting + training (game images, state/action/reward spaces, network,
      training, MDP nature, Atari evaluation for a newcomer); IQM + optimality gap explained; Figure 2 one game per row +
      HNS; Figure 4 two games per row; pomdp-analysis.md merged into §5; audit; commit + push. Hourly reviews cancelled. O: orch.
- [~] Budget. Until 01:00 17 Nov: ≤ 2 `general` GPUs, ≤ 6 `preempt` GPUs, ≤ 10 CPU cores (standby incl.).
      From 01:00: ≤ 4 / 20 / 30 (A3). [S] by A5.
- [~] Budget (A5, 2026-11-19 12:48; supersedes A3 GPUs): ≤ 8 `general` GPUs and ≤ 24 `preempt` GPUs (the account's
      Slurm limits, shared with the other agent: use what is free, never touch their jobs); ≤ 30 CPU cores (A3 stands).
      Check `ae slurm squeue` before every submission. O: orch.
- [~] Never touch another project's job, branch or directory (`ae-dcogpo-*`, `dco-*`, `tg-*`, `ae-tg-*`, `arnav-*`). O: orch.
- [~] Vault and OGPO repo read-only; nothing run there. O: orch, all sub-agents.
- [~] Online only (A2). Offline work deferred, not cancelled; report says so in "What was run" and "Limits".
- [x] (done 13:47, +227 min; FINDINGS 13:50) Lead game first (A3): Breakout complete (S2 13×3, S3 13×3, F1–F4, manipulation) for the 10:00 interim;
      lead-game jobs get the first free `general` lane; never wait behind another game. O: orch.
- [x] Reports (A3): interim 1 at 10:00, interim 2 at 14:00, final report + audit + certification afterwards. COMPLETE 12:57:
      every job finished; report.md 1e14e18; addendum A1–A6 audited (passes 1–3) and pushed 2298eee.
- [!] owner decision: the username is in pushed commits ef9200f and 5911160 (audit script paths; fixed in 2298eee).
      Rewriting main's history needs a force push; not done without the owner's go-ahead (log 12:57). O: owner.
      (forecast in each interim and each hourly review). Lead game section first; never present one game as an aggregate.
- [~] Hourly review (§8) until the final report; one-shot alarms 08:30, 09:45, 12:30, 13:00. → CronList. O: orch.
- [~] Standing rules: never present unexecuted work as results; do not force a positive result; never claim the
      audit guarantees no errors; privacy (no name/email/keys in external requests or logs).
- [ ] Preempt is a bonus (A3): never run one run in both pools; cancel the queued duplicate when the other starts.
- [~] Renew standbys before they lapse (A3); set job `time=` with margin (A3 supersedes "end before 13:00").

## 1. First run (agent.md) — done 22:41–23:00
- [x] project inspected; harness excluded (`.git/info/exclude`); `ae init --no-claude-md`
- [x] config.sh: AE_REMOTE_REPO, AE_BRANCH=main, AE_REMOTE_ROOT=~/ae-pdc, AE_INV_PREFIX=pdc-inv, standby names/sizes,
      AE_DBG_EXCLUDE (8 nodes). → config.sh
- [x] first commit d258db6 pushed; repo private (gh); Babel clone ~/projects/pdc-study
- [x] ssh + Babel→GitHub ok; `ae setup`: held preempt_qos, preempt_cpu_qos, normal; repo main@d258db6; home 31 GB free
- [x] self-tests skipped (PROJECT §2: harness certified)
- [x] limits measured (one call): normal 8 GPU/user, 10 running, 50 submit; preempt_qos 24 GPU, 24 running, 100
      submit; preempt_cpu_qos 64 cpu/user, 32 cpu/job, 20 running; general MaxTime 2 d, preempt 31 d. Queue at 22:48:
      preempt 1183 PD / 261 R; general 165 PD / 210 R; cpu qos 199 PD / 27 R. → log/2026-11.md
- [x] cluster/CARD.md "Verified on this account" filled (00:15). CPU standby cancelled 00:22 (not needed).

## 2. Step 1 — read and specify (gate before code)
- [x] note 13 in full; note 08 §2–3.5; acx.py make_targets/fit/qloss/Critic/pick_level
- [x] paper: Fig. 4 text, §4.1, App. A, Tab. B.1–B.3 verified against the PDF (pdftotext)
- [x] OGPO flow files summarised (sub-agent "OGPO summary", verified against spec needs; found an old/new
      log-prob normalisation mismatch K+1 vs K in OGPO — not copied). → context/pdc-spec.md §5
- [x] context/pdc-spec.md v1 (heads, targets, losses, open points O1–O7)
- [x] predictions R1–R8 registered before any result → state/DECISIONS.md
- [ ] skim notes 09 §8.9, 12, 06 for Step 3/4 specifics (grep when writing S3 brief and §4.3(a)). O: orch.

## 3. Step 2 online — code and tests
- [x] env: uv venv at $PROJ_DATA/venv: jax 0.5.3 (CUDA, L40S verified), flax 0.10.4, envpool 0.8.4, numpy 1.26.4.
      jax 0.4.35 failed (nvidia.cuda_nvcc path) → IMPLEMENTATION-LOG
- [x] pdc/losses.py, nets.py, learner.py (packed families, hand Adam), replay.py, envs.py, train_online.py
- [x] unit tests 33/33 pass on standby (commit after "sg test tolerance"): HL-Gauss vs paper listing, mean inside,
      edge bias (|y|≥9: mean pulled inward, 9.73 at y=10), NaN fix (clip y); two-hot mean; C51 mass, mean,
      terminal, clipping, brute-force; quantile loss brute force + minimiser; CE minimiser; PDC level targets by
      hand; rand head covers {0..4}; replay stacking/boundaries/valid; sg equality (sg 2e-6 vs no-sg ~1e-3).
- [x] independent review (sub-agent): no wrong result; fixes applied (HL guard clip ±11, replay stack, truncation test,
      RNG streams); recorded SAME padding, TF32 drift of -sg, no mid-run checkpoint. → log 00:20
- [x] envpool vs Dopamine preprocessing: exact after a 1-frame reset no-op (Seaquest, Asterix); ≥99.6 % steps identical (Breakout max 58, Qbert 45).
      → results/pdc-envcheck. O: orch.
- [x] end-to-end run of every arm: standby e2e (4 min) + canary 11182083 (15 min, 1M replay): 13 arms finite, eval + F4 ok.
- [x] speed: 2 head-superset families, patch-matmul convs (= nn.Conv, test), GPU stacking, 2 processes per GPU (1.54×).
- [x] full suite 39/39 at d4591eb (incl. flow tests, stack-1 replay, env truncation).
- [x] canary Pong 13 × 1 seed (11182083): 76 sps old code, all arms finite → results/pdc-canary-pong-s1. 11182084 cancelled (stale code).
- [x] frame budget 5M, 3 seeds, 2 processes/job, mem 7.3 GB/learner → DECISIONS 00:20
- [x] preemption rule: restart unfinished processes from scratch; no checkpoint (jobs 3–4.5 h) → DECISIONS 00:20

## 4. Step 2 online — Breakout (lead) then the other games
- [~] Breakout canary = `pdc-s2-breakout-a` (11182546, seeds 0,1, general) RUNNING since 00:23 (babel-w5-32); first metric
      00:29: ~107 sps, 13 arms finite, returns at random level. Family released 00:32.
- [x] other games Step 2 on preempt (bonus): qbert-b 11182669 (s1,s2), seaquest-a 11182671 (s0,s1), asterix-a 11182672 (s0,s1),
      sqax-c 11182673 (Seaquest s2, Asterix s2). Qbert s0 in pdc-s4m-breakout-ns (general, 01:00). Move to general only by
      cancelling the preempt copy first (A3 item 5).
- [~] s4m RUNNING 08:35. sqax-c cancelled → Seaquest s2 in s3-breakout-b, Asterix s2 in asterix-c (11186421, preempt).
      qbert-b on `general`, released 08:49 after 11186420 started (DECISIONS 08:44). O: orch.
- [!] queue: fair share ~0 → backfill only (log 03:22). s4m HELD 03:30 so Step 3 Breakout goes first; release
      when s3-breakout-a starts. 06:22: other games move to `general` only after s3-breakout-a starts (A3 order). Feasibility audit 05:30: no cut (A3 sets no end time); order Breakout → P1 → P3 → P4 2nd game. O: orch.
- [x] breakout-b 11182981 COMPLETED 04:5x, harvested; s2 + stack-1 final → FINDINGS 05:00.
- [~] `pdc-s2-breakout-b` (11182981: Breakout s2 + manipulation stack 1/sticky) and `pdc-s4m-breakout-ns` (11182982:
      manipulation stack 4/no sticky + Qbert s0) submitted 01:05, general, TimeLimit 10:00. Breakout A ends ≈ 05:30.
- [x] Breakout 13 arms × 3 seeds complete (06:00): 39/39 `complete`, eval + F4 present → FINDINGS 05:50.
- [x] Step 2 DONE on all four games 18:56 (+296 min; sacct, audit 01:33): Qbert 13:21 (FINDINGS 13:29), Asterix 17:28 (17:35), Seaquest 18:54 (19:05). Old: Running: Qbert s0 (s4m), s1–s2 (qbert-b),
      Seaquest s2 (s3-breakout-b). Pending preempt: seaquest-a, asterix-a, asterix-c → move to `general` as lanes free. O: orch.
- [x] Step 3 recipes for Qbert, Seaquest, Asterix written 10:25 (5 jobs, 9 processes; log 10:22). Submit after the
      Step 2 minimums have lanes. O: orch.
- [~] sanity per run: no flat curves, no identical arms, scores within game range, finite losses, GPU asserted.
      04:22 (t 0.94–1.25M): ok; same arm order in 3 seeds; pdc-mse-c51-base lowest score, highest Q.
      02:22 (t 470k): ok in all 5 processes; Q inflation of pdc-mse-c51-base in all 6 instances; c51 slowest.
      01:22 Breakout A (t 235k): ok; anomaly `pdc-mse-c51-base` base Q 2.5–3× `mse` in both seeds → investigate with
      F4 bias + `-sg` control (O: orch). → log 01:22
- [ ] score definitions: training return over last 10 % of frames + eval read (ε 0.001, 5 episodes); human/random
      scores from a cited table (Mnih 2015 / Badia 2020); rliable IQM, optimality gap, stratified bootstrap.
- [D] Step 2 offline (P2), CQL, DQN Replay download — deferred (A2).

## 5. Step 3 online — OGPO-style flow actor (zeroth order)
- [x] code: pdc/flow.py + FlowPacked (PPO on G=8 chains from EMA reference, a'~π̄ bootstrap, four reads); tests pass
      (log-prob vs brute force, ratio 1 at equal params, PPO direction, update + reads).
- [ ] tune σ, PPO clip, actor lr once on Pong (O2, O7); record.
- [x] gate v1 `pdc-s3-gate-g` (11182680) cancelled 01:05: actor collapse (|adv| = 0 from t = 29k) → design refined
      (bounded mean, noise on every step; DECISIONS 01:04; tests added).
- [x] gate v2 `pdc-s3-gate2` (11182986): read 02:35 → Design A FAILS (Pong at random at σ 0.5/1.0; Breakout σ 1.0
      below random; actor ratio dev 0.0). Primary → Design B (pre-registered). → DECISIONS 02:35, log 02:22.
- [x] Design B code 9054027 (tests run as the first step of each job): (Step 2 update and ε-greedy acting unchanged; PPO actor on detached features;
      four reads), bound loss β·relu(|pre|−1)², `sat` metric, σ 0.5; tests (critic path identical to dqn with the
      same seed; actor gradient nonzero at the bound). O: orch.
- [x] family canary = s3-breakout-a (08:43, actor step 29k, s0): ratio dev 0.009–0.083, sat ≤ 0.004; test_flow 7/7.
      11183809 cancelled (redundant). → DECISIONS 08:44. O: orch.
- [x] Breakout Step 3 13 × 3: pdc-s3-breakout-a + -b COMPLETED (Seaquest s2 inside -b); FINDINGS 13:29. O: orch.
- [~] Step 3 other games: Qbert DONE 22:44 (FINDINGS 22:55); Seaquest DONE 23:22 (FINDINGS 23:27); Asterix s2 DONE 22:30.
      Asterix DONE 01:00 (FINDINGS 01:02). Step 3 MINIMUM MET (4 × 13 × 3). O: orch.
- [S] verify the freeze cause on gate2 params: gate2 cancelled before saving them; mechanism shown by unit test.
- [ ] control (X): actor with its own trunk on a reduced arm set; Design A with the bound loss as control; first-order flow actor.
- [D] Step 3 offline (P5) — deferred (A2).

## 6. Step 4 — POMDP and features
- [ ] (a) written analysis (half page): frame stack/velocity, sticky actions, flicker/max-pool, hidden timers,
      27k limit, reward clipping; note 13 §7 prediction (no learned memory → loss cannot change what is known).
- [x] Breakout probes F1–F3 on Step 2 checkpoints: v2 `pdc-p-breakout2` (11185290, 978d3a8) → FINDINGS 05:58.
      v1 11185207 rejected (artefact, log 05:51). Step 3 checkpoints: after Step 3 runs. O: orch.
- [x] probe robustness: v3 `pdc-p-breakout3` (11186233, 3 min) → FINDINGS 08:35: reward/life-5 track score on both
      state sets; srank does not; F1 flat only on mse states; RAM probe unusable. Interim 1 §5 updated (ba4358b). O: orch.
- [ ] F1 return probe, F2 hidden-variable probes (executed action under sticky, reward/termination k ahead, RAM if
      available), F3 effective rank / dead units / norm, F4 value accuracy (from eval traces), F5 if time.
- [ ] (d) manipulation on Breakout (lead): arms mse, hlgauss, c51, qr, pdc-mse-c51-base, pdc-hlg-c51-base ×
      {stack 1 + sticky, stack 4 no sticky} × 3 seeds. Breakout DONE (FINDINGS 13:29).
- [x] (d) second game (P4 MINIMUM, missed until 22:32): Asterix, same 6 arms × 2 conditions × 3 seeds:
      pdc-s4m-asterix (11195803, general) COMPLETED 03:38 (sacct), harvested; FINDINGS 03:41; D13 (score choice). O: orch.
- [~] probes F1–F3 on the other games' Step 2 checkpoints (P4 MINIMUM): pdc-p-others-s2 (11195810) DONE 00:45
      (FINDINGS 00:47; 3 games × 13 arms × 3 seeds × 2 sets). Then their Step 3 checkpoints: recipe exp/pdc-p-others-s3.sh written 22:58 (6 phases; general) DONE 01:11 (11196977; FINDINGS 01:14). Probes on all 4 games × both steps DONE. O: orch.
- [x] (c) controls: `pdc-x-ctrl-breakout` (11183210) COMPLETED 06:05, harvested; read in FINDINGS 06:10 (dqn-path diff
      checked 8d0355b..3043ca5). O: orch.
- [x] (c) C1 control `pdc-x-lr-breakout` (11198573, 8dc18cf; DECISIONS 05:25) COMPLETED 07:19, harvested; FINDINGS 07:22
      (rule: training "loss explains", 3/3 both; eval "no clear attribution"). O: orch.
      Priority raised by the 01:22 anomaly: the -sg arm separates "trunk shaped by levels" from other causes.

## 7. Analysis, reports, audit
- [x] laptop analysis venv `.venv-analysis` (rliable, matplotlib, pandas, scipy).
- [x] analysis script (9ed8363, 06:45): passenger selection, --partial-ok, F4, probes, manipulation figures; checked by
      eye on partial-0630 (Breakout). Step 3 reads figure untested until passenger runs exist. O: orch.
- [x] interim 1 delivered 09:45 (reports/2026-11-17-pdc-atari/report.md; numbers recomputed independently, log 09:45). O: orch.
- [x] interim 2 written 13:29, traced (audit/trace_check.py + hand pass; log 13:00–13:30), pushed c62fa67. O: orch.
- [~] final report: DRAFT drafts/final-report.md (01:14; 844 words; trace_check 0 unmatched; placeholders = Asterix manipulation, data time). §6 row for paper Fig. 15 (HL-Gauss loses its lead without sticky actions; Breakout: lead grows 40 → 62, one game); limits: learning-rate confound C1 in the base-loss factor; deterministic aggregate bootstrap DONE (global seed; byte-identical numbers.json, log 20:35); manifest.csv with the node of every run (mixed L40S/A6000/L40, log 14:22) — generator analysis/manifest.py done 66f73dc, gate2 and canary rows marked (`used`, 01:05); trace_check tied to keys DONE 21:50 (log); ρ and gaps added 22:40; partial audit DONE 01:33 (drafts/audit-partial.md; 6 mismatches fixed, log 01:33); final audit supplement after the Asterix manipulation; deviations, manifest. O: orch.
- [x] Breakout Step 3 probes: pdc-p-breakout-s3 11189504 COMPLETED 13:47 → FINDINGS 13:50. Breakout complete (A3). O: orch.
- [x] final report + deviations.md + manifest.csv + audit.md + certification: report.md pushed 1e14e18; addendum A1–A6 pushed 2298eee (log, final entry
      18 Nov). Audit passes A–D: 357 checks, 23 mismatches, all fixed. O: orch + audit sub-agent.
- [x] x-ctrl + x-lr Breakout → addendum-2026-11-18.md, audited (114 items, 2 rounding fixes, 5 objections taken), pushed ef9200f (07:28). O: orch.
- [x] x-lr on Qbert, Seaquest, Asterix (11198959/60/61) COMPLETED 08:44/08:52/09:04, harvested; FINDINGS 09:07. Addendum
      A4/A5 audited (pass 2: 103 items, 2 mismatches fixed, 5 objections taken); pushed 5911160. O: orch.
- [x] x-lrp: PDC base factor lr control (pdc-mse-{c51,qr}-base-tb2, pdc-hlg-{c51,qr}-base-tb1; 624ffe0; DECISIONS 09:23).
      [x] 4 jobs COMPLETED 12:19/12:24/12:44/12:28 (sacct), harvested; 48 runs complete, n_eval 5 (log 12:47).
      [x] read: 15/24 at MSE's lr, 23/24 at HL-Gauss's lr → depends on the lr (FINDINGS 12:47).
      [x] addendum A6 + 48 manifest rows (old 30 rows unchanged, diff checked).
      [x] audit pass 3: 94 items, 93 match, 0 mismatch, 1 cannot verify; 7 objections fixed → pushed 2298eee (12:57).
- [S] "14:00 final certified report", 12:30 "launch nothing new", 13:00 freeze/cancel, `time=` ends before 13:00 (A3).
