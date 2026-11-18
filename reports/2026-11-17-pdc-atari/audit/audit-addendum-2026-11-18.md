# Audit of addendum-2026-11-18.md

Purpose: check every number and factual claim in `addendum-2026-11-18.md` against raw files. Auditor: independent
pass, 2026-11-18 07:27 EST. Script: `audit/audit_addendum_2026-11-18.py` (stdlib + numpy; reads `curves.json`,
both manifests, `LEDGER.jsonl`, `DECISIONS.md`, `PROJECT.md`, job `tail.log`, and git). Values are compared at the
addendum's precision (0.1 for scores and gaps, 0.01 for bias), from unrounded data.

## Result

Counts: items 114, match 112, mismatch 2, cannot verify 0

Mismatches (both are rounding errors of 0.1; no count, mean or verdict changes):

| id | addendum | correct |
|---|---|---|
| A2 `pdc-mse-c51-base` s1 training return | 10.8 | 10.7 (10.746) |
| A3 `hlgauss` − `hlgauss-tb1` s1 training gap | +34.7 | +34.6 (+34.650 = 55.941 − 21.292) |

Notes on scope:
- The `dqn` path check compares `pdc/learner.py` from `head_means` to `class FlowPacked` (includes `td_loss`,
  `adam_step`, `Packed`) as text at d4591eb, 8d0355b, 3043ca5 and 8dc18cf: identical. `nets.py`, `losses.py`,
  `replay.py` have no diff. All `learner.py`/`train_online.py`/`flow.py` changes are in `FlowPacked`, the flow or
  passenger branches, `ppo_loss`, a `bound_coef` meta key, and two new `ARMS` entries. `probes.py` also changed
  (not on the training path).
- `general` pool: both job `tail.log` files print `qos=normal part=general`.
- GPU types come from the job `tail.log` (`NVIDIA L40`, `NVIDIA RTX A6000`).
- "Registered before the run": DECISIONS entry 05:25, commit 8dc18cf 05:25:18, ledger submit 05:25:43 EST,
  start 05:29:07. The rule precedes the start; its order against the submit is within one minute.
- "No written reading rule" for `-sg`/`-l1x4`: PROJECT §4.3(c) lists the arms; no decision rule text was found.

## Objections to interpretation

1. **A3 "the loss effect is real" overclaims.** At lr 6.25e-5 the training gaps are +1.1 / +1.7 / +2.4. The
   `-sg` arm is the `mse` learner by construction (PROJECT §4.3(c) requires step-for-step equality), yet
   `-sg` − `mse` across nodes is −2.5 / −0.3 / +2.0 (training) and −3.0 / −3.8 / +6.2 (eval). The cross-node noise
   is as large as the loss gap. The 3/3 rule is met, but "real" is not supported. Quote the rule's verdict
   ("loss explains the gap") and state this noise level.
2. **A3 "most of the +35.1 comes from the higher learning rate" depends on the decomposition order.** lr first:
   +33.4 lr, +1.7 loss. Loss first: +20.8 loss, +14.4 lr. The interaction is about +19. Say that the two factors
   interact, not that one explains most of the gap. The sentence also sits uneasily next to the rule's verdict
   "loss explains the gap".
3. **A2 "not through the level heads' outputs" is not tested.** In `pdc-mse-c51-base` the base head alone acts and
   forms the target (`td_loss`: `h = 0`, target from `mt[0]`), so level outputs never reach acting or the base
   target in any arm. `-sg` rules out nothing on that side.
4. **A2 "`-sg` against `mse` shows no clear effect"** reads as an effect estimate. The two are identical by
   construction, so this comparison measures run-to-run noise (hardware, process batching), not an effect.
5. **A4 hardware** names only GPU types. babel-w5-16 also lacks `avx512f` (log 2026-11, line 536); the card warns
   that CPU instruction sets can change simulator states. Mention it.

## Item table (script output)

| id | claim | recomputed | verdict |
|---|---|---|---|
| A1-ctrl-job | pdc-x-ctrl-breakout job 11183210 | 11183210 | match |
| A1-ctrl-sha | pdc-x-ctrl-breakout commit 3043ca5 | 3043ca5 | match |
| A1-ctrl-arms | pdc-x-ctrl-breakout arms pdc-mse-c51-base-sg/pdc-mse-c51-base-l1x4 | pdc-mse-c51-base-sg/pdc-mse-c51-base-l1x4 | match |
| A1-ctrl-seeds | pdc-x-ctrl-breakout seeds 0,1,2 | [0, 1, 2] | match |
| A1-ctrl-end | pdc-x-ctrl-breakout ended 06:05 | 06:05 | match |
| A1-ctrl-setting | stack 4, sticky 0.25, 5M frames (dqn, complete) | (4, 0.25, 5000000.0, 'complete', 1250000, 'dqn') | match |
| A1-ctrl-pool | `general` pool | tail.log: part=general | match |
| A1-lr-job | pdc-x-lr-breakout job 11198573 | 11198573 | match |
| A1-lr-sha | pdc-x-lr-breakout commit 8dc18cf | 8dc18cf | match |
| A1-lr-arms | pdc-x-lr-breakout arms mse-tb2/hlgauss-tb1 | mse-tb2/hlgauss-tb1 | match |
| A1-lr-seeds | pdc-x-lr-breakout seeds 0,1,2 | [0, 1, 2] | match |
| A1-lr-end | pdc-x-lr-breakout ended 07:19 | 07:19 | match |
| A1-lr-setting | stack 4, sticky 0.25, 5M frames (dqn, complete) | (4, 0.25, 5000000.0, 'complete', 1250000, 'dqn') | match |
| A1-lr-pool | `general` pool | tail.log: part=general | match |
| A1-eval5 | eval read of 5 episodes; all 12 reads have 5 | 12 reads, (n_eval,len) set {(5, 5)} | match |
| A1-evalmean | (implicit) eval read = mean of eval_returns | all 51 reads consistent: True | match |
| A1-s2-sha | Step 2 pairs at d4591eb, 8d0355b | 8d0355b,d4591eb | match |
| A4-s2-nodes | Step 2 pairs on babel-w5-32, babel-v5-20 | babel-v5-20,babel-w5-32 | match |
| A4-x-nodes | controls on babel-w5-16 (ctrl), babel-w9-32 (lr) | {'pdc-x-ctrl-breakout': ['babel-w5-16'], 'pdc-x-lr-breakout': ['babel-w9-32']} | match |
| A4-gpu | w5-16 L40, w9-32 A6000 | {'pdc-x-ctrl-breakout': 'L40', 'pdc-x-lr-breakout': 'A6000'} | match |
| A0-report | report.md at 1e14e18, 04:04 | 1e14e18 2026-11-18 04:03:48 -0500 | match |
| A1-dqnpath | dqn path unchanged across d4591eb/8d0355b/3043ca5/8dc18cf except flow/passenger and new arms | nets/losses/replay untouched=True; head_means..Packed (incl. td_loss, adam_step) text identical=True; dqn branch lines identical=True; learner.py ARMS additions=2 | match |
| A3-lr | mse-tb2 lr 2.5e-4 eps 3.125e-4; hlgauss-tb1 lr 6.25e-5 eps 1.5e-4 | 8dc18cf learner.py ARMS/TB1/TB2 | match |
| A3-lr-s2 | (implicit) Step 2 mse at TB1, hlgauss at TB2 in d4591eb/8d0355b | learner.py | match |
| A1-registered | lr arms and reading rule registered before the run (DECISIONS 05:25) | DECISIONS 05:25 entry present=True; ledger submit 2026-11-18T10:25:43Z (UTC); start 2026-11-18T05:29:07 | match |
| A1-sg-planned | -sg/-l1x4 planned in PROJECT §4.3(c), no written reading rule | PROJECT §4.3(c) lists both arms; no decision rule text found | match |
| A2-mse-s0-train | mse s0 training 20.9 | 20.898 | match |
| A2-mse-s0-eval | mse s0 eval 21.6 | 21.600 | match |
| A2-mse-s0-bias | mse s0 bias -0.17 | -0.1675 | match |
| A2-mse-s1-train | mse s1 training 19.6 | 19.559 | match |
| A2-mse-s1-eval | mse s1 eval 26.8 | 26.800 | match |
| A2-mse-s1-bias | mse s1 bias -0.21 | -0.2127 | match |
| A2-mse-s2-train | mse s2 training 17.7 | 17.681 | match |
| A2-mse-s2-eval | mse s2 eval 21.4 | 21.400 | match |
| A2-mse-s2-bias | mse s2 bias -0.37 | -0.3717 | match |
| A2-pdc-mse-c51-base-s0-train | pdc-mse-c51-base s0 training 9.3 | 9.300 | match |
| A2-pdc-mse-c51-base-s0-eval | pdc-mse-c51-base s0 eval 6.6 | 6.600 | match |
| A2-pdc-mse-c51-base-s0-bias | pdc-mse-c51-base s0 bias +2.64 | +2.6390 | match |
| A2-pdc-mse-c51-base-s1-train | pdc-mse-c51-base s1 training 10.8 | 10.746 | mismatch |
| A2-pdc-mse-c51-base-s1-eval | pdc-mse-c51-base s1 eval 9.0 | 9.000 | match |
| A2-pdc-mse-c51-base-s1-bias | pdc-mse-c51-base s1 bias +4.10 | +4.1037 | match |
| A2-pdc-mse-c51-base-s2-train | pdc-mse-c51-base s2 training 9.6 | 9.592 | match |
| A2-pdc-mse-c51-base-s2-eval | pdc-mse-c51-base s2 eval 9.4 | 9.400 | match |
| A2-pdc-mse-c51-base-s2-bias | pdc-mse-c51-base s2 bias +3.27 | +3.2743 | match |
| A2-pdc-mse-c51-base-sg-s0-train | pdc-mse-c51-base-sg s0 training 18.4 | 18.361 | match |
| A2-pdc-mse-c51-base-sg-s0-eval | pdc-mse-c51-base-sg s0 eval 18.6 | 18.600 | match |
| A2-pdc-mse-c51-base-sg-s0-bias | pdc-mse-c51-base-sg s0 bias -0.23 | -0.2251 | match |
| A2-pdc-mse-c51-base-sg-s1-train | pdc-mse-c51-base-sg s1 training 19.3 | 19.303 | match |
| A2-pdc-mse-c51-base-sg-s1-eval | pdc-mse-c51-base-sg s1 eval 23.0 | 23.000 | match |
| A2-pdc-mse-c51-base-sg-s1-bias | pdc-mse-c51-base-sg s1 bias -0.27 | -0.2749 | match |
| A2-pdc-mse-c51-base-sg-s2-train | pdc-mse-c51-base-sg s2 training 19.7 | 19.680 | match |
| A2-pdc-mse-c51-base-sg-s2-eval | pdc-mse-c51-base-sg s2 eval 27.6 | 27.600 | match |
| A2-pdc-mse-c51-base-sg-s2-bias | pdc-mse-c51-base-sg s2 bias -0.17 | -0.1711 | match |
| A2-pdc-mse-c51-base-l1x4-s0-train | pdc-mse-c51-base-l1x4 s0 training 5.6 | 5.596 | match |
| A2-pdc-mse-c51-base-l1x4-s0-eval | pdc-mse-c51-base-l1x4 s0 eval 6.0 | 6.000 | match |
| A2-pdc-mse-c51-base-l1x4-s0-bias | pdc-mse-c51-base-l1x4 s0 bias +4.14 | +4.1378 | match |
| A2-pdc-mse-c51-base-l1x4-s1-train | pdc-mse-c51-base-l1x4 s1 training 5.7 | 5.673 | match |
| A2-pdc-mse-c51-base-l1x4-s1-eval | pdc-mse-c51-base-l1x4 s1 eval 2.6 | 2.600 | match |
| A2-pdc-mse-c51-base-l1x4-s1-bias | pdc-mse-c51-base-l1x4 s1 bias +5.46 | +5.4628 | match |
| A2-pdc-mse-c51-base-l1x4-s2-train | pdc-mse-c51-base-l1x4 s2 training 5.1 | 5.130 | match |
| A2-pdc-mse-c51-base-l1x4-s2-eval | pdc-mse-c51-base-l1x4 s2 eval 9.6 | 9.600 | match |
| A2-pdc-mse-c51-base-l1x4-s2-bias | pdc-mse-c51-base-l1x4 s2 bias +4.98 | +4.9840 | match |
| A2-b1a | -sg > base 3/3 training | 3/3 | match |
| A2-b1b | -sg > base 3/3 eval | 3/3 | match |
| A2-b1c | -sg > mse 1/3 training | 1/3 | match |
| A2-b1d | -sg > mse 1/3 eval | 1/3 | match |
| A2-b3a | -l1x4 < base 3/3 training | 3/3 | match |
| A2-b3b | -l1x4 < base 2/3 eval | 2/3 | match |
| A2-b3c | -l1x4 bias > base 3/3 | 3/3 | match |
| A2-b1e | -sg bias returns to mse level | sg [-0.23, -0.27, -0.17] vs mse [-0.17, -0.21, -0.37] | match |
| A3-hlgauss-mse-train-s0 | hlgauss - mse train s0 +30.4 | +30.422 | match |
| A3-hlgauss-mse-train-s1 | hlgauss - mse train s1 +36.4 | +36.382 | match |
| A3-hlgauss-mse-train-s2 | hlgauss - mse train s2 +38.6 | +38.569 | match |
| A3-hlgauss-mse-train-mean | hlgauss - mse train mean +35.1 | +35.124 | match |
| A3-hlgauss-mse-eval-s0 | hlgauss - mse eval s0 +55.4 | +55.400 | match |
| A3-hlgauss-mse-eval-s1 | hlgauss - mse eval s1 +21.2 | +21.200 | match |
| A3-hlgauss-mse-eval-s2 | hlgauss - mse eval s2 +43.2 | +43.200 | match |
| A3-hlgauss-mse-eval-mean | hlgauss - mse eval mean +39.9 | +39.933 | match |
| A3-hlgauss-tb1-mse-train-s0 | hlgauss-tb1 - mse train s0 +1.1 | +1.054 | match |
| A3-hlgauss-tb1-mse-train-s1 | hlgauss-tb1 - mse train s1 +1.7 | +1.732 | match |
| A3-hlgauss-tb1-mse-train-s2 | hlgauss-tb1 - mse train s2 +2.4 | +2.411 | match |
| A3-hlgauss-tb1-mse-train-mean | hlgauss-tb1 - mse train mean +1.7 | +1.732 | match |
| A3-hlgauss-tb1-mse-eval-s0 | hlgauss-tb1 - mse eval s0 +2.6 | +2.600 | match |
| A3-hlgauss-tb1-mse-eval-s1 | hlgauss-tb1 - mse eval s1 +1.2 | +1.200 | match |
| A3-hlgauss-tb1-mse-eval-s2 | hlgauss-tb1 - mse eval s2 -4.0 | -4.000 | match |
| A3-hlgauss-tb1-mse-eval-mean | hlgauss-tb1 - mse eval mean -0.1 | -0.067 | match |
| A3-hlgauss-mse-tb2-train-s0 | hlgauss - mse-tb2 train s0 +17.9 | +17.886 | match |
| A3-hlgauss-mse-tb2-train-s1 | hlgauss - mse-tb2 train s1 +26.9 | +26.850 | match |
| A3-hlgauss-mse-tb2-train-s2 | hlgauss - mse-tb2 train s2 +17.5 | +17.536 | match |
| A3-hlgauss-mse-tb2-train-mean | hlgauss - mse-tb2 train mean +20.8 | +20.757 | match |
| A3-hlgauss-mse-tb2-eval-s0 | hlgauss - mse-tb2 eval s0 +51.8 | +51.800 | match |
| A3-hlgauss-mse-tb2-eval-s1 | hlgauss - mse-tb2 eval s1 +19.0 | +19.000 | match |
| A3-hlgauss-mse-tb2-eval-s2 | hlgauss - mse-tb2 eval s2 +30.4 | +30.400 | match |
| A3-hlgauss-mse-tb2-eval-mean | hlgauss - mse-tb2 eval mean +33.7 | +33.733 | match |
| A3-mse-tb2-mse-train-s0 | mse-tb2 - mse train s0 +12.5 | +12.536 | match |
| A3-mse-tb2-mse-train-s1 | mse-tb2 - mse train s1 +9.5 | +9.532 | match |
| A3-mse-tb2-mse-train-s2 | mse-tb2 - mse train s2 +21.0 | +21.033 | match |
| A3-mse-tb2-mse-train-mean | mse-tb2 - mse train mean +14.4 | +14.367 | match |
| A3-mse-tb2-mse-eval-s0 | mse-tb2 - mse eval s0 +3.6 | +3.600 | match |
| A3-mse-tb2-mse-eval-s1 | mse-tb2 - mse eval s1 +2.2 | +2.200 | match |
| A3-mse-tb2-mse-eval-s2 | mse-tb2 - mse eval s2 +12.8 | +12.800 | match |
| A3-mse-tb2-mse-eval-mean | mse-tb2 - mse eval mean +6.2 | +6.200 | match |
| A3-hlgauss-hlgauss-tb1-train-s0 | hlgauss - hlgauss-tb1 train s0 +29.4 | +29.368 | match |
| A3-hlgauss-hlgauss-tb1-train-s1 | hlgauss - hlgauss-tb1 train s1 +34.7 | +34.650 | mismatch |
| A3-hlgauss-hlgauss-tb1-train-s2 | hlgauss - hlgauss-tb1 train s2 +36.2 | +36.158 | match |
| A3-hlgauss-hlgauss-tb1-train-mean | hlgauss - hlgauss-tb1 train mean +33.4 | +33.392 | match |
| A3-hlgauss-hlgauss-tb1-eval-s0 | hlgauss - hlgauss-tb1 eval s0 +52.8 | +52.800 | match |
| A3-hlgauss-hlgauss-tb1-eval-s1 | hlgauss - hlgauss-tb1 eval s1 +20.0 | +20.000 | match |
| A3-hlgauss-hlgauss-tb1-eval-s2 | hlgauss - hlgauss-tb1 eval s2 +47.2 | +47.200 | match |
| A3-hlgauss-hlgauss-tb1-eval-mean | hlgauss - hlgauss-tb1 eval mean +40.0 | +40.000 | match |
| A3-rule-train | rule on training: HL-Gauss > MSE at both lr 3/3 -> loss | loss explains the gap | match |
| A3-rule-eval | rule on eval: no clear attribution | mixed / no clear attribution | match |
| A3-rule-eval-n | eval gap at lr 6.25e-5 holds in 2/3 | 2/3 | match |
| A3-rule-train-n | training: 3/3 at both lr | 3/3, 3/3 | match |

# Pass 2 (four-game version)

Purpose: check the new and reworded parts of the four-game addendum. Auditor: independent pass, 2026-11-18 09:09 EST.
Script: `audit/audit_addendum_2026-11-18_pass2.py` (stdlib + numpy). Step 2 references were selected from
`results/*/**/curves.json` (game, stack 4, sticky 0.25, algo `dqn`, arms include `mse` and `hlgauss`, `pdc-x-*`
excluded). Each (arm, game, seed) occurs once. Qbert s0 comes from `pdc-s4m-breakout-ns`, Seaquest s2 from
`pdc-s3-breakout-b`, Asterix s2 from `pdc-s2-asterix-c`.

## Result (pass 2)

Counts (pass 2): items 103, match 100, mismatch 2, cannot verify 1

| id | addendum | correct |
|---|---|---|
| A1 registration time | "07:25 for the four-game rule" | The DECISIONS heading is `2026-11-18 07:24`. The rule was still written before the submissions (DECISIONS.md mtime 07:24:43; ledger submits 07:25:10–07:25:29 EST). |
| A4 four-game rule | applied | Not fully as written. The 07:24 rule says "the share of the reported gap left at each equal lr is stated per game". A4 gives no shares. Recomputed (training, lr 6.25e-5 / lr 2.5e-4): Breakout +5 % / +59 %, Qbert −84 % / +101 %, Seaquest +3 % / +75 %, Asterix −120 % / +185 %. The pass/fail verdict (5/12, 12/12 → fails) is correct. |

Cannot verify: the `-sg` unit test. `tests/test_learner.py::test_stopgrad_base_follows_mse` (3043ca5) exists. It
asserts that the trunk and base head match `mse` within 2e-5 after 12 updates at "highest" matmul precision. The test
was not run (rules). The production code sets no matmul precision, so production runs use the default precision.

Verified and correct: all A4 cells (20 means, 20 seed counts), the pair totals, eval totals 8/12, 4/12 and 10/12,
Qbert `mse-tb2` eval (75, 2,825), "loses 3/3 on Qbert and Asterix", "MSE 9/12; lowers MSE on Asterix in 2/3",
the unregistered best-of-two-lr 12/12, per-game 05:25 verdicts (Breakout "loss", the rest "no clear
attribution"), A5 (no control run shares a node with its pairs), the A2 margins (8.6–10.1, 12.0–18.2), the noise
values, the interaction (+19.0), the new job IDs, commit, end times, `general` pool, and the 30 reads of 5 episodes. The `dqn`
path is identical at d4591eb, 7eedb0f, 8d0355b, 33f1e9a, 3043ca5 and 8dc18cf, except for the two new arm entries.

## Objections (pass 2)

1. **The four-game rule omits a required output.** State the per-game shares (table above). They show the point
   better than the means: at lr 6.25e-5 almost nothing of the gap is left on Breakout and Seaquest (+5 %, +3 %), and
   it reverses on Qbert and Asterix.
2. **"Loses 3/3 on Qbert and Asterix" needs the noise caveat.** Asterix s1 is −11.3 and Seaquest s0 is −7.3.
   The addendum states that these games have no noise measurement. One of the Asterix "losses" can be noise.
   Qbert (−66 to −770) is clearer.
3. **"Qbert's eval read is unusable for ranking … as in the report" overstates the report.** The report says the
   read "agrees poorly" with training return (ρ 0.55). It does not call it unusable.
4. **A5 hardware caveat is incomplete.** The Asterix Step 2 references s0 and s1 ran on babel-w5-16, the node
   without `avx512f`. Its controls ran on babel-m5-20. The CPU-feature caveat applies to Asterix pairs too, not only
   to the stop-gradient job.
5. **A5's audit sentence is now stale.** "The rewording after the audit was not re-audited" is no longer true after
   this pass. Update it with these counts.

## Item table (pass 2, script output)

| id | claim | recomputed | verdict |
|---|---|---|---|
| R-refs | each (arm, game, seed) once among references and controls | missing [], duplicates [] | match |
| R-setting | all runs complete, 5M frames (1.25M agent steps) | True | match |
| A1-manifest-rows | manifest has 30 rows | 30 | match |
| A1-pdc-x-ctrl-breakout-job | pdc-x-ctrl-breakout job 11183210 | 11183210 | match |
| A1-pdc-x-ctrl-breakout-sha | pdc-x-ctrl-breakout commit 3043ca5 | 3043ca5 | match |
| A1-pdc-x-ctrl-breakout-end | pdc-x-ctrl-breakout ended 06:05 | 06:05 | match |
| A1-pdc-x-ctrl-breakout-arms | pdc-x-ctrl-breakout arms ['pdc-mse-c51-base-sg', 'pdc-mse-c51-base-l1x4'], seeds 0-2 | ['pdc-mse-c51-base-sg', 'pdc-mse-c51-base-l1x4'] [0, 1, 2] | match |
| A1-pdc-x-ctrl-breakout-pool | pdc-x-ctrl-breakout `general` pool | part=general | match |
| A1-pdc-x-lr-breakout-job | pdc-x-lr-breakout job 11198573 | 11198573 | match |
| A1-pdc-x-lr-breakout-sha | pdc-x-lr-breakout commit 8dc18cf | 8dc18cf | match |
| A1-pdc-x-lr-breakout-end | pdc-x-lr-breakout ended 07:19 | 07:19 | match |
| A1-pdc-x-lr-breakout-arms | pdc-x-lr-breakout arms ['mse-tb2', 'hlgauss-tb1'], seeds 0-2 | ['mse-tb2', 'hlgauss-tb1'] [0, 1, 2] | match |
| A1-pdc-x-lr-breakout-pool | pdc-x-lr-breakout `general` pool | part=general | match |
| A1-pdc-x-lr-qbert-job | pdc-x-lr-qbert job 11198959 | 11198959 | match |
| A1-pdc-x-lr-qbert-sha | pdc-x-lr-qbert commit 8dc18cf | 8dc18cf | match |
| A1-pdc-x-lr-qbert-end | pdc-x-lr-qbert ended 08:44 | 08:44 | match |
| A1-pdc-x-lr-qbert-arms | pdc-x-lr-qbert arms ['mse-tb2', 'hlgauss-tb1'], seeds 0-2 | ['mse-tb2', 'hlgauss-tb1'] [0, 1, 2] | match |
| A1-pdc-x-lr-qbert-pool | pdc-x-lr-qbert `general` pool | part=general | match |
| A1-pdc-x-lr-seaquest-job | pdc-x-lr-seaquest job 11198960 | 11198960 | match |
| A1-pdc-x-lr-seaquest-sha | pdc-x-lr-seaquest commit 8dc18cf | 8dc18cf | match |
| A1-pdc-x-lr-seaquest-end | pdc-x-lr-seaquest ended 08:52 | 08:52 | match |
| A1-pdc-x-lr-seaquest-arms | pdc-x-lr-seaquest arms ['mse-tb2', 'hlgauss-tb1'], seeds 0-2 | ['mse-tb2', 'hlgauss-tb1'] [0, 1, 2] | match |
| A1-pdc-x-lr-seaquest-pool | pdc-x-lr-seaquest `general` pool | part=general | match |
| A1-pdc-x-lr-asterix-job | pdc-x-lr-asterix job 11198961 | 11198961 | match |
| A1-pdc-x-lr-asterix-sha | pdc-x-lr-asterix commit 8dc18cf | 8dc18cf | match |
| A1-pdc-x-lr-asterix-end | pdc-x-lr-asterix ended 09:04 | 09:04 | match |
| A1-pdc-x-lr-asterix-arms | pdc-x-lr-asterix arms ['mse-tb2', 'hlgauss-tb1'], seeds 0-2 | ['mse-tb2', 'hlgauss-tb1'] [0, 1, 2] | match |
| A1-pdc-x-lr-asterix-pool | pdc-x-lr-asterix `general` pool | part=general | match |
| A1-30reads | all 30 control reads have 5 episodes | 30 reads, set {(5, 5)} | match |
| A1-refsha | reference commits d4591eb, 7eedb0f, 8d0355b, 33f1e9a | 33f1e9a,7eedb0f,8d0355b,d4591eb | match |
| A1-dqnpath | dqn path same in d4591eb/7eedb0f/8d0355b/33f1e9a/3043ca5/8dc18cf | nets/losses/replay no diff=True; head_means..Packed identical=True; dqn branch lines identical=True; pre-existing ARMS identical=True | match |
| A1-reg-0525 | Breakout rule at DECISIONS 05:25 | heading present=True | match |
| A1-reg-0725 | four-game rule at DECISIONS 07:25 | 07:25 heading present=False; heading is 07:24=True | mismatch |
| A1-reg-before | four-game rule registered before the runs | heading 07:24; ledger submits (UTC) ['2026-11-18T12:25:10Z', '2026-11-18T12:25:20Z', '2026-11-18T12:25:29Z'] = 07:25:10-07:25:29 EST | match |
| A2-tab-base-s1 | pdc-mse-c51-base s1 training 10.7 (fixed) | 10.746 | match |
| A2-sg-margin-train | -sg beats base by 8.6 to 10.1 (train) | 8.56 to 10.09; per seed [9.06, 8.56, 10.09] | match |
| A2-sg-margin-eval | -sg beats base by 12.0 to 18.2 (eval) | 12.00 to 18.20; per seed [12.0, 14.0, 18.2] | match |
| A2-noise-train | -sg - mse noise (train) [-2.5, -0.3, 2.0] | [-2.54, -0.26, 2.0] | match |
| A2-noise-eval | -sg - mse noise (eval) [-3.0, -3.8, 6.2] | [-3.0, -3.8, 6.2] | match |
| A2-unittest | -sg base head follows mse step for step in float32 (unit test) | tests referencing level_sg at 3043ca5: 3043ca5:tests/test_learner.py (test not run) | cannot verify |
| A3-fix-s1 | Breakout hlgauss - hlgauss-tb1 s1 training +34.6 (fixed) | +34.650 | match |
| A3-noise | lr 6.25e-5 gap +1.1 to +2.4 vs noise -2.5 to +2.0 | +1.05 to +2.41 | match |
| A3-interaction | HL-Gauss gains more from higher lr than MSE, by about 19 (Breakout training) | +19.03 | match |
| A4-Breakout-rep-mean | Breakout rep mean +35.1 | +35.12 | match |
| A4-Breakout-rep-n | Breakout rep 3/3 | 3/3 | match |
| A4-Breakout-loss_lo-mean | Breakout loss_lo mean +1.7 | +1.73 | match |
| A4-Breakout-loss_lo-n | Breakout loss_lo 3/3 | 3/3 | match |
| A4-Breakout-loss_hi-mean | Breakout loss_hi mean +20.8 | +20.76 | match |
| A4-Breakout-loss_hi-n | Breakout loss_hi 3/3 | 3/3 | match |
| A4-Breakout-lr_mse-mean | Breakout lr_mse mean +14.4 | +14.37 | match |
| A4-Breakout-lr_mse-n | Breakout lr_mse 3/3 | 3/3 | match |
| A4-Breakout-lr_hl-mean | Breakout lr_hl mean +33.4 | +33.39 | match |
| A4-Breakout-lr_hl-n | Breakout lr_hl 3/3 | 3/3 | match |
| A4-Qbert-rep-mean | Qbert rep mean +486.9 | +486.89 | match |
| A4-Qbert-rep-n | Qbert rep 3/3 | 3/3 | match |
| A4-Qbert-loss_lo-mean | Qbert loss_lo mean -410.6 | -410.64 | match |
| A4-Qbert-loss_lo-n | Qbert loss_lo 0/3 | 0/3 | match |
| A4-Qbert-loss_hi-mean | Qbert loss_hi mean +490.6 | +490.59 | match |
| A4-Qbert-loss_hi-n | Qbert loss_hi 3/3 | 3/3 | match |
| A4-Qbert-lr_mse-mean | Qbert lr_mse mean -3.7 | -3.70 | match |
| A4-Qbert-lr_mse-n | Qbert lr_mse 2/3 | 2/3 | match |
| A4-Qbert-lr_hl-mean | Qbert lr_hl mean +897.5 | +897.53 | match |
| A4-Qbert-lr_hl-n | Qbert lr_hl 3/3 | 3/3 | match |
| A4-Seaquest-rep-mean | Seaquest rep mean +1299.4 | +1299.38 | match |
| A4-Seaquest-rep-n | Seaquest rep 3/3 | 3/3 | match |
| A4-Seaquest-loss_lo-mean | Seaquest loss_lo mean +39.7 | +39.65 | match |
| A4-Seaquest-loss_lo-n | Seaquest loss_lo 2/3 | 2/3 | match |
| A4-Seaquest-loss_hi-mean | Seaquest loss_hi mean +972.6 | +972.56 | match |
| A4-Seaquest-loss_hi-n | Seaquest loss_hi 3/3 | 3/3 | match |
| A4-Seaquest-lr_mse-mean | Seaquest lr_mse mean +326.8 | +326.83 | match |
| A4-Seaquest-lr_mse-n | Seaquest lr_mse 3/3 | 3/3 | match |
| A4-Seaquest-lr_hl-mean | Seaquest lr_hl mean +1259.7 | +1259.73 | match |
| A4-Seaquest-lr_hl-n | Seaquest lr_hl 3/3 | 3/3 | match |
| A4-Asterix-rep-mean | Asterix rep mean +193.9 | +193.90 | match |
| A4-Asterix-rep-n | Asterix rep 3/3 | 3/3 | match |
| A4-Asterix-loss_lo-mean | Asterix loss_lo mean -232.5 | -232.45 | match |
| A4-Asterix-loss_lo-n | Asterix loss_lo 0/3 | 0/3 | match |
| A4-Asterix-loss_hi-mean | Asterix loss_hi mean +358.2 | +358.21 | match |
| A4-Asterix-loss_hi-n | Asterix loss_hi 3/3 | 3/3 | match |
| A4-Asterix-lr_mse-mean | Asterix lr_mse mean -164.3 | -164.31 | match |
| A4-Asterix-lr_mse-n | Asterix lr_mse 1/3 | 1/3 | match |
| A4-Asterix-lr_hl-mean | Asterix lr_hl mean +426.4 | +426.36 | match |
| A4-Asterix-lr_hl-n | Asterix lr_hl 3/3 | 3/3 | match |
| A4-total-rep | rep pairs > 0: 12/12 | 12/12 | match |
| A4-total-loss_lo | loss_lo pairs > 0: 5/12 | 5/12 | match |
| A4-total-loss_hi | loss_hi pairs > 0: 12/12 | 12/12 | match |
| A4-total-lr_mse | lr_mse pairs > 0: 9/12 | 9/12 | match |
| A4-total-lr_hl | lr_hl pairs > 0: 12/12 | 12/12 | match |
| A4-rule-Breakout | Breakout 05:25 rule (training): loss | loss | match |
| A4-rule-Qbert | Qbert 05:25 rule (training): mixed | mixed | match |
| A4-rule-Seaquest | Seaquest 05:25 rule (training): mixed | mixed | match |
| A4-rule-Asterix | Asterix 05:25 rule (training): mixed | mixed | match |
| A4-rule4 | four-game rule (>=10/12 both loss comparisons) fails | 5/12 and 12/12 -> fails | match |
| A4-b-lr | higher lr helps HL-Gauss 12/12, MSE 9/12; lowers MSE on Asterix 2/3 | 12/12, 9/12, Asterix 2/3 | match |
| A4-b-lose | at MSE lr, HL-Gauss loses 3/3 on Qbert and Asterix | Qbert 3/3, Asterix 3/3 | match |
| A4-b-best | HL-Gauss (own lr) beats MSE at better of two lr 12/12 (unregistered) | 12/12 | match |
| A4-eval-rep | eval rep 8/12 | 8/12 | match |
| A4-eval-loss_lo | eval loss_lo 4/12 | 4/12 | match |
| A4-eval-loss_hi | eval loss_hi 10/12 | 10/12 | match |
| A4-qbert-eval | Qbert mse-tb2 eval 75 (s1), 2,825 (s2) | [580.0, 75.0, 2825.0] | match |
| A4-rule4-share | 07:24 rule: share of reported gap left at each equal lr stated per game | addendum A4 states shares: False; recomputed Breakout +5%/+59%, Qbert -84%/+101%, Seaquest +3%/+75%, Asterix -120%/+185% | mismatch |
| A5-audit-ref | first audit: 114 items, 112 match, 2 rounding mismatches, 5 objections | pass-1 counts line present=True; objections 5 | match |
| A5-nodes | every control run on another node than its Step 2 pairs | same-node pairs []; unresolved [] | match |

## Pass 3

Purpose: check the parts of the addendum that changed since pass 2. These are A6, the four new A1 rows and the A1
text, the Purpose and Main point sentences, the last A4 bullet, and the 48 new manifest rows. Auditor: independent
pass, 2026-11-18 12:54 EST. Script: `audit/audit_addendum_2026-11-18_pass3.py` (stdlib + numpy). It reads
`curves.json` by its `meta`, both manifests, `LEDGER.jsonl`, `DECISIONS.md`, job `tail.log`, git (read-only), and
Slurm (`ae slurm sacct` and `sinfo`, read-only). Values are compared at the addendum's precision, from unrounded data.

### Result (pass 3)

Counts (script): items 94, match 93, mismatch 0, cannot verify 1.

No number, count, share, label or citation in the pass-3 scope is wrong.

| id | addendum | evidence | verdict |
|---|---|---|---|
| A1-reg-before-submit | the A6 rule was registered before the runs | DECISIONS heading 09:23 (minute precision); commit 624ffe0 09:23:30; first submit 09:23:42 EST; first start 09:27:47; the 09:24 log entry cites "DECISIONS 09:24" | cannot verify |

The rule predates every job start and all data. Its order against the first submission (same minute) cannot be
shown to the second.

Notes on scope:
- References: 48 runs (4 PDC base arms × 4 games × 3 seeds), each found once by `meta`. Qbert seed 0 is in
  `pdc-s4m-breakout-ns`; Seaquest seed 2 is in `pdc-s3-breakout-b`. The 48 new runs are each found once.
- The `-tb1`/`-tb2` arms are defined at 624ffe0 by the existing `_pdc` pairing plus an override (`tb=`). The
  8dc18cf → 624ffe0 code diff is 7 lines in `pdc/learner.py`, all in `_pdc` and `ARMS`.
- The 30 older manifest rows are identical, field by field, to the manifest committed in 624ffe0.
- Reference nodes in `manifest.csv` agree with `sacct` of the reference jobs.

### Objections (pass 3)

1. **The `avx512f` sentence in A6 reads as if the pairs are matched on CPU features; they are not.** All 48 new runs
   ran on `avx512f` nodes, but 20 of the 48 reference runs did not (`sinfo` features): every Breakout reference
   (babel-w5-32 seeds 0–1, babel-v5-20 seed 2) and Asterix seeds 0–1 (babel-w5-16). So 10 of the 24 pairs in each
   A6 comparison cross CPU feature sets. A5 names only babel-w5-16, so "the limits in A5 apply" understates this.
   (The `sinfo` feature list is an admin label; it may not list every CPU flag.)
2. **"Depends on the lr" on three of four games overstates what A6 shows.** The reported 6-pair base gain already
   failed the 5/6 rule on Qbert (4/6) and Asterix (3/6); report §1 item 2 says "not clearly" there. A reported gain
   that disappears at MSE's learning rate is shown only on Breakout. On Qbert and Asterix the gain at HL-Gauss's
   learning rate (5/6, 6/6) is clearer than as reported, which is a different finding.
3. **The Main point's "behaves the same way" and "15 of 24" hide the split by level type.** At MSE's learning rate
   all 12 C51 wins come against `pdc-mse-c51-base`, the arm A2 shows is damaged by its level gradients. On the QR
   pairs the HL-Gauss base wins only 3 of 12. A6 says this in a bullet, but the Main point does not. The game pattern
   also differs: in A4 only Breakout meets the rule at both rates; in A6 only Seaquest does.
4. **The "as reported" column is a subset of the report's numbers.** It uses only the base-acting arms (6 pairs per
   game, 19/24). Report §1 item 2 counts 12 pairs per game with the `-rand` arms (recomputed 12/12, 9/12, 12/12,
   8/12). Label the column "reported runs, base-acting arms" or state the subset once.
5. **Shares above 100 % need one sentence.** Seaquest (104 %) and Asterix (134 %) mean that the MSE base at lr 2.5e-4
   scores below the MSE base at its own lr. A reader can misread them as rounding or as more than the whole effect.
   The pooled share also adds C51 gaps (driven by `pdc-mse-c51-base`) to QR gaps.
6. **"The higher learning rate does not remove that overestimate" is weak on Breakout.** There `pdc-mse-c51-base-tb2`
   reads +1.78 to +2.73, below `pdc-mse-c51-base` (+2.64 to +4.10) and close to the highest other Breakout arm
   (`pdc-mse-c51-rand`, +1.94). The claim holds clearly on Qbert, Seaquest and Asterix (+5.37 to +10.83).
7. **The audit paragraph at the end of the addendum is stale.** "The pass-2 fixes were not re-audited" and the lack
   of any A6 audit are no longer true after this pass; update it with these counts.

### Item table (pass 3, script output)

| id | addendum | recomputed | verdict |
|---|---|---|---|
| R-refs | each reference (arm, game, seed) once: dqn, stack 4, sticky 0.25 PDC base runs (48) | found 48/48, missing [], duplicates [] | match |
| R-new | each new (arm, game, seed) once among pdc-x-lrp runs (48) | found 48/48, missing [], duplicates [] | match |
| R-qbert-s0 | Qbert seed 0 reference sits in pdc-s4m-breakout-ns (meta, not folder) | pdc-s4m-breakout-ns | match |
| R-setting | references and new runs complete; new runs stack 4, sticky 0.25, 5M frames | True | match |
| R-f4head | value bias read from f4[0] (head 0 = base head) | True | match |
| A6-Breakout-rep | Breakout as reported 6/6, +40.2 | 6/6, +40.22 | match |
| A6-Breakout-lo-n | Breakout at lr 6.25e-5 3/6 (C51 3, QR 0) | 3/6 (C51 3, QR 0) | match |
| A6-Breakout-lo-mean | Breakout at lr 6.25e-5 mean +5.3 | +5.30 | match |
| A6-Breakout-lo-share | Breakout at lr 6.25e-5 share 13 % | +13.2 % | match |
| A6-Breakout-hi-n | Breakout at lr 2.5e-4 6/6 | 6/6 | match |
| A6-Breakout-hi-mean | Breakout at lr 2.5e-4 mean +18.7 | +18.71 | match |
| A6-Breakout-hi-share | Breakout at lr 2.5e-4 share 47 % | +46.5 % | match |
| A6-Breakout-label | Breakout rule label 'depends on the lr' (5/6 rule) | depends on the lr | match |
| A6-Qbert-rep | Qbert as reported 4/6, +391.7 | 4/6, +391.70 | match |
| A6-Qbert-lo-n | Qbert at lr 6.25e-5 4/6 (C51 3, QR 1) | 4/6 (C51 3, QR 1) | match |
| A6-Qbert-lo-mean | Qbert at lr 6.25e-5 mean -38.2 | -38.17 | match |
| A6-Qbert-lo-share | Qbert at lr 6.25e-5 share -10 % | -9.7 % | match |
| A6-Qbert-hi-n | Qbert at lr 2.5e-4 5/6 | 5/6 | match |
| A6-Qbert-hi-mean | Qbert at lr 2.5e-4 mean +365.3 | +365.27 | match |
| A6-Qbert-hi-share | Qbert at lr 2.5e-4 share 93 % | +93.3 % | match |
| A6-Qbert-label | Qbert rule label 'depends on the lr' (5/6 rule) | depends on the lr | match |
| A6-Seaquest-rep | Seaquest as reported 6/6, +1324.3 | 6/6, +1324.26 | match |
| A6-Seaquest-lo-n | Seaquest at lr 6.25e-5 5/6 (C51 3, QR 2) | 5/6 (C51 3, QR 2) | match |
| A6-Seaquest-lo-mean | Seaquest at lr 6.25e-5 mean +76.0 | +76.04 | match |
| A6-Seaquest-lo-share | Seaquest at lr 6.25e-5 share 6 % | +5.7 % | match |
| A6-Seaquest-hi-n | Seaquest at lr 2.5e-4 6/6 | 6/6 | match |
| A6-Seaquest-hi-mean | Seaquest at lr 2.5e-4 mean +1370.9 | +1370.94 | match |
| A6-Seaquest-hi-share | Seaquest at lr 2.5e-4 share 104 % | +103.5 % | match |
| A6-Seaquest-label | Seaquest rule label 'gain at equal lr' (5/6 rule) | gain at equal lr | match |
| A6-Asterix-rep | Asterix as reported 3/6, +430.5 | 3/6, +430.48 | match |
| A6-Asterix-lo-n | Asterix at lr 6.25e-5 3/6 (C51 3, QR 0) | 3/6 (C51 3, QR 0) | match |
| A6-Asterix-lo-mean | Asterix at lr 6.25e-5 mean +129.9 | +129.90 | match |
| A6-Asterix-lo-share | Asterix at lr 6.25e-5 share 30 % | +30.2 % | match |
| A6-Asterix-hi-n | Asterix at lr 2.5e-4 6/6 | 6/6 | match |
| A6-Asterix-hi-mean | Asterix at lr 2.5e-4 mean +578.0 | +577.99 | match |
| A6-Asterix-hi-share | Asterix at lr 2.5e-4 share 134 % | +134.3 % | match |
| A6-Asterix-label | Asterix rule label 'depends on the lr' (5/6 rule) | depends on the lr | match |
| A6-all-rep | all: as reported 19/24 | 19/24 | match |
| A6-all-lo | all: at lr 6.25e-5 15/24 | 15/24 | match |
| A6-all-hi | all: at lr 2.5e-4 23/24 | 23/24 | match |
| A6-all-label | all: rule label 'depends on the lr' (20/24 rule) | depends on the lr | match |
| A6-b-only-sea | only Seaquest meets the rule at both rates | ['Seaquest'] | match |
| A6-b-sea-6 | Seaquest gap at MSE's lr is 6 % of the reported gap | 5.7 % | match |
| A6-b-c51qr | at MSE's lr HL-Gauss base wins 12/12 C51 pairs, 3/12 QR pairs | C51 12/12, QR 3/12 | match |
| A6-b-lowest | pdc-mse-c51-base scores lowest on all four games (Step 2) | {'Breakout': ('pdc-mse-c51-base', 13), 'Qbert': ('pdc-mse-c51-base', 13), 'Seaquest': ('pdc-mse-c51-base', 13), 'Asterix': ('pdc-mse-c51-base', 13)} | match |
| A6-b-overest | pdc-mse-c51-base overestimates value on all four games (bias > 0, 12 runs) | min +2.64, 12/12 > 0 | match |
| A6-b-tb2-bias | pdc-mse-c51-base-tb2 value bias +1.8 to +10.8 (12 runs) | +1.778 to +10.830 (12 runs, 12 > 0) | match |
| A6-b-ast-qr | Asterix reported QR gap negative (-257.4) | -257.39 (C51 +1118.35) | match |
| A6-b-eval | eval reads: as reported 19/24, lr 6.25e-5 17/24, lr 2.5e-4 19/24 | 19/24, 17/24, 19/24 | match |
| A6-b-3of4 | joint effect (label 'depends on the lr') on three of four games | 3/4 | match |
| A6-rep12 | report §1 item 2: 12/12 Breakout and Seaquest, 9/12 Qbert, 8/12 Asterix (12 pairs incl. -rand) | {'Breakout': 12, 'Qbert': 9, 'Seaquest': 12, 'Asterix': 8} | match |
| A6-pairing | each PDC base used its own lr: MSE base 6.25e-5/1.5e-4 (TB1), HL-Gauss base 2.5e-4/3.125e-4 (TB2) | commits ['33f1e9a', '7eedb0f', '8d0355b', 'd4591eb']+624ffe0: pairing line and TB1/TB2 identical = True | match |
| A6-newarms | new arms: pdc-mse-L-base-tb2 at TB2, pdc-hlg-L-base-tb1 at TB1 | code at 624ffe0: True | match |
| A4-last | A4 last bullet: PDC base factor has the same lr pairing as mse/hlgauss; A6 tests it | mse=TB1, hlgauss=TB2 and PDC pairing line present: True | match |
| A6-norand | the -rand arms were not re-run (lrp jobs hold only the four new arms) | {('pdc-mse-c51-base-tb2', 'pdc-mse-qr-base-tb2', 'pdc-hlg-c51-base-tb1', 'pdc-hlg-qr-base-tb1')} | match |
| A6-rule | registered rule DECISIONS 09:23: 5/6 per game, 20/24 overall, both comparisons | entry found=True, text has 5/6, 20/24, both=True | match |
| A6-rule-labels | labels in A6 follow the registered wording | three labels in entry=True | match |
| A6-share-reg | per-game share of the reported base gap registered with the rule | 'share of the reported base gap' in entry=True | match |
| A1-pdc-x-lrp-breakout-job | pdc-x-lrp-breakout job 11199408 | ledger ['11199408'], meta ['11199408'] | match |
| A1-pdc-x-lrp-breakout-sha | pdc-x-lrp-breakout commit 624ffe0 | ledger ['624ffe0'], meta ['624ffe0'] | match |
| A1-pdc-x-lrp-breakout-end | pdc-x-lrp-breakout ended 12:19 | 2026-11-18T12:19:23 | match |
| A1-pdc-x-lrp-breakout-arms | pdc-x-lrp-breakout arms pdc-mse-{c51,qr}-base-tb2, pdc-hlg-{c51,qr}-base-tb1; seeds 0, 1, 2 | [('pdc-mse-c51-base-tb2', 'pdc-mse-qr-base-tb2', 'pdc-hlg-c51-base-tb1', 'pdc-hlg-qr-base-tb1')] [(0, 1, 2)] | match |
| A1-pdc-x-lrp-breakout-pool | pdc-x-lrp-breakout `general` pool | part=general | match |
| A1-pdc-x-lrp-qbert-job | pdc-x-lrp-qbert job 11199429 | ledger ['11199429'], meta ['11199429'] | match |
| A1-pdc-x-lrp-qbert-sha | pdc-x-lrp-qbert commit 624ffe0 | ledger ['624ffe0'], meta ['624ffe0'] | match |
| A1-pdc-x-lrp-qbert-end | pdc-x-lrp-qbert ended 12:24 | 2026-11-18T12:24:50 | match |
| A1-pdc-x-lrp-qbert-arms | pdc-x-lrp-qbert arms pdc-mse-{c51,qr}-base-tb2, pdc-hlg-{c51,qr}-base-tb1; seeds 0, 1, 2 | [('pdc-mse-c51-base-tb2', 'pdc-mse-qr-base-tb2', 'pdc-hlg-c51-base-tb1', 'pdc-hlg-qr-base-tb1')] [(0, 1, 2)] | match |
| A1-pdc-x-lrp-qbert-pool | pdc-x-lrp-qbert `general` pool | part=general | match |
| A1-pdc-x-lrp-seaquest-job | pdc-x-lrp-seaquest job 11199430 | ledger ['11199430'], meta ['11199430'] | match |
| A1-pdc-x-lrp-seaquest-sha | pdc-x-lrp-seaquest commit 624ffe0 | ledger ['624ffe0'], meta ['624ffe0'] | match |
| A1-pdc-x-lrp-seaquest-end | pdc-x-lrp-seaquest ended 12:44 | 2026-11-18T12:44:03 | match |
| A1-pdc-x-lrp-seaquest-arms | pdc-x-lrp-seaquest arms pdc-mse-{c51,qr}-base-tb2, pdc-hlg-{c51,qr}-base-tb1; seeds 0, 1, 2 | [('pdc-mse-c51-base-tb2', 'pdc-mse-qr-base-tb2', 'pdc-hlg-c51-base-tb1', 'pdc-hlg-qr-base-tb1')] [(0, 1, 2)] | match |
| A1-pdc-x-lrp-seaquest-pool | pdc-x-lrp-seaquest `general` pool | part=general | match |
| A1-pdc-x-lrp-asterix-job | pdc-x-lrp-asterix job 11199431 | ledger ['11199431'], meta ['11199431'] | match |
| A1-pdc-x-lrp-asterix-sha | pdc-x-lrp-asterix commit 624ffe0 | ledger ['624ffe0'], meta ['624ffe0'] | match |
| A1-pdc-x-lrp-asterix-end | pdc-x-lrp-asterix ended 12:28 | 2026-11-18T12:28:44 | match |
| A1-pdc-x-lrp-asterix-arms | pdc-x-lrp-asterix arms pdc-mse-{c51,qr}-base-tb2, pdc-hlg-{c51,qr}-base-tb1; seeds 0, 1, 2 | [('pdc-mse-c51-base-tb2', 'pdc-mse-qr-base-tb2', 'pdc-hlg-c51-base-tb1', 'pdc-hlg-qr-base-tb1')] [(0, 1, 2)] | match |
| A1-pdc-x-lrp-asterix-pool | pdc-x-lrp-asterix `general` pool | part=general | match |
| A1-78reads | all 78 reads have 5 episodes | 78 control reads, (n_eval, len) set {(5, 5)} | match |
| A1-refsha | paired Step 2 runs at d4591eb, 7eedb0f, 8d0355b, 33f1e9a (PDC base references) | ['33f1e9a', '7eedb0f', '8d0355b', 'd4591eb'] | match |
| A1-dqnpath-624 | dqn path unchanged at 624ffe0; diff touches only new arm entries | code files ['pdc/learner.py']; 7 changed lines, all in _pdc/ARMS = True | match |
| A1-reg-0923 | A6 rule registered at DECISIONS 09:23 | heading ['2026-11-18 09:23'] | match |
| A1-reg-before-start | rule registered before the runs started | heading 09:23 < first start 2026-11-18T09:27:47 | match |
| A1-reg-before-submit | rule predates the first submission | first submit 09:23:42 EST, commit 2026-11-18 09:23:30 -0500; heading has minute precision; log/2026-11.md 09:24 cites 'DECISIONS 09:24' | cannot verify |
| M-count | manifest: 78 rows = 30 older + 48 new | 78 = 30 + 48 | match |
| M-old-same | the 30 older rows unchanged (vs. manifest committed in 624ffe0) | committed 30 rows; identical=True | match |
| M-nodup | one row per run, no duplicate (arm, game, seed) | duplicates [] | match |
| M-new-keys | new rows cover exactly the 48 new runs | missing [], extra [] | match |
| M-new-fields | 48 new rows agree with curves.json, ledger and sacct (state, node, start, end, restarts) | 48/48 rows clean; problems [] | match |
| A6-avx | all 48 runs ran on nodes with avx512f | ['babel-m5-20', 'babel-o5-16', 'babel-o9-32']: ['babel-m5-20', 'babel-o5-16', 'babel-o9-32'] | match |
| A6-othernode | each new run on another node than its Step 2 pair (manifest node) | reference nodes resolved=True; same-node pairs [] | match |
| R-refnodes-sacct | reference manifest nodes agree with sacct of their jobs | disagreements [] | match |
| MP-15-23 | Main point: HL-Gauss base wins 15/24 at MSE's lr, 23/24 at its own | 15/24, 23/24 | match |
| P-a6-games | Purpose: A6 covers all four games | ['Asterix', 'Breakout', 'Qbert', 'Seaquest'] | match |

Counts: items 94, match 93, mismatch 0, cannot verify 1
