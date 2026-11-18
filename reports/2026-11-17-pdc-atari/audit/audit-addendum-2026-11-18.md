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
