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
