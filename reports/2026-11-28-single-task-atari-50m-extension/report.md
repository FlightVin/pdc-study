# Single-task Atari to 50M: C51, HL-Gauss and PDC, plain and LayerNorm, with rescaled raw rewards (study "arx")

**Status: PRELIMINARY — 48 controls of 160 runs.** This version covers the 48 finished phase-1 mean-behavior
controls on the original four games: 24 with the plain network (§3.1–3.9) and 24 with the LayerNorm network (§3.10,
added 2026-12-01). Of the 32 phase-1 upper-tail runs, 2 have finished and are not yet reported; the rest are training
or queued. Phase 2 (80 runs) has not started. This is not the audited interim
report, and it has not been audited. It will be updated in place: to the audited interim report when all 80 phase-1
runs finish, and to the final report after phase 2. External certification: PENDING (no external review received). Sections 3.8 (HNS and IQM) and 3.9 (comparison with published and earlier results) were added 2026-11-30.

Written 2026-11-29 from data read by the analysis run that finished at 16:17 EST. Analysis: `scripts/ars/analyze_arx.py` at commit `adde5fa`, run on a
compute node; tables and plotted numbers in `research-artifacts/results/prelim-adde5fa/`.

**Purpose.** The study asks how C51, HL-Gauss and PDC compare over 50M training agent steps when game rewards keep
their magnitudes and are rescaled during training, with a plain and a LayerNorm network, and whether an upper-tail
behavior policy changes the result. This preliminary version can answer only the first part, for the plain network.

## 1. Answer so far (4 games, 2 seeds, mean behavior)

**LayerNorm (added 2026-12-01; §3.10).** The LayerNorm network raises every method's score in all 24 seed-matched
pairs at sticky 0.25. It also changes the order: the four-game IQM of human-normalized score is C51 2.32, HL-Gauss 1.77,
PDC 1.19 (plain: 0.48, 0.65, 0.35). C51 is consistently above PDC on Breakout, Qbert and Seaquest and above HL-Gauss on
Breakout; HL-Gauss is consistently above C51 on no game. LayerNorm C51 has a higher training return than Dopamine's
plain C51 on three of four games. The plain-network answer follows.

**Plain network.**

1. **HL-Gauss leads where any order is consistent.** "Consistent" means the same sign for both seeds and both sticky
   modes at 50M (analysis plan §2). Four of the twelve game-by-pair comparisons are consistent:
   - Qbert: HL-Gauss > C51 and HL-Gauss > PDC.
   - Seaquest: HL-Gauss > C51.
   - Breakout: HL-Gauss > PDC.
   The 0–50M learning-curve area agrees in sign for both seeds in all four cases.
2. **PDC and C51 have no consistent order on any game.** PDC's 50M score is close to HL-Gauss on Seaquest seed 1
   (6,136 vs 6,215) but collapses on Seaquest seed 2 (782; §3.4).
3. **Asterix gives no consistent order at 50M.** At 10M, C51 led on Asterix in both seeds (10M study). At 50M, C51 leads
   with seed 1 and HL-Gauss with seed 2.
4. **A single 50M snapshot is noisy.** On Asterix the last-5M evaluation means have standard deviations of 4,300–5,200
   (sticky 0). For example, HL-Gauss seed 1 scores 1,576 at 50M but averages 7,670 over the last 5M steps. The
   curve areas and last-5M means are therefore reported beside every final score.
5. **These are observations, not significance tests.** Two training seeds were run; evaluation episodes are samples
   within one trained model, not extra seeds. No clipped-reward control exists, so reward processing cannot be named
   as the cause of any difference.

## 2. What was run

| item | value |
|---|---|
| runs in this version | 24 = 3 methods (C51, HL-Gauss, PDC) × 4 games (Breakout, Qbert, Seaquest, Asterix) × seeds 1–2; plain network; mean behavior (ε-greedy on mean values) |
| C51, HL-Gauss | continuations of the 10M study's runs (read-only milestone, commit `e072643`) from their 10M checkpoints to 50M; checkpoint hashes match `CONTINUATION.json` (deep review 14) |
| PDC | fresh runs from step 0: HL-Gauss base head acts; 8 C51 level heads; summed loss |
| horizon | 50,000,000 training agent steps per run, warm-up included; all 24 runs reached exactly 50M |
| evaluation | mean policy, ε = 0.001, sticky 0.25 (primary) and 0 (secondary); 74 points per run; 10 episodes per point, 100 at 10M and at 50M |
| counters | every run: 12,495,026–12,495,082 updates, 6,248 target copies, sampled transitions = 32 × updates (`tables/counters.md`) |
| code | src identical to `31c5b70` from each run's move to the amendment code; the move is behavior-neutral for these runs (plain network bitwise check; deep review 14) |

## 3. Results

### 3.1 Learning curves

![Evaluation curves, sticky 0.25](figures/curves_eval_plain_mean_sticky025.png)

*Figure 1. Mean-policy evaluation return, sticky 0.25. Thin lines: seeds 1 and 2; thick line: mean of the two seeds.
The dotted vertical line marks 10M, where the C51 and HL-Gauss continuations start. Each point is the mean of 10
episodes, except 100 at 10M and 50M.*

![Evaluation curves, sticky 0](figures/curves_eval_plain_mean_sticky000.png)

*Figure 2. As Figure 1, sticky 0.*

- **Qbert.** All three methods level off near 4,000–5,000 by 15M. HL-Gauss rises again after 35M (seed 2 to ≈ 8,000).
- **Seaquest.** HL-Gauss stays highest from about 10M on. C51 stays near 2,000. PDC seed 1 follows HL-Gauss; PDC
  seed 2 stays low and falls after about 30M.
- **Breakout.** Scores stay in the tens of points and the curves cross repeatedly. PDC is lowest for most of training.
- **Asterix.** All methods rise to 5,000–8,000 with large swings between neighbouring points.

### 3.2 Final scores, curve areas and late-training level

![Final scores at 50M](figures/final50m_plain_mean.png)

*Figure 3. Score at 50M, 100 episodes per run and sticky mode. Filled marker: seed 1; open: seed 2; vertical bar: 95 %
interval over episodes (within-seed only); black line: mean of seeds.*

Sticky 0.25 (primary). Area = trapezoidal area under the evaluation curve divided by the step span. Last 5M = the 20
points from 45.25M to 50M.

| game | method | 10M, s1 / s2 | 50M ± SE, s1 / s2 | area 0–50M, s1 / s2 | last 5M mean, s1 / s2 |
|---|---|---|---|---|---|
| Breakout | C51 | 60.0 / 36.5 | 57.3 ± 3.5 / 20.1 ± 1.3 | 36.6 / 30.5 | 44.7 / 20.1 |
| Breakout | HL-Gauss | 34.7 / 26.4 | 39.7 ± 2.6 / 30.3 ± 2.0 | 39.1 / 33.3 | 25.1 / 32.5 |
| Breakout | PDC | 23.7 / 23.5 | 10.7 ± 1.1 / 19.6 ± 1.7 | 23.3 / 26.8 | 24.3 / 24.8 |
| Qbert | C51 | 2,590 / 3,533 | 4,337 ± 191 / 5,441 ± 68 | 3,990 / 3,828 | 4,599 / 4,734 |
| Qbert | HL-Gauss | 4,904 / 4,360 | 5,443 ± 95 / 8,035 ± 122 | 4,385 / 5,099 | 6,491 / 7,631 |
| Qbert | PDC | 2,519 / 1,483 | 4,675 ± 110 / 4,350 ± 140 | 3,497 / 3,030 | 4,134 / 3,761 |
| Seaquest | C51 | 1,868 / 2,469 | 1,899 ± 176 / 1,812 ± 108 | 2,905 / 1,340 | 2,447 / 1,673 |
| Seaquest | HL-Gauss | 3,590 / 5,203 | 6,215 ± 158 / 6,686 ± 164 | 5,072 / 5,490 | 6,540 / 6,222 |
| Seaquest | PDC | 4,184 / 1,683 | 6,136 ± 159 / 782 ± 30 | 3,890 / 1,922 | 5,025 / 632 |
| Asterix | C51 | 7,153 / 6,052 | 7,255 ± 487 / 4,896 ± 335 | 5,793 / 5,502 | 5,902 / 7,543 |
| Asterix | HL-Gauss | 3,971 / 3,310 | 5,373 ± 531 / 9,242 ± 849 | 5,981 / 5,576 | 6,841 / 7,668 |
| Asterix | PDC | 4,565 / 4,637 | 3,749 ± 337 / 7,993 ± 502 | 5,200 / 5,373 | 6,811 / 6,407 |

The sticky 0 table, the 0–10M and 10–50M areas and the last-5M standard deviations are in
`research-artifacts/results/prelim-adde5fa/tables/summary_sticky000.md` and `summary_sticky025.md`.

### 3.3 Seed-matched method differences

![Paired differences](figures/paired_final_plain_mean.png)

*Figure 4. Difference of the 50M score between two methods with the same seed, divided by the mean 50M score of all
methods in that game and sticky mode (so games share an axis; no pooling of raw scores). Circles: sticky 0.25;
diamonds: sticky 0; filled: seed 1; open: seed 2.*

| game | comparison | 50M difference, sticky 0.25 (s1 / s2) | sticky 0 (s1 / s2) | area 0–50M, sticky 0.25 (s1 / s2) | consistent |
|---|---|---|---|---|---|
| Breakout | C51 − HL-Gauss | +17.6 / −10.2 | −11.0 / −23.2 | −2.5 / −2.7 | no |
| Breakout | PDC − HL-Gauss | −29.1 / −10.7 | −46.3 / −20.3 | −15.8 / −6.5 | **yes, HL-Gauss higher** |
| Breakout | PDC − C51 | −46.7 / −0.5 | −35.3 / +2.9 | −13.3 / −3.8 | no |
| Qbert | C51 − HL-Gauss | −1,106 / −2,595 | −633 / −2,635 | −396 / −1,271 | **yes, HL-Gauss higher** |
| Qbert | PDC − HL-Gauss | −769 / −3,686 | −948 / −3,208 | −889 / −2,069 | **yes, HL-Gauss higher** |
| Qbert | PDC − C51 | +338 / −1,091 | −314 / −572 | −493 / −799 | no |
| Seaquest | C51 − HL-Gauss | −4,317 / −4,874 | −4,683 / −3,665 | −2,167 / −4,149 | **yes, HL-Gauss higher** |
| Seaquest | PDC − HL-Gauss | −79 / −5,904 | +724 / −5,234 | −1,182 / −3,568 | no |
| Seaquest | PDC − C51 | +4,238 / −1,029 | +5,407 / −1,570 | +985 / +582 | no |
| Asterix | C51 − HL-Gauss | +1,882 / −4,346 | +6,504 / −14,938 | −188 / −75 | no |
| Asterix | PDC − HL-Gauss | −1,624 / −1,250 | +491 / −12,424 | −781 / −204 | no |
| Asterix | PDC − C51 | −3,506 / +3,097 | −6,013 / +2,514 | −593 / −129 | no |

Relative to the 10M study, the Qbert and Seaquest leads of HL-Gauss over C51 persist to 50M. The Asterix lead of C51
does not: it holds for seed 1 only. The Asterix area differences are small (−188 and −75 on areas near 5,500–6,000).

### 3.4 Surprise: PDC Seaquest seed 2 ends far below seed 1

PDC seed 2 on Seaquest scores 782 at 50M (sticky 0.25) and 760 (sticky 0); seed 1 scores 6,136 and 6,620. Seed 2 was
already behind at 10M (1,683 vs 4,184). Its training returns rose to about 3,000 near 28M and then fell to about 600
by 50M (Figure 5). Its reward-scale denominator did not change in that period, and its HL-Gauss base targets never
fell outside the support (Figure 6), so neither a rescaling event nor a support error explains the decline.
The cause is unknown. C51 seed 1 on Seaquest shows a smaller late decline in training return (≈ 4,400 at 30M to
≈ 2,000 at 50M); its denominator rose from ≈ 450 to ≈ 1,000 near 30M and to ≈ 2,000 near 47M. Both are open questions for the interim
report (checklist 5.1); the decline is reported here, not averaged away.

### 3.5 Training returns

![Training returns](figures/train_returns_plain_mean.png)

*Figure 5. Raw training episode returns of the ε-greedy behavior policy, mean per 1M steps. Darker tone: seed 1;
lighter tone: seed 2. These are not the evaluation metric.*

Training returns follow the evaluation order on Qbert and Seaquest. On Qbert, HL-Gauss seed 2 jumps from ≈ 4,800 to
≈ 7,000 near 30M; its evaluation curve rises after the same point.

### 3.6 Normalization, support errors and loss

![Diagnostics](figures/diagnostics_plain_mean.png)

*Figure 6. Top: reward-scale denominator D (log scale). Middle: target probability mass outside the value support (C51:
mass above plus below; HL-Gauss and PDC base head: fraction of scalar targets outside the support). Bottom: training
loss (PDC: base head only). Mean per 1M steps; diagnostics sampled every 5th logged update.*

- **Denominator.** D rises fast in the first 5–15M steps and then changes only in steps. The two seeds of one method
  can end at different D (Seaquest HL-Gauss: ≈ 1,100 and ≈ 750), so the two seeds train on differently scaled
  targets late in training.
- **Support errors.** C51's mass outside the support peaks at 0.33 % (per-1M mean, Seaquest seed 2, ≈ 1.5M). After
  15M it stays below 0.06 %: zero on most 1M windows, with short spikes on Qbert up to about 45M. HL-Gauss and the PDC base head have zero targets outside the support throughout.
- **Loss.** C51's cross-entropy (≈ 1.1–2.3 after 10M) and HL-Gauss's (≈ 1.2) measure different distributions; their levels are
  not comparable across methods.

### 3.7 PDC level heads

![PDC heads](figures/pdc_heads_plain_mean.png)

*Figure 7. Diagnostic only. Top: 50M evaluation return when acting greedily on each PDC level head (base: 100 episodes;
heads 1–8: 10 episodes each; sticky 0.25). Bottom: fraction of probe states where a level head's greedy action equals
the base head's, at the last probe.*

Level heads agree with the base head's greedy action in 20–70 % of probe states. On Breakout, acting on any level head
scored 15–31 against 11 (seed 1) and 20 (seed 2) for the base head; with 10 episodes per head this is a weak signal. The PDC policy always
acts on the base head.

### 3.8 Human-normalized scores and IQM (plain network, final 50M evaluations)

Added 2026-11-30 (owner instruction). HNS = (run's 50M mean raw return − random) / (human − random): 0 is random play,
1 is the human reference. Values are not clipped. Reference: DQN Zoo `atari_data.py` (commit `359945d`), one fixed table
for every condition; values and game-name mapping in `research-artifacts/results/hns/atari_human_random_reference.json`.

**Protocol differences from the reference.** The reference used 1–30 random no-op starts, no sticky actions, and at
least 3 episodes per game. We use no no-op starts, sticky actions 0.25 (primary) or 0.0, epsilon 0.001, and 100 episodes
per run. Both cap episodes at 108,000 frames. Sticky actions usually lower agent scores, so HNS at sticky 0.25 is not
directly comparable with published HNS.

Per-run HNS, sticky 0.25 (raw 50M mean in brackets; s1, s2, then the seed mean):

| game | C51 | HL-Gauss | PDC |
|---|---|---|---|
| Breakout | 1.931 [57.3], 0.641 [20.1]; mean 1.286 | 1.321 [39.7], 0.993 [30.3]; mean 1.157 | 0.311 [10.7], 0.622 [19.6]; mean 0.466 |
| Qbert | 0.314 [4,336.8], 0.397 [5,440.8]; mean 0.355 | 0.397 [5,443.0], 0.592 [8,035.2]; mean 0.495 | 0.339 [4,674.5], 0.315 [4,349.8]; mean 0.327 |
| Seaquest | 0.044 [1,898.9], 0.042 [1,811.8]; mean 0.043 | 0.146 [6,215.4], 0.158 [6,686.0]; mean 0.152 | 0.145 [6,136.4], 0.017 [782.4]; mean 0.081 |
| Asterix | 0.849 [7,254.5], 0.565 [4,896.0]; mean 0.707 | 0.622 [5,372.5], 1.089 [9,242.0]; mean 0.856 | 0.427 [3,748.5], 0.938 [7,992.5]; mean 0.683 |

IQM of HNS, original four games, plain network, mean behavior (8 runs per cell: 4 games × 2 training seeds):

| sticky | C51 | HL-Gauss | PDC |
|---|---|---|---|
| 0.25 (primary) | 0.479 | 0.651 | 0.348 |
| 0.0 | 0.431 | 0.562 | 0.295 |

**Aggregation convention.** The IQM is taken over the 8 individual run HNS values of one condition (not per-game seed
means, not pooled episodes): sort, drop the 2 lowest and 2 highest (25% each side), average the middle 4. Only balanced,
complete game × seed sets are aggregated. HL-Gauss has the highest IQM in both sticky modes, in line with §1. C51's
IQM is above PDC's, but §1 found no consistent C51–PDC order on any single game, so this gap is not established. With
two training seeds there is no reliable uncertainty estimate for these IQMs; the IQM over 8 runs can move a lot with
one run (for example PDC Seaquest seed 2). Per-run tables for sticky 0.0 are in the CSV files.

Verification: an independent script (different code, numpy and `scipy.stats.trim_mean`, no manifest) recomputed all
94 finished per-run HNS values (max difference 0.0) and all 6 IQMs (max difference 6e-17). Two values were also checked by
hand (C51 Breakout s1: (57.3 − 1.7)/(30.5 − 1.7) = 1.931).

LayerNorm HNS and IQM, side by side with these: §3.10.

### 3.9 Comparison with published results and earlier pdc-study runs (original four games)

Added 2026-11-30 (owner instruction). Every comparator HNS below is recomputed from its raw score with the same
reference table as §3.8. Aggregates use only Breakout, Qbert, Seaquest and Asterix. A published full-suite IQM is never
compared with these four-game values. Every published value is a reported table or data-file value, except the
"Stop Regressing" values, which are digitized from curves and labelled as such. LayerNorm rows: §3.10.

**Comparators**

| comparator | budget per game | policy | sticky | score | seeds/runs | tier |
|---|---|---|---|---|---|---|
| ours (plain, mean behavior) | 50M steps = 200M frames | one per game | 0.25 train; eval 0.25 and 0 | eval: 100 episodes, final 50M; also training return, last 1M frames | 2 | — |
| Dopamine JAX baselines, Nature CNN (C51, DQN, Rainbow, IQN, QR-DQN) | 200M frames | one per game | 0.25 | training return, last 1M frames (ε 0.01), iteration 199 | 5 runs | **matched** (training-return metric) |
| Machado et al. 2018, DQN (Table 9) | 200M frames, frame skip 5 | one per game | 0.25 | training return, last 100 episodes; 18 actions; 18K-frame cap | 5 trials (mean) | partial |
| pdc-study single-task 10M ("ars", same code family) | 10M steps = 40M frames | one per game | 0.25 train; eval 0.25 and 0 | eval: 100 episodes, final 10M | 2 | earlier study, smaller budget |
| pdc-study multi-task (study 2) | 100k or 500k steps per game = 0.4M or 2M frames per game; 10.4M or 52M frames in total over 26 games | **one shared policy** for 26 games | 0.25 | eval: 10 episodes per game, final; 1 no-op per reset; 18 actions | 3 (100k), 2 (500k) | earlier study, much smaller budget |
| Rainbow paper (C51, DQN, Rainbow; Table 6), IQN paper, MuZero (Table S1), Agent57, MEME@200M (Table 6), BBF | 200M frames to tens of billions; BBF 0.4M frames | one per game | none, except MEME Table 6 | evaluation; 30 no-op starts or as stated; Rainbow/IQN use the best snapshot | 1 value per game | **context only** |

The Dopamine C51 configuration (`jax/agents/rainbow/configs/c51.gin`) has the same hyperparameters as our C51: 51
atoms, v_max 10, Adam lr 2.5e-4 with eps 3.125e-4, update horizon 1, target period 8,000, ε_train 0.01, replay 1M,
batch 32. The known differences are reward processing (Dopamine clips rewards to [−1, 1]; we keep raw rewards and
rescale them, which is this study's design), the implementation, and the number of runs. Dopamine publishes training
returns, not evaluations, so our matched number is the mean raw return of training episodes that ended in the last 1M
frames (`scripts/ars/train_last_iteration.py`).

**Matched comparison: training return, last 1M frames, sticky 0.25 (raw [HNS])**

| method | Breakout | Qbert | Seaquest | Asterix | run-level IQM |
|---|---|---|---|---|---|
| ours C51 (2 seeds) | 25.9 [0.84] | 4,418 [0.32] | 1,973 [0.045] | 6,289 [0.73] | 0.478 |
| ours HL-Gauss (2 seeds) | 25.6 [0.83] | 6,513 [0.48] | 6,395 [0.15] | 6,119 [0.71] | 0.575 |
| ours PDC (2 seeds) | 21.9 [0.70] | 4,140 [0.30] | 2,891 [0.067] | 5,782 [0.67] | 0.485 |
| Dopamine C51 (5 runs) | 314.2 [10.85] | 13,308 [0.99] | 1,914 [0.044] | 25,834 [3.09] | 2.039 |
| Dopamine DQN | 199.4 [6.86] | 11,097 [0.82] | 5,515 [0.13] | 16,655 [1.98] | 1.403 |
| Dopamine Rainbow | 122.0 [4.18] | 18,458 [1.38] | 17,007 [0.40] | 18,125 [2.16] | 1.768 |
| Dopamine IQN | 91.5 [3.12] | 14,780 [1.10] | 25,758 [0.61] | 13,048 [1.55] | 1.324 |
| Dopamine QR-DQN | 71.3 [2.42] | 14,423 [1.07] | 5,552 [0.13] | 5,167 [0.60] | 0.835 |
| Machado 2018 DQN (partial match) | 35.1 [1.16] | 9,876 [0.73] | 1,486 [0.034] | 2,867 [0.32] | 0.526 (game-level) |

Run-level IQM: over the individual (game, run) values, 25% trimmed each side (8 values for ours, 20 for Dopamine).
Game-level IQM: over the 4 per-game means (middle 2 of 4), used only where a source gives means.

**What this shows.** With the same hyperparameters, plain-network C51 with rescaled raw rewards reaches 8% of
Dopamine C51's training return on Breakout, 33% on Qbert and 24% on Asterix; on Seaquest the two are similar (1,973 vs 1,914). Every Dopamine agent
is above all three of our plain-network methods on Breakout and Qbert, and every one except QR-DQN on Asterix. The differences are large, but they
are not explained by this comparison: reward clipping is the main known difference, and no clipped-reward control was
run in this study. The LayerNorm runs are compared with Dopamine in §3.10.

**Direct comparison with "Stop Regressing" (Farebrother et al. 2024, arXiv 2403.03950v1)**

The paper publishes no per-game table and no per-game data. Its per-game results exist only as curves (appendix
Figure C.1, "Training curves on single-task online RL ... for all 60 Atari games. All games ran for 200M frames").
The values below are **digitized estimates**, not reported numbers. They were read from the vector paths of the figure
file in the arXiv source (`atari-200m-per-game-new-colors.pdf`), with linear axes calibrated from the tick labels
(tick fit residual ≤ 0.01), at iteration 199, the last iteration that every curve has. Each curve is the mean of 5
seeds; the shaded band is symmetric about it and its statistic is not stated. Per-seed values are not available, so
only an IQM over per-game means (game-level) can be compared.

| game | paper C51 | paper HL-Gauss | ours C51 plain | ours HL-Gauss plain | ours PDC plain |
|---|---|---|---|---|---|
| Breakout | 204.7 [7.05] (band 197.6–211.8) | 313.0 [10.81] (305.4–320.6) | 25.9 [0.84] | 25.6 [0.83] | 21.9 [0.70] |
| Qbert | 9,632 [0.71] (9,259–10,006) | 12,382 [0.92] (11,920–12,844) | 4,418 [0.32] | 6,513 [0.48] | 4,140 [0.30] |
| Seaquest | 32,090 [0.76] (22,883–41,298) | 31,537 [0.75] (18,983–44,090) | 1,973 [0.045] | 6,395 [0.15] | 2,891 [0.067] |
| Asterix | 13,754 [1.63] (12,899–14,609) | 21,660 [2.59] (21,385–21,935) | 6,289 [0.73] | 6,119 [0.71] | 5,782 [0.67] |
| game-level IQM | 1.198 | 1.753 | 0.527 | 0.595 | 0.485 |

Raw [HNS]. Ours: training return over the last 1M frames (2-seed mean), the closest match to the paper's training
curves; our evaluation-based game-level IQMs are C51 0.531, HL-Gauss 0.675, PDC 0.397. The paper has no PDC.

**Protocol differences** (ours vs the paper; "not stated" = the paper does not say; Dopamine defaults are noted but not
assumed to be what the paper ran)

| item | ours | paper | status |
|---|---|---|---|
| reward processing | raw rewards × α, α = 8/D, D = max(1, largest absolute discounted suffix return seen in training) | not stated; built on Dopamine, whose runner clips rewards to [−1, 1] by default | **unresolved** (clipping likely, not confirmed) |
| C51 support | 51 atoms, linspace(−10, 10) | 51 locations, [−10, 10] (Table B.2) | same |
| HL-Gauss bins | 51 bins, edges linspace(−10, 10, 52), decoded at bin centres | Listing 1: edges linspace(min, max, bins + 1); bins = 51 inherited from Table B.2 | same as the listing; Atari code not released |
| HL-Gauss smoothing | σ/ς = 0.75 (σ = 0.294) | σ/ς = 0.75 (Table B.3) | same |
| bootstrap target | target-network greedy action on the mean | not stated (built on Dopamine C51) | unresolved |
| network | Nature CNN; LayerNorm variant adds 4 LN layers | Nature CNN (B.1); no LayerNorm | same for plain; LayerNorm has no paper counterpart |
| optimizer | Adam, lr 2.5e-4, ε 3.125e-4, β 0.9/0.999 | Adam, lr 2.5e-4, ε 3.125e-4 (Table B.2); β not stated | same where stated |
| replay and updates | uniform 1M, batch 32, start 20K, update every 4 steps, target every 8,000, n = 1, γ 0.99 | same values (Table B.1); replay scheme not stated | same where stated |
| environment | minimal action set, frame skip 4, no no-op starts, life loss not terminal, 27K-step cap | 27K-step cap (B.1); the rest not stated | partly unresolved |
| exploration | ε 0.01 after linear decay over 250K steps | same (Table B.1) | same |
| sticky actions | 0.25 | 0.25 (Table B.1) | same |
| budget | 200M frames | 200M frames | same |
| seeds | 2 | 5 | differs |
| score | training return, last 1M frames; also final evaluation (100 episodes) | "Episode Return" per iteration from training curves; averaging window not stated (a Dopamine iteration is 1M frames); final iteration ("relative final performance", Fig. C.2) | close; window inferred |
| value type | computed from logs | digitized from the figure | differs |

**Agreement (plain network).**
- Ordering: the paper's HL-Gauss is above its C51 on Breakout, Qbert and Asterix with non-overlapping bands, and
  level with it on Seaquest. Ours agrees on Qbert (HL-Gauss > C51 for both seeds and both sticky modes, §1). It
  disagrees on Seaquest, where our HL-Gauss is far above our C51 (6,395 vs 1,973), and on Breakout and Asterix,
  where our two methods have no consistent order. Both studies give HL-Gauss the higher game-level IQM.
- Absolute level: ours is below the paper on every game for both methods. Our C51 reaches 13% of the paper's C51 on
  Breakout, 46% on Qbert, 6% on Seaquest and 46% on Asterix; our HL-Gauss reaches 8%, 53%, 20% and 28%.
- This comparison does not identify the cause. Reward processing differs (if the paper clipped), as do the
  implementation, the seed count and the score extraction. No matched clipped-reward control was run.

**Dopamine's released C51 baseline is not the paper's C51.** With the same listed hyperparameters, the two disagree
on three games (Breakout 314 vs ≈ 205, Seaquest 1,914 vs ≈ 32,090, Asterix 25,834 vs ≈ 13,754). The reason is
unknown. The Dopamine rows above are a separate comparator.

LayerNorm rows: §3.10. Files: `research-artifacts/results/comparators/stop_regressing/`
(figure file and tex sources, extraction script, check images, `hns_stop_regressing.py` and its CSV).

**Earlier pdc-study runs (evaluation, sticky 0.25; same-game IQMs)**

| comparator | Breakout | Qbert | Seaquest | Asterix | IQM |
|---|---|---|---|---|---|
| ours C51 / HL-Gauss / PDC, 50M (eval, 2 seeds) | 1.29 / 1.16 / 0.47 | 0.36 / 0.50 / 0.33 | 0.043 / 0.15 / 0.081 | 0.71 / 0.86 / 0.68 | 0.479 / 0.651 / 0.348 |
| single-task 10M C51 / HL-Gauss (2 seeds) | 1.62 / 1.00 | 0.22 / 0.34 | 0.050 / 0.10 | 0.77 / 0.41 | 0.494 / 0.375 |
| multi-task 500k C51 (lr 1e-4) / HL-Gauss / PDC (2 seeds) | 1.06 / 0.61 / 1.10 | 0.35 / 0.084 / 0.087 | 0.023 / 0.010 / 0.021 | 0.22 / 0.10 / 0.22 | 0.284 / 0.093 / 0.152 |
| multi-task 100k C51 (lr 3e-4) / HL-Gauss / PDC (3 seeds) | 0.83 / 0.53 / 1.11 | 0.050 / 0.052 / 0.048 | 0.017 / 0.007 / 0.011 | 0.11 / 0.061 / 0.12 | 0.079 / 0.057 / 0.083 |

Values are per-game seed-mean HNS; IQMs are run-level over 4 games × seeds. The multi-task runs had 100 to 500 times
fewer frames per game, one shared network for 26 games, 10 evaluation episodes, and the 500k PDC seeds were selected
as the best two of four at 100k. They are context for scale, not a test of single-task versus multi-task training.
The 10M single-task runs are the first 10M steps of the same plain C51 and HL-Gauss runs (continuations, §2): from
10M to 50M, the C51 four-game IQM is nearly unchanged (0.494 → 0.479) and HL-Gauss rises (0.375 → 0.651).

**Context only (not protocol-matched; game-level IQM over the 4 games).** Rainbow-paper C51 (Table 6): 11.2;
Rainbow: 8.5; IQN: 13.7; MEME@200M with sticky actions (Table 6): 14.7; MuZero (Table S1): 26.9; Agent57: 35.5;
BBF (0.4M frames): 0.39. These use no-op or human starts, mostly no sticky actions, best-snapshot or unstated
checkpoint selection, and much larger compute for MuZero/Agent57/MEME. They show the range of published scores on these
games; they are not evidence that any method is better than ours or than another under our protocol.

Sources, extracted values, protocol blocks and scripts: `research-artifacts/results/comparators/` (README there).

### 3.10 LayerNorm network (24 controls, original four games, mean behavior)

Added 2026-12-01 (owner instructions 0.17–0.20), after the last LayerNorm control finished at 00:49 EST. The
LayerNorm network adds one LayerNorm layer after each of the 4 trunk layers (3 convolutions and the 512-unit dense
layer), before the ReLU; everything else matches the plain runs. All 24 runs are fresh (no 10M continuation). Each has
50M training steps, 74 evaluation points per sticky mode, 100 + 100 final evaluation episodes, and exact counter
identities (checked at each job's end). Analysis: `scripts/ars/analyze_arx.py`, `hns_iqm.py`,
`train_last_iteration.py` and `compare_hns.py`, unchanged since the plain analysis, run on a compute node at 01:00
EST over all 50 finished runs. Outputs: `research-artifacts/results/phase1-ln-20261201/`.

**Main result: LayerNorm raises every method, and it changes the order.**

IQM of HNS, original four games, mean behavior, final 50M evaluation (8 runs per cell: 4 games × 2 seeds):

| network | sticky | C51 | HL-Gauss | PDC |
|---|---|---|---|---|
| LayerNorm | 0.25 (primary) | **2.317** | 1.765 | 1.185 |
| LayerNorm | 0.0 | **3.001** | 1.588 | 1.034 |
| plain (§3.8) | 0.25 (primary) | 0.479 | **0.651** | 0.348 |
| plain (§3.8) | 0.0 | 0.431 | **0.562** | 0.295 |

- LayerNorm beats plain in all 24 seed-matched pairs (game × method × seed) at sticky 0.25. The smallest gain is
  HL-Gauss Seaquest seed 2 (×1.12). At sticky 0, 22 of 24 pairs improve; the exceptions are PDC Breakout seed 2 (8.4 vs 11.3, ×0.75) and
  HL-Gauss Breakout seed 1 (49.6 vs 55.7, ×0.89).
- With the plain network HL-Gauss had the highest IQM. With LayerNorm, C51 has the highest IQM in both sticky modes,
  then HL-Gauss, then PDC.

Per-run HNS, LayerNorm, sticky 0.25 (raw 50M mean in brackets; s1, s2, then the seed mean):

| game | C51 | HL-Gauss | PDC |
|---|---|---|---|
| Breakout | 5.514 [160.5], 5.410 [157.5]; mean 5.462 | 2.939 [86.3], 2.410 [71.1]; mean 2.674 | 1.326 [39.9], 1.330 [40.0]; mean 1.328 |
| Qbert | 1.138 [15,293.2], 1.353 [18,143.2]; mean 1.246 | 1.359 [18,227.5], 1.187 [15,942.5]; mean 1.273 | 1.047 [14,073.2], 1.040 [13,988.8]; mean 1.043 |
| Seaquest | 0.239 [10,093.1], 0.211 [8,941.7]; mean 0.225 | 0.207 [8,760.9], 0.177 [7,492.6]; mean 0.192 | 0.212 [8,956.8], 0.096 [4,083.1]; mean 0.154 |
| Asterix | 3.240 [27,079.0], 3.535 [29,529.0]; mean 3.388 | 2.105 [17,668.5], 3.703 [30,917.5]; mean 2.904 | 3.450 [28,825.0], 3.448 [28,801.5]; mean 3.449 |

Sticky-0 per-run values are in `hns/hns_per_run.csv`. Verification: the independent script of §3.8 (no shared code,
`scipy.stats.trim_mean`) recomputed all 100 finished per-run HNS values (max difference 0.0) and all 12 complete IQMs
(max difference 6e-17). Hand check: C51 Breakout s1, (160.5 − 1.7)/(30.5 − 1.7) = 5.514.

![LayerNorm learning curves, sticky 0.25](figures/curves_eval_layernorm_mean_sticky025.png)

*Figure 9. Mean-policy evaluation return of the LayerNorm runs, sticky 0.25 (thin: seeds 1 and 2; thick: mean). The
dotted line at 10M is only a reference; these runs are not continuations. Sticky 0: `figures/curves_eval_layernorm_mean_sticky000.png`.*

**Seed-matched method differences (LayerNorm).** Same rule as §3.3: a difference is "consistent" when it has the same
sign for both seeds and both sticky modes at 50M.

| game | consistent differences | not consistent |
|---|---|---|
| Breakout | C51 > HL-Gauss (+74 / +86 at sticky 0.25); C51 > PDC (+121 / +118) | PDC vs HL-Gauss |
| Qbert | HL-Gauss > PDC (+4,154 / +1,954); C51 > PDC (+1,220 / +4,155) | C51 vs HL-Gauss (−2,934 / +2,201) |
| Seaquest | C51 > PDC (+1,136 / +4,859) | C51 vs HL-Gauss; PDC vs HL-Gauss |
| Asterix | none | all three pairs |

So C51 is above PDC on three of the four games, and HL-Gauss is above C51 on no game. With the plain network the
consistent differences all favoured HL-Gauss (§3.3). The 0–50M curve areas tell a partly different story on Seaquest:
C51 learned more slowly early (area 5,780 / 5,881 against HL-Gauss 6,937 / 6,604 and PDC seed 1 7,074) and overtook
late (Figure 9). Full table: `analysis/tables/paired.md`; figure: `figures/paired_final_layernorm_mean.png`.

**PDC Seaquest seed 2 is again the low run.** It scores 4,083 at 50M (seed 1: 8,957), as the plain PDC seed 2 did
(§3.4). Unlike the plain run, it did not collapse: its last-5M mean is 7,227 ± 1,829 (sd over 20 points), close to
seed 1 (8,589 ± 837). The 50M snapshot catches a dip. That the same seed is the low PDC Seaquest run with both networks is
noted; whether it is more than chance is unknown.

**Snapshot noise remains large on Asterix.** The last-5M standard deviations are 7,200–12,900 (sticky 0.25), so the
order at a single 50M snapshot is unreliable there. The per-run 50M values, curve areas and last-5M means are in
`analysis/tables/summary_sticky025.md` and `summary_sticky000.md`.

**Comparison with Dopamine and "Stop Regressing" (training return, last 1M frames, sticky 0.25; raw [HNS]).**
The matched score is the same as in §3.9. An independent script (`phase1-ln-20261201/verify_ln_train.py`: run
directories found by name, not the manifest; numpy and scipy) recomputed all 12 per-game means and the 6 IQMs below
from the raw training-episode logs; all agree exactly.

| method | Breakout | Qbert | Seaquest | Asterix | run-level IQM | game-level IQM |
|---|---|---|---|---|---|---|
| ours C51 LayerNorm (2 seeds) | 151.2 [5.19] | 15,173 [1.13] | 8,963 [0.21] | 28,087 [3.36] | 2.245 | 2.245 |
| ours HL-Gauss LayerNorm (2 seeds) | 84.6 [2.88] | 14,732 [1.10] | 8,171 [0.19] | 15,969 [1.90] | 1.498 | 1.498 |
| ours PDC LayerNorm (2 seeds) | 43.4 [1.45] | 12,887 [0.96] | 7,479 [0.18] | 15,660 [1.86] | 1.135 | 1.202 |
| Dopamine C51 (5 runs; §3.9) | 314.2 [10.85] | 13,308 [0.99] | 1,914 [0.044] | 25,834 [3.09] | 2.039 | — |
| paper C51 (digitized; §3.9) | 204.7 [7.05] | 9,632 [0.71] | 32,090 [0.76] | 13,754 [1.63] | — | 1.198 |
| paper HL-Gauss (digitized; §3.9) | 313.0 [10.81] | 12,382 [0.92] | 31,537 [0.75] | 21,660 [2.59] | — | 1.753 |

- Against Dopamine C51 (same hyperparameters, clipped rewards, plain network): our LayerNorm C51 has a higher training
  return on Qbert (15,173 vs 13,308), Seaquest (8,963 vs 1,914) and Asterix (28,087 vs 25,834), and a lower one on
  Breakout (151 vs 314). Its run-level IQM is 2.245 against 2.039. The plain C51 reached 8–33% of Dopamine on three
  games (§3.9).
- Against the paper (digitized curves): our LayerNorm C51 is above the paper's C51 on Qbert and Asterix and below it on
  Breakout and Seaquest; its game-level IQM is 2.245 against 1.198. Our LayerNorm HL-Gauss is above the paper's
  HL-Gauss on Qbert, below it on Breakout, Seaquest and Asterix; game-level IQM 1.498 against 1.753.
- Order: the paper has HL-Gauss above C51 on three games. Our LayerNorm runs have C51 above HL-Gauss on Breakout
  (consistent) and Asterix (training return; not consistent at evaluation); on Qbert and Seaquest the two are
  close (15,173 vs 14,732; 8,963 vs 8,171).
- Limits: the paper and Dopamine used no LayerNorm, so this is not a like-for-like architecture comparison. The
  paper values are digitized, Seaquest bands are wide (≈ ±9,000–12,500), and reward processing differs (§3.9). No
  cause is attributed.

The earlier pdc-study runs used the plain network only, so §3.9's comparison with them is unchanged.

## 4. Interpretation and limits

1. Two seeds only. A difference is called consistent only when both seeds and both sticky modes agree. With the plain
   network four of twelve game-by-pair comparisons meet that bar, all in favor of HL-Gauss. With LayerNorm five meet
   it: four favor C51 (over PDC on three games, over HL-Gauss on Breakout) and one favors HL-Gauss over PDC (Qbert).
   The method order therefore depends on the architecture.
2. The 50M score is one snapshot of a noisy curve. Last-5M means and curve areas are the more stable summaries; they
   agree with the consistent 50M orders above.
3. No clipped-reward control, so differences cannot be attributed to reward processing.
4. Plain C51 and HL-Gauss ran 0–10M in the 10M study (commit `e072643`) and 10–50M in this extension; plain PDC and all
   LayerNorm runs ran 0–50M in this extension. Hyperparameters and evaluation are identical; the code change at the move is behavior-neutral for these
   runs (bitwise check). The difference in origin is still a disclosed asymmetry.
5. Phase 1 is incomplete. The upper-tail comparisons (analysis plan §2, items 5–7) and all discovery and coverage
   analyses (§3) need runs that have not finished. The layernorm comparison (item 4) is reported in §3.10.
6. LayerNorm versus published results: Dopamine and "Stop Regressing" used no LayerNorm, so §3.10's comparison with them
   mixes an architecture difference with the reward-processing and implementation differences of §3.9.

## 5. Incidents affecting these runs

Every run restarted at least once, each time from an exact checkpoint (`restarts` in `tables/counters.md`: 1–4).

| incident | effect on these 24 runs |
|---|---|
| I-X1 GPU out-of-memory at the first probe | fixed before production (allocator policy) |
| I-X2 killed processes left stale outputs | outputs beyond each restore point quarantined; ≤ 250K steps per run redone at the 2026-11-28 10:50 reorganisation |
| I-X3 trainer out-of-memory in replay chunk copy | fixed by block-wise copy before production |
| D-X22/D-X23 move to the amendment code | graceful signal checkpoints at exact steps; restored at `114d790`/`9b988e0` (src `31c5b70`) |
| I-X5, I-X7 W&B logging | sidecar uploader added; all 24 runs uploaded to 50M and verified |

## 6. Reproduction and artifacts

| artifact | location |
|---|---|
| analysis script | `scripts/ars/analyze_arx.py` (commit `adde5fa`) |
| tables, plotted numbers | `research-artifacts/results/prelim-adde5fa/` (`tables/*.md`, `tables/*.csv`, `data.json`) |
| run data (compute storage) | `/data/user_data/vineethb/pdc-study/arx/runs/<run_id>`; 0–10M of continuations in the read-only `.../ars/runs/` |
| run identities | `research-artifacts/run_manifest.json` (method, architecture, behavior, seed, config hash, commit) |
| analysis plan (fixed before results) | `research-artifacts/analysis_plan.md` |
| W&B | https://forge.coreweave.com/wandb/RL-experiments/pdc-study (group `arx`) |
| HNS/IQM | `scripts/ars/hns_iqm.py` (commit `6e022a8`); tables in `research-artifacts/results/hns/phase1-6e022a8-20261130/`; reference table and verifier in `research-artifacts/results/hns/` |
| comparison (§3.9) | `scripts/ars/compare_hns.py`, `scripts/ars/train_last_iteration.py`; extracted sources, tables and verifier in `research-artifacts/results/comparators/` |
| LayerNorm analysis (§3.10) | same four scripts, unchanged, run 2026-12-01 01:00 EST over 50 finished runs; outputs in `research-artifacts/results/phase1-ln-20261201/` (`analysis/`, `hns/`, `cmp/`, `train_last_iter.csv`) |
| independent recomputation | five values (50M means of three runs, one 10M milestone mean, one last-5M mean and SD) recomputed from raw evaluation files without the analysis code: all match |
