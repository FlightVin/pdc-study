# Single-task Atari: C51 and HL-Gauss with dynamically rescaled raw rewards (study "ars")

**Status: complete.** All 16 runs reached 10M training agent steps, and every scheduled evaluation is done. The final
four-pass audit (`research-artifacts/audits/2026-11-28-final-four-pass-audit.md`) verified all 41 requirements. This report covers results only from this study's 16 production
runs (2026-11-28).

**Purpose.** We ask how C51 and HL-Gauss compare when game rewards keep their magnitudes and are rescaled during
training with Study 2's normalizer, instead of clipped to [−1, 1]. Everything else follows the single-task recipe of
"Stop Regressing" (Farebrother et al., 2024).

## 1. Answer

1. **The ranking depends on the game.**
   - HL-Gauss scores higher on Qbert and Seaquest. This holds for both seeds, both sticky modes, the final score and
     the 0–10M area under the curve.
   - C51 scores higher on Asterix, by the same criteria.
   - Breakout gives no consistent order.
2. **Support errors do not explain the ranking.**
   - C51 sometimes builds targets with probability mass outside its fixed support: up to 3.1 % of a minibatch's mass,
     most often on Seaquest.
   - HL-Gauss never produced a scalar target outside [−10, 10].
   - C51 also has support errors on Asterix, where it leads. The two measures also differ in definition (§4).
3. **Only two training seeds were run.** Evaluation episodes are nested within a trained model; they are not extra
   seeds. These are observations, not significance tests.
4. **This study has no clipped-reward control.**
   - Comparisons with the paper and the 2026-11-17 report are contextual (§6).
   - They cannot show that reward processing alone caused a difference.
   - At 40M frames, the paper's own curves show the same method order on Seaquest (HL-Gauss ahead) and Asterix (C51
     ahead). On Qbert the paper shows near-equal methods (C51 slightly ahead).
   - Our Breakout and Qbert training returns are far below the paper's.

## 2. What was run

| item | value |
|---|---|
| games | Breakout, Qbert, Seaquest, Asterix (minimal action sets: 4, 6, 18, 9 actions) |
| methods | C51 (51 atoms on [−10, 10]); HL-Gauss (51 bins on [−10, 10], σ = 0.75 × bin width) |
| seeds | 1 and 2 per game and method; C51 and HL-Gauss share the initial network of each game/seed |
| budget | exactly 10,000,000 training agent steps per run, warm-up included (≈ 40M emulator frames; 39.98–39.99M measured) |
| reward | raw points summed over the 4 frames of an agent step; no clipping; rescaled by α = 8/D at sampling time |
| recipe | Dopamine-style network (SAME padding), Adam 2.5e-4 / ε 3.125e-4, replay 1M, batch 32, one update per 4 steps, target copy every 8,000 steps, ε-greedy 1.0 → 0.01 over 250k steps after a 20k-step warm-up, γ = 0.99, FP32 |
| environment | sticky actions 0.25 in training, frame skip 4, max of last 2 frames, 84 × 84 grayscale, stack 4, 27,000-step cap, no life-loss termination |
| evaluation | ε = 0.001, sticky 0.25 (primary) and 0 (secondary); 10 episodes at 0, 0.25M, 0.5M, 1M…8M, 8.25M…9.75M; 100 fresh episodes per mode at 10M |
| final model | the 10M model; no checkpoint selection |
| code | fresh package `src/atari_rescale` at commit 13f2ba3 (frozen code 52a714b); no use of `src/pdc_mta` |

**Normalizer.** It is reimplemented from Study 2's documented contract and verified against Study 2's reports and
code (`research-artifacts/source_audit.md`).
- A segment ends at a life loss, a game over or the step cap.
- At each segment end, the normalizer computes the discounted return-to-go (γ = 0.99) of every step in the segment.
- M is the largest absolute return-to-go seen so far, and D = max(1, M).
- Before the first segment, D is the largest absolute per-step reward seen so far (at least 1).
- Replay stores raw rewards, and each minibatch uses one value of α.
- Life loss affects only the normalizer. It does not change TD termination.

**Reconstruction choices** (`research-artifacts/decisions.md`). The paper and the pinned Dopamine commit (485ea99)
are references, not the authors' experiment code.
- The project's explicit Adam values and i.i.d. uniform replay sampling override Dopamine's defaults (D4).
- HL-Gauss uses the published transform with no scalar clamp, computed in log space (D5).

**Verification.** Every run's counters match the schedule exactly: updates, 32 sampled transitions per update and
1,248 target copies. That gives 8.000 sampled transitions per agent step after warm-up (deep reviews 1–3).

## 3. Main results

### 3.1 Learning curves

![Evaluation learning curves](figures/curves_eval.png)

*Figure 1. Held-out evaluation, raw game score against training agent steps. Rows are games; left column sticky 0.25,
right column sticky 0. Thin lines are seeds (seed 1 solid, seed 2 dashed); thick lines are the mean of the two seeds.
Each point is the mean of 10 episodes, except 100 at 10M.*

- **Qbert and Seaquest.** HL-Gauss leads for most of training in both modes. On Seaquest the gap opens before 1M
  steps.
- **Asterix.** HL-Gauss leads up to about 2M steps. From about 4M steps, C51 is ahead in both modes.
- **Breakout.** The scores stay low (tens of points) for both methods, the curves cross repeatedly, and the
  10-episode points are noisy.
- **Late fluctuation.** Several curves swing strongly between 8M and 10M, for example C51 on Qbert and Asterix. A
  single final checkpoint therefore carries large checkpoint-to-checkpoint noise. The area under the curve (Table 1)
  is the steadier summary.

![Training-episode returns](figures/curves_train_return.png)

*Figure 2. Training-episode raw return (ε-greedy, sticky 0.25), 100-episode moving mean. These are training returns,
not held-out evaluations.*

### 3.2 Final scores and area under the curve

*Table 1. Mean of the two seeds. Final = 100 episodes per run and mode with the 10M model. AUC = mean raw score over
0–10M by the trapezoid rule on the evaluation points. Per-seed values in brackets.*

| game | sticky | C51 final [s1 / s2] | HL-Gauss final [s1 / s2] | C51 AUC | HL-Gauss AUC |
|---|---:|---|---|---:|---:|
| Breakout | 0.25 | 48.2 [60.0 / 36.5] | 30.5 [34.7 / 26.4] | 28.4 | 27.7 |
| Breakout | 0 | 42.0 [61.7 / 22.2] | 46.0 [37.8 / 54.2] | 34.3 | 32.6 |
| Qbert | 0.25 | 3,061 [2,590 / 3,533] | 4,632 [4,904 / 4,360] | 1,457 | 2,067 |
| Qbert | 0 | 2,936 [1,266 / 4,605] | 4,892 [5,098 / 4,687] | 1,569 | 2,075 |
| Seaquest | 0.25 | 2,168 [1,868 / 2,469] | 4,396 [3,590 / 5,203] | 1,303 | 2,600 |
| Seaquest | 0 | 2,342 [2,365 / 2,319] | 5,037 [4,800 / 5,274] | 1,318 | 2,650 |
| Asterix | 0.25 | 6,602 [7,153 / 6,052] | 3,640 [3,971 / 3,310] | 4,084 | 3,085 |
| Asterix | 0 | 8,970 [9,707 / 8,234] | 2,462 [2,666 / 2,258] | 5,001 | 3,365 |

- **Truncations.** Episodes hit the 27,000-step cap only for C51 on Breakout. In the final sets: seed 1, 1 of 100 in
  each mode; seed 2, 12 of 100 (sticky 0.25) and 9 of 100 (sticky 0). These episodes count with their score at the
  cap.
- **Full table.** Medians, standard deviations, clipped-score means and truncation counts per run are in
  `research-artifacts/results/tables/final_and_auc.md`.
- **Sticky modes.** Sticky 0 scores higher than sticky 0.25 in 12 of the 16 runs. The exceptions are C51 Breakout
  seed 2, C51 Qbert seed 1 and both HL-Gauss Asterix seeds, where sticky 0 is lower. The methods keep the same order in both modes on Qbert, Seaquest and Asterix.

![Final distributions](figures/final_distributions.png)

*Figure 3. Final evaluation, raw score per episode (100 per run and mode).*

### 3.3 Normalization, support errors and optimization diagnostics

![Training diagnostics](figures/diagnostics_training.png)

*Figure 4. Per game, left to right:*
1. *Normalizer denominator D (log scale).*
2. *C51 probability mass of the projected-from target outside [−10, 10].*
3. *HL-Gauss fraction of scalar targets outside [−10, 10].*
4. *Global gradient L2 norm.*

*Values come from the training minibatch every 1,000 updates. C51 is blue and HL-Gauss red; seed 1 solid, seed 2
dashed.*

**Scale.** D only grew: 16–52 changes per run, with no decrease after the first segment.
- D was usually set early, with most growth in the first 1–3M steps. Later rises came from rare high-scoring segments.
  Example: Qbert seed 1 HL-Gauss, D 3,107 → 3,675 at 6.24M.
- Final D: Breakout 115–130; Qbert 3,072–3,675; Seaquest 200–1,091; Asterix 1,189–2,818.
- D differs between the methods of one game/seed because it follows each agent's own experience.

**Support errors** (`research-artifacts/results/tables/support_and_scale.csv`).
- **C51.** The mean outside-support mass per minibatch was 2e-5 to 1.1e-3, and the maximum 0.7–3.1 %.
  - It was largest on Seaquest seed 1, where 696 of 2,495 diagnostic records exceeded 1e-3.
  - Peaks often followed a scale increase. That is temporal coincidence only.
  - The largest absolute change in the target mean caused by projection was 0.035.
- **HL-Gauss.** 0 of 19,960 records had a scalar target outside [−10, 10], and no target was clipped.
  - The finite-interval encoding pulls targets near ±10 inward. An independent recomputation decodes 9.9 as 9.70.
  - This shows as an encoding error of up to 0.008 (minibatch mean) when the largest scalar targets neared 9.8–9.9
    on Qbert, Seaquest and Asterix. The median error is 1.2e-6.
- **Different measures.** C51 counts atom mass; HL-Gauss counts scalar targets. They are not one error rate.

**Values and gradients.**
- The top predicted-Q quantile reached 8.7–9.7 (support edge 10) in 11 of the 12 Qbert, Seaquest and Asterix runs,
  for both methods (7.8 in the twelfth). The normalizer did not keep values far from the edge.
- Global gradient norms peaked at 0.7–2.4 for C51 and 2.7–4.9 for HL-Gauss.
- Cross-entropy losses of the two methods are not comparable and are not compared here.
- No nonfinite value occurred in any run.

![Probe diagnostics](figures/diagnostics_probe.png)

*Figure 5. Fixed probe (1,024 transitions per game from the C51 seed-1 replay at 250k steps), evaluated on the models
saved every 250k steps. Top: effective rank of the penultimate (fc) features. Bottom: fraction of zero fc activations.
C51 blue, HL-Gauss red; seed 1 solid, seed 2 dashed.*

In every run the fraction of zero fc activations rose from about 0.5 to 0.91–0.97. The effective rank fell from
10–150 at initialization to about 5–19 at 10M. The probe shows this in both methods. It does not show whether it limits performance.

**Small value differences.** On Breakout, the action gap (the difference between the two best actions' values) is
tiny late in training. For C51 seed 2 at 7.5M, the training-minibatch median is 0.003 and the probe mean is 0.004. That is small against the categorical bin width of 0.39 and the atom spacing of
0.4: with α ≈ 0.065, rescaled Breakout values occupy only a few bins near zero. This is a hypothesis for the low
Breakout scores (§6). It was not tested.

### 3.4 Compute, preemptions and recovery

| item | value |
|---|---|
| hardware | 8 jobs on 8 NVIDIA L40S (general partition), 2 runs per GPU (measured 828–839 vs 854 steps/s solo, D10) |
| GPU time | 28.5 GPU-hours (sacct elapsed 3 h 15 m – 4 h 20 m per job, including final evaluations) |
| training wall time per run | 3.1–4.1 h (11,208–14,911 s; from liveness records) |
| throughput per run | 671–892 agent steps/s; 2,681–3,567 emulator frames/s; 167–223 updates/s |
| bottleneck | host CPU: the loop is CPU-bound; the two Breakout s1 runs on an older Xeon node ran 25 % slower |
| checkpoints | 40 per run, 51–80 s total per run (< 0.7 % of wall time); 2 verified generations kept; final gen-10M sha256-verified |
| preemptions / restarts | 0 / 0 in production; recovery tested before launch by a forced requeue (job 11304346, exact resume) |

`research-artifacts/optimization_log.md` records the optimization work: profiling, candidates C1–C8, the fused device
path, the in-place frame stack and the packing measurements.

## 4. Interpretation and limits

- **The methods differ under this reward processing, and the direction depends on the game.** HL-Gauss is ahead on
  Qbert and Seaquest, C51 on Asterix, and neither consistently on Breakout. With two seeds, each per-game direction
  rests on two paired models. The per-seed values agree in direction on Qbert, Seaquest and Asterix in every mode,
  but the margins vary widely. Example: C51 Qbert sticky 0 gives 1,266 for seed 1 and 4,605 for seed 2.
- **Support errors and scale changes do not track the ranking.** C51's outside-support mass is largest on Seaquest,
  where it trails. But C51 has comparable errors on Asterix, where it leads. HL-Gauss never left its interval in any
  game. The evidence does not tie the method difference to support errors.
- **Uncertain.**
  - Whether reward processing changes the ranking: no matched clipped control exists.
  - Whether the late-training swings would settle with more training.
  - Whether the low Breakout scores come from compressed rescaled values (§3.3) or from another cause.

## 5. Incidents and known defects

| id | what | effect | resolution |
|---|---|---|---|
| I1 | first hourly review ran 9 min late (cron fires only when the session is idle) | none | disclosed; work turns kept under an hour |
| F1 (D15) | `counters.wall_train_s` is never incremented (always 0.0) | informational field only | training wall time taken from liveness and sacct |
| F2 (D16) | `analyze.py` first read a non-existent key for the HL-Gauss clip count | one table column (would read 0 regardless) | key fixed; true count verified as 0 in all records |
| — | default (non-deterministic) GPU kernels in production (D9) | runs are not bitwise reproducible; saved state and its restore are exact | disclosed; no bitwise-reproducibility claim |

No run failed, was restarted or was excluded.

## 6. Contextual comparison

### 6.1 Differences between the three sources

| aspect | this study | Stop Regressing (Farebrother et al., 2024) | 2026-11-17 report |
|---|---|---|---|
| reward processing | raw rewards, dynamic rescaling α = 8/D | clipped to [−1, 1] | clipped to [−1, 1] |
| support / bins | 51 on [−10, 10]; HL-Gauss σ = 0.75 bin | same | same (plus other arms) |
| architecture | Dopamine network, SAME padding | Dopamine network | same family |
| budget | 10M agent steps (40M frames) | 200M frames (50M agent steps); we read 40M frames | 1.25M agent steps (5M frames) |
| replay exposure | 32 transitions per 4 steps | same | same |
| optimizer | Adam 2.5e-4, ε 3.125e-4 | same (classification values) | Adam 2.5e-4 (C51, HL-Gauss) |
| environment | sticky 0.25, frame skip 4, 27k cap | sticky 0.25 | sticky 0.25 |
| score shown here | held-out evaluation (ε 0.001) and training return | training-episode return curves (Fig. C.1) | training return over the last 10 % of frames |
| seeds | 2 | 5 | 3 |
| code | fresh `src/atari_rescale` | authors' (not available; Dopamine-based) | `src/pdc_mta` |

### 6.2 Scores near matched budgets

**Paper values.** We read Fig. C.1 at iteration 40 (40M frames; 1 iteration = 1M frames) with a pixel script:
`scripts/ars/paper_fig_c1.py` on the panels in `research-artifacts/results/paper_fig_c1/`. The values are approximate
plot readings, with ranges over iterations 37–43. They are training-episode returns of clipped-reward agents, the
mean of 5 seeds.

**Our values.** We show training-episode raw returns over the last 0.5M steps (9.5–10M), the mean of 2 seeds. That
is the closest counterpart to the paper's curves. Our held-out final evaluations are in Table 1.

| game | paper C51 ≈ | paper HL-Gauss ≈ | ours C51 (train) | ours HL-Gauss (train) |
|---|---:|---:|---:|---:|
| Breakout | 222 (212–231) | 216 (203–233) | 37.0 | 30.2 |
| Qbert | 10,045 (9,591–10,682) | 9,364 (9,091–9,591) | 3,070 | 4,304 |
| Seaquest | 1,676 (1,500–2,029) | 5,206 (4,500–5,735) | 2,004 | 4,207 |
| Asterix | 6,279 (5,969–6,589) | 4,961 (4,496–5,504) | 5,215 | 4,295 |

- **Same order.** On Seaquest (HL-Gauss ahead) and Asterix (C51 ahead), both the order and the size of the scores are
  close to the paper's.
- **Different order and level.** On Qbert the paper's methods are near-equal (C51 slightly ahead), while ours favour
  HL-Gauss and reach about 30–45 % of the paper's level.
- **Breakout.** Both our methods reach about 15 % of the paper's level.
- These gaps may come from reward processing, implementation differences or seed count. No matched control in this
  study separates them.

**Comparison with the 2026-11-17 report** (training return over 1.125–1.25M steps, the same window as that report's
"last 10 % of 5M frames").

| game | 2026-11-17 C51 | 2026-11-17 HL-Gauss | ours C51 | ours HL-Gauss |
|---|---:|---:|---:|---:|
| Breakout | 17.0 | 54.5 | 15.5 | 30.8 |
| Qbert | 896 | 1,447 | 458 | 781 |
| Seaquest | 268 | 1,650 | 448 | 2,022 |
| Asterix | 766 | 1,618 | 893 | 2,221 |

At 1.25M steps, HL-Gauss leads C51 on all four games in both studies. On Asterix, this study's C51 later overtakes
HL-Gauss (from about 4M steps), which the shorter earlier study could not observe. That report used clipped rewards,
other code and 3 seeds, so the comparison is contextual only.

## 7. Bounded follow-up suggestions

These are not launched. Each would need the owner's decision.
1. A matched clipped-reward control with this code, the same games, seeds and budget. It would test whether reward
   processing changes the ranking.
2. More seeds (for example 5) on Qbert and Asterix, where seed spread and late swings are largest.
3. A Breakout check of the compressed-value hypothesis (§3.3). Compare action gaps against the bin width under a
   different scale numerator, as a diagnostic study, not a new condition in this one.

## 8. Reproduction and artifacts

- **Figures and tables.** Regenerate them with `python scripts/ars/analyze.py <run_root> <out_dir>` (commit after
  9ab7463) from the preserved run data at `/data/user_data/vineethb/pdc-study/ars/runs`. The copies here are
  `figures/*.png` and `research-artifacts/results/{tables/, data.json}`.
- **Configuration and manifest.** `research-artifacts/run_manifest.json` lists the 16 runs with configuration
  hashes, versions, ROM MD5s, action meanings and frozen evaluation seeds. Each run's `config.json` matches it.
- **Per run on disk.** 41 saved models (every 250k steps), the final checkpoint generations 9.75M and 10M, all
  evaluation records per episode, the probe diagnostics, `train_diag`, `reward_stats`, `events` and `episodes` logs.
- **Process records.** `research-artifacts/{state, checklist, decisions, source_audit, validation, optimization_log,
  metrics}.md`, `reviews/` (hourly and deep reviews), `handovers/`, `audits/`.
