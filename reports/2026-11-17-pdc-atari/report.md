# Distributional and pseudo-distributional critics on Atari — INTERIM REPORT 2

Status: **interim 2, 2026-11-17 14:00 EST**; replaces interim 1 (commit f28d3b5). Each number is **final** (its
runs are complete) or **partial**. Numbers and figures are traced to the result files (§7); the full audit is still
to come. Online runs only (A2). Reduced-scale replication: 5M frames and 3 seeds, not 200M frames, 5 seeds, 60 games.

## 1. Answer in five sentences

1. On Breakout and Qbert, HL-Gauss beats the squared-error (MSE) critic in every seed; C51 does not beat MSE on
   Breakout and is unclear on Qbert (final, two games).
2. In a pseudo-distributional critic (PDC: a scalar base head plus level heads that share the trunk), the base-head
   loss has the largest effect on both games (HL-Gauss over MSE base: +1.28 HNS on Breakout, +0.040 on Qbert), and
   C51 levels on an MSE base lower the score in 6 of 6 seed pairs on both games (final, two games).
3. In Step 3 (Design B, Breakout) the flow actor scores what its critic's greedy policy scores (mean difference
   −0.7, ρ 0.93 across arms), so a better critic gives a better flow actor by the same margin (final, one game).
4. Better features are not one quantity: on Breakout, decodability of reward and of a life loss 5 steps ahead follows
   score while feature rank does not; the HL-Gauss lead over MSE shrinks from 40 to 4 points with a 1-frame stack
   and grows to 62 points without sticky actions (final, one game).
5. Over the two complete games, PDC on an HL-Gauss base and HL-Gauss rank highest (IQM of HNS 0.95–1.07), but this
   aggregate mostly reflects Breakout; Seaquest and Asterix are running.

## 2. What was run

| step | games | seeds | runs done / planned |
|---|---|---|---|
| 2 online, 13 arms, 5M frames | Breakout, Qbert done; Seaquest s2 done, s0–s1 running; Asterix running | 3 | 91 / 156 |
| 3 online, Design B, 13 arms | Breakout done; Qbert s0–s1 running; Seaquest, Asterix after | 3 | 39 / 156 |
| 3 gate, Design A | Breakout, Pong | 1 | 4 runs, gate failed; not results |
| 4 probes F1–F3 (2 state sets), F4 | Breakout Step 2 done; Breakout Step 3 queued | 3 | 39 + 18 checkpoints |
| 4 observability manipulation, 6 arms | Breakout (stack 1; no sticky actions) | 3 | 36 / 36 |
| offline (paper Fig. 4 right) | — | — | deferred by A2, not run |

Score: training-episode return over the last 10 % of frames (primary), and a separate evaluation read (ε 0.001,
5 episodes). Human-normalised score (HNS) uses the random and human scores of Badia et al. (2020).

## 3. Step 2 — the paper's arms plus quantile and PDC critics

### Breakout (final)

| arm | mean HNS [95 % CI] | eval return | arm | mean HNS [95 % CI] | eval return |
|---|---|---|---|---|---|
| pdc-hlg-c51-rand | 2.19 [1.98, 2.55] | 64.7 | pdc-mse-qr-rand | 1.18 [1.04, 1.36] | 39.3 |
| pdc-hlg-c51-base | 2.11 [2.02, 2.24] | 59.6 | pdc-mse-qr-base | 1.06 [1.01, 1.11] | 27.6 |
| pdc-hlg-qr-base | 2.02 [1.99, 2.07] | 56.1 | qr | 0.74 [0.71, 0.79] | 28.2 |
| hlgauss | 1.83 [1.72, 1.89] | 63.2 | mse | 0.61 [0.55, 0.67] | 23.3 |
| pdc-hlg-qr-rand | 1.79 [1.73, 1.84] | 53.0 | c51 | 0.53 [0.43, 0.62] | 19.5 |
| twohot | 1.75 [1.71, 1.81] | 47.3 | pdc-mse-c51-rand | 0.48 [0.43, 0.56] | 15.5 |
| | | | pdc-mse-c51-base | 0.28 [0.26, 0.31] | 8.3 |

- HL-Gauss and two-hot beat MSE in every seed; C51 does not (0.53 vs 0.61).
- **Base loss** dominates: hlg-base minus mse-base, +1.28 HNS [0.99, 1.58], 12 of 12 pairs.
- **Levels on an MSE base** split by level loss: quantile levels raise the score in 6 of 6 seed pairs; C51 levels
  lower it in 6 of 6 and inflate the value estimate (§5). On an HL-Gauss base both level losses help a little
  (+0.23 [0.13, 0.36]).
- **Acting head** (rand − base): +0.04 [−0.10, 0.18]. No effect detected.

### Qbert (final)

| arm | training return | HNS | arm | training return | HNS |
|---|---|---|---|---|---|
| pdc-hlg-qr-rand | 1657 | 0.112 | pdc-hlg-qr-base | 1072 | 0.068 |
| hlgauss | 1447 | 0.097 | pdc-mse-qr-base | 1020 | 0.064 |
| pdc-hlg-c51-rand | 1448 | 0.097 | mse | 960 | 0.060 |
| pdc-mse-qr-rand | 1300 | 0.085 | qr | 923 | 0.057 |
| twohot | 1214 | 0.079 | c51 | 896 | 0.055 |
| pdc-hlg-c51-base | 1135 | 0.073 | pdc-mse-c51-rand | 487 | 0.024 |
| | | | pdc-mse-c51-base | 404 | 0.018 |

- HL-Gauss beats MSE in 3 of 3 seeds; two-hot and C51 in 2 of 3; QR in 1 of 3. At 5M frames every arm is below
  12 % of the human score.
- **Base loss** again has the largest effect: +0.040 HNS [0.019, 0.062], 9 of 12 pairs.
- **C51 levels on an MSE base** lower the score in 6 of 6 pairs, as on Breakout; pdc-mse-c51-base is the lowest arm
  in every seed. Quantile levels on an MSE base raise it in 5 of 6.
- Unlike Breakout, the random acting head helps (+0.024 [0.007, 0.040], 10 of 12 pairs), and levels on an HL-Gauss
  base lower the score (−0.026 [−0.044, −0.010], 1 of 6 pairs above 0).
- The Qbert evaluation read does not rank arms: near-greedy play repeats one path (mse seed 2: 475–500 in all 5
  episodes; training return 622).

### Across games (Breakout and Qbert, 3 seeds each; partial for the study)

![](figures/fig1_aggregate_dqn.png)
*Figure 1. IQM and optimality gap of HNS over Breakout and Qbert (6 runs per arm), 95 % stratified bootstrap
intervals.*

pdc-hlg-* and HL-Gauss rank highest (IQM 0.95–1.07), pdc-mse-c51-* lowest (0.14–0.23). Weak evidence:
Breakout HNS is 10–30 times Qbert HNS for the same arm, so the IQM mostly reflects Breakout and the optimality gap
mostly reflects Qbert. Seaquest seed 2 (partial) has the same top and bottom: pdc-hlg-c51-base 2732 and HL-Gauss
1766 training return, mse 357, pdc-mse-c51-base 182.

![](figures/fig3_factors_dqn.png)
*Figure 2. Paired differences in HNS (same game and seed) for each PDC factor, one panel per game (Seaquest: one
seed, partial), 95 % bootstrap intervals over pairs.*

## 4. Step 3 — flow actor (Breakout, final; other games running)

Design A (the actor acts and bootstraps the critic, as in OGPO) failed its gate: the actor never moved (a unit test
shows a zero policy gradient at the bound on the latent mean). The primary is the pre-registered Design B: a PPO flow
actor trains beside an unchanged Step 2 critic, on detached features; the critic acts.

![](figures/fig_s3_reads.png)
*Figure 3. Breakout Step 3: four evaluation reads per arm — flow actor SDE-N1 (primary), ODE, best-of-8, and the
critic's greedy action — mean of 3 seeds.*

- **The flow actor reproduces its critic's greedy policy.** SDE-N1 minus greedy is −0.7 on average over 39 runs
  (16 of 39 above 0). The arm order of SDE-N1 matches greedy (Spearman ρ 0.93), ODE (0.96) and best-of-8 (0.90).
- **The critic effects carry over.** On SDE-N1, HL-Gauss, two-hot and QR beat MSE in 3 of 3 seeds (HL-Gauss 52.0
  vs MSE 18.3); C51 in 2 of 3. C51 levels on an MSE base lower SDE-N1 in 5 of 6 pairs; QR levels raise it in 6 of 6.
  pdc-hlg-c51-base is highest (91.8; one seed 128.4).
- **The Step 3 critics replicate Step 2.** Base loss +1.35 HNS [1.07, 1.64] (Step 2: +1.28); the arm order of
  SDE-N1 matches the Step 2 greedy order (ρ 0.89).
- **Limit.** In Design B the actor neither acts nor supplies targets. This does not test the OGPO setting, where the
  actor's data and targets shape the critic.

## 5. Step 4 — partial observability and features (Breakout; final for Step 2 checkpoints)

![](figures/fig_probes_Breakout-dqn-k4-st0.25.png)
*Figure 4. Held-out R² of ridge probes on the 512-d features, and effective rank (srank), per arm and seed, on
6,000 states of the mse seed-0 policy.*

![](figures/fig_f4_bias.png)
*Figure 5. Value bias (predicted value minus realised discounted clipped return) on evaluation episodes, per seed,
for Step 2 on each game present (Seaquest: one seed) and Step 3 on Breakout.*

![](figures/fig_manip_Breakout.png)
*Figure 6. Breakout evaluation return of six arms under three observation conditions, mean of 3 seeds.*

- **Probes** (as in interim 1; states of a weak and a strong policy). Reward and life loss 5 steps ahead follow
  score on both sets (Spearman ρ across arms 0.84–0.97); feature rank does not (ρ 0.08 / 0.09); the return probe F1
  depends on the state set (ρ 0.32 / 0.62).
- **Value bias (F4).** pdc-mse-c51-base overestimates value in every seed on both games (Breakout +2.6 to +4.1,
  Qbert +4.4 to +5.5; Step 3 Breakout +1.9 to +3.7), and is the most biased arm in each. Other arms: Breakout
  −0.6 to +1.9; Qbert −0.5 to +3.0, in line with the repeated-path evaluation.
- **Observability manipulation** (Figure 6). With a 1-frame stack (ball velocity hidden) every arm drops to 5–12
  and the HL-Gauss lead over mse falls from 40 to 4 points. Without sticky actions (no repeated-action noise) the
  lead grows: HL-Gauss 92.9 and pdc-hlg-c51-base 100.3 against mse 31.3. The HL-Gauss gain does not depend on
  sticky-action noise; most of it needs the velocity in the frame stack. This agrees with prediction P-b of
  `pomdp-analysis.md`.

## 6. Agreement with the paper and with the pre-registered predictions

| claim | paper / prediction | Breakout (final) | Qbert (final) |
|---|---|---|---|
| HL-Gauss > MSE | paper: yes | agrees (3/3 seeds) | agrees (3/3 seeds) |
| C51 > MSE | paper: yes; R1 | disagrees (0.53 vs 0.61) | unclear (2/3 seeds; 896 vs 960) |
| Two-hot last of the four paper arms | paper: yes; R1 | disagrees (second)¹ | disagrees (second) |
| QR ≈ C51 | R2 | disagrees: QR > C51 | agrees (923 vs 896; 1/3 seeds) |
| hlg-base − mse-base ≈ HL-Gauss − MSE | R3 | agrees (+1.28 vs 1.22) | agrees (+0.040 vs 0.037) |
| C51 levels ≈ QR levels | R4 | disagrees on MSE base | disagrees (QR − C51 +0.030 [0.005, 0.054]) |
| rand ≤ base | R5 | agrees (no difference) | disagrees (rand > base, 10/12) |
| pdc-mse-*-base ≈ mse | R6 | disagrees | disagrees (C51 levels lower the score) |
| no critic gains under stack 1 | R7 | disagrees: the lead shrinks from 40 to 4 points | not run |

Two games cannot test the paper's 60-game order. These rows say only whether each game points the same way.
¹ Correction to interim 1, which said "third": two-hot (1.75) is second of the four paper arms, after HL-Gauss.

## 7. Limits

- Two complete games; Seaquest has 1 of 3 seeds, Asterix none. Figure 1 mostly reflects Breakout.
- Evaluation uses 5 episodes per seed (3 for pdc-mse-c51-base Breakout seed 1: 60k-step cap); on Qbert it does
  not rank arms.
- Each probe-state set comes from one probed policy (mse s0, hlgauss s0). The C51-level value inflation has no
  tested cause; its stop-gradient control is held behind the minimum runs.
- Not audited. A trace check at 13:29 recomputed the means, pair counts, factor means, IQM, F4 and manipulation
  values from `curves.json` with a script that does not import the analysis code. It is not the audit; the full
  audit, by an independent sub-agent, runs before the final report.

## 8. Coverage and forecast

Coverage is in §2. The three remaining Step 2 jobs started on `general` at 12:57, 13:03 and 13:24. A job of two
packed processes took 3.9–4.6 h today (qbert-b 08:53–12:49; s3-breakout-b 08:48–13:24).

| milestone | target (A3) | forecast (at 13:30) | slip |
|---|---|---|---|
| Breakout complete (Step 3 probes F1–F3 still to run; CPU job waits for a slot) | 10:00 | ≈ 15:30 if it starts by 14:30 | ≈ +330 min |
| Step 2 on all four games | 14:00 | ≈ 17:30–18:00 | ≈ +210 to +240 min |
| Step 3 on the other three games (5 jobs; 1 running since 13:29, 4 after Step 2) | — | ≈ 22:30 | — |
| final report, audit, certification | open | ≈ 18 Nov 06:00 | — |

The Step 3 forecast assumes each lane passes to the next job within 30 minutes.
