# Distributional and pseudo-distributional critics on Atari — FINAL REPORT

Status: **final, data as of 03:38 EST, 2026-11-18**. Replaces interim 2. Online only (A2).
Reduced-scale replication: 4 games, 5M frames, 3 seeds (the paper: 60 games, 200M frames, 5 seeds). Audit:
`audit.md`; deviations: `deviations.md`; every run: `manifest.csv`; per-game tables: `tables.md`.

## 1. Answer

1. HL-Gauss beats the squared-error (MSE) critic in 12 of 12 game–seed pairs and C51 beats it in 2 of 12, so on
   these four games the paper's HL-Gauss result holds and its C51 result does not.
2. In a pseudo-distributional critic (PDC: a scalar base head plus four level heads on one trunk), an HL-Gauss base
   beats an MSE base on Breakout and Seaquest (12 of 12 pairs each) but not clearly on Qbert (9/12) or Asterix
   (8/12), and the level loss depends on the base: on an MSE base, C51 levels lower the score in 24 of 24 pairs,
   QR levels raise it in 21 of 24, and `pdc-mse-c51-base` overestimates value on every game.
3. A flow actor trained beside each critic (Step 3, Design B) keeps most of the critic ranking (Spearman ρ 0.70–0.98
   with the Step 2 order): HL-Gauss beats MSE in 12 of 12 pairs and `pdc-mse-c51-base` is lowest on every game.
4. Better features are not one quantity: how well the features predict reward 5 steps ahead rises with score on all
   four games (weakly on Qbert and Seaquest), while feature rank rises with score on Qbert, Seaquest and Asterix but
   not on Breakout.
5. Observability gives no general answer: a 1-frame stack shrinks the HL-Gauss lead over MSE on Breakout (35 → 3.5)
   but widens it on Asterix (194 → 793), and without sticky actions the lead grows on Breakout (53) but reverses on
   Asterix (MSE ahead in 3 of 3 seeds); these are training returns; the Asterix evaluation means point the same way but
   meet the seed rule for neither change.

## 2. What was run

| step | games | arms × seeds | runs |
|---|---|---|---|
| 2: critic only | Breakout, Qbert, Seaquest, Asterix | 13 × 3 | 156 / 156 |
| 3: flow actor beside the critic (Design B) | same 4 | 13 × 3 | 156 / 156 |
| 3 gate: actor in the loop (Design A) | Breakout, Pong | 1 learner × 4 | failed gate; not results |
| 4: probes F1–F3 (2 probe-state sets), value bias F4 | same 4, Steps 2 and 3 | 13 × 3 | 312 checkpoints |
| 4: observability manipulation | Breakout, Asterix | 6 × 3 × 2 conditions per game | 72 / 72 |
| offline (paper Fig. 4 right) | — | — | not run (A2) |

Arms: `mse`, `twohot`, `hlgauss`, `c51`, `qr`, and eight PDC arms `pdc-{mse,hlg}-{c51,qr}-{base,rand}` (base loss,
level loss, acting head: base head or a random head). Score: training return over the last 10 % of frames; a
separate evaluation read uses ε 0.001 and 5 episodes. HNS: (score − random) / (human − random). Offline learning
(the paper's Fig. 4, right) was deferred on the owner's instruction (A2) and was not run.

## 3. Step 2 — critic arms

![](figures/fig1_aggregate_dqn.png)
*Figure 1. IQM and optimality gap of HNS over 4 games × 3 seeds, 95 % stratified bootstrap intervals.*

| comparison (training return) | Breakout | Qbert | Seaquest | Asterix |
|---|---|---|---|---|
| HL-Gauss > MSE, seeds | 3/3 | 3/3 | 3/3 | 3/3 |
| C51 > MSE, seeds | 0/3 | 2/3 | 0/3 | 0/3 |
| QR > MSE, seeds | 3/3 | 1/3 | 2/3 | 2/3 |
| HL-Gauss base − MSE base, HNS (pairs > 0) | +1.28 (12/12) | +0.040 (9/12) | +0.032 (12/12) | +0.054 (8/12) |
| C51 levels on MSE base lower the score, pairs | 6/6 | 6/6 | 6/6 | 6/6 |
| random head − base head, HNS (pairs > 0) | +0.038 (6/12) | +0.024 (10/12) | +0.002 (8/12) | +0.055 (11/12) |
| best / worst arm | pdc-hlg-c51-rand / pdc-mse-c51-base | pdc-hlg-qr-rand / pdc-mse-c51-base | pdc-hlg-c51-base / pdc-mse-c51-base | pdc-hlg-c51-rand / pdc-mse-c51-base |

- The four highest arms by IQM (0.145–0.161) are `pdc-hlg-c51-rand`, `pdc-hlg-qr-rand`, `hlgauss` and
  `pdc-mse-qr-rand`; their intervals overlap. `pdc-mse-c51-base` is lowest (0.021). The HL-Gauss HNS on
  Breakout is 9–49 times its HNS on the other games, so the aggregate weights games unequally.
- The random acting head helps on Qbert and Asterix only.
- QR levels beat C51 levels on an MSE base in 6 of 6 pairs on every game; on an HL-Gauss base C51 levels beat QR
  levels in 6 of 6 on Breakout, Seaquest and Asterix (Qbert 3 of 6).
- Rule for "beats", "helps" and "agrees" in this report: at least 3 of 3 seeds, 5 of 6 or 10 of 12 pairs in one
  direction. Fewer is "no clear effect".

![](figures/fig3_factors_dqn.png)
*Figure 2. Paired differences in HNS (same game and seed) for each PDC factor, per game, 95 % bootstrap intervals.*

![](figures/fig8_curves_dqn.png)
*Figure 3. Step 2 training return against frames, mean of 3 seeds, per game and arm group.*

## 4. Step 3 — flow actor

Design A (the actor acts and supplies the critic's targets, as in OGPO) failed its pre-registered gate: the actor
froze at the bound of its latent mean. The primary is Design B: a PPO flow actor trains on detached critic features
beside an unchanged Step 2 critic, and the critic acts. The actor is measured by its evaluation read (SDE-N1).

![](figures/fig_s3_reads.png)
*Figure 4. Step 3 evaluation reads per arm — flow actor SDE-N1 (primary), ODE, best-of-8, and the critic's greedy
action — mean of 3 seeds, 5 episodes each.*

| | Breakout | Qbert | Seaquest | Asterix |
|---|---|---|---|---|
| SDE-N1 − critic greedy (mean over 39 runs) | −0.7 | +284.5 | −53.3 | +24.4 |
| Spearman ρ, SDE-N1 vs greedy arm order | 0.93 | 0.55 | 0.94 | 0.61 |
| HL-Gauss > MSE on SDE-N1, seeds | 3/3 | 3/3 | 3/3 | 3/3 |
| ρ, Step 3 SDE-N1 vs Step 2 training order | 0.93 | 0.70 | 0.98 | 0.84 |

- The actor keeps its critic's ranking on Breakout and Seaquest. On Qbert the greedy read is a weak reference (§7). On Asterix the actor ranks HL-Gauss above MSE in 3 of 3 seeds and the critic's greedy read ranks
  MSE above HL-Gauss in 3 of 3 (5 episodes per read).

## 5. Step 4 — partial observability and features

![](figures/fig_probes_Breakout-dqn-k4-st0.25.png)
*Figure 5. Breakout (lead game) Step 2 probe scores per arm on probe-state set v2, one dot per seed and a circle for
the mean (the table below covers all four games and both sets).*

![](figures/fig_f4_bias.png)
*Figure 6. Value bias (predicted value minus realised discounted clipped return) on evaluation episodes, per seed.*

![](figures/fig_manip_Breakout.png)
*Figure 7. Breakout: training return (left) and evaluation read (right) of six arms under three observation
conditions, mean of 3 seeds.*

![](figures/fig_manip_Asterix.png)
*Figure 8. Asterix, same layout as Figure 7.*

| probe (Spearman ρ across arms with score; state set v2 / v3) | Breakout | Qbert¹ | Seaquest | Asterix |
|---|---|---|---|---|
| reward 5 steps ahead R² | +0.93 / +0.97 | +0.50 / +0.65 | +0.41 / +0.91 | +0.76 / +0.84 |
| life loss 5 steps ahead R² | +0.84 / +0.95 | +0.41 / +0.26 | +0.60 / +0.72 | −0.13 / −0.10 |
| feature rank (srank) | +0.08 / +0.09 | +0.66 / +0.63 | +0.91 / +0.86 | +0.56 / +0.52 |

Step 2 checkpoints. ¹ Qbert against training return, because its greedy read agrees poorly with it (ρ 0.55).

- **Probes.** Reward 5 steps ahead rises with score on every game; the weakest cells are Qbert and Seaquest v2. Feature rank does not on Breakout but does on
  Seaquest and Asterix, and on Qbert, Seaquest and Asterix in Step 3 (ρ 0.51–0.93). The return probe F1 changes order with the probe
  states.
- **Value bias (F4).** In Step 2, `pdc-mse-c51-base` overestimates value in every seed on every game (Breakout +2.6
  to +4.1, Qbert +4.4 to +5.5, Seaquest +8.4 to +9.7, Asterix +6.4 to +7.4); every other arm stays within −0.9 to
  +4.2. Step 3 (actor's evaluation episodes) shows the same pattern: +1.9 to +9.2 against −2.4 to +4.2.
- **Manipulation.** Score: training return (deviation D13).

| HL-Gauss − MSE (seeds > 0) | Breakout | Asterix |
|---|---|---|
| stack 4, sticky 0.25 (standard) | +35.1 (3/3) | +193.9 (3/3) |
| stack 1, sticky 0.25 | +3.5 (3/3) | +793.0 (3/3) |
| stack 4, no sticky actions | +53.1 (3/3) | −175.9 (0/3) |

- Breakout, 1-frame stack (ball velocity hidden): every arm drops to 4.6–11.6.
- Asterix, 1-frame stack: MSE drops in 2 of 3 seeds (mean 1424 → 1063) and HL-Gauss rises in 3 of 3 (1618 → 1856).
  Without sticky actions both rise in 3 of 3 seeds, MSE more (1424 → 1926) than HL-Gauss (1618 → 1750).
- The evaluation read agrees on Breakout (3/3 in each condition). On Asterix it does not confirm the training
  result: without sticky actions HL-Gauss leads on evaluation in 2 of 3 seeds, and with a 1-frame stack its
  evaluation mean falls (1967 → 1517); see D13.
- `pdc-mse-c51-base` is lowest in every condition on both games.

## 6. Agreement with the paper and the registered predictions

| claim | source | Breakout | Qbert | Seaquest | Asterix |
|---|---|---|---|---|---|
| HL-Gauss > MSE | paper | agrees | agrees | agrees | agrees |
| C51 > MSE | paper; R1 | disagrees | unclear (2/3) | disagrees | disagrees |
| two-hot last of the four paper arms | paper; R1 | disagrees | disagrees | disagrees | disagrees |
| QR ≈ C51 | R2 | QR higher (3/3) | ≈ (1/3) | QR higher (3/3) | QR higher (3/3) |
| HL-Gauss base − MSE base ≈ HL-Gauss − MSE | R3 | agrees (1.28 vs 1.22) | agrees (0.040 vs 0.037) | agrees (0.032 vs 0.031) | larger (0.054 vs 0.028) |
| C51 levels ≈ QR levels | R4 | disagrees: sign depends on base | disagrees on MSE base | disagrees: sign depends on base | disagrees: sign depends on base |
| random head ≤ base head | R5 | agrees (6/12) | disagrees (10/12) | agrees (8/12) | disagrees (11/12) |
| `pdc-mse-*-base` ≈ MSE | R6 | disagrees | disagrees | disagrees | disagrees |
| under a 1-frame stack no critic gains relative to MSE | R7 | disagrees: `pdc-mse-c51-base` gains 3/3 (−9.5 → −3.4, near the floor); HL-Gauss lead shrinks 3/3 (35 → 3.5) | not run | not run | disagrees: HL-Gauss gains 3/3 (+194 → +793) |
| HL-Gauss loses its lead without sticky actions | paper Fig. 15; R7 | disagrees: lead grows (3/3) | not run | not run | agrees on training return (MSE ahead 3/3); evaluation 1/3 |

Four games cannot test the paper's 60-game ranking. Each cell says only whether one game points the same way.

## 7. Limits

- Offline learning was deferred on the owner's instruction (A2) and was not run.
- 4 games, 5M frames (1.25M agent steps), 3 seeds: early-training results. Rankings can change with more training.
- The base-loss factor is confounded with the learning rate (C1); no learning-rate control was run.
- Evaluation uses 5 episodes; 5 of 852 reads have 3–4, because of the evaluation step cap. Qbert's greedy read
  agrees poorly with its training return (ρ 0.55).
- Step 3 tests a passenger actor (Design B) that neither acts nor supplies targets, not the OGPO loop. The actor differs from OGPO's (deviations D8, D9).
- The cause of the C51-level value inflation is not tested; its stop-gradient control (`pdc-x-ctrl-breakout`) was
  held behind the minimum runs and released at 03:44. It is not part of this report.
- The manipulation score (training return) was chosen after the Asterix evaluation reads were seen (D13).
- Each probe-state set comes from one policy (MSE seed 0, HL-Gauss seed 0).

## 8. Coverage and forecast

All PROJECT §6 minimums are met: P1 (156/156), P3 (156/156), P4 (analysis, F1–F4 on both steps, manipulation on 2
games). Extensions not run (x-ctrl released 03:44). Deadlines: Breakout complete at 13:47 (+227 min
against 10:00); Step 2 on all games at 18:56 (+296 min against 14:00); Step 3 complete at 01:00.

## 9. Certification

Independent sub-agents audited this report (`audit.md`) with code that does not import the analysis code. They made
357 checks against raw result files, checked every run against the ledger and Slurm, every caption, and the
deviations tied to results (D11–D13, E2, E4); every mismatch found was fixed. Not checked: learner and simulator
code, every number, the other deviations. Open: x-ctrl, the
learning-rate confound (C1), Asterix evaluation noise. The audit does not prove that the report has no errors.
