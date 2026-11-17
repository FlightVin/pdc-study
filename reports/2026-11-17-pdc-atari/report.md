# Distributional and pseudo-distributional critics on Atari — INTERIM REPORT 1

Status: **interim 1, 2026-11-17 10:00 EST.** It covers one game (Breakout, the lead game). Every number is marked
**final** (the runs behind it are complete and will not change) or **partial**. Nothing here is audited yet.
All runs are online (amendment A2). This is a *reduced-scale replication*: 5M frames, 3 seeds, not the paper's 200M
frames, 5 seeds and 60 games.

## 1. Answer in five sentences

1. On Breakout, HL-Gauss and two-hot critics beat the squared-error (MSE) critic in every seed; C51 does not
   (final, one game).
2. A pseudo-distributional critic (PDC: a scalar base head plus level heads that share the trunk) helps or hurts
   depending on its level loss: quantile levels on an MSE base raise the score in 6 of 6 seed pairs, and C51 levels
   lower it in 6 of 6 and inflate the value estimate (final, one game).
3. The base-head loss is the largest PDC factor (HL-Gauss over MSE: +1.28 human-normalised score, 95 % interval
   0.99–1.58); the acting head has no detectable effect (final, one game).
4. Linear probes do not show "better features" as one quantity: decodability of reward and of a life loss 5 steps
   ahead follows the score on two different state sets, while feature rank does not (final for these checkpoints).
5. Step 3 has no result yet: the OGPO-style design (Design A) failed its gate, the pre-registered fallback
   (Design B) passed its in-job unit tests, and its 39 Breakout runs started at 08:33–08:48 (no score yet).

## 2. What was run

| step | games | seeds | frames | runs done / planned |
|---|---|---|---|---|
| 2 online, 13 arms | Breakout done; Qbert s0–s2 and Seaquest s2 running; rest queued | 3 | 5M | 39 / 156 (52 running) |
| 3 online, Design B, 13 arms | Breakout running | 3 | 5M | 0 / 39 for Breakout (39 running); other games after |
| 3 gate, Design A (mse critic) | Breakout, Pong | 1 | ≤ 5M | 4 runs, gate failed; not results |
| 4 probes F1–F3 (2 state sets), F4 bias | Breakout, Step 2 checkpoints | 3 | — | 39 stack-4 + 18 stack-1 checkpoints |
| 4 observability manipulation, 6 arms | Breakout | 3 | 5M | 18 / 36 (stack 1 done; no-sticky running) |
| offline (paper Fig. 4 right) | — | — | — | deferred by A2, not run |

Score: training-episode return over the last 10 % of frames, and a separate evaluation read (ε 0.001,
5 episodes). Human-normalised score (HNS) uses the random and human scores of Badia et al. (2020).

## 3. Step 2 — the paper's arms plus quantile and PDC critics (Breakout, final)

Only Breakout is complete, so this report has no aggregate over games. The paper's aggregate (IQM and optimality
gap over games) waits for Qbert, Seaquest and Asterix.

![](figures/fig1_aggregate_dqn.png)
*Figure 1. Breakout only (not an aggregate over games): mean human-normalised score (HNS) per arm and mean
shortfall below the human score, 3 seeds, 95 % bootstrap intervals over seeds.*

| arm | mean HNS [95 % CI] | eval return | arm | mean HNS [95 % CI] | eval return |
|---|---|---|---|---|---|
| pdc-hlg-c51-rand | 2.19 [1.98, 2.55] | 64.7 | pdc-mse-qr-rand | 1.18 [1.04, 1.36] | 39.3 |
| pdc-hlg-c51-base | 2.11 [2.02, 2.24] | 59.6 | pdc-mse-qr-base | 1.06 [1.01, 1.11] | 27.6 |
| pdc-hlg-qr-base | 2.02 [1.99, 2.07] | 56.1 | qr | 0.74 [0.71, 0.79] | 28.2 |
| hlgauss | 1.83 [1.72, 1.89] | 63.2 | mse | 0.61 [0.55, 0.67] | 23.3 |
| pdc-hlg-qr-rand | 1.79 [1.73, 1.84] | 53.0 | c51 | 0.53 [0.43, 0.62] | 19.5 |
| twohot | 1.75 [1.71, 1.81] | 47.3 | pdc-mse-c51-rand | 0.48 [0.43, 0.56] | 15.5 |
| | | | pdc-mse-c51-base | 0.28 [0.26, 0.31] | 8.3 |

![](figures/fig3_factors_dqn.png)
*Figure 3. Paired differences in HNS (same seed) for each PDC factor, with 95 % bootstrap intervals over pairs.*

![](figures/fig8_curves_dqn.png)
*Figure 8. Training return against frames, mean of 3 seeds, Breakout.*

- **Base loss** dominates: hlg-base minus mse-base, +1.28 [0.99, 1.58], 12 pairs.
- **Level loss** (qr − c51, +0.25 [−0.05, 0.54]) pools two opposite effects. On an MSE base, quantile levels help
  (31–41 vs 18–21 training return) and C51 levels hurt (9–18). On an HL-Gauss base, both help a little
  (levels on HL base: +0.23 [0.13, 0.36]).
- **Acting head** (rand − base): +0.04 [−0.10, 0.18]. No effect detected.
- The training-return order and the evaluation order agree for the top and bottom groups. The eval means of the
  top six arms lie between 47 and 65 and rest on 5 episodes per seed, so I do not rank them.

## 4. Step 3 — flow actor (no results)

Design A (actor acts and bootstraps the critic) failed the gate: at σ 0.5 and 1.0 Pong stayed at the random score
and Breakout did not learn (σ 0.5 flat at 3.5 after 0.5M agent steps; σ 1.0 at 0.1, below random). The actor's probability ratio never
moved (deviation 0.0). Cause: the latent mean is clipped to [−1, 1]; at the bound, the chain log-probability does
not depend on the actor, so the policy gradient is exactly zero. A unit test shows this. Following the
pre-registered rule, the primary is now Design B: a PPO flow actor trains beside an unchanged Step 2 critic, on
detached features, with a loss that pulls the pre-clip mean back inside the bound. The Breakout runs started at 08:33–08:48.
The in-job unit tests passed (7 of 7). By 0.6–0.8M frames the actor updates in every arm (probability-ratio deviation
0.002–0.10) and at most 0.7 % of its pre-clip means lie outside the bound (partial). Figure 4 (SDE-N1, ODE,
best-of-8 and greedy-Q reads) waits for these runs to finish.

## 5. Step 4 — partial observability and features (Breakout, final for Step 2 checkpoints)

![](figures/fig_probes_Breakout-dqn-k4-st0.25.png)
*Figure 5. Held-out R² of ridge probes on the 512-d features, and effective rank (srank), per arm and seed, on
6,000 states of the mse seed-0 policy (the weak set).*

![](figures/fig_f4_bias.png)
*Figure 6. Value bias (predicted value minus realised discounted clipped return) on evaluation episodes, per seed.*

![](figures/fig_manip_Breakout.png)
*Figure 7. Evaluation return with a 4-frame stack versus a 1-frame stack, both with sticky actions, mean of 3 seeds.*

- **Two state sets.** The probes ran on states of a weak policy (mse, seed 0) and of a strong one (hlgauss, seed 0).
  Rank correlations below are Spearman ρ across the 13 arms, against eval return, on the weak / strong set.
- **Reward and life loss 5 steps ahead** follow score on both sets (reward ρ 0.93 / 0.97; life loss ρ 0.84 / 0.95).
  Life-loss R²: 0.66–0.71 for arms with eval return ≥ 39 and 0.47 for mse on the weak set.
- **F1 return probe** depends on the state set: flat on the weak set (R² 0.34–0.39, ρ 0.32), rising with score on
  the strong set (ρ 0.62), and the arm order differs between sets (ρ 0.30). In both sets pdc-mse-c51-base is lowest.
- **srank** does not follow score (ρ 0.08 / 0.09): pdc-hlg-qr-* score 53–56 with srank about 155 and 46–48 %
  dead units. A RAM probe failed on the strong set (negative R² for every arm) and is not used.
- **F4**: pdc-mse-c51-base overestimates value in every seed (+2.64, +4.10, +3.27); pdc-mse-c51-rand also
  (+1.30, +1.94, +0.24). Every other arm lies within −0.6 to +0.6, except one seed of pdc-hlg-qr-rand (+1.29).
- **Frame stack 1** (ball velocity hidden): every arm drops to eval return 5–12. HL-Gauss still leads mse (11.9 vs
  8.3; training return higher in 3 of 3 seeds), but the gap falls from 40 points to 4.

The written analysis of where Atari is not Markov is in `pomdp-analysis.md`. Its prediction P-b (under stack 1 no
critic's lead over mse grows) agrees with Figure 7. P-a (no critic recovers information outside the 4-frame
window) is not yet tested directly.

## 6. Agreement with the paper and with the pre-registered predictions

| claim | paper / prediction | Breakout result |
|---|---|---|
| HL-Gauss > MSE | paper: yes | agrees |
| C51 > MSE | paper: yes; R1 | disagrees (0.53 vs 0.61) |
| Two-hot last | paper: yes; R1 | disagrees (two-hot 1.75, third) |
| QR ≈ C51 | R2 | disagrees: QR > C51, intervals do not overlap |
| hlg-base > mse-base by the HL-Gauss−MSE gap | R3 | agrees (+1.28 vs gap 1.22) |
| c51 levels ≈ qr levels | R4 | disagrees on MSE base; agrees on HL base |
| rand ≤ base | R5 | agrees (no difference) |
| pdc-mse-*-base ≈ mse | R6 | disagrees: the two level losses move the score in opposite directions |
| no critic gains under stack 1 | R7 | disagrees: HL-Gauss still leads, but the lead shrinks from 40 to 4 points |

One game cannot test the paper's 60-game order. These rows say only whether Breakout points the same way.

## 7. Limits

- One game. No aggregate claim. Qbert Step 2 (3 seeds) and Seaquest seed 2 run; the other Seaquest and Asterix
  seeds wait in the queue.
- No Step 3 result. No offline result (deferred by A2).
- Evaluation uses 5 episodes per seed; a 60k-step cap cut pdc-mse-c51-base seed 1 to 3 episodes.
- Each probe-state set comes from one policy that is also a probed checkpoint (mse s0, hlgauss s0). The
  executed-action probe favours the reference arm and is not compared.
- The C51-level inflation has no tested cause. The stop-gradient control that separates "trunk shaped by the
  levels" from other causes is queued and held behind the minimum runs.
- Not audited. At 09:45 a separate script, which does not import the analysis code, recomputed the §3 table,
  the pair counts, the factor means, F4 and Figure 7 from the result files; all matched. The full audit runs before
  the final report.

## 8. Coverage and forecast

Our fair-share factor is near zero, but jobs on the `general` partition still rank high enough to start: four of
ours started there between 08:33 and 08:52. They run at 85 agent steps per second per process (73 for the 18-learner
manipulation process); a run is 1.25M agent steps (5M frames), so training takes 4.1–4.7 h, then evaluation.

| milestone | target (A3) | forecast (at 09:25) | slip |
|---|---|---|---|
| Breakout complete (Step 3 13×3, manipulation, F1–F4 on Step 3) | 10:00 | ≈ 15:30 | ≈ +330 min |
| Step 2 on all four games | 14:00 | ≈ 20:00 | ≈ +360 min |
| final report, audit, certification (includes Step 3 on the other games) | open | ≈ 18 Nov 12:00 | — |

The Breakout forecast rests on measured speed. The other two assume that the remaining Seaquest and Asterix jobs get
`general` lanes as ours free up (≈ 13:30–15:00); Slurm gives our `preempt` jobs no start estimate.
