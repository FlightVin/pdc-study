# FINDINGS — append-only durable results

<!-- `ae harvest` appends one line per harvested experiment. Add a dated entry for every durable
     conclusion, with the evidence (result path, numbers, SE) and how it was verified. Correct an
     entry by appending a dated CORRECTION; never edit history silently. -->
- 2026-11-17  **pdc-canary-pong-s1**  COMPLETED  sha=eff7794faab5a931587223f45ad833051a53bac8  job=11182083  results=slurm-agentic-engineering/results/pdc-canary-pong-s1/
- 2026-11-17  **pdc-s3-gate2**  CANCELLED by 6010497  sha=3043ca581662e1eea805d6f6f202ac8eb12c63a3  job=11182986  results=slurm-agentic-engineering/results/pdc-s3-gate2/
- 2026-11-17  **pdc-s2-breakout-b**  COMPLETED  sha=8d0355bab4d10b4fd9d7bb464e41c5bb69066462  job=11182981  results=slurm-agentic-engineering/results/pdc-s2-breakout-b/

### 2026-11-17 05:00 Breakout Step 2, seed 2 (stack 4) and stack-1 manipulation (3 seeds): final for these runs
Source: results/pdc-s2-breakout-b/*/curves.json (job 11182981, commit 8d0355b, 5M frames, complete).
- Seed 2, stack 4, eval (ε 0.001, 5 episodes): hlgauss 64.6, pdc-hlg-qr-rand 61.8, pdc-hlg-c51-base 59.8,
  twohot 59.0, pdc-hlg-qr-base 50.8, pdc-hlg-c51-rand 45.8, pdc-mse-qr-base 39.4, pdc-mse-qr-rand 36.0, qr 24.8,
  mse 21.4, c51 17.8, pdc-mse-c51-rand 11.8, pdc-mse-c51-base 9.4. One seed: no claim on the order.
- F4 value bias (eval traces, base head − realised discounted return): pdc-mse-c51-base +3.27 (rmse 3.31); every
  other arm −0.56 to +0.24. Stack-1: pdc-mse-c51-base +2.45 to +3.56 in all 3 seeds, corr 0.09/0.62/0.09; the
  other arms +0.17 to +1.81. The level heads carry the same bias as the base.
- Mechanism candidate (not tested): td_loss picks a' = argmax of the acting head (learner.py:80). The base arm
  uses its own argmax (single estimator); the rand arm uses another head in 4 of 5 draws, like double Q-learning,
  and its bias is +0.24. The -sg control (pdc-x-ctrl-breakout) tests whether trunk shaping by the C51 levels is
  needed for the inflation.
- Stack-1 + sticky, training return over the last 10 % of frames (s0/s1/s2): pdc-hlg-c51-base 11.5/11.1/11.7,
  hlgauss 10.8/11.4/12.5, mse 8.3/8.3/7.5, qr 7.2/9.0/8.2, c51 6.0/5.8/4.4, pdc-mse-c51-base 4.4/4.9/4.5.
  The stack-4 comparison for the same arms waits for seeds 0 and 1 (breakout-a, ≈ 05:45).
- Eval caveat: the 60k-step eval cap cut some stack-1 reads short (pdc-mse-c51-base s2: 3 episodes; c51 s2: 4;
  pdc-hlg-c51-base s2: 3 including one 0).
- 2026-11-17  **pdc-s2-breakout-a**  COMPLETED  sha=d4591eb68ba6135b74f4cbbcbdfc6159fc80bc17  job=11182546  results=slurm-agentic-engineering/results/pdc-s2-breakout-a/

### 2026-11-17 05:50 Breakout Step 2 online: 13 arms × 3 seeds, 5M frames — FINAL for Breakout (one game)
Source: results/pdc-s2-breakout-a (11182546, d4591eb) and pdc-s2-breakout-b (11182981, 8d0355b), all 39 runs
status `complete`; eval ε 0.001, 5 episodes (pdc-mse-c51-base s1: 3, cut by the 60k-step cap). Numbers from
analysis/analyze.py → reports/2026-11-17-pdc-atari/partial-0600/numbers.json and a direct read of curves.json.
| arm | train, last 10 % (s0/s1/s2) | eval mean of 3 seeds | F4 bias s0/s1/s2 |
|---|---|---|---|
| pdc-hlg-c51-rand | 58.6/75.1/60.5 | 64.7 | −0.53/−0.51/−0.33 |
| hlgauss | 51.3/55.9/56.2 | 63.2 | −0.46/−0.35/−0.46 |
| pdc-hlg-c51-base | 66.3/59.9/61.5 | 59.6 | −0.21/−0.07/−0.18 |
| pdc-hlg-qr-base | 61.2/58.9/59.8 | 56.1 | −0.43/−0.32/−0.29 |
| pdc-hlg-qr-rand | 53.4/54.8/51.5 | 53.0 | −0.51/+1.29/−0.56 |
| twohot | 51.7/54.0/51.0 | 47.3 | +0.07/−0.01/−0.17 |
| pdc-mse-qr-rand | 40.8/31.7/34.2 | 39.3 | −0.17/−0.05/−0.14 |
| qr | 22.6/24.5/22.2 | 28.2 | −0.12/−0.03/−0.27 |
| pdc-mse-qr-base | 30.7/32.3/33.6 | 27.6 | +0.57/+0.15/−0.15 |
| mse | 20.9/19.6/17.7 | 23.3 | −0.17/−0.21/−0.37 |
| c51 | 19.5/17.4/14.1 | 19.5 | −0.08/−0.33/−0.28 |
| pdc-mse-c51-rand | 14.5/17.8/14.2 | 15.5 | +1.30/+1.94/+0.24 |
| pdc-mse-c51-base | 9.3/10.7/9.6 | 8.3 | +2.64/+4.10/+3.27 |
Observations (one game, 3 seeds; no aggregate claim):
- HL-Gauss and two-hot beat MSE in all 3 seeds (training return), as in the paper's Fig. 4 direction.
- PDC on an HL-Gauss base: training return ≥ hlgauss in 10 of 12 arm×seed pairs (exceptions: pdc-hlg-qr-rand
  s1 54.8 < 55.9 and s2 51.5 < 56.2). Small gain in training return; eval means overlap.
- PDC on an MSE base: QR levels raise return over mse in 6/6 pairs (31–41 vs 18–21); C51 levels lower it in 6/6
  pairs (9–18 vs 18–21) and inflate the value estimate (bias +1.3 to +4.1; all other arms −0.6 to +0.6 except one).
- Correction to the 05:00 candidate: pdc-mse-c51-rand is also inflated (+1.30, +1.94 in s0, s1). The double-
  estimator story explains less than stated; the -sg control remains the test (held: extension).
- 2026-11-17  **pdc-p-breakout**  COMPLETED  sha=905402788d727008da5c6837c0f7406b3b82e72b  job=11185207  results=slurm-agentic-engineering/results/pdc-p-breakout/
- 2026-11-17  **pdc-p-breakout2**  COMPLETED  sha=978d3a8816fde9886351b1f138eb9389f584d59b  job=11185290  results=slurm-agentic-engineering/results/pdc-p-breakout2/

### 2026-11-17 05:58 Breakout probes F1–F3 on Step 2 checkpoints (v2) — final for these checkpoints, one game
Source: results/pdc-p-breakout2/probes-s2.json (job 11185290, commit 978d3a8; probe set: 20 episodes of mse s0,
ε 0.05, sticky 0.25, 6000 states, 14/6 train/test episodes). Mean of 3 seeds; held-out R² of a ridge probe on the
512-d penultimate features. v1 (11185207) rejected: per-unit standardisation artefact (log 05:51).
| arm (stack 4) | F1 return | reward 5 ahead | life loss 5 ahead | RAM | srank | dead frac |
|---|---|---|---|---|---|---|
| mse | 0.36 | 0.79 | 0.47 | 0.34 | 415 | 0.01 |
| twohot | 0.34 | 0.82 | 0.69 | 0.34 | 328 | 0.10 |
| hlgauss | 0.37 | 0.86 | 0.66 | 0.35 | 396 | 0.01 |
| c51 | 0.38 | 0.75 | 0.52 | 0.28 | 341 | 0.02 |
| qr | 0.36 | 0.79 | 0.58 | 0.12 | 226 | 0.14 |
| pdc-mse-c51-base / -rand | 0.24 / 0.21 | 0.62 / 0.72 | 0.45 / 0.38 | 0.22 / 0.23 | 316 / 354 | 0.24 / 0.14 |
| pdc-mse-qr-base / -rand | 0.39 / 0.37 | 0.82 / 0.83 | 0.67 / 0.70 | 0.20 / 0.35 | 292 / 249 | 0.21 / 0.27 |
| pdc-hlg-c51-base / -rand | 0.37 / 0.34 | 0.87 / 0.87 | 0.71 / 0.71 | 0.32 / 0.33 | 370 / 385 | 0.05 / 0.03 |
| pdc-hlg-qr-base / -rand | 0.38 / 0.38 | 0.82 / 0.83 | 0.69 / 0.70 | 0.22 / 0.23 | 153 / 157 | 0.48 / 0.46 |
Observations (one game; partial for the study):
- F1 (linear return decodability) does not follow score: 0.34–0.39 for arms scoring 19–65; only pdc-mse-c51-* is
  lower (0.21–0.24), and it is also the worst-scoring pair.
- Life loss 5 steps ahead follows score better: the arms scoring ≥ 39 have 0.66–0.71; mse 0.47, c51 0.52.
- srank and dead units do not follow score: pdc-hlg-qr-* score 53–56 with srank ~155 and 46–48 % dead units.
- Stack 1 + sticky: every probe drops (F1 0.02–0.29; life-5 0.06–0.31); pdc-mse-c51-base lowest (F1 0.02).
Caveats: probe states come from one policy (mse s0, return 12–19), so late-game states that high scorers reach are
missing. The executed-action probe favours the reference arm (mse 0.56 balanced accuracy), so it is not compared.
- 2026-11-17  **pdc-p-breakout3**  COMPLETED  sha=d5de777bdd6ce49c5a6abccb17036b0479fdc3bf  job=11186233  results=slurm-agentic-engineering/results/pdc-p-breakout3/

### 2026-11-17 08:35 Probe robustness: second probe-state set (hlgauss s0 policy) — final for these checkpoints, one game
Source: results/pdc-p-breakout3/probeset-hlg-s2.json (job 11186233, commit d5de777; 20 episodes of hlgauss s0,
ε 0.05, sticky 0.25, 22,473 states, 6000 sampled; clipped episode return 15–44) against v2 (FINDINGS 05:58).
Spearman ρ across the 13 stack-4 arms (mean of 3 seeds) against the arms' eval score, v2 (mse states) / v3 (hlgauss
states), and ρ between the two sets' arm orders. Computed by a direct read of both JSON files (log 08:35).
| probe | ρ with score v2 / v3 | ρ v2 vs v3 | range across arms v2 / v3 |
|---|---|---|---|
| F1 return R² | +0.32 / +0.62 | +0.30 | 0.21–0.39 / 0.17–0.50 |
| reward 5 ahead R² | +0.93 / +0.97 | +0.96 | 0.62–0.87 / 0.40–0.81 |
| life loss 5 ahead R² | +0.84 / +0.95 | +0.90 | 0.38–0.71 / 0.12–0.69 |
| srank | +0.08 / +0.09 | +0.99 | 153–415 / 156–416 |
| RAM mean R² | +0.32 / −0.02 | −0.08 | 0.12–0.35 / −2.07 to −0.34 |
Reading:
- Robust to the state set: reward and life loss 5 steps ahead follow score; srank does not (same order in both sets).
- Not robust: "F1 is flat". On hlgauss states F1 rises with score (ρ 0.62), but the arm order of F1 differs between
  sets (ρ 0.30). Robust part: pdc-mse-c51-base is lowest on F1 in both sets (0.24 / 0.17).
- RAM probe fails on hlgauss states (every arm negative held-out R²): not usable; RAM is not reported.
- Stack-1 rows: 6 arms; v3 values are near 0 for life-5 (0.02–0.08) and F1 order flips; no reading.
Caveat: v3 states come from one of the probed checkpoints (hlgauss s0), as v2 states came from mse s0.
- 2026-11-17  **pdc-s2-qbert-b**  COMPLETED  sha=7eedb0f741b9171897c8192db45cbfa4c1311a7d  job=11182669  results=slurm-agentic-engineering/results/pdc-s2-qbert-b/
- 2026-11-17  **pdc-s3-breakout-a**  COMPLETED  sha=905402788d727008da5c6837c0f7406b3b82e72b  job=11183807  results=slurm-agentic-engineering/results/pdc-s3-breakout-a/
- 2026-11-17  **pdc-s4m-breakout-ns**  COMPLETED  sha=8d0355bab4d10b4fd9d7bb464e41c5bb69066462  job=11182982  results=slurm-agentic-engineering/results/pdc-s4m-breakout-ns/
- 2026-11-17  **pdc-s3-breakout-b**  COMPLETED  sha=33f1e9a10788373df8a3c73115e051636d67bea9  job=11186420  results=slurm-agentic-engineering/results/pdc-s3-breakout-b/

### 2026-11-17 13:29 Qbert Step 2, Breakout Step 3, Breakout manipulation (no sticky) — final for these runs
Source: results/pdc-s2-qbert-b (11182669), pdc-s4m-breakout-ns (11182982), pdc-s3-breakout-a (11183807),
pdc-s3-breakout-b (11186420); numbers from analysis/analyze.py (c62fa67) → reports/2026-11-17-pdc-atari/figures/
numbers.json, checked by audit/trace_check.py and direct reads of curves.json (log 13:29).
- Qbert Step 2 (13 × 3): training return pdc-hlg-qr-rand 1657, hlgauss 1447, pdc-hlg-c51-rand 1448, twohot 1214,
  mse 960, c51 896, pdc-mse-c51-base 404 (lowest in 3/3 seeds). HL-Gauss > MSE 3/3 seeds. Factors (HNS, 12 pairs
  unless stated): base +0.040 [0.019, 0.062]; level qr−c51 +0.030 [0.005, 0.054]; head rand−base +0.024 [0.007,
  0.040] (10/12); levels on HL base −0.026 [−0.044, −0.010] (1/6 > 0); C51 levels on MSE base lower 6/6.
- Qbert eval read (ε 0.001, 5 ep) compresses arms near 500 (mse s2: 475–500 in all 5 episodes): not used to rank.
  F4 on Qbert: pdc-mse-c51-base +4.4 to +5.5 (highest in every seed); other arms −0.5 to +3.0.
- 2-game aggregate (Breakout + Qbert): IQM pdc-hlg-* and hlgauss 0.95–1.07, pdc-mse-c51-* 0.14–0.23; Breakout HNS is
  10–30× Qbert HNS per arm, so the IQM mostly reflects Breakout.
- Breakout Step 3 (Design B, 13 × 3): SDE-N1 − greedy −0.7 mean over 39 runs (16/39 > 0); Spearman ρ of arm means
  SDE-N1 vs greedy 0.93, ODE 0.96, BO8 0.90; vs Step 2 greedy 0.89. SDE-N1: hlgauss 52.0, mse 18.3, pdc-hlg-c51-base
  91.8. Critic base factor +1.35 [1.07, 1.64]. F4 pdc-mse-c51-base +1.9 to +3.7. Reading: the passenger actor
  reproduces its critic's greedy policy; Design B does not test actor-shaped critic data.
- Breakout stack 4, no sticky (6 arms × 3): eval hlgauss 92.9, pdc-hlg-c51-base 100.3, mse 31.3, qr 28.7, c51 18.3,
  pdc-mse-c51-base 11.8. HL-Gauss − mse gap: 61.5 (no sticky) vs 39.9 (sticky) vs 3.7 (stack 1).
- Seaquest s2 (one seed, partial): pdc-hlg-c51-base 2732, hlgauss 1766, mse 357, pdc-mse-c51-base 182.
CORRECTION to interim 1 §6: two-hot is second of the four paper arms on Breakout, not third.
- 2026-11-17  **pdc-p-breakout-s3**  COMPLETED  sha=4cfca1787c39a1a54d2833e01213e21afb15a2c0  job=11189504  results=slurm-agentic-engineering/results/pdc-p-breakout-s3/

### 2026-11-17 13:50 Breakout probes F1–F3 on Step 3 critics — final, one game
Source: results/pdc-p-breakout-s3/probes-s3.json (v2 states, mse s0) and probeset-hlg-s3.json (v3 states, hlgauss
s0), job 11189504, commit 4cfca17; 39 passenger checkpoints each. Compared by a direct read with Step 2 (v2:
pdc-p-breakout2, v3: pdc-p-breakout3) and with the Step 3 SDE-N1 eval means (log 13:50).
| probe | ρ with S3 SDE-N1, v2 / v3 | ρ S2 vs S3 arm order, v2 / v3 | mean S3 − S2, v2 / v3 |
|---|---|---|---|
| F1 return R² | 0.23 / 0.54 | 0.68 / 0.54 | −0.001 / +0.022 |
| reward 5 ahead R² | 0.92 / 0.93 | 0.91 / 0.98 | −0.002 / +0.008 |
| life loss 5 ahead R² | 0.92 / 0.93 | 0.90 / 0.98 | +0.005 / +0.001 |
| srank | −0.01 / 0.04 | 0.99 / 0.99 | +1.8 / +2.2 |
Reading: an independent training of the same critics reproduces the Step 2 probe profile; the robust parts
(reward and life loss follow score, srank does not, F1 depends on the state set) hold. Breakout complete (A3).
- 2026-11-17  **pdc-s2-asterix-c**  COMPLETED  sha=33f1e9a10788373df8a3c73115e051636d67bea9  job=11186421  results=slurm-agentic-engineering/results/pdc-s2-asterix-c/

### 2026-11-17 16:35 Asterix Step 2 seed 2 (pdc-s2-asterix-c, 11186421, babel-q9-32; one seed — partial for the game)
Greedy eval (10 episodes) / last-10 train score / F4 value bias. Random 210.
- Highest eval: hlgauss 2270, pdc-mse-qr-rand 2200, pdc-hlg-c51-rand 2150, qr 1930; mse 1700, twohot 1430.
- pdc-mse-c51-base 280 (train 381), bias +7.44 — near random, value inflated (the effect seen on Breakout and Qbert).
  Other arms' bias +0.23 to +2.79. c51 1050.
- `rand` head above `base` in 4/4 PDC pairs on this seed (train and eval agree in 3/4; pdc-hlg-qr: train yes, eval no).
Seeds 0–1 run in pdc-s2-asterix-a (forecast ≈ 17:45). No game-level claim before then.
- 2026-11-17  **pdc-s2-asterix-a**  COMPLETED  sha=7eedb0f741b9171897c8192db45cbfa4c1311a7d  job=11182672  results=slurm-agentic-engineering/results/pdc-s2-asterix-a/

### 2026-11-17 17:35 Asterix Step 2 FINAL (13 × 3; pdc-s2-asterix-a 11182672 s0+s1, pdc-s2-asterix-c 11186421 s2)
Train score = mean of last 10 bins; HNS from it (random 210, human 7127.7); eval = greedy, 10 episodes; bias = F4.
| arm | train (s0 s1 s2) | HNS | eval | bias |
|---|---|---|---|---|
| pdc-hlg-c51-rand | 1740 (1744 1698 1780) | 0.221 | 1860 | +1.77 |
| hlgauss | 1618 (1579 1664 1612) | 0.204 | 1967 | +1.55 |
| pdc-mse-qr-rand | 1622 (1499 1807 1560) | 0.204 | 1793 | +2.24 |
| qr | 1592 (1623 1705 1447) | 0.200 | 1937 | +0.65 |
| pdc-hlg-qr-rand | 1518 | 0.189 | 1550 | +0.48 |
| pdc-hlg-c51-base | 1497 | 0.186 | 1600 | +1.94 |
| mse | 1424 (1509 1259 1504) | 0.176 | 1790 | +1.61 |
| pdc-mse-qr-base | 1366 | 0.167 | 1473 | +2.98 |
| twohot | 1317 | 0.160 | 1313 | +2.00 |
| pdc-hlg-qr-base | 1109 | 0.130 | 1140 | +2.19 |
| pdc-mse-c51-rand | 994 | 0.113 | 1027 | +1.55 |
| c51 | 766 (542 854 901) | 0.080 | 1017 | +0.56 |
| pdc-mse-c51-base | 378 (352 402 381) | 0.024 | 400 | +6.98 |
Paired factors (HNS, per seed): base hlg − mse +0.054 (8/12 > 0); level qr − c51 +0.036 (6/12; qr better on the mse
base, c51 better on the hlg base); head rand − base +0.055 (11/12, as on Qbert, unlike Breakout); PDC levels vs the
plain base, base head: mse −0.080 (2/6), hlg −0.046 (0/6); hlgauss − mse +0.028 (3/3).
- pdc-mse-c51-base fails on the third game too: near random, bias +6.98 (largest of all arms). Computed by an
  inline script from results/pdc-s2-asterix-*/…/curves.json (not analysis/analyze.py).
- Step 2 complete on 3 of 4 games (Breakout, Qbert, Asterix). Seaquest s0/s1 forecast ≈ 19:05.
- 2026-11-17  **pdc-s2-seaquest-a**  COMPLETED  sha=7eedb0f741b9171897c8192db45cbfa4c1311a7d  job=11182671  results=slurm-agentic-engineering/results/pdc-s2-seaquest-a/

### 2026-11-17 19:05 Seaquest Step 2 FINAL (13 × 3; pdc-s2-seaquest-a 11182671 s0+s1, pdc-s3-breakout-b 11186420 s2)
Train score = mean of last 10 bins; HNS (random 68.4, human 42054.7); eval = greedy, 10 episodes; bias = F4.
s2 ran in a different job (commit 33f1e9a, node babel-u5-28) than s0/s1 (7eedb0f, babel-w9-32); same Step 2 code path.
| arm | train (s0 s1 s2) | HNS | eval | bias |
|---|---|---|---|---|
| pdc-hlg-c51-base | 2317 (2097 2121 2732) | 0.0535 | 2311 | +0.17 |
| pdc-hlg-c51-rand | 2246 (2018 2479 2242) | 0.0519 | 2545 | −0.52 |
| hlgauss | 1650 (1630 1553 1766) | 0.0377 | 1241 | +0.14 |
| twohot | 1408 | 0.0319 | 1349 | +0.57 |
| pdc-hlg-qr-rand | 1243 | 0.0280 | 1277 | −0.23 |
| pdc-hlg-qr-base | 991 | 0.0220 | 1187 | +0.32 |
| pdc-mse-qr-base | 468 | 0.0095 | 499 | +4.03 |
| pdc-mse-qr-rand | 417 | 0.0083 | 456 | +3.01 |
| mse | 350 (350 344 357) | 0.0067 | 472 | +2.71 |
| qr | 349 | 0.0067 | 412 | +2.95 |
| pdc-mse-c51-rand | 320 | 0.0060 | 283 | +2.68 |
| c51 | 268 | 0.0048 | 251 | +1.52 |
| pdc-mse-c51-base | 191 (179 212 182) | 0.0029 | 169 | +8.85 |
Paired factors (HNS): base hlg − mse +0.032 (12/12 > 0); level qr − c51 −0.012 (6/12; c51 better on hlg base);
head rand − base +0.002 (8/12); PDC levels vs plain base, base head: mse −0.000 (3/6), hlg +0.000 (3/6);
hlgauss − mse +0.031 (3/3).
- The cross-entropy (HL-Gauss/two-hot) arms are 4–7× the MSE arms; the base loss dominates on Seaquest.
- pdc-mse-c51-base is lowest again, bias +8.85 (largest). This failure now holds on all four games.
- Scores are low in HNS (≤ 0.054); 5M frames is early for Seaquest. Inline script, not analysis/analyze.py.
- **Step 2 is complete on all four games (52 runs × 13 arms) at ≈ 18:54.**
- 2026-11-18  **pdc-s3-qbert-a**  COMPLETED  sha=4cfca1787c39a1a54d2833e01213e21afb15a2c0  job=11189503  results=slurm-agentic-engineering/results/pdc-s3-qbert-a/

### 2026-11-17 19:15 Qbert Step 3 seeds 0–1 (pdc-s3-qbert-a 11189503; partial for the game, s2 in pdc-s3-qbsq-b)
Both runs complete, 13 arms, reads sde/ode/bo8/greedy (5 episodes each). Mean of 2 seeds: SDE-N1 − critic greedy
+286 points, Spearman ρ over arms 0.62 (Breakout: −0.7, ρ 0.93). Highest SDE: hlgauss 3173, pdc-hlg-c51-base 2328,
twohot 2075; lowest pdc-mse-c51-base 413. Caution: Qbert greedy eval repeats one path (FINDINGS 13:29), so the
greedy read is a weak reference here; the gap and ρ are not yet interpretable. Inline script, not analyze.py.
- 2026-11-18  **pdc-s3-asterix-b**  COMPLETED  sha=66f73dc9e1083c893e2199841ff6f12aba0552fd  job=11194096  results=slurm-agentic-engineering/results/pdc-s3-asterix-b/
- 2026-11-18  **pdc-s3-qbsq-b**  COMPLETED  sha=b4c6f112102b1f76ffe7a3b88fe1a1e8edab94cd  job=11192290  results=slurm-agentic-engineering/results/pdc-s3-qbsq-b/

### 2026-11-17 22:55 Qbert Step 3 FINAL (13 × 3; pdc-s3-qbert-a s0+s1, pdc-s3-qbsq-b s2) + first single-seed reads
Recompute by audit/trace_check.py (independent of analyze.py). Training-score factors (HNS, paired per seed):
base hlg − mse +0.047 (10/12 > 0); level qr − c51 +0.027 (9/12); head rand − base +0.015 (11/12); levels vs plain
base, base head: mse −0.021 (1/6), hlg −0.035 (1/6). Same signs as Qbert Step 2 (FINDINGS 13:29).
Eval reads, mean over arms of SDE-N1 − critic greedy and Spearman ρ across the 13 arms:
| game | seeds | SDE − greedy | ρ |
|---|---|---|---|
| Breakout | 3 | −0.7 | 0.93 |
| Qbert | 3 | +284.5 | 0.55 |
| Seaquest | 1 (s0) | −86.6 | 0.82 |
| Asterix | 1 (s2) | −23.8 | 0.25 |
Qbert: the actor scores above its critic's greedy read, but the greedy read repeats one path on Qbert (FINDINGS
13:29), so this gap may be an artefact of the greedy read, not a better actor. Seaquest and Asterix: one seed,
5 episodes per arm — partial, no claim.

### 2026-11-17 23:23 Correction: evaluation episodes
The entries of 16:35, 17:35 and 19:05 say "greedy, 10 episodes". The result files say 5 (`n_eval` = 5 in
results/pdc-s2-asterix-c and every other run checked). The numbers in those entries are unchanged.
Check of all 608 harvested eval reads (23:23): 603 have 5 episodes; 5 have 3–4, cut by the eval step cap
(`--eval-max-steps`, pdc/train_online.py:263): Breakout k1 c51 (4), pdc-mse-c51-base (3), pdc-hlg-c51-base (3);
Breakout s1 pdc-mse-c51-base (3); Seaquest S3 s0 pdc-mse-c51-base (4). Their means use the completed episodes only.
- 2026-11-18  **pdc-s3-seaquest-c**  COMPLETED  sha=b4c6f112102b1f76ffe7a3b88fe1a1e8edab94cd  job=11193019  results=slurm-agentic-engineering/results/pdc-s3-seaquest-c/

### 2026-11-17 23:27 Seaquest Step 3 FINAL (13 × 3; pdc-s3-qbsq-b s0, pdc-s3-seaquest-c s1+s2)
Recompute by audit/trace_check.py. Training-score factors (HNS, paired per seed): base hlg − mse +0.029 (12/12 > 0);
level qr − c51 −0.008 (6/12); head +0.003 (8/12); levels vs plain base, base head: −0.000 (3/6), −0.005 (3/6) — the
same pattern as Seaquest Step 2 (FINDINGS 19:05). Eval reads: SDE-N1 − critic greedy −53.3, Spearman ρ 0.94 across
arms (3 seeds × 5 episodes). With Breakout (−0.7, ρ 0.93) this is the second game where the flow actor scores what its
critic's greedy policy scores and keeps the critics' order. Qbert (ρ 0.55) is the exception, with a weak greedy read.
- 2026-11-18  **pdc-p-others-s2**  COMPLETED  sha=82f910a52c179701789de81f0e55c5b6ac650ed7  job=11195810  results=slurm-agentic-engineering/results/pdc-p-others-s2/

### 2026-11-18 00:47 Probes F1–F3 on the Step 2 checkpoints of Qbert, Seaquest, Asterix (P4 minimum, Step 2 part)
Source: results/pdc-p-others-s2/ (job 11195810, commit 82f910a, 20 min on `general`, CPU forced). Breakout protocol
unchanged: v2 states from the mse s0 policy, v3 from the hlgauss s0 policy; 20 episodes, 6000 states; ridge probe on
the 512-d penultimate features, held-out R². All 13 arms × 3 seeds present in each set (39 rows per file).
Spearman ρ across the 13 stack-4 arms (mean of 3 seeds) against the arms' eval score, v2 / v3. Qbert's eval read is
unusable for ranking (FINDINGS 13:29), so its ρ against the training score (last 10 episodes) is given too.
Computed by a direct read of the JSON files (scratchpad probes_rho.py, using audit/trace_check.runs).
| probe | Breakout (08:35) | Qbert eval / train | Seaquest | Asterix |
|---|---|---|---|---|
| reward 5 ahead R² | +0.93 / +0.97 | +0.74 / +0.64 ; +0.50 / +0.65 | +0.41 / +0.91 | +0.76 / +0.84 |
| life loss 5 ahead R² | +0.84 / +0.95 | +0.35 / +0.06 ; +0.41 / +0.26 | +0.60 / +0.72 | −0.13 / −0.10 |
| F1 return R² | +0.32 / +0.62 | +0.27 / +0.51 ; −0.23 / +0.74 | +0.18 / −0.09 | +0.35 / +0.65 |
| srank | +0.08 / +0.09 | +0.19 / +0.21 ; +0.66 / +0.63 | +0.91 / +0.86 | +0.56 / +0.52 |
| dead frac | — | −0.02 / +0.01 ; −0.38 / −0.36 | −0.81 / −0.73 | −0.42 / −0.34 |
ρ of the arm order between v2 and v3: reward 5 ahead 0.90 / 0.58 / 0.92 (Qbert / Seaquest / Asterix); srank 0.99 /
0.96 / 0.99; F1 −0.31 / 0.79 / 0.01.
Reading (per game; not an aggregate):
- Reward 5 steps ahead follows score on all 4 games in both state sets (ρ +0.41 to +0.97). Weakest: Seaquest v2,
  where R² is near 0 for every arm (0.02–0.18), so its order carries little information.
- Life loss 5 ahead follows score on Breakout and Seaquest only. Asterix: no relation (R² 0.11–0.20 for every arm).
- The Breakout statement "srank does not track score" does not hold on the other games: srank follows score on
  Seaquest (+0.91 / +0.86) and Asterix (+0.56 / +0.52), and dead-unit share falls with score there. So feature rank is
  game-dependent, not uninformative.
- F1 (return R²) arm order changes with the state set on Qbert and Asterix (ρ v2 vs v3 −0.31, 0.01): not robust.
- RAM probe: negative R² on Qbert v2 (−1.14 to −0.25); unusable, as on Breakout.
- 2026-11-18  **pdc-s3-asterix-a**  COMPLETED  sha=66f73dc9e1083c893e2199841ff6f12aba0552fd  job=11193914  results=slurm-agentic-engineering/results/pdc-s3-asterix-a/

### 2026-11-18 01:02 Asterix Step 3 FINAL (Design B passenger, 13 × 3) — Step 3 complete on all 4 games
Source: pdc-s3-asterix-a (11193914, s0+s1, 5 h 54 min, COMPLETED) + pdc-s3-asterix-b (s2); commit 66f73dc (Step 3
training code identical to 9054027). 39 complete runs; every eval read has 5 episodes. Actor healthy at the end: sat
max 0.0074, ratio dev 0.003–0.034. Recomputed with audit/trace_check.py.
| arm | train (last 10) | SDE-N1 | ODE | BO-8 | critic greedy |
|---|---|---|---|---|---|
| mse | 1688 | 1353 | 1707 | 1970 | 1837 |
| hlgauss | 1644 | 1917 | 2077 | 2187 | 1177 |
| c51 / qr | 763 / 1610 | 833 / 1290 | 743 / 1477 | 923 / 1727 | 1073 / 1510 |
| pdc-mse-c51-base / -rand | 394 / 975 | 333 / 883 | 520 / 1130 | 503 / 1053 | 553 / 1183 |
| pdc-hlg-c51-base / -rand | 1596 / 1709 | 1983 / 2153 | 2210 / 2187 | 2117 / 2290 | 1660 / 1767 |
Factors (training score, HNS): base +0.046 (6/12), level +0.036 (6/12), head +0.045 (12/12); C51 levels on MSE base
lower 5/6. Same pattern as Asterix Step 2 (rand head helps, pdc-mse-c51-base near random).
SDE-N1 − critic greedy: +24.4, Spearman ρ 0.61 across arms. All four games (3 seeds each):
| game | SDE − greedy | ρ |
|---|---|---|
| Breakout | −0.7 | 0.93 |
| Qbert | +284.5 | 0.55 (weak greedy read) |
| Seaquest | −53.3 | 0.94 |
| Asterix | +24.4 | 0.61 |
Asterix detail, to report and not over-read (5 episodes per read, one game): hlgauss − mse is positive in all 3 seeds
under the actor (SDE +360, +800, +530) and negative in all 3 under the critic's greedy read (−630, −370, −980);
the training score is mixed (1/3). So on Asterix the actor and its critic disagree on which base is better.
- 2026-11-18  **pdc-p-others-s3**  COMPLETED  sha=c4452db158149a7f5a7e8191cc42dc81b368f817  job=11196977  results=slurm-agentic-engineering/results/pdc-p-others-s3/

### 2026-11-18 01:14 Probes F1–F3 on the Step 3 (passenger) checkpoints of Qbert, Seaquest, Asterix
Source: results/pdc-p-others-s3/ (job 11196977, commit c4452db, 10 min, CPU forced). Same probe-state sets as the
Step 2 probes (FINDINGS 00:47). All 13 arms × 3 seeds per set. Spearman ρ across arms (mean of 3 seeds) against the
actor's SDE-N1 eval score, v2 / v3; in brackets against the training return (the critic acts).
| probe | Qbert | Seaquest | Asterix |
|---|---|---|---|
| reward 5 ahead R² | +0.13 / +0.31 (+0.45 / +0.55) | +0.04 / +0.91 (+0.10 / +0.92) | +0.69 / +0.72 (+0.42 / +0.63) |
| life loss 5 ahead R² | +0.55 / −0.09 | +0.53 / +0.85 | +0.60 / +0.38 |
| F1 return R² | −0.58 / +0.65 | −0.07 / +0.02 | +0.65 / +0.77 |
| srank | +0.84 / +0.80 | +0.93 / +0.93 | +0.51 / +0.51 |
| dead frac | −0.70 / −0.68 | −0.77 / −0.60 | −0.11 / −0.32 |
Arm order of reward-5-ahead R² (v2), Step 2 vs Step 3 checkpoints: ρ 0.98 / 0.62 / 0.71 (Qbert / Seaquest / Asterix).
Reading (per game):
- srank follows the score on all three games in Step 3 (+0.51 to +0.93), more than in Step 2 on Qbert (+0.19 → +0.84).
- Reward 5 ahead follows the score on Asterix and on Seaquest v3; on Qbert it is weak against the actor's read.
- F1 changes sign between state sets on Qbert (−0.58 / +0.65): not robust, as in Step 2.
- Same arms are low in both steps: the probe pattern of a critic does not change when a passenger actor is added,
  which is expected because the critic update is identical (Design B).

### 2026-11-18 01:33 Corrections from the partial audit (drafts/audit-partial.md, independent sub-agent)
- Step 2 on all four games ended 18:56:24 (sacct End of 11182671), not 18:54: slip +296 min, not +294.
- Eval reads: 5 of 816 have 3–4 episodes (156 Step 2 + 624 Step 3 + 36 manipulation, all complete runs). The 23:23
  denominator 608 is stale.
- Qbert "near-greedy play repeats one path" (13:29) rests on one example (mse s2: 475–500 in 5 episodes); only 2 of
  78 Qbert greedy reads have 5 equal returns. Supported statement: the Qbert greedy read agrees poorly with the
  training return (Spearman ρ 0.55 across arms, Step 2).
- Level loss × base interaction (new, recomputed): QR levels beat C51 levels on an MSE base in 6/6 pairs on all 4
  games; on an HL-Gauss base C51 levels beat QR levels in 6/6 on Breakout, Seaquest, Asterix (Qbert 3/6).
- Only pdc-mse-c51-base inflates value; pdc-mse-c51-rand exceeds mse's bias in 5/12 pairs.
- 2026-11-18  **pdc-s4m-asterix**  COMPLETED  sha=82f910a52c179701789de81f0e55c5b6ac650ed7  job=11195803  results=slurm-agentic-engineering/results/pdc-s4m-asterix/

## 2026-11-18 03:41 Asterix observability manipulation — FINAL (pdc-s4m-asterix, 11195803, 82f910a, COMPLETED 03:38)
6 arms × 3 seeds × 2 conditions, 1.25M agent steps each; standard condition = Step 2 runs. Source: analyze.py af477b3,
numbers.json["manipulation"]["Asterix"]. HL-Gauss − MSE per seed (training return, last 10 %; eval read, 5 episodes):
| condition | train gap per seed | mean | > 0 | eval gap mean | > 0 |
|---|---|---|---|---|---|
| stack 4, sticky 0.25 (standard) | 69 / 405 / 108 | +193.9 | 3/3 | +176.7 | 2/3 |
| stack 1, sticky 0.25 | 1056 / 606 / 717 | +793.0 | 3/3 | +386.7 | 2/3 |
| stack 4, sticky 0.0 | −60 / −230 / −237 | −175.9 | 0/3 | −70.0 | 2/3 |
- Stack 1: the HL-Gauss lead grows on Asterix (MSE 1424 → 1063, HL-Gauss 1618 → 1856, training). On Breakout it shrinks
  (35.1 → 3.5 training; 39.9 → 3.7 eval). R7 part 2 ("no critic gains under stack 1") fails on Asterix.
- No sticky: MSE beats HL-Gauss in 3/3 seeds on Asterix (training); the paper's Fig. 15 direction holds there. On
  Breakout the lead grows (35.1 → 53.1 training, 3/3). One game each way.
- Eval reads on Asterix are too noisy for the decision rule (per-seed eval gaps −500 to +570 in the standard condition).
- pdc-mse-c51-base stays near 290–380 training in all conditions; pdc-hlg-c51-base 1407–1644.
- 2026-11-18  **pdc-x-ctrl-breakout**  COMPLETED  sha=3043ca581662e1eea805d6f6f202ac8eb12c63a3  job=11183210  results=slurm-agentic-engineering/results/pdc-x-ctrl-breakout/

## 2026-11-18 06:10 Feature controls of §4.3(c), Breakout — FINAL (pdc-x-ctrl-breakout, 11183210, 3043ca5; one game)
Per seed s0/s1/s2, standard condition (stack 4, sticky 0.25), paired by seed with Step 2 (d4591eb, 8d0355b; dqn path
unchanged: `git diff 8d0355b 3043ca5` touches only FlowPacked and the actor log). Eval reads: 5 episodes each.

| arm | training return, last 10 % | eval read | F4 bias (eval traces) |
|---|---|---|---|
| mse | 20.9 / 19.6 / 17.7 | 21.6 / 26.8 / 21.4 | −0.17 / −0.21 / −0.37 |
| pdc-mse-c51-base | 9.3 / 10.7 / 9.6 | 6.6 / 9.0 / 9.4 | +2.64 / +4.10 / +3.27 |
| pdc-mse-c51-base-sg | 18.4 / 19.3 / 19.7 | 18.6 / 23.0 / 27.6 | −0.23 / −0.27 / −0.17 |
| pdc-mse-c51-base-l1x4 | 5.6 / 5.7 / 5.1 | 6.0 / 2.6 / 9.6 | +4.14 / +5.46 / +4.98 |

- Stop-gradient between the level heads and the trunk removes the harm and the value inflation: -sg >
  pdc-mse-c51-base 3/3 on training return and on eval; bias at the mse level (−0.17 to −0.27).
- -sg vs mse: no clear effect (training −2.5/−0.3/+2.0; eval −3.0/−3.8/+6.2). Expected: in float32 the -sg base head
  follows mse step for step (unit test); TF32 production runs drift apart.
- So the pdc-mse-c51-base deficit on Breakout comes through the trunk: the C51 level gradients shape the features
  that the MSE base head reads. It is not an effect of the level heads' outputs, which do not act.
- l1x4 (four copies of level 1) is worse than pdc-mse-c51-base 3/3 on training return and bias (+4.1 to +5.5); eval
  2/3. This arm also has four times the level-1 gradient, so it does not separate level diversity from loss weight.
- 2026-11-18  **pdc-x-lr-breakout**  COMPLETED  sha=8dc18cf0b1764f5f0ea3dc513edf16343451a5e9  job=11198573  results=slurm-agentic-engineering/results/pdc-x-lr-breakout/

## 2026-11-18 07:22 Learning-rate swap control for confound C1, Breakout — FINAL (pdc-x-lr-breakout, 11198573, 8dc18cf; one game)
Paired by seed with Step 2 (d4591eb, 8d0355b; `git diff d4591eb 8dc18cf`: dqn path unchanged except the two arm
entries). Eval reads 5 episodes each. Means over 3 seeds, training return (last 10 %) / eval read:
mse 19.4 / 23.3; hlgauss 54.5 / 63.2; mse-tb2 (mse at lr 2.5e-4) 33.7 / 29.5; hlgauss-tb1 (hlgauss at lr 6.25e-5) 21.1 / 23.2.

| paired gap (per seed s0/s1/s2) | training return | eval read |
|---|---|---|
| hlgauss − mse (reported, confounded) | +30.4 / +36.4 / +38.6 (3/3), mean +35.1 | +55.4 / +21.2 / +43.2 (3/3), +39.9 |
| loss at lr 6.25e-5: hlgauss-tb1 − mse | +1.1 / +1.7 / +2.4 (3/3), mean +1.7 | +2.6 / +1.2 / −4.0 (2/3), −0.1 |
| loss at lr 2.5e-4: hlgauss − mse-tb2 | +17.9 / +26.9 / +17.5 (3/3), mean +20.8 | +51.8 / +19.0 / +30.4 (3/3), +33.7 |
| lr, mse loss: mse-tb2 − mse | +12.5 / +9.5 / +21.0 (3/3), mean +14.4 | +3.6 / +2.2 / +12.8 (3/3), +6.2 |
| lr, hlgauss loss: hlgauss − hlgauss-tb1 | +29.4 / +34.6 / +36.2 (3/3), mean +33.4 | +52.8 / +20.0 / +47.2 (3/3), +40.0 |

- Pre-registered rule (DECISIONS 05:25): training return → "loss explains the gap" (both cross comparisons 3/3).
  Eval → "mixed / no clear attribution" (hlgauss-tb1 vs mse 2/3).
- Size: the loss effect depends on the lr. At the MSE lr it is +1.7 (9 % of mse); at the HL-Gauss lr it is +20.8.
  The higher lr helps both losses (+14.4 mse, +33.4 hlgauss). So most of the reported +35.1 gap on Breakout comes
  from the higher lr and from HL-Gauss gaining more from it; the loss alone gives a small, consistent gain.
- Limits: one game; two lr values (the paper's two settings), eps changes with lr; hardware differs from Step 2 (A6000).

## 2026-11-18 07:28 Correction to the 06:10 and 07:22 entries (independent audit of the addendum)
- Rounding: pdc-mse-c51-base s1 training 10.7 (not 10.8); hlgauss − hlgauss-tb1 s1 training +34.6 (not +34.7). Fixed above.
- -sg vs mse is run-to-run noise between jobs and nodes, not an effect: −2.5 to +2.0 (training), −3.8 to +6.2 (eval).
- At lr 6.25e-5 the HL-Gauss − MSE training gap (+1.1 to +2.4) is within that noise; "loss explains the gap" (rule
  label) overstates it. A loss gain is clear only at lr 2.5e-4 (+20.8). The lr × loss interaction is about +19;
  the split depends on the order (lr first: +33.4 / +1.7; loss first: +20.8 / +14.4).
- "Not through the level heads' outputs" is withdrawn: level outputs never act or enter the base target, so no arm tests it.
- 2026-11-18  **pdc-x-lr-qbert**  COMPLETED  sha=8dc18cf0b1764f5f0ea3dc513edf16343451a5e9  job=11198959  results=slurm-agentic-engineering/results/pdc-x-lr-qbert/
- 2026-11-18  **pdc-x-lr-seaquest**  COMPLETED  sha=8dc18cf0b1764f5f0ea3dc513edf16343451a5e9  job=11198960  results=slurm-agentic-engineering/results/pdc-x-lr-seaquest/
- 2026-11-18  **pdc-x-lr-asterix**  COMPLETED  sha=8dc18cf0b1764f5f0ea3dc513edf16343451a5e9  job=11198961  results=slurm-agentic-engineering/results/pdc-x-lr-asterix/

## 2026-11-18 09:06 Learning-rate swap control, all four games — FINAL (pdc-x-lr-{breakout,qbert,seaquest,asterix}; 8dc18cf)
Jobs 11198573/11198959/11198960/11198961, all COMPLETED; all 24 eval reads have 5 episodes. Paired by seed with Step 2
(d4591eb, 7eedb0f, 8d0355b, 33f1e9a; dqn path unchanged, E2 and git diff to 8dc18cf). Training return (last 10 %),
mean of 3 seeds, and seeds with a positive gap:

| game | reported hlgauss − mse | loss at lr 6.25e-5 (hlgauss-tb1 − mse) | loss at lr 2.5e-4 (hlgauss − mse-tb2) | lr, mse | lr, hlgauss |
|---|---|---|---|---|---|
| Breakout | +35.1 (3/3) | +1.7 (3/3) | +20.8 (3/3) | +14.4 (3/3) | +33.4 (3/3) |
| Qbert | +486.9 (3/3) | −410.6 (0/3) | +490.6 (3/3) | −3.7 (2/3) | +897.5 (3/3) |
| Seaquest | +1299.4 (3/3) | +39.7 (2/3) | +972.6 (3/3) | +326.8 (3/3) | +1259.7 (3/3) |
| Asterix | +193.9 (3/3) | −232.5 (0/3) | +358.2 (3/3) | −164.3 (1/3) | +426.4 (3/3) |
| pairs > 0 | 12/12 | 5/12 | 12/12 | 9/12 | 12/12 |

- Four-game rule (DECISIONS 07:24): "loss gain at equal lr" needs ≥ 10/12 for both cross comparisons → FAILS
  (5/12 at lr 6.25e-5; 12/12 at lr 2.5e-4). Per game (05:25 rule): Breakout "loss explains" (gap within noise,
  addendum A3); Qbert, Seaquest, Asterix "mixed / no clear attribution".
- At the MSE lr, HL-Gauss does not beat MSE: it loses 3/3 on Qbert and Asterix. At the HL-Gauss lr it wins 12/12.
  HL-Gauss gains from the higher lr in 12/12 pairs; MSE in 9/12 (not on Asterix, 1/3).
- So the report's 12/12 HL-Gauss win (§1 item 1) depends on the learning rate: it is a loss × lr interaction, not
  a loss effect at any lr. Exploratory (not registered): hlgauss beats the better of MSE's two lrs per pair in 12/12.
- Eval reads (shown beside, as in the report): reported 8/12; loss at lr 6.25e-5 4/12; at lr 2.5e-4 10/12; Qbert eval
  is unusable for ranking (mse-tb2 s1 75, s2 2825).
- Limits: two lrs only; eps moves with lr; 3 seeds; control runs on other nodes than their pairs.
- 2026-11-18  **pdc-x-lrp-breakout**  COMPLETED  sha=624ffe0474d363f5c226e928ef7a6d2e546af5f8  job=11199408  results=slurm-agentic-engineering/results/pdc-x-lrp-breakout/

## 2026-11-18 12:20 x-lrp Breakout (one game; PDC base factor lr control; rule DECISIONS 09:23)
- Job 11199408, 624ffe0, babel-m5-20, 09:27–12:19, COMPLETED, 0 restarts. 12 runs, all eval reads n_eval 5.
  dqn training path same as the Step 2 commits (diff touches flow/passenger modes and arm entries only).
- Training return, paired by seed with Step 2 (hlg − mse base, same level type):
  | level | as reported | at lr 6.25e-5 (tb1 − base) | at lr 2.5e-4 (base − tb2) |
  |---|---|---|---|
  | C51 | +52.7 | +13.8 / +19.3 / +14.8, mean +16.0 (30 %) | +35.1 / +20.9 / +29.9, mean +28.6 (54 %) |
  | QR | +27.8 | −6.3 / −5.7 / −4.1, mean −5.4 (−19 %) | +12.8 / +4.7 / +8.9, mean +8.8 (32 %) |
- Rule: at MSE's lr 3/6, at HL-Gauss's lr 6/6 → "the base-loss gain depends on the lr" (Breakout).
- At MSE's lr the HL-Gauss base wins only with C51 levels, where pdc-mse-c51-base is broken through the trunk (A2).
  With QR levels the MSE base wins 3/3.
- Eval beside: at lr 6.25e-5 5/6 (C51 3/3, QR 2/3); at lr 2.5e-4 3/6 (C51 3/3, QR 0/3).
- Value bias (F4): pdc-mse-c51-base-tb2 +1.78 / +2.73 / +2.31 (Step 2 at lr 6.25e-5: +2.64 / +4.10 / +3.27).
- Other three games still running; no aggregate yet.
- 2026-11-18  **pdc-x-lrp-qbert**  COMPLETED  sha=624ffe0474d363f5c226e928ef7a6d2e546af5f8  job=11199429  results=slurm-agentic-engineering/results/pdc-x-lrp-qbert/
- 2026-11-18  **pdc-x-lrp-seaquest**  COMPLETED  sha=624ffe0474d363f5c226e928ef7a6d2e546af5f8  job=11199430  results=slurm-agentic-engineering/results/pdc-x-lrp-seaquest/
- 2026-11-18  **pdc-x-lrp-asterix**  COMPLETED  sha=624ffe0474d363f5c226e928ef7a6d2e546af5f8  job=11199431  results=slurm-agentic-engineering/results/pdc-x-lrp-asterix/

## 2026-11-18 12:47 x-lrp all four games (PDC base factor lr control; rule DECISIONS 09:23)
- Jobs 11199408/29/30/31, 624ffe0, COMPLETED 12:19 / 12:24 / 12:44 / 12:28 (sacct), 0 restarts. 48 runs, all
  status complete at 1,250,000 agent steps, all 48 eval reads n_eval 5. dqn path same as the Step 2 commits.
- Pairs won by the HL-Gauss base (training return, paired by seed and level type with Step 2):
  | game | at lr 6.25e-5 (MSE's) | at lr 2.5e-4 (HL-Gauss's) | label |
  |---|---|---|---|
  | Breakout | 3/6 (C51 3, QR 0) | 6/6 | depends on the lr |
  | Qbert | 4/6 (C51 3, QR 1) | 5/6 (C51 3, QR 2) | depends on the lr |
  | Seaquest | 5/6 (C51 3, QR 2) | 6/6 | base-loss gain at equal lr |
  | Asterix | 3/6 (C51 3, QR 0) | 6/6 | depends on the lr |
  | all | 15/24 (rule 20/24: fails) | 23/24 (holds) | depends on the lr |
- Share of the reported base gap left (pooled over level types): B +13 % / +47 %, Q −10 % / +93 %, S +6 % / +104 %,
  A +30 % / +134 % (at MSE's lr / at HL-Gauss's lr). Asterix QR's reported gap is negative (−257), so its share is not
  meaningful alone.
- Pattern: at MSE's lr the HL-Gauss base wins 12/12 with C51 levels but 3/12 with QR levels. The C51 wins compare
  against pdc-mse-c51-base, which fails on all four games (value bias +2.6 to +9.7).
- Eval beside: 17/24 at MSE's lr, 19/24 at HL-Gauss's lr (neither meets 20/24).
- Sanity: no identical arms; HL-Gauss base drops at the low lr on every game (e.g. Seaquest C51 2097–2732 → 256–377);
  on Asterix the high lr lowers the MSE-QR base 3/3 (1151–1599 → 437–597), as for plain mse in x-lr.
- Same conclusion as x-lr: the report's base factor (§1 item 2) is a joint effect of the base loss and its lr, except
  on Seaquest. Three seeds, two lrs, one ε per lr; control runs on other nodes than their pairs.
- 2026-11-18  **pdc-task-frames**  COMPLETED  sha=c61ce94e23d87e265c96fdb2a43187cbd3d44246  job=11203068  results=slurm-agentic-engineering/results/pdc-task-frames/

## 2026-11-18 17:22 CORRECTION: Asterix human reference score (affects every Asterix HNS above)
analysis/analyze.py used HUMAN["Asterix"] = 7127.7, which is Alien's human score. Correct: 8503.3 (Badia et al. 2020;
DeepMind DQN Zoo atari_data.py: asterix (210.0, 8503.3), alien (227.8, 7127.7)). Every Asterix HNS in earlier
entries is 1.199 times too large, and four-game IQMs too high (optimality gaps too low). Raw scores, pair signs and
pair counts are unaffected. Found by the independent audit of report revision A4; the earlier audit scripts had copied
the same constant from the analysis code. Corrected values: report.md (A4 revision), tables.md, numbers.json.
- 2026-11-19  **pdc-breakout-ball**  COMPLETED  sha=1c154a2551cd583ea7e4efede4ad75661467d170  job=11204399  results=slurm-agentic-engineering/results/pdc-breakout-ball/
- 19:53 pdc-breakout-ball (11204399): Breakout ball moves 4/6/8 screen px per agent step vertically (8 after counted paddle
  hits 4–7, 4 or 6 otherwise; cause of each change unchecked), 2–8 horizontally; 1.6–3.2 / 1.1–4.2 px at 84×84.
  Velocity is in the 4-frame window. Report §5.1 velocity row corrected (pushed).
