# Prior sources: Farebrother et al. 2024 and study 1

Purpose: source notes for comparing the current Atari study with two prior sources. Every fact carries a citation. This file holds no comparison and no interpretation.

Conventions. "Agent step" = one action after frame skip. "Frames" = emulator frames. With frame skip 4, frames = 4 × agent steps. "Est. (Fig. N)" = read off a plot by eye; treat it as approximate. Paper source: arXiv 2403.03950 **v1** (6 Mar 2024; the only version on arXiv on 2026-11-27), read from the PDF, including Appendices A–D.

## Farebrother et al. 2024 ("Stop Regressing", arXiv 2403.03950v1)

### A. Setup

Single-task online Atari (the main experiment; §4.1, Fig. 4 left, App. B.1, Fig. C.1–C.2).

| item | value | citation |
|---|---|---|
| algorithm | DQN+Adam (Dopamine JAX); MSE TD loss is the regression baseline; HL-Gauss and Two-Hot built on Dopamine's JAX C51 | §4.1; App. B.1 |
| arms | MSE, Two-Hot, HL-Gauss, C51 | Fig. 4; Fig. C.1 caption |
| network | "standard DQN Nature architecture": 3 conv layers + 1 non-linear fully connected layer. Layer widths not stated. No LayerNorm mentioned | App. B.1 |
| games | 60 Atari games. No game table; the 60 names appear only as panels of Fig. C.1. Breakout, Qbert, Seaquest and Asterix are all among them | §4.1; Fig. C.1 |
| budget | 200M frames. The paper does not state the frame skip. With the Dopamine/Mnih frame skip of 4 (assumed): 50M agent steps. One x-axis "iteration" = 1M frames = 250k agent steps (inferred: 200 iterations = 200M frames) | §4.1; App. B.1; Fig. C.1 caption |
| seeds | 5 per game | App. B.1 |
| discount, n-step | γ 0.99; n = 1 | Tab. B.1 |
| replay | 1,000,000; minimum history 20,000 agent steps | Tab. B.1 |
| update frequency | one update every 4 environment steps; batch 32. Derived: 0.25 updates per agent step, 8 samples per agent step, about 12.5M updates in 50M agent steps | Tab. B.1 |
| target network | update every 8,000 agent steps | Tab. B.1 |
| exploration | ε 0.01; ε decay over 250,000 agent steps (start value not stated) | Tab. B.1 |
| optimizer, MSE | Adam, lr 6.25e-5, Adam ε 1.5e-4 | Tab. B.1 |
| optimizer, C51/Two-Hot/HL-Gauss | lr 2.5e-4 (0.00025), Adam ε 3.125e-4 | Tab. B.2, B.3 |
| categorical support | 51 locations on [−10, 10] (C51, Two-Hot, HL-Gauss). HL-Gauss: 52 bin edges = `linspace(min, max, num_bins+1)`; mean from bin centres | Tab. B.2; App. A, Listings 1–2 |
| HL-Gauss σ | σ/ς = 0.75 (ς = bin width = (v_max − v_min)/m); "distributes mass to approximately 6 locations". For 51 bins on [−10, 10], σ = 0.75 × 20/51 ≈ 0.294 (computed) | §3.1; Tab. B.3 |
| reward processing | not stated in the paper (no clipping or transform mentioned) | — |
| sticky actions | 0.25 ("with 25 % probability … execute the previous action") | Tab. B.1; §5.2.1(b) |
| episode cap | 27,000 agent steps | Tab. B.1 |
| metric | IQM and optimality gap of human-normalized score, 95 % stratified bootstrap CIs (Agarwal et al. 2021), over 60 games | §4.1 "Evaluation"; Fig. 4 |
| training vs evaluation return | not stated. Fig. C.1 is captioned "Training curves" with y-axis "Episode Return"; Fig. C.2 (right) is "IQM normalized training curves". Evaluation ε and episode count not stated | Fig. C.1, C.2 captions |

Other Atari experiments (secondary).

| experiment | setup | citation |
|---|---|---|
| SoftMoE scaling (single-task online) | SoftMoE DQN (Obando-Ceron 2024) on Impala ResNet; penultimate layer → SoftMoE with 1, 2, 4, 8 experts; 20 games (not listed); 5 seeds; HL-Gauss vs MSE only (no C51); budget not stated | §4.2.1; App. B.1.1; Fig. 5 |
| multi-task online | IMPALA actor-critic; Asteroids (63 variants) and Space Invaders (29 variants); Impala-CNN (≤ 2M params) to ResNet-101 (44M); 15B frames; 5 seeds; HL-Gauss vs MSE only (no C51); scores normalized by an IMPALA+MSE baseline | §4.2.2; App. B.1.2; Fig. 6, D.1–D.3 |
| multi-game offline | Scaled QL setup (Kumar et al. 2023): one policy, 40 games, ResNet-34/50/101 with spatial embeddings; HL-Gauss, C51, MSE, Two-Hot; 1 seed per configuration; the game list is not given (Fig. 7 art shows Amidar, Asterix, Yars' Revenge, Zaxxon) | §4.2.2; App. B.1.2; Fig. 7, D.4 |
| offline single-task | CQL on 10 % DQN replay, 17 games, 3 seeds, 6.25M gradient steps | §4.1; App. B.1 |
| σ/ς sweep (online) | 13 games (not listed); bins {21, 51, 101, 201}; σ/ς {0.25, 0.5, 0.75, 1.0, 2.0}; [v_min, v_max] fixed | §5.1.2; Fig. 13 |
| sticky on/off (online) | 60 games, sticky 0.25 vs deterministic; MSE, C51, HL-Gauss | §5.2.1(b); Fig. 15 |

### B. Results: HL-Gauss vs C51 (and MSE)

Aggregate, single-task online, 60 games, 200M frames, 5 seeds (training curves; see A).

| arm | IQM HNS at 200M | optimality gap | citation |
|---|---|---|---|
| HL-Gauss | est. ≈ 1.55 (CI ≈ 1.48–1.62) | lowest; tick labels unreadable (all rounded to 0.2/0.3) | Est. (Fig. 4 left; Fig. C.2 right end ≈ 1.55) |
| C51 | est. ≈ 1.39 (CI ≈ 1.35–1.43) | second lowest | Est. (Fig. 4 left; Fig. C.2 right ≈ 1.39) |
| MSE | est. ≈ 1.36 (CI ≈ 1.29–1.44) | third | Est. (Fig. 4 left; Fig. C.2 right ≈ 1.36) |
| Two-Hot | est. ≈ 1.17 (CI ≈ 1.08–1.24) | highest | Est. (Fig. 4 left; Fig. C.2 right ≈ 1.17) |

Fig. 4's x-tick labels read "1.2, 1.4, 1.5" at equal spacing, so they are rounded. The estimates assume ticks at 1.20/1.35/1.50; this agrees with the end points of Fig. C.2 (right). Text: "HL-Gauss substantially outperforms the Two-Hot and MSE losses … also improves upon … C51" (§4.1). Order: HL-Gauss > C51 > MSE > Two-Hot (Fig. 4).

Per-game, four games. **No per-game table exists.** Per-game values exist only as training curves in Fig. C.1 (y = "Episode Return", raw game score, mean of 5 seeds with a band). All values below are est. (Fig. C.1) at the end of training (200M frames).

| game | HL-Gauss | C51 | MSE | Two-Hot | HL-Gauss vs C51 at 200M |
|---|---|---|---|---|---|
| Breakout | ≈ 310–325 | ≈ 200–215 | ≈ 200–215 | ≈ 235–250 | HL-Gauss higher |
| Qbert | ≈ 12,000–12,500 | ≈ 9,800–10,300 | ≈ 11,800–12,300 | ≈ 9,500–10,000 | HL-Gauss higher |
| Seaquest | ≈ 30,000–34,000 (wide band) | ≈ 30,000–35,000 (wide band) | ≈ 9,000–12,000 | ≈ 11,000–13,000 | no clear difference (bands overlap) |
| Asterix | ≈ 21,000–22,500 | ≈ 13,000–14,000 | ≈ 9,500–10,500 | ≈ 5,000–5,700 | HL-Gauss higher |

At the study-1 horizon (5M frames = iteration 5 of 200), the per-game curves cannot be read: all arms are near the origin in Fig. C.1. Fig. C.2 (left) gives per-game percent improvement of HL-Gauss over MSE in HNS, but the game labels overlap and cannot be read reliably. Its caption: HL-Gauss beats MSE in "≈ 3/4 of all games" and by ≥ 10 % in "1/2 of all games".

Sticky actions vs deterministic, 60 games (Fig. 15; est.):

| | MSE | C51 | HL-Gauss |
|---|---|---|---|
| deterministic | ≈ 1.77 | ≈ 1.61 | ≈ 1.75 |
| sticky 0.25 | ≈ 1.39 | ≈ 1.42 | ≈ 1.60 |

The body text says HL-Gauss beats MSE with sticky actions and is comparable under deterministic dynamics, "while outperforming distributional C51" (§5.2.1(b)). **The Fig. 15 caption says the opposite**: "HL-Gauss only outperforms MSE under deterministic dynamics". The plotted bars agree with the body text.

Multi-task and multi-game (secondary):
- Multi-task online, Asteroids: HL-Gauss ≈ 1.65 vs MSE ≈ 1.05 (Impala-CNN); ≈ 3.35 vs ≈ 1.5 (ResNet-101). At ResNet-18, MSE (≈ 3.45) is slightly above HL-Gauss (≈ 3.25). Est. (Fig. 6). No C51 arm.
- Fig. 1: +115 % HL-Gauss over MSE for "Online Multi-task Atari (IMPALA)" and +82 % for "Offline Multi-game Atari (Scaled QL)", both at ResNet-101; +29 % for single-task SoftMoE with 8 experts.
- Multi-game offline, IQM HNS (est. Fig. 7): HL-Gauss ≈ 0.50 / 0.90 / 1.35 at 31M / 60M / 79M parameters; C51 ≈ 0.55 / 0.65 / 1.15; MSE ≈ 0.55 / 0.63 / 0.75. HL-Gauss is the lowest arm at 31M parameters. Text: "about 45 %" over the best prior multi-game result with ResNet-101 (§4.2.2).

### C. Learning-curve shape statements

- Aggregate (est. Fig. C.2 right): MSE is slightly highest for about the first 15–20 iterations (15–20M frames). The four curves overlap up to about iteration 30. HL-Gauss separates from C51 and MSE from about iteration 35–40. The gap then grows to the end. C51 stays slightly above MSE from about iteration 60.
- Breakout (est. Fig. C.1): C51 rises fastest and plateaus near 210–220 by about iteration 35–40. HL-Gauss crosses C51 at about iteration 40 and keeps rising.
- Qbert (est. Fig. C.1): C51 rises fastest and plateaus near 10,000 from about iteration 30. MSE and HL-Gauss pass it and end near 12,000.
- Asterix (est. Fig. C.1): C51 is slightly ahead early. HL-Gauss crosses it at about iteration 90–100, then pulls far ahead.
- Seaquest (est. Fig. C.1): MSE and HL-Gauss lead up to about iteration 100. C51 starts slowest. HL-Gauss and C51 both rise steeply late, with wide seed bands.
- Scale: HL-Gauss beats MSE by a near-constant factor (≈ 30 % IQM) at every SoftMoE expert count (§4.2.1; Fig. 5). HL-Gauss "scales better" with ResNet size in multi-task online; MSE degrades beyond ResNet-18 on Asteroids (§4.2.2; Fig. 6; Fig. D.2 caption: "MSE performance drops after 1300M frames"). In multi-game offline, MSE plateaus beyond ResNet-34 and HL-Gauss keeps improving (§4.2.2; Fig. 7). With DQN normalization, HL-Gauss improves faster with scale than C51 (Fig. D.4 caption).
- Offline single-task (CQL): MSE degrades with longer training; HL-Gauss and C51 stay stable (§4.1; Fig. 4 right).

### D. Diagnostics reported

| diagnostic | result | citation |
|---|---|---|
| softmax output + MSE loss (online) | no gain over MSE; est. IQM MSE+Softmax ≈ 1.13, MSE ≈ 1.30, C51 ≈ 1.33, HL-Gauss ≈ 1.53. The game set and seed count are not stated | §5.1.1; est. (Fig. 11) |
| σ/ς sweep, 13 games | most σ values beat Two-Hot; the best σ "seems independent" of bin count. The x-axis is labelled σ, not σ/ς. For 51 bins the point x-positions match σ = ratio × 20/51, and the highest point is at σ/ς = 1.0, with 0.75 second (inference from x-positions). The y-axis spacing is non-linear, so no y-values are given | §5.1.2; est. (Fig. 13) |
| reward noise (offline) | HL-Gauss degrades more gracefully than MSE as uniform reward noise η grows from 0.1 to 1.0. No C51 arm | §5.2.1(a); Fig. 14 |
| sticky vs deterministic (online) | see B (body text and caption conflict) | §5.2.1(b); Fig. 15 |
| linear probe on frozen 200M-frame features (re-learn Q from scratch) | HL-Gauss best, C51 second, MSE last. Est. IQM ≈ 0.34 / 0.28 / 0.19; optimality gap ≈ 0.60 / 0.67 / 0.74 | §5.2.2; est. (Fig. 16) |
| plasticity, synthetic CIFAR-10 targets of growing magnitude | L2 regression loses the ability to fit; Two-Hot and HL-Gauss do not; HL-Gauss beats Two-Hot. No C51 arm | §5.2.3; App. B.4; Fig. 17 |
| non-stationarity, offline SARSA vs Q-learning | most HL-Gauss gain over MSE vanishes with SARSA. Arms: MSE, Two-Hot, HL-Gauss (no C51) | §5.2.3; Fig. 18 |
| feature rank, gradient norms, value bias | not reported | — |

### F. Not available / uncertain (paper)

- Per-game numeric tables: not reported. Per-game values exist only as plots (Fig. C.1).
- Frame skip, reward clipping or transform, evaluation ε, episode count, and whether curves come from training or evaluation phases: not stated. "Training curves" is the only label.
- Network layer widths, and any normalization layers: not stated.
- The game lists for the 20-game SoftMoE set, the 13-game σ sweep and the 40-game multi-game set: not given.
- The game set and seed count for Fig. 11 and Fig. 16: not stated.
- Fig. 15 caption contradicts §5.2.1(b) text.
- Fig. 4 and Fig. 13 axis labels are rounded or non-linear, so values read from them are approximate.
- Multi-task online has no C51 arm. C51 appears only in single-task online, offline CQL, Fig. 11, 12, 15, 16 and multi-game offline.

## Study 1 (reports/2026-11-17-pdc-atari)

Files: `report.md` (final, data as of 2026-11-18 03:38), `addendum-2026-11-18.md` (controls; corrects claims), `tables.md`, `deviations.md`, `research-artifacts/pdc-spec.md`, `figures/numbers.json`. The report itself corrects an earlier error: the Asterix human score was 7,127.7 (Alien's); it is now 8,503.3, and all Asterix HNS were divided by 1.199 (`report.md` header). All HNS below use the corrected value.

### A. Setup

| item | value | citation |
|---|---|---|
| algorithm | DQN+Adam with Dopamine settings (paper Tab. B.1–B.3); 1-step targets for every arm; target network selects and evaluates a′ | `report.md` §2.1 "Training"; `pdc-spec.md` §2, §4 |
| arms | 13: `mse`, `twohot`, `hlgauss`, `c51`, `qr`, and 8 PDC arms `pdc-{mse,hlg}-{c51,qr}-{base,rand}` | `report.md` §2 |
| network (the "study-1 Nature-DQN network") | Nature CNN: conv 32 × 8×8 stride 4, 64 × 4×4 stride 2, 64 × 3×3 stride 1, dense 512, ReLU; input uint8/255; Xavier-uniform init. Each head is one linear map of the 512-d feature. No LayerNorm listed | `pdc-spec.md` §1; `report.md` §2.1 Fig. 2 |
| games | Breakout, Qbert, Seaquest, Asterix (all four) | `report.md` §2; `deviations.md` D1 |
| budget | 5M frames = 1.25M agent steps per run (frame skip 4). About 1/40 of the paper's 200M frames. Derived: (1.25M − 20k)/4 = 307,500 updates | `report.md` §2.1, §7 |
| seeds | 3 per arm per game | `report.md` header; `deviations.md` D1 |
| reward | clipped to [−1, 1] for learning; raw points for reported scores | `report.md` §2.1; `pdc-spec.md` §4 |
| observation | 84×84 gray, max of last 2 frames, frame skip 4, stack 4 (zero-padded at start); minimal action set; no life-loss terminal, no fire reset, no-op max 1 (envpool) | `pdc-spec.md` §4; `deviations.md` D3 |
| support | 51 atoms on [−10, 10] (Δz 0.4) for C51, Two-Hot, categorical levels. HL-Gauss: 52 edges on [−10, 10], ς = 20/51, σ = 0.75ς (σ/ς 0.75); target clipped to [−10, 10] before encoding | `pdc-spec.md` §1; `deviations.md` D4 |
| QR | 200 quantiles, Huber κ 1, lr 5e-5, Adam ε 3.125e-4 | `deviations.md` D6 |
| replay, updates | 1,000,000 transitions, uniform; learning starts at 20,000 agent steps; 1 update per 4 agent steps; batch 32 | `report.md` §2.1; `pdc-spec.md` §4 |
| target network | hard copy every 8,000 agent steps | `report.md` §2.1 |
| exploration | ε 1.0 for 20k agent steps, linear to 0.01 at 270k, then 0.01 | `report.md` §2.1 |
| optimizer | Adam. lr 6.25e-5 (ε 1.5e-4) for MSE bases; 2.5e-4 (ε 3.125e-4) for HL-Gauss, Two-Hot, C51; 5e-5 for QR. The lr is tied to the base loss (confound C1) | `report.md` §2.1; `deviations.md` D10 |
| loss detail | MSE = ½ squared error, not Huber; TF32 matmul precision | `pdc-spec.md` §2, O4; `deviations.md` D7 |
| sticky actions | 0.25 per emulator frame (standard condition); 0.0 in the manipulation | `report.md` §2.1, §5.2 |
| episode cap | 27,000 agent steps; truncation keeps the bootstrap | `report.md` §2.1; `pdc-spec.md` §1 |
| primary score | **training return**: mean game score of episodes in the last 10 % of frames (ε 0.01) | `report.md` §2, §2.1 |
| evaluation read | after training, ε 0.001, 5 episodes (5 of 852 reads have 3–4) | `report.md` §2.1; `deviations.md` D11 |
| aggregate | HNS (Badia et al. 2020 random/human scores); IQM and optimality gap over 4 games × 3 seeds = 12 runs; 95 % stratified bootstrap, 2,000 resamples. The IQM drops all 3 Breakout runs of every arm, so it in effect ranks Qbert, Seaquest and Asterix | `report.md` §2.1, §3 |

### B. Results: HL-Gauss vs C51 vs MSE (Step 2, standard condition, 5M frames)

Aggregate IQM HNS of training return, 12 runs (`figures/numbers.json` → `dqn_aggregate`; values rounded to 3 decimals here):

| arm | IQM [95 % CI] | optimality gap |
|---|---|---|
| `hlgauss` | 0.133 [0.127, 0.140] | 0.674 |
| `twohot` | 0.106 [0.101, 0.112] | 0.689 |
| `mse` | 0.103 [0.090, 0.116] | 0.793 |
| `c51` | 0.061 [0.049, 0.071] | 0.836 |

Per game, training return, mean of 3 seeds [range] (`tables.md`, Step 2):

| game | `hlgauss` | `c51` | `mse` | `hlgauss` eval | `c51` eval | `mse` eval |
|---|---|---|---|---|---|---|
| Breakout | 54.5 [51.3, 56.2] | 17.0 [14.1, 19.5] | 19.4 [17.7, 20.9] | 63.2 | 19.5 | 23.3 |
| Qbert | 1447.3 [1273.0, 1623.3] | 896.2 [771.5, 1028.4] | 960.4 [622.3, 1266.2] | 578.3 | 680.0 | 645.0 |
| Seaquest | 1649.6 [1552.6, 1766.3] | 267.8 [232.3, 319.1] | 350.2 [343.8, 356.7] | 1241.3 | 250.7 | 472.0 |
| Asterix | 1618.2 [1578.7, 1664.2] | 765.5 [541.5, 901.2] | 1424.3 [1259.4, 1509.4] | 1966.7 | 1016.7 | 1790.0 |

- HL-Gauss > MSE: 3/3 seeds on every game, 12/12 pairs (training return) (`report.md` §1 item 1, §3 table).
- C51 > MSE: 0/3, 2/3, 0/3, 0/3 seeds (Breakout, Qbert, Seaquest, Asterix), 2/12 pairs (`report.md` §3 table).
- HL-Gauss vs C51: the report states no seed count. With 3 seeds the bracket is the seed range (`tables.md` header). The ranges do not overlap on any game, so HL-Gauss > C51 in every seed pairing on all four games (derived here). On the eval read, C51 is above HL-Gauss on Qbert (680.0 vs 578.3). The report says the Qbert eval read ranks arms poorly (ρ 0.55; `report.md` §5.2 footnote 1, §7).
- **Addendum correction**: the HL-Gauss > MSE result (12/12) depends on the learning rate. At MSE's lr (6.25e-5), HL-Gauss beats MSE in 5/12 pairs and is below MSE in 3/3 seeds on Qbert and Asterix. At 2.5e-4 it wins 12/12 (`addendum-2026-11-18.md` A4). C51 and HL-Gauss share lr 2.5e-4, so the HL-Gauss vs C51 comparison is not lr-confounded (`report.md` §2.1). C51 was not rerun at another lr (not reported).
- Agreement with the paper: "HL-Gauss > MSE" agrees on 4/4 games; "C51 > MSE" disagrees on Breakout, Seaquest, Asterix and is unclear on Qbert (`report.md` §6).

### C. Learning-curve shape statements

- Training is not finished at 5M frames: in 43 of 52 curves, the return over 4.4–5.0M frames exceeds the return over 3.4–4.0M frames by more than 5 % (`report.md` §3, "What the curves show").
- Breakout: every curve stays near random (about 2 points) for the first 0.8M frames; ε reaches 0.01 at 1.08M frames (`report.md` §3).
- Seaquest: `mse`, `qr` and every MSE-base PDC arm stay below 500; `twohot`, `hlgauss` and HL-Gauss-base PDC arms reach 980–2,240 over 4.4–5.0M frames (`report.md` §3).
- Asterix: `hlgauss` peaks at 3.8M frames (1,952), then falls to about 1,630 over 4.4–5.0M frames, so the arm order depends on the stop time (`report.md` §3).
- `pdc-mse-c51-base` is the lowest curve on all four games (`report.md` §3; Figure 5).
- No C51-specific curve-shape statement is made beyond its final position (not reported).

### D. Diagnostics reported

| diagnostic | result | citation |
|---|---|---|
| linear probes (ridge, R²) on 512-d features, 13 arms | reward 5 steps ahead tracks score on all 4 games with probe set v3 (ρ 0.65–0.97), but not on Qbert (0.50) or Seaquest (0.41) with set v2. Life loss 5 ahead tracks score on Breakout and Seaquest only. Long-horizon return probe (F1) does not track score on Breakout | `report.md` §5.2 |
| feature rank (srank, 99 % of singular-value sum; Kumar et al. 2021) | ρ with score: Breakout +0.08/+0.09; Qbert +0.66/+0.63; Seaquest +0.91/+0.86; Asterix +0.56/+0.52 (chance level). On Breakout, `mse` has the highest srank (415) | `report.md` §5.2 probe table, Fig. 7 notes |
| per-arm Breakout probes (set v2, mean of 3 seeds): F1 / reward-5 / life-5 / srank / dead-unit fraction | `hlgauss` 0.37 / 0.86 / 0.66 / 396 / 0.01; `c51` 0.38 / 0.75 / 0.52 / 341 / 0.02; `mse` 0.36 / 0.79 / 0.47 / 415 / 0.01 | `research-artifacts/FINDINGS.md` entry "2026-11-17 05:58 Breakout probes F1–F3" |
| value bias (prediction − realised discounted clipped return) | `pdc-mse-c51-base` overestimates on every seed and game (+2.6 to +9.7); all other arms −0.9 to +4.2 | `report.md` §5.2, Fig. 8 |
| cause of that bias | stopping level gradients at the trunk restores score and bias to `mse` level (Breakout only) | `addendum-2026-11-18.md` A2 |
| observability manipulation (HL-Gauss − MSE, training return) | Breakout: +35.1 (standard), +3.5 (stack 1), +53.1 (no sticky). Asterix: +193.9, +793.0, −175.9 (0/3). C51 was not in the manipulation table | `report.md` §5.2 |
| gradient norms, plasticity | not reported | — |

### E. PDC results and baselines

| item | value | citation |
|---|---|---|
| comparison setting | Step 2, 4 games, 5M frames, stack 4, sticky 0.25, 3 seeds, paired by seed; training return primary | `report.md` §2, §3; `tables.md` header |
| baselines | `mse` (PDC vs MSE and vs plain base arm); base-loss factor `pdc-hlg-*` vs `pdc-mse-*` | `report.md` §3, §6 R3, R6 |
| top IQM arms | `pdc-hlg-c51-rand` 0.143, `pdc-hlg-qr-rand` 0.135, `hlgauss` 0.133, `pdc-mse-qr-rand` 0.128 (CIs overlap); lowest `pdc-mse-c51-base` 0.019 | `numbers.json`; `report.md` §3 |
| HL-Gauss base vs MSE base | +1.28 HNS (12/12) Breakout, +0.040 (9/12) Qbert, +0.032 (12/12) Seaquest, +0.045 (8/12) Asterix | `report.md` §3 table |
| **addendum correction** to base factor | at HL-Gauss lr 23/24 pairs; at MSE lr 15/24 pairs; only Seaquest holds at both. All 12 C51 wins at MSE lr are against `pdc-mse-c51-base` | `addendum-2026-11-18.md` A6 |
| level loss depends on base | MSE base: QR levels beat C51 levels 24/24. HL-Gauss base: C51 levels beat QR levels 21/24 (Qbert 3/6) | `report.md` §3 |
| acting head | HL-Gauss base: random vs base head 16/24 (no clear effect). MSE base: 19/24, gain from C51 levels (12/12) | `report.md` §3 |
| best arm per game (training return) | Breakout `pdc-hlg-c51-rand` 64.7; Qbert `pdc-hlg-qr-rand` 1656.7; Seaquest `pdc-hlg-c51-base` 2316.6; Asterix `pdc-hlg-c51-rand` 1740.5 | `tables.md`; `report.md` §3 |
| PDC vs plain `c51` | not tabled as a comparison. Per-game means are in `tables.md` | — |

### F. Not available / uncertain (study 1)

- HL-Gauss vs C51 seed-pair counts: not stated; derived above from non-overlapping seed ranges.
- C51 at another learning rate: not run.
- Results beyond 5M frames: not run. All study-1 scores are early-training (`report.md` §7).
- Offline experiments: not run (owner amendment A2).
- Evaluation reads use 5 episodes; Qbert eval and training orders disagree (ρ 0.55).
- Hardware and CPU feature (`avx512f`) differ between some paired runs; noise was measured on Breakout only (`addendum-2026-11-18.md` A5).
- Gradient norms, plasticity, Huber loss: not measured.

## Verification (orchestrator, 2026-11-27)
- Study 1 values checked against the files: IQM arm range 0.128–0.143 and `pdc-mse-c51-base` 0.019 (report.md
  lines 174–175); HL-Gauss vs MSE 12/12 at lr 2.5e-4 and 5/12 at lr 6.25e-5 (addendum lines 85, 97); PDC base factor
  23/24 vs 15/24 (addendum lines 138–140); 5M frames, 3 seeds, training return over the last 10 % of frames (report.md
  lines 10, 46). All agree with the notes above.
- Paper, second independent read of arXiv 2403.03950 (HTML v1). Verbatim: 200M frames (§4.1); σ/ς = 0.75 (§3.1);
  sticky actions with 25 % probability (§5.2.1(b)); Fig. 15 caption says "HL-Gauss only outperforms MSE under
  deterministic dynamics", which contradicts the §5.2.1(b) text. From the appendix (read via summary, not verbatim):
  51 locations, [−10, 10], batch 32, update every 4 agent steps, n-step 1, target update 8,000 agent steps, replay 1M,
  27,000-step episode cap. Learning rates: DQN/MSE 6.25e-5; the 2.5e-4 row is attributed inconsistently to C51/Two-Hot
  or HL-Gauss by the two reads; study 1 used 2.5e-4 for both HL-Gauss and C51 "as in the paper" (addendum). Treat the
  per-critic paper learning rate as unverified. Frame skip and reward clipping: not stated in the text read.
- Per-game paper values above are plot readings (Fig. C.1) and are labelled as estimates; they are training curves.
