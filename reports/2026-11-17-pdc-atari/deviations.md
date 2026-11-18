# Deviations from the paper and from PROJECT.md

Final, 2026-11-18 (data as of 03:38). Companion to report.md. Each row gives what differs, why, and where it is recorded.

## From the paper's protocol

| # | Deviation | Reason | Effect on the results | Record |
|---|---|---|---|---|
| D1 | Scale: 5M frames (1.25M agent steps) per learner, 3 seeds, 4 games (Breakout, Qbert, Seaquest, Asterix). | Measured throughput; A3 deadlines. The lowest rung of PROJECT §6. | Scores are early-training scores. They do not compare with the paper's final scores. Rankings can change with more training. | DECISIONS 2026-11-17 00:20 |
| D2 | Online only. Offline steps (P2, P5) not run. | Owner amendment A2. | No offline result in this report. | DECISIONS 2026-11-16 22:49 |
| D3 | envpool resets with one no-op frame (noop_max = 1). Otherwise frames match Dopamine preprocessing exactly (Seaquest, Asterix) or on ≥ 99.6 % of steps (Breakout, Qbert). | envpool minimum. | Small change to the start-state distribution. Same for all arms. | DECISIONS 2026-11-17 00:30; results/pdc-envcheck/preproc.json |
| D4 | HL-Gauss target clipped to [−10, 10] before encoding (guard at ±11 only prevents 0/0). | The paper's edge-defined bins bias the mean inward near the support edge (mean 9.73 at y = 10). | No effect inside the reachable target range (\|y\| ≤ 10.71). | DECISIONS 2026-11-16 23:25 (O8); context/pdc-spec.md |
| D5 | The `rand` arm draws its acting head from base + 4 levels. | PROJECT §5 takes precedence over acx.py. | Defines the `-rand` arms. | DECISIONS 2026-11-16 23:05 |
| D6 | QR-DQN-1 settings: 200 quantiles, κ = 1, lr 5e-5, Adam ε 3.125e-4, 1-step targets. | Paper defaults for QR-DQN-1. | — | context/pdc-spec.md |
| D7 | Training uses the GPU default matmul precision (TF32). The stop-gradient test runs in full float32. | Speed. | Small numeric differences from a float32 run. Same for all arms. | DECISIONS 2026-11-16 23:25 |

## Step 3 (flow actor)

| # | Deviation | Reason | Effect | Record |
|---|---|---|---|---|
| D8 | Design A (actor and critic trained together) failed its pre-registered gate: Pong stayed at random at σ 0.5 and 1.0, and the actor froze (ratio deviation 0.0). The primary is Design B: a passenger flow actor trained by PPO on detached critic features. The Step 2 learner is unchanged. | Pre-registered fallback rule (PROJECT §4.2). | Step 3 measures how well a flow actor extracts a policy from each critic. It does not measure the critic's effect on a jointly trained actor. | DECISIONS 2026-11-17 02:35 and 02:55 |
| D9 | Flow actor (D-flow1): latent mean clipped to [−1, 1] at every Euler step; noise on every step including the last; log-probability over all K = 10 steps, normalised by K·A; bound loss β = 1.0 on the pre-clip mean; σ = 0.5. | Without these the actor collapsed to one action per state (gate run 11182680) or froze at the clip. | Differs from OGPO's flow policy. Recorded so the actor is not read as an OGPO replication. | DECISIONS 2026-11-17 01:04 and 02:35 |

## Design and analysis

| # | Deviation | Reason | Effect | Record |
|---|---|---|---|---|
| D10 | Confound C1: the learning rate follows the base loss (`mse` base: lr 6.25e-5, ε 1.5e-4; `hlg` base: lr 2.5e-4, ε 3.125e-4). | Paper tables B.1 and B.2; PROJECT §5. | The base-loss factor (hlg base vs mse base) mixes the loss and the learning rate. No lr-sensitivity run was done. | context/pdc-spec.md line 44–45 |
| D11 | Evaluation: ε 0.001, 5 episodes per read, with a step cap per read. 847 of 852 reads have 5 episodes; 5 reads have 3–4, all greedy reads of C51-level or c51 arms: 2 of the 780 Step 2 and Step 3 reads (Breakout Step 2, Seaquest Step 3) and 3 of the 72 manipulation reads (Breakout, 1-frame stack). Listed in FINDINGS 23:23. | Time per read. | Those 5 means use fewer episodes. No reported number changes. | FINDINGS 2026-11-17 23:23 |
| D12 | Second game for the frame-stack / sticky-action manipulation is Asterix. It was submitted late (22:33 EST, ledger), after the gap in the P4 minimum was found, and completed 2026-11-18 03:38. | P4 minimum asks for the manipulation on 2 games. | — | DECISIONS 2026-11-17 22:45 |
| D13 | The manipulation is stated on training return (last 10 %); the eval read is shown beside it in Figures 9–10 (7–8 before the A4 revision). This choice was made after the Asterix eval reads were seen. | Asterix eval reads (5 episodes) give per-seed HL-Gauss − MSE gaps from −500 to +570 in the standard condition; no condition passes the decision rule on eval. | Breakout: none (both scores 3/3 in every condition). Asterix: same sign of the mean gap on both scores in each condition; only training return passes the decision rule. | DECISIONS 2026-11-18 03:41 |

## Execution

| # | Deviation | Reason | Effect | Record |
|---|---|---|---|---|
| E1 | Mixed GPU hardware (L40S, L40, A6000, A100). | Slurm placement. | Arms of one seed share a process, so paired comparisons share hardware. Seeds can differ in hardware. Node per run: manifest.csv. | log 2026-11-17 14:22 |
| E2 | Runs of one game come from different jobs and commits. Step 2 training code is identical in d4591eb, 7eedb0f and 8d0355b (only pdc/probes.py differs). Seaquest s2 (Step 2, packed with Breakout Step 3 s2) and Asterix s2 (Step 2) ran in 33f1e9a; its diff (7eedb0f..33f1e9a) touches pdc/flow.py and pdc/probes.py, and in pdc/learner.py and pdc/train_online.py only `FlowPacked` and the flow/passenger branches, so the `dqn` path is unchanged (checked 2026-11-18 00:26). Step 3 training code is identical from 9054027 to 82f910a (only pdc/probes.py differs). | Lane packing. | None: the training code of each step is the same for all its runs. | DECISIONS 2026-11-17 08:44; `git diff --stat` 2026-11-18 00:26 |
| E3 | Probe jobs for Qbert, Seaquest and Asterix ran on a `general` GPU node with CPU forced (`CUDA_VISIBLE_DEVICES=` empty). | The CPU queue gave no start estimate. | None: same computation. | DECISIONS 2026-11-18 00:24 |
| E4 | Cancelled runs are not results: pdc-s3-gate2 (Design A gate, harvested as gate evidence only), pdc-canary-pong-s3, pdc-s3-gate, pdc-s2-sqax-c, pdc-s3-gate-g, pdc-s3-canary-b. | Replaced or redundant. | Excluded from every figure. Each has a manifest.csv row with `used` = no and the reason. | ae status; DECISIONS |
