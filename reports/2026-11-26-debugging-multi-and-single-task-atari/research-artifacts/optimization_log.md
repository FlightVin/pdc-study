# ARS optimization log

Purpose: record every performance hypothesis, measurement and decision (project.md §12). Benchmarks are labelled
tests, not production results. Unless stated: NVIDIA L40S (general), one learner process, `scripts/ars/bench.py`,
end-to-end agent steps/s including all required per-step work (diagnostics every 1,000 updates included), no
checkpoints during the window.

## Reference path (commit of 2026-11-27 23:20, `src/atari_rescale` as first validated)
Host numpy replay; per-step jitted greedy action (synchronous); one jitted update every 4 steps on a host-gathered
batch; JAX default (non-deterministic) GPU kernels.

| date | tag | game/method | window | steps/s | updates/s | notes |
|---|---|---|---|---:|---:|---|
| 11-27 23:21 | ref | Breakout c51 | 24k–36k (eps 0.9→0.86) | 1,049 | 262 | few greedy actions |
| 11-27 23:21 | ref | Breakout hlgauss | 24k–36k | 1,115 | 279 | |
| 11-27 23:22 | ref-profile | Breakout c51 | 24k–32k, synchronized timers | 977 | 244 | breakdown below |

Synchronized phase breakdown (ref-profile, µs per call): env.step 378 (×8,000); train_step 1,233 (×2,000, includes H2D
of the 32×2 stacked states); replay.gather 663 (×2,000); replay.sample_indices 56; q_values 308 (×246 greedy calls);
replay.add 3.7; normalizer.observe 1.6.

### Reference steady state (11-27 23:28–00:03; warm-up 280k steps, measured 280k–300k, eps 0.01; babel-p9-24)
| game | c51 steps/s | hlgauss steps/s |
|---|---:|---:|
| Breakout | 793.7 | 773.1 |
| Qbert | 784.4 | 832.7 |
| Seaquest | 792.1 | 782.7 |
| Asterix | 828.2 | (pending) |
Updates/s = steps/s ÷ 4 (193–208). At ~790 steps/s a 10M-step run takes ≈ 3.5 h of training (evaluation runs in a
separate process). Same-node (babel-m5-16) reference repetition 1: 764.6 steps/s (Breakout c51).

## Bottleneck list (prioritized, 23:26)
1. Learner update (1.23 ms) + host gather (0.66 ms) per 4 steps ≈ 0.47 ms/step.
2. Environment step 0.38 ms/step (ALE 4 frames + grayscale + INTER_AREA resize).
3. Greedy action dispatch 0.31 ms per greedy step; at eps 0.01 this is every step.
4. Expected steady state ≈ 1.2 ms/step ≈ 850 steps/s → about 3.3 h per 10M-step run (to be measured).

## Candidates (status)
- C1 GPU-resident replay frames (device gather; upload one frame per step). Pending.
- C2 Fuse "update then greedy action of the next state" into one device call on update steps. Pending.
- C3 Smaller action-dispatch path (device-resident stack, donate buffers). Pending.
- C4 Deterministic GPU kernels (`--xla_gpu_deterministic_ops=true`): cost to be measured; needed for bitwise
  reproducibility tests. Pending.
- C5 Packing 2–4 runs per GPU (independent processes). Pending (needs CPU/GPU measurement).
- C6 Diagnostic overhead (diag every 1,000 updates; heavy every 10,000): to be measured with diag disabled in a
  benchmark only.
- C7 Checkpoint cost (zstd chunk + generation write) and evaluation worker cost: to be measured.
