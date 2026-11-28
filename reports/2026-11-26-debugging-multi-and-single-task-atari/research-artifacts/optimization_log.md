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
| Asterix | 828.2 | 832.2 |
Updates/s = steps/s ÷ 4 (193–208). At ~790 steps/s a 10M-step run takes ≈ 3.5 h of training (evaluation runs in a
separate process). Same-node (babel-m5-16) reference repetition 1: 764.6 steps/s (Breakout c51).

## Measurements 11-27 23:40 – 11-28 00:42
### C4 deterministic kernels (babel-p9-24, Breakout c51, 280k–300k)
default 793.7 steps/s; `--xla_gpu_deterministic_ops=true` 679.1 (−14 %). **Rejected for production** (D9); kept for
bitwise tests.

### C1+C2 fused device path, first version (23:3x): rejected
One device call per step carrying the full learner state (~40 arrays) every step: 714 steps/s (babel-m5-16) vs reference
794 (babel-p9-24, different node). Restructured into three calls (write-only batched uploads; write + greedy action;
full update) — commit d76d549, equivalence tests pass.

### C1+C2 fused device path, restructured: same-node comparison (babel-m5-16, Breakout c51, 280k–300k)
| rep | reference | fused | conditions |
|---|---:|---:|---|
| 1 | 764.6 | 894.2 | test job 11304346 sharing the node (CPU contention) |
| 2 | 775.3 | 890.1 | same |
| 3 | 850.3 | 853.9 | node otherwise idle |
Reading: equal when uncontended; +16 % under CPU contention (fewer host copies/gathers per update). Production packs 2
learners + 2 evaluation workers per node, i.e. contended. **Adopted** (D11) with equivalence evidence
(`test_fastpath.py`: counters, replay metadata and frames identical; parameters within 1e-5 under deterministic kernels).

### Profile of the fused loop (cProfile, 10k steps at 280k, babel-m5-16)
train_and_act incl. device dispatch 4.56 s tottime; result wait (`int(a)`) 1.70 s; env.step 3.20 s (+ resize 0.56 s);
`np.roll` 0.65 s; prev-frame copy 0.17 s; replay sampling 0.14 s; normalizer 0.03 s.

### O1 in-place frame-stack shift: adopted
Replaces `np.roll` (≈65 µs/step) with an in-place slice shift; equality test `test_inplace_stack_shift_equals_roll`;
full suite passes (commit a4a8012 + cache fix 52a714b).

### C5 packing (babel-p9-24, fused, steady state 280k–300k; concurrent independent processes)
| learners per GPU | per-run steps/s | aggregate per GPU |
|---|---|---:|
| 1 | 854.1 | 854 |
| 2 | 828.0, 839.4 | 1,667 |
| 4 | 628.9, 637.6, 637.2, 664.9 | 2,569 |
**Decision D10:** 2 learners per GPU on the 8 general GPUs (16 runs at ~830 steps/s ≈ 3.4 h of training each). Four
per GPU would raise per-GPU throughput but slow each run by 25 % and leave 4 GPUs idle.

### Incident: compilation cache and determinism (00:40)
With a shared `JAX_COMPILATION_CACHE_DIR`, deterministic-mode tests reused non-deterministic executables (3 bitwise
tests failed with 6.5e-4 differences). Fix: separate cache directories per mode (env.sh, commit 52a714b); 6/6 rerun pass.

## Bottleneck list (prioritized; updated 00:45)
1. Device dispatch + synchronous greedy-action result: ≈ 0.6 ms/step (fused profile). Next: AOT-compiled callables,
   fewer pytree leaves per call, measure the pure dispatch floor.
2. Environment step ≈ 0.38 ms/step (ALE emulation dominates; resize 0.056 ms). Next: check thread affinity under packing.
3. Evaluation worker CPU competing with learners on the same node (to be measured in production system logs).

## Candidates (status)
- C1 GPU-resident replay frames: adopted with C2 (D11).
- C2 Fused device calls: adopted (D11).
- C3 Smaller action-dispatch path (device-resident stack, donate buffers). Pending.
- C4 Deterministic kernels: rejected for production (−14 %), D9.
- C5 Packing: 2 per GPU adopted (D10).
- C6 Diagnostic overhead (diag every 1,000 updates; heavy every 10,000): to be measured with diag disabled in a
  benchmark only.
- C7 Checkpoint cost (zstd chunk + generation write) and evaluation worker cost: to be measured.

## Production observations (deep review 1, 01:18)
- CPU model dominates speed: both Breakout s1 runs on babel-p5-32 (Xeon Silver 4314 @ 2.4 GHz) 639–642 steps/s; runs on
  AMD EPYC 9354 nodes 807–913 steps/s (attempt averages incl. warm-up). Candidate C8: add a CPU-feature constraint for
  any future (re)start (not applied to running jobs; requeueing to chase a faster node would cost queue time).
- GPU memory per packed job 36.9 / 46 GB; evaluation workers ~0.4 core each and keep pace.

## Production observations (deep review 2, 03:17)
Per-run 666–898 steps/s unchanged; GPU 36.8–36.9 / 46 GB, 44–46 % utilization; checkpoint 1.3–1.7 s each.
Rejected: migrating the two Breakout s1 runs off the slow babel-p5-32 (gain ~20 min < restart and requeue risk).
Remaining items (future restarts only): C8 EPYC preference, dispatch floor, final-evaluation vectorization.

## Final production summary (deep review 3, 05:17)
Training wall 11,208–14,911 s per run (liveness); 2,681–3,567 frames/s; 167–223 updates/s; checkpoints 51–80 s total
per run (<0.7 %); 0 restarts. Open candidates (C8 EPYC preference, dispatch floor, final-eval vectorization) cannot
affect this completed study; recorded as open for future studies (diminishing returns for ars).
