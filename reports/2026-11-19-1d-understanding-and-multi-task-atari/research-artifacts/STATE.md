# STATE — pdc-study, study 2 (updated 2026-11-20 00:40 EST, review 1)

## Objective
Two programs, both answers by **Mon 2026-11-23 11:00 EST** (H1, project.md §0.1):
- Phase 1 (1-D sketch): does each critic head learn its state-wise return law (exact W1/W2)? Does the "explorer"
  reading of the professor's note do anything (tasks B, B2)? Due Sun 12:00 (G1).
- Phase 2 (Atari sketch, H1 scope): 26-game DrQ-ε+BRC agent, 6 anchors; lr grid (18 runs); finals 6 × 3 seeds at
  100k; horizon check; value bias; per-state W1/W2 diagnostic on the 6 grid networks. Due Mon 11:00.

## Established (code and infrastructure; no research result yet)
- Committed and verified by rerun on the standby: `pdc_wdist` (26 tests), `pdc_toy1d` chain + exact GT (32 tests;
  variant T judged on the bulk, 20/20 states pass), `pdc_toy1d.explore` (Part B; 47 tests; data-consistent oracle R14,
  m3 warm-up R15), `pdc_mta` learning core (anchors 1–6 vs a slow reference; 39/40, the failure is a contended GPU
  timing test), `pdc_mta.diag` (49 tests; ale-py equals envpool frame-for-frame).
- Throughput (L40S, shared, upper bounds): 178–192 ms/update for anchors 1–4, 333 (anchor 5), 510 (anchor 6) →
  100k steps ≈ 10 / 18.5 / 28 h. Compute-bound: packing will not help. Diagnostic ≈ 6–8k agent steps/s per job.
- First-study checkpoints deleted (15 GB); /data/user_data 164 / 500 GB. Tie-rule margin 0.0087 HNS.

## Uncertain
- Exact throughput on an idle GPU and with the per-head feature-gradient metric off; the canary decides.
- Whether the GPU budget fits: grid at 50k ≈ 130 GPU-h + finals ≈ 260 + diagnostic ≈ 30, against ≈ 460 general
  GPU-h from Fri 20:00 to Mon 06:00. Preempt GPUs (984 pending at 00:37) would make it comfortable.
- Part B: prediction B4 is likely to fail for a mechanical reason (Q⁰ lock-in on the safe path), seen in smoke runs.

## Decisions (and why) — DECISIONS.md
- H1 fallback "grid at 50k" applied provisionally from the benchmark; the canary confirms or reverses it.
- Coding agents work in worktrees from now on; submissions only from a clean tree (guard kept).

## Blockers
None. Waiting on two coding agents (Phase 2 loop; Phase 1 Part A learners).

## Next actions
1. Verify and commit the loop (envs/replay/train) and Part A learners; integrate `adapter.load_run`.
2. Profile anchors 5–6 (why 510 ms), re-benchmark on an idle GPU; then the 6 canaries (M2 inputs) and audits 1–3.
3. Submit Phase 1 Part A (tabular, 5 variants) and Part B as pinned CPU jobs once the tree is clean.
