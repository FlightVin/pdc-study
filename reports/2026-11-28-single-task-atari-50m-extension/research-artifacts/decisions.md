# ARX decisions (ARS 50M extension)

Dated decisions with their reason. Times EST, from `date`. Decisions D1–D17 of the completed 10M study are in
`../../2026-11-26-debugging-multi-and-single-task-atari/research-artifacts/decisions.md` and still apply unless
changed here.

## D-X1 2026-11-28 (recorded 09:35) — Identity, layout, run ids
Study id `arx`. Report directory `reports/2026-11-28-single-task-atari-50m-extension/`. Data root
`/data/user_data/vineethb/pdc-study/arx/runs/`. Plain runs keep the completed study's run ids
(`ars-<method>-<game>-s<seed>`), so each continuation's identity is unchanged; LayerNorm runs are
`ars-<method>-ln-<game>-s<seed>` (amendment §8). Harness expids will use the prefix `arx-`. Code stays in
`src/atari_rescale/`.

## D-X2 2026-11-28 (recorded 09:35) — Milestone protection and continuation seeding
- Before seeding: stat manifest of all 3,532 milestone files (26.2 GB; path, size, mtime_ns, inode), digest
  bfbf7b13…6be4, at `arx/milestone/ars-runs-stat-before.json`. The final audit re-checks it.
- Seeding (`scripts/ars/seed_continuation.py`): copy the verified `gen-0010000000` into the extension directory (sha256
  checked), hard-link the 4 live replay chunks (chunks are written once by atomic rename and never modified;
  retention in the extension directory removes only its own links), copy metric logs and config.json
  (`config-10m.json`), copy the common probe, write `CONTINUATION.json` (source path, generation, COMPLETE sha256,
  old and new hashes, chunk inodes). Done for all 16 runs; a second pass verified each record.
- After seeding (before 09:35): `chmod -R a-w` on `ars/runs` (0 writable entries afterwards; a test write was refused). The venv and JAX
  caches under `ars/` stay writable; they are not milestone results.

## D-X3 2026-11-28 (recorded 09:35) — Model-file retention (storage)
Measured: 177 GB free of the 500 GB quota (`df` on standby 11309136, between 08:57 and 09:22). Keeping every 250K model for all runs to 50M needs about
550 GB. Rule (`src/atari_rescale/retention.py`), applied by the evaluation worker only after a model's probe and all
of its evaluations are written: keep the 10M and 50M models in full; rewrite other 1M multiples online-only; delete
the remaining 250K models. Evaluations, probes, metrics and training checkpoints are never thinned. Projected peak
use is about 120 GB plus checkpoints for 96 runs; disk headroom is a standing hourly-review item.

## D-X4 2026-11-28 (recorded 09:35) — Restore memory fix (found by real-data validation)
Three packed continuations restoring at once ran out of GPU memory: `FusedRun` held its initial 7 GB zero replay
buffer while uploading the restored 7 GB buffer. Fix: delete the old device buffer before `device_put`
(`fastpath.frames_restored`). Behavior-neutral (same array contents). The rerun passed (D-X2 validation).

## D-X5 2026-11-28 (recorded 09:35) — Seed-3 cancellation (scope amendment §2)
Reconciled at 09:32 (`date`): `squeue -u vineethb` showed only standbys 11309136 and 11309137; the harness ledger has 0
extension rows and no extension recipes exist. No seed-3 job, process or artifact ever existed. Seed 3 was
removed from `config.SEEDS` (the only matrix generator; recipes and the manifest derive from it). Cancelled job ids:
none. Seed-3 compute consumed: 0 GPU-h.

## D-X6 2026-11-28 (recorded 09:35) — Architecture condition in the configuration
`Config.arch` ∈ {plain, layernorm}. Plain configurations omit `arch` from the hashed dictionary, so plain hashes,
run ids and continuation records are unchanged. LayerNorm hashes include it, so a plain checkpoint can never pass
the hash check of a LayerNorm run (and the parameter trees differ). `is_continuation` requires `arch == plain`.

## D-X7 2026-11-28 (recorded 09:35) — Horizon migration design
A checkpoint with a different hash loads only through `migration.check` (16 continuations, stored hash ==
recomputed legacy 10M hash, exactly 10M steps, legacy schema, matching CONTINUATION.json). The 10M stop had stored
the last transition and run its train-check but not selected the next action; all 16 milestone checkpoints have an
episode in progress, so each continuation first selects that action with the restored online network and act RNG,
exactly as the uninterrupted loop would. New checkpoints record `pending_after_horizon` and `horizon` explicitly.
Validation: bitwise-equal continuation vs an uninterrupted run (ref and fused paths; mid-episode and
episode-end cuts), and a 100K-step continuation of 3 real milestone runs (updates +25,000 each, migration and
continuation events logged once, restarts 0).

## D-X8 2026-11-28 (recorded 09:35) — wall_train_s fix (D15)
`counters.wall_train_s` now accumulates the training loop's wall time (including checkpoint writes; `wall_ckpt_s`
reports those separately). It is informational and never read by learning. For continuations it starts at 0 at 10M
(the completed study never filled it).

## D-X9 2026-11-28 (recorded 10:05) — Production job layout (scripts/ars/make_recipes_arx.py)
32 jobs, 3 runs per GPU (one learner process + evaluation worker per run), so all 96 runs can run at once on the
8 general + 24 preempt GPUs. General (8 jobs, non-preemptible, 48 h): per original game and seed, the plain c51 and
hlgauss continuations plus plain c51 on the paired new game; these contain only validated run families and launch
first. Preempt (24 jobs, 7-day wall, any GPU with ≥ 48 GB via `constraint=VRAM_48GB|VRAM_80GB|VRAM_96GB|VRAM_141GB`):
8 plain jobs (hlgauss + pdc on a new game, pdc on its paired original game) and 16 LayerNorm jobs (c51, hlgauss, pdc
of one game and seed). Pairs: Breakout–Pong, Qbert–SpaceInvaders, Seaquest–MsPacman, Asterix–Frostbite. The
generator asserts that the layout covers the 96 cells exactly once and only seeds 1–2. Measured basis: 3 packed
continuations ran at 658–687 steps/s per run on one L40S (D-X2 validation). PDC and LayerNorm throughput will be
measured before their launch; the layout is revisited if packing 3 per GPU proves slower overall.

## D-X10 2026-11-28 (recorded 10:05) — Owner-directed deletion of three directories
Owner instruction (2026-11-28, after 09:58): keep retention rule D-X3, and delete (1) `pdc-study/study2/pmt/ckpt`,
(2) `arnav/`, (3) `qis/` from `/data/user_data/vineethb`. Before deletion (09:58): each path verified as a
directory owned by vineethb; only standbys 11309136/11309137 were running; full listings (size, path) saved to
`/data/user_data/vineethb/pdc-study/deletion-records-20261128/` (study2 ckpt: 965 entries, 145.8 GB apparent;
arnav: 165,416 entries, 135.2 GB; qis: 161,093 entries, 22.1 GB). Deleted with `rm -rf --` on the three literal
paths (no globs). After (10:04): all three absent; `df` 60 GB used, 441 GB free (was 326 GB used). Untouched and
verified: the rest of `study2` (p1d, pmt/{diag,qa,follow,...}, wandb, venv2-freeze.txt), `ars/runs` (still read-only),
`arx`, `envs`, `.cache`, `robomimic`, venvs.
10:07: the deletion-record directory `pdc-study/deletion-records-20261128/` (3 listing files, 3.4 MB) was deleted on
the owner's instruction; the entry counts and sizes above remain the record.

## D-X11 2026-11-28 (recorded 10:33) — Probe builder restricted to the plain c51 seed-1 run
The common per-game probe (completed study D7) was built by "the c51 seed-1 run" at 250K. With two architectures,
both plain and LayerNorm c51 seed 1 qualified and could race on the same file (check-then-write), so workers could
read different probes. Now only the plain c51 seed-1 run builds it (train.py); original-game probes are the
completed study's files (copied, sha256-checked); new-game probes come from the plain c51 seed-1 runs, which are in
the general jobs. Test: test_only_plain_c51_seed1_builds_probe.

## D-X12 2026-11-28 (recorded 10:33) — Code freeze and release order
Production code: commit a017c94 (134 tests PASS, deterministic kernels, standby 11309137, 10:29). Submission commit
b2c7cec adds only run_manifest.json. Release order: (1) canary general job arx-gen-breakout-s1 (11309985; two
continuations + one fresh plain c51 run), checked for first training metrics before the other 7 general jobs;
(2) real interruption/resume test arx-test-pack-resume (11309984, preempt; plain pdc, layernorm c51, layernorm pdc);
(3) PDC and LayerNorm production after the resume test and the benchmark (Pass 3–4), with one canary per family.
Standby 11309136 cancelled 10:32 to free a general GPU; 11309137 runs the benchmark and is cancelled after it.

## D-X13 2026-11-28 (recorded 10:45) — Packed GPU memory policy (incident I-X1)
Incident I-X1: canary 11309985 (arx-gen-breakout-s1) FAILED at 10:41:09 after 494 s. The hlgauss-breakout-s1
evaluation worker ran out of GPU memory computing the 10.25M probe (jax RESOURCE_EXHAUSTED in jit_relu); run_pack
then stopped the job; all three trainers received SIGTERM and wrote signal checkpoints (c51-breakout-s1 at
10,248,582; hlgauss-breakout-s1 at 10,262,435; c51-pong-s1 at 327,087), so no training state was lost. Cause: with
preallocation off, each of the 6 JAX processes (3 trainers + 3 workers) may grow its cache to 75 % of the GPU. The
benchmark (120K steps) never reached a probe, so it did not exercise this. Also a process error: the other 7 general
jobs were released at 10:40 from a metrics check of a canary that had run only about 7 minutes and had not yet
passed its first probe; 4 of them were still pending and were held (after 10:43:53), 3 had started (11310035/37/38).
Fix (allocator settings only; numerics unchanged): trainers XLA_PYTHON_CLIENT_MEM_FRACTION=0.25; evaluation workers
XLA_PYTHON_CLIENT_ALLOCATOR=platform (scripts/ars/run_pack.py). Canary rule tightened: release the remaining jobs only
after the canary has passed its first probe and first evaluation point after (re)start and the job is still RUNNING.

## D-X14 2026-11-28 (recorded 11:00) — Two sequential phases (owner instruction received before 10:50)
Phase 1 = Breakout, Qbert, Seaquest, Asterix: 3 methods × 2 architectures × seeds 1–2 = 48 runs to 50M, then an
audited interim report labelled as the original-four-game subset. Phase 2 = Pong, SpaceInvaders, MsPacman, Frostbite
(48 runs), launched automatically once the interim report is pushed. Layout (scripts/ars/make_recipes_arx.py): per
phase, 8 general jobs `arx-p<N>-plain-<game>-s<seed>` (plain c51, hlgauss, pdc; in phase 1 c51/hlgauss are the
continuations) and 8 preempt jobs `arx-p<N>-ln-<game>-s<seed>` (layernorm c51, hlgauss, pdc); jobs never mix phases.
The mixed-game layout D-X9 is superseded (its recipes are archived in exp/superseded-mixed-layout/).
Pausing the already-started new-game runs (10:50:27): `ae slurm cancel` of the 4 running mixed jobs (11310076,
11310035, 11310037, 11310038), the 4 held ones (11310040/45/47/61) and the pending resume test 11310079. Result (read
10:50:39): only 7 of the 20 started runs had a checkpoint newer than their start point (I-X2 below); progress since
each run's last verified checkpoint was lost (at most about 250K steps per run). Phase-2 runs keep their checkpoints:
c51-pong-s1 at 327,087; c51-pong-s2 at 250,000; c51-spaceinvaders-s2 at 250,000. c51-spaceinvaders-s1 reached 221,036
without a checkpoint; it restarts from scratch in phase 2 and its old outputs are quarantined (D-X15).

## D-X15 2026-11-28 (recorded 11:00) — Incident I-X2: killed processes and stale outputs; quarantine on restart
Finding: on Babel a job's processes are SIGKILLed about 1 s after SIGTERM (measured in the harness preamble notes) and
the preempt partition has GraceTime=0 (`scontrol show partition preempt`, read between 10:50 and 10:52). A cancelled
or preempted run therefore usually ends WITHOUT a signal checkpoint and restarts from its last scheduled generation
(at most 250K steps or 30 min old), as D8 anticipated. Two consequences were unhandled: (a) outputs written after that
generation (models, evaluations, probes, TRAIN_DONE/EVAL_DONE) would survive, and the evaluation worker skips steps
whose output exists, so stale results could be credited to the restarted lineage; (b) a run killed before its first
checkpoint restarted from scratch and appended to its old metric logs. The completed 10M study had 0 restarts and is
unaffected. Fix: src/atari_rescale/recovery.py moves such outputs (never deletes) into <run>/discarded/<time>-from-<E>/
with a manifest and appends to <run>/recovery.jsonl. run_pack calls it for each run before starting any process of
that run; Run.run calls it again before restore (idempotent). It refuses to act inside ars/runs. Tests:
test_quarantine_outputs_beyond_restore_point, test_quarantine_without_checkpoint_restarts_clean,
test_quarantine_refuses_milestone_tree. Graceful pause procedure from now on: send USR1 to the batch shell (the
preemption-notice path: signal checkpoints, exit 143, self-requeue), then cancel the requeued pending job. A plain
`scancel` is not graceful on Babel.

## D-X16 2026-11-28 (recorded 11:00) — Independent audits (owner instruction received between 10:50 and 10:52)
Independent audit subagents review algorithm correctness, experimental fidelity, checkpoint/resume/recovery,
diagnostics and analysis, with read access to the code, configurations, tests and artifacts. They never submit,
cancel or modify jobs. Each finding and its resolution is recorded in audits/; disagreements stay visible. An
auditor's approval is not evidence; every claim must still cite code, configs, tests, logs, checkpoints or outputs.

## D-X17 2026-11-28 (recorded 11:49) — Incident I-X3: trainer OOM copying a replay chunk; block-wise copy
Canary 11310211 (arx-p1-plain-breakout-s1, commit 2982291) FAILED at 11:33:02: both continuation trainers raised
RESOURCE_EXHAUSTED allocating 1.65 GiB (`jit_broadcast_in_dim`) while copying a 250K-frame replay chunk (250,000 ×
84 × 84 bytes = 1.64 GiB) from the GPU for their 11M checkpoint, under the 25 % per-trainer cap (D-X13; 11.11 GiB).
Earlier checkpoints (10.5M, 10.75M) had succeeded; the training step's workspace and allocator fragmentation
consumed the remaining margin. The continuations restart from gen-0010750000 (progress 10.75M→about 11.0M lost);
pdc-breakout-s1 stopped through the normal SIGTERM path. Fix (checkpoint.write_chunk): copy the chunk in blocks of
16,384 frames (about 115 MB); the written bytes are identical. Measured under the production cap (GPU standby
11310302, 6 repetitions each): peak 8.21 GiB with the old one-array copy vs 6.68 GiB with blocks (replay alone
6.57 GiB). Checkpoint/resume/continuation/quarantine tests: 21 passed (11:49:21). Hard-requeue real test (job
11310298, pre-fix commit 7c6f5fb) PASSED at 11:43:43: restore from the 500K generations after a kill without a
checkpoint, contiguous episode records, strictly increasing diagnostic update counts.

## D-X18 2026-11-28 (recorded 13:05) — Four trainers per GPU measured and rejected; layernorm released to preempt
Owner instruction (about 12:40): maximize useful compute; run the production-commit resume test inside a general
allocation; benchmark a 4th trainer; repack only if Phase 1 finishes sooner.
Benchmark (BENCHMARK, not production; inside general job 11310752 on babel-u5-24; monitor every 2 s, liveness every
30 s; data `arx-validation/bench4/monitor.jsonl`): 4th process = run_pack with one layernorm PDC run (production code
9f964b6, trainer cap 0.18), covering its step-0 evaluations and probe, 250K checkpoint, signal stop, restarts.
| window | production runs (steps/s each) | 4th trainer | total per GPU | GPU util mean / max | GPU mem max | host RSS max |
|---|---|---|---|---|---|---|
| baseline, 3 runs (225 s) | 751 / 763 / 681 | — | 2,195 | 73 % / 77 % | 30,821 MiB | 11.6 GiB |
| steady, 4 runs (216 s, after last restart) | 472 / 471 / 467 | 480 | 1,890 | 90 % / 95 % | 41,036 MiB | 15.2 GiB |
| all 4-run segments (853 s) | 477 / 479 / 475 | 429 | 1,860 | 87 % / 98 % | 41,062 MiB | 18.8 GiB |
Result: a 4th trainer cuts each production run by about 37 % and total throughput per GPU by 14 %; GPU memory rises
to 41 of 46 GB. The apparent headroom (about 25 % GPU utilization, 15 GB memory, idle CPU) is not usable: training
is bound by per-step GPU interleaving across processes, not by free memory or cores. Repacking would delay Phase 1,
so the 3-per-GPU layout stays (make_recipes_arx.py DENSE_P1 = False; the dense variant is kept for reference).
Resume test at the production code inside the general allocation (same benchmark run): SIGTERM to run_pack →
signal checkpoint at 259,864, trainer exit 143; relaunch restored 259,864; SIGKILL of the whole process group at
300,133 (no checkpoint) → relaunch restored 259,864 again and finished at 420,000; episodes contiguous (1,257),
diagnostic update counts strictly increasing, locks reacquired after the kill. PASS. This, with the layernorm c51/pdc
runs of the earlier real-job resume test (11310298), serves as the layernorm family canary evidence (production
configuration and code paths: training, probes, evaluations, checkpoints, restores). The preempt resume-test job
11310676 was cancelled while pending (no longer the gate; it would have taken a preempt GPU from production).
Placement: phase-1 plain (24 runs) on the 8 general GPUs; phase-1 layernorm (24 runs) submitted as 8 preempt jobs.
Remaining idle capacity: none on general (8/8 GPUs, 3 runs each, measured optimum among 2–4 per GPU); preempt GPUs
idle for us only because the queue has not started our jobs (blocker: queue priority). Rebalancing rule: when
general GPUs free (phase-1 plain completes, Sunday morning by estimate), any phase-1 layernorm job still pending on
preempt is moved to general (`ae slurm hold/update Partition=general QOS=normal/release`).

## D-X19 2026-11-28 (recorded 13:13) — Upper-tail behavior amendment: review, holds, layout, code version
Three-pass review before any edit: audits/2026-11-28-upper-tail-amendment-three-pass-review.md (P1–P3).
- 13:08: the 8 phase-1 layernorm control jobs (11311213, 11311234–40, 11311242; never started) were HELD so these
  controls record the amendment's new diagnostics (coverage proxy, discovery measures, behavior probes) identically
  from step 0; they are resubmitted at the new code once its gates pass.
- Configuration: `behavior` ∈ {mean, upper_tail}, `ut_beta` 1.0, `ut_rho` 0.5, `pdc_behavior_level` 4, hashed only for
  upper-tail runs, so all 96 control hashes and ids are unchanged. 160 production cells (test_scope_matrix).
- Layout (make_recipes_arx.py): per phase, 8 general plain-control jobs (3 runs), 8 preempt layernorm-control jobs
  (3 runs), 16 preempt upper-tail jobs `arx-p<N>-ut-<plain|ln>-<game>-s<seed>` (c51-ut + pdc-ut, 2 runs) = 24 preempt
  GPUs, the full preempt allocation; 64 recipes, 160 runs. Rebalancing to general as general GPUs free (D-X18 rule).
- Code version: after the implementation passes its gates and the three independent audits, the running plain
  controls move to the new code by the graceful USR1 procedure (D-X15), so that all phase-1 runs share one version and
  controls record behavior probes and the coverage proxy. Disclosed limitation: their coverage proxy starts at that
  restart (plain continuations have no 0–10M history in any case; plain PDC controls miss their first ~3M steps);
  comparisons of discovery use matched windows only.
- Reviews re-created for the amendment: 81ab3210 (hourly), 19ce6bba (deep); old 6b134ce6 and e44b5e0c deleted (no
  duplicates). The deep review's 13:47 slot is skipped by the re-creation (next 14:53): gap G2, disclosed.
- External certification: will be requested with an external-review package; marked PENDING until real reviews arrive.

## D-X20 2026-11-28 (recorded 16:35) — Coverage proxy revised before any comparative result (P3.3 → width 8)
The proxy pre-registered at 13:20 (7×7 grid of 12×12 blocks, floor(mean/32)) is near-degenerate on uniform-random
play (implementation subagent, then confirmed by the orchestrator between 16:28 and 16:35 on CPU standby 11309978; 20,000 random
steps per game, sticky 0.25; script scratchpad/covcand.py, covcand2.py). Distinct keys at 20K steps:
| candidate | Breakout | Qbert | Seaquest | Asterix | Pong | SpaceInvaders | MsPacman | Frostbite |
|---|---|---|---|---|---|---|---|---|
| A 7×7, /32 (pre-registered) | 8 | 25 | 158 | 140 | 24 | 2 | 414 | 347 |
| E 12×12, /32 | 92 | 1,374 | 3,304 | 9,316 | 2,204 | 28 | 6,619 | 3,342 |
| G 7×7, /16 | 21 | 567 | 343 | 6,649 | 47 | 492 | 2,104 | 1,353 |
| **F 7×7, /8 (adopted)** | **408** | **2,422** | **4,858** | **9,194** | **3,970** | **3,835** | **10,279** | **4,399** |
| B 12×12, /16 | 1,125 | 3,734 | 11,139 | 11,988 | 4,592 | 2,897 | 12,767 | 6,146 |
| C 12×12, /8 | 2,480 | 6,702 | 14,058 | 12,361 | 15,310 | 7,318 | 13,538 | 9,056 |
| D 21×21, /32 | 1,719 | 5,583 | 11,880 | 12,524 | 14,120 | 4,906 | 12,924 | 6,317 |
Choice: F (7×7 grid of 12×12 blocks, floor(mean/8), 32 levels; exact 49-byte keys) — the coarsest candidate that is
informative in all 8 games; finer candidates make up to 70–77 % of random frames unique, which would make the key
set (and trainer memory) grow nearly with the step count over 50M steps. The choice used only random-policy data:
no upper-tail run and no control coverage data existed (the proxy code was not yet deployed). Code:
stats.COVERAGE_LEVEL_WIDTH 32 → 8; test updated (boundaries at block sum 8 × 144). The proxy remains labelled a
proxy; it does not by itself establish useful exploration.

## D-X21 2026-11-28 (recorded 16:47) — Upper-tail audits UT-M/UT-I/UT-F: findings and resolutions; release blocked
Reports: audits/2026-11-28-audit-UT-{M-math,I-implementation,F-fidelity}.md; resolutions:
audits/2026-11-28-upper-tail-audits-resolution.md. Release of upper-tail runs and the layernorm controls stays
blocked until the fixes are implemented and tested, the pinned suite passes, and the manifest (160) is regenerated.
Corrections to D-X19 (audit UT-F F1): the running plain controls' cumulative coverage and first-reward measures start at
their restart onto the amendment code and are NOT comparable with their upper-tail pairs in any window; the plain-arm
coverage comparison uses only the history-independent per-window distinct count (analysis_plan.md §3). D-X19's "~3M
missed steps" was stale: at 16:41 plain PDC controls were at ~11.5M and continuations at ~22M (+~2.5M per hour).
Held layernorm jobs (pinned to 125de74) will be CANCELLED by job id and resubmitted at the release commit (F15).

## D-X22 2026-11-28 (recorded 17:20) — Upper-tail release steps at code 31c5b70 (submission commit 114d790)
Evidence for release: all §12 gates PASS on CPU (validation.md upper-tail pass; results/tests/ut_batches_31c5b70_cpu.log),
including the bitwise control regression against pre-amendment code 908baec; audit fixes implemented (resolution
table); manifest 160 (31c5b70; all 64 upper-tail init digests equal their controls'). Pinned full CPU suite 11313892
queued (its result is recorded when available; a failure pauses affected work). GPU-kernel runs of the gates: not
possible yet (no GPU standby has started all afternoon); the first upper-tail canary provides GPU evidence.
- 17:16:58: held layernorm jobs (125de74) cancelled by id; 8 layernorm control jobs resubmitted at 114d790
  (11313906/07/11/21/23/24/26/28, preempt). Layernorm family canary evidence: D-X18.
- Upper-tail canary arx-p1-ut-plain-breakout-s1 (11313929, preempt) submitted; the other 15 phase-1 upper-tail jobs
  follow its first checkpoint, probe, evaluation, coverage record and behavior counters.
- Control move canary: 17:19:27 USR1 to 11310660 (arx-p1-plain-breakout-s1); all 3 trainers wrote signal checkpoints
  at their exact live steps (23,500,353 / 23,557,367 / 13,041,141); requeued job cancelled; resubmitted as 11313936 at
  114d790. The other 7 plain jobs move after this one's restart and first coverage records are verified.

## D-X23 2026-11-28 (recorded 17:35) — Controls moved to the amendment code; incident I-X4 (general GPUs lost to the queue)
Move canary verified at 17:27:48 (arx-p1-plain-breakout-s1, 11313936): code_segments.jsonl records 114d790 at each
run's exact restore step; `diagnostics_started` events (behavior counters, coverage, first-reward events); first
coverage records at 23.75M / 13.25M with the width-8 hashed label (key `proxy`) and the first window flagged
incomplete; random-branch share 0.97 % (= ε 0.01); model metadata `behavior: mean` and the new commit. Then the other
7 plain jobs were moved 17:28–17:32 (USR1 → all 21 trainers exit 143 with signal checkpoints → requeued jobs cancelled
→ resubmitted at 9b988e0, documentation-only after 114d790; code = 31c5b70): new jobs 11314013/33/41/46/51/57/65.
Incident I-X4: after the moves, other users' jobs took freed L40S GPUs; at 17:35 three moved jobs
(arx-p1-plain-seaquest-s2, -asterix-s1, -asterix-s2) were PENDING (Resources; 279 general jobs pending). Their state is
safe (signal checkpoints at their live steps); they resume when general GPUs free. Lesson: on a contended partition a
job-by-job resubmission can lose the slot; future code moves of running jobs should be avoided unless needed for
validity, or done by in-place requeue (same commit) only.

## I-X5 — no W&B logging in ars/arx (owner flagged 2026-11-28 ~19:50; recorded 20:01 from `date`)
Fact: `src/atari_rescale` (the 10M study's fresh implementation, reused by the extension) has no W&B logging. The
earlier studies logged online through `src/pdc_mta` (study 3 handover: forge.coreweave.com/wandb/RL-experiments/
pdc-study, group `dms`). Cause: the 10M study had to be written without pdc_mta, and its W&B logging lived only in
pdc_mta. Neither the 10M project.md nor the extension's planning listed W&B as a required output. I did not carry
the convention over and did not flag the gap at planning, in the 10M study or in this extension. Babel already holds
W&B credentials for api.wandb.ai and api.forge.coreweave.com (~/.netrc, host names only checked).
Plan (approved by the owner ~20:05; DONE for phase 1 at 20:58, see deep review 5): a fresh sidecar uploader (no pdc_mta code; CPU job) that reads each run's JSONL files
and logs them to W&B (one W&B run per run id; step = env steps; group `arx`), including a backfill of history and the
milestone's 0–10M part for continuations. Training code and running jobs stay unchanged. Open item until done.
Status 20:58: scripts/ars/wandb_sync.py (17e74a4); 24 phase-1 runs uploaded and checked independently (canary
39/39 evaluation points, 7,495/7,495 losses, no duplicate steps); recurring job arx-wandb-sync 11316133 pending on
preempt_cpu_qos. Measured W&B semantics: resume overwrites re-sent steps in place (docstring corrected).

## I-X6 — pinned CPU suite: 4 control-regression failures caused by CPU hardware, not by code (recorded 23:16)
Evidence: arx-test-suite-cpu 11313892 (31c5b70, babel-n5-20, no AVX-512) ended FAILED at 23:08: 217 passed, 4 failed,
all in test_control_trajectories_equal_pre_amendment_code
(results/tests/suite_31c5b70_cpu_babel-n5-20_11313892.txt). In each case the 9 discrete fields matched the 908baec
fixture: replay actions, rewards and flags; act and replay RNG states; counters; normalizer; record count. Only the
floating-point fields differed: online, target and Adam parameters, and train_diag.
Cause: the fixture was made on babel-y5-16 (INTEL XEON GOLD 6530, AVX-512); XLA:CPU code depends on the host
instruction set. The fixture key (backend, jax, jaxlib) did not include the CPU model.
Discriminating test (standby 11315270, babel-v5-32, AMD EPYC 7763, 23:10–23:13): the same driver on the 908baec tree
and on the 31c5b70 tree gave identical digests in all 4 cases, all fields. Both differed from the y5-16 fixture in
exactly the 4 floating-point fields. So the amendment left control trajectories bitwise unchanged on that node.
Fix (9739504, tests only): the fixture is keyed by CPU model and holds both entries; other models skip. Result: 4/4
pass on babel-v5-32 and 4/4 on babel-y5-16
(results/tests/control_regression_9739504_two_cpu_models.txt). No production code or run is affected. The CPU suite
is otherwise 217/221 at 31c5b70; the 2 known LayerNorm-PDC CPU tolerance failures did not occur on this node.

## I-X7 — W&B uploader stopped one checkpoint short of 50M on finished runs (recorded 2026-11-29 04:50)
Symptom: the first 9 runs finished at 50M between ≈ 03:50 and 04:15 (TRAIN_DONE, EVAL_DONE, final 50M evaluation with
100 episodes per sticky mode, gen-0050000000 COMPLETE). Their W&B state stopped at next_step 49,750,001.
Cause: the cut is the older of the two newest COMPLETE generations, which guards against a restore that truncates
logs. A finished run writes no later generation, so the cut stayed at 49.75M and the 50M point (with the final
evaluation) would never upload.
Fix (f878ec2, sidecar only): when TRAIN_DONE and EVAL_DONE both exist, the cut is the newest COMPLETE generation
(a finished run never restores). New test test_finished_run_cut_reaches_final_generation; 8/8 sync tests pass on
standby 11315270. Read-only check on real data: ars-c51-qbert-s2 (finished) cut 50M with n = 100/100; running runs
c51-seaquest-s2 and pdc-qbert-s2 keep the old cut (47.75M, 41M).
Deployment: job 11316133 cancelled at 04:35:21 between passes; job 11321268 submitted at f878ec2 (same recipe
6994456c18a5), pending on preempt_cpu_qos (Priority) at 04:45. No training run, run directory or checkpoint is
touched by this change.
Deployed and verified (06:57): job 11321268 started 06:48 and uploaded every finished run to 50M in its first pass
(06:48:26–06:51:09, no ERROR). Independent check of ars-c51-seaquest-s2 on W&B: cut 50M; 74/74 evaluation points
equal the files (the 50M point has n = 100, mean 1811.8); W&B historyLineCount 12,696 equals the 12,696 distinct steps
the uploader computes from the files; a scan of 49–50M returns 250/250 train rows. Note for later checks:
`run.history(samples=…)` returns at most 10,000 sampled rows, so a full-row comparison of a 50M run needs
historyLineCount or windowed `scan_history(min_step, max_step)`.

## D-X23 2026-11-29 (recorded 07:46) — Upper-tail canary passed; 15 phase-1 upper-tail jobs submitted; rebalance order
Evidence: canary 11313929 (arx-p1-ut-plain-breakout-s1) moved to general at 07:30 (D-X18 rule), RUNNING since
07:30:51. By 07:43 both runs had COMPLETE checkpoints (C51 0.25M and 0.5M; PDC 0.25M), evaluations at 0 and 0.25M in
both sticky modes (10 episodes, ε 0.001, kind intermediate), probes at 0 and 0.25M (ut/params β 1, ρ 0.5, PDC k 4;
mass violations 0; nonfinite scores 0), coverage records with the proxy label, and behavior counters: C51 85,965 of
351,745 greedy actions changed by the bonus (24 %); PDC 28,455 of 104,806 (27 %). Greedy + random actions = training
steps (env steps + 1) at the checkpoint, as in the controls. Job still RUNNING (canary rule, I-X1).
Action: the other 15 phase-1 upper-tail jobs submitted to preempt at c23d529 (src, run_pack.py, env.sh and manifest
identical to 114d790): 11322835/36/37/38/41/43/45 (plain) and 11322851/52/53/58/59/62/64/66 (layernorm).
Rebalance order as general GPUs free (D-X18 rule): the 7 pending layernorm control jobs first (oldest), then the 7
plain upper-tail jobs, then the 8 layernorm upper-tail jobs. The first layernorm upper-tail job to start is a
canary for that combination: its first probe, evaluation, coverage record and counters are checked before the next
layernorm upper-tail job is moved to general.

## I-X8 2026-11-29 (recorded 11:51) — Hung node babel-u5-24 stopped the layernorm seaquest-s1 job; restart blocked by the
## run locks (guard worked); quarantine runs before the lock (code finding)
Symptom (hourly review 27, 11:32): ars-{c51,hlgauss,pdc}-ln-seaquest-s1 liveness 13–15 min old near 4.99M (20 min by
11:39); `srun --overlap` into job 11313923 never returned; node state "mixed". Same signs as the card's earlier hangs.
Actions: 11:39:48 `ae slurm cancel 11313923` (stays COMPLETING on the hung node). babel-u5-24 excluded (recipe,
AE_DBG_EXCLUDE, ExcNodeList of all 15 pending upper-tail jobs and the moved jobs). Resubmitted at 155dab2 (src identical
to 31c5b70; recipe only adds the exclusion) as 11325168 → general → started 11:46:03 on babel-x5-20 (RTX 6000 Ada 48 GB,
allowed by the recipe's VRAM_48GB constraint) and FAILED after 25 s: all three trainers raised DuplicateWriter, because
the hung processes still hold the NFS trainer locks. No run data was overwritten.
Code finding (open): run_pack's recovery quarantine ran (16:46Z, outputs beyond the 4.75M restore point moved to
discarded/) BEFORE the trainer lock check. Harmless here (the old writers are frozen and cancelled), but quarantine
should only run under the trainer lock. Not changed mid-phase; fix with a test before the next code release.
Placement: the freed general GPU went to layernorm asterix-s2 (11313928, 11:50, babel-o9-32). Seaquest-s1 resubmitted as
11325249, pending on general (QOSMaxGRESPerUser); it starts at the next free general GPU (canary ≈ Monday 02:30) and
needs the old locks released first (it fails harmlessly again otherwise). Loss: 3 runs × ≈ 0.24M steps since 4.75M,
plus ≈ 15 h of delay for this job unless a GPU frees earlier.
Update (12:41): a second hang, job 11313907 (layernorm breakout-s2, babel-o9-16). Each trainer froze inside its
checkpoint write right after writing its 250K model metadata (12:13:03, 12:14:10, 12:19:28); trainers in state Dl with
wchan os_acquire_rwlock_read (NVIDIA driver lock), nvidia-smi unresponsive, host memory 57/755 GB. Same signature as
the card's babel-o9-28 driver hang. Both hangs (u5-24, o9-16) stopped trainers within 2K–21K steps of a 250K
boundary, i.e. in the checkpoint's device-to-host copy. Plain jobs ran ≈ 110 job-hours without a hang; the layernorm
jobs hit 2 in ≈ 30 job-hours. Cause unknown: node driver faults or something in the checkpoint path under these runs.
Actions 12:38:53: 11313907 cancelled; babel-o9-16 excluded everywhere; the freed GPU went to seaquest-s1 11325249
(started 12:39 on babel-q9-32; restored from 4.75M, new locks held, training); breakout-s2 resubmitted at a91d42c as
11325763, pending on general. New deterministic stall monitor (scratchpad stallwatch.sh): checks every 5 min for runs
with liveness 15 min – 6 h old (ignoring the two cancelled jobs) and wakes the orchestrator; it takes no action.
Next: if a third hang occurs, pause new layernorm starts and examine the checkpoint device-to-host path on a GPU standby.

## D-X24 2026-11-29 (recorded 15:36) — Move layernorm seaquest-s2 off a slow node (babel-w9-22)
Evidence (hourly review 31): the three layernorm seaquest-s2 runs (11313924, started ≈ 09:34 on babel-w9-22) trained at
≈ 250–280 steps/s per run since 13:33, against 510–630 on the L40S nodes. babel-w9-22 has a Xeon Silver 4110 at 2.1 GHz,
4 × A6000 and no `avx512f` feature; the trainers are CPU-bound (≈ 112 % CPU each, GPU 33 %). At that rate the runs would
reach ≈ 44M at the 48 h general wall and occupy one of our 8 general GPU slots ≈ 28 h longer than on an L40S node.
Earlier reviews (27–30) reported "510–610 steps/s" for all layernorm runs; that range was wrong for seaquest-s2.
Action: 15:34:39 USR1 to the batch shell (D-X15 graceful procedure); all three trainers wrote signal checkpoints
(c51 5,698,312; hlgauss 5,863,809; pdc 5,117,658); the job requeued itself 15:35:17; held, ExcNodeList += babel-w9-22
(and the hung nodes o9-16, u5-24), released; same job id and pinned commit 114d790. Locks free (15:36 test).
Breakout-s2 11325763 (ExcNodeList += babel-w9-22, 15:34) takes the freed GPU; seaquest-s2 waits for the next free
general GPU (≈ Monday 02:30 at the canary's end). Recipes arx-p1-ln-{seaquest-s1,seaquest-s2,breakout-s2} exclude
babel-w9-22 for later resubmissions. Rule: exclude babel-w9-22 when moving the upper-tail jobs to general; measure any
other non-avx512f node (p5-20, s9-32, w5-*, v5-20) before trusting it.
Validity: a restart restores the exact signal-checkpoint step (I-X8 restore verified, deep 13); hardware does not
change the algorithm. Scientific runs are not affected; only their wall-clock placement.

## D-X25 2026-11-30 (recorded 07:53) — First general GPU after the layernorm wave: plain upper-tail Breakout s2 moved
Evidence: job 11313926 (layernorm asterix-s1) COMPLETED 07:50:27 (exit 0:0). Its three runs were verified at 07:51
(fin3.py):
- TRAIN_DONE at 50,000,000 with every counter identity exact; no restart;
- 74 + 74 evaluation points; 100 + 100 episodes at 10M and at 50M; PDC aux readouts 16; EVAL_DONE; no missing.json.
Harvested 07:52.
Action (D-X23 order: layernorm controls are all running, so the 7 plain upper-tail jobs come next):
- 07:51:44: hold, update and release 11322835 (arx-p1-ut-plain-breakout-s2). The update set Partition=general, QOS=normal,
  TimeLimit=2-00:00:00 and ExcNodeList = the previous list + babel-w9-22 (D-X24).
- The job started 07:52:04 on babel-w5-24 (AMD EPYC 7763, no avx512f; NVIDIA L40). The plain upper-tail family passed
  its canary (11313929), so no new canary is needed.
- D-X24 requires a throughput measurement on a w5-* node. It is checked at the next review; if the rate is far below
  the canary's ≈ 745 steps/s per run, the job is moved with the D-X15 graceful procedure.
Correction: hourly reviews 45–47 said the first freed GPU would go to 11322851 (layernorm upper-tail Breakout s1). That
contradicted D-X23, which puts the 7 plain upper-tail jobs before the 8 layernorm upper-tail jobs. The action follows
D-X23. The layernorm upper-tail canary (11322851) comes after the plain upper-tail jobs.
Update (08:06): job 11313906 (layernorm breakout-s1) COMPLETED 08:03:15 (exit 0:0). Its three runs were verified at 08:05:
TRAIN_DONE at 50M with every counter identity exact; no restart; 74 + 74 points; 100 + 100 at 10M and 50M; PDC aux 16;
EVAL_DONE; no missing.json. Harvested. 08:05:22: 11322836 (arx-p1-ut-plain-qbert-s1) hold/update/release with the same
settings and ExcNodeList. It started 08:06:04 on babel-m5-28, the node that held the breakout-s1 job (review 46: node
load 12–23). Its throughput is checked at the next review. Phase 1: 32/80 complete.
Update (08:31): job 11313921 (layernorm qbert-s2) COMPLETED 08:29:05 (exit 0:0). Its three runs were verified at 08:30 with
the same checks (all pass; PDC aux 16). Harvested. 08:30:20: 11322837 (arx-p1-ut-plain-qbert-s2) hold/update/release with
the same settings; it started 08:31:04 on babel-n5-24. Phase 1: 35/80 complete.

## I-X9 2026-11-30 (recorded 08:56) — Third GPU driver hang: babel-n5-24 stopped plain upper-tail qbert-s2 (11322837)
Symptom: the stall monitor reported at 08:50 that both runs in job 11322837 had liveness ≈ 16 min old. The job started
08:31:04 on babel-n5-24. Liveness stopped at ≈ 08:34:40: ars-c51-ut-qbert-s2 at 234,484 steps, ars-pdc-ut-qbert-s2 at
228,539. The PDC run had just written model-0000250000.msgpack.json; the C51 run had written its 250K evaluation. The
job's system sampler also stopped at ≈ 08:34.
Evidence (08:51, `srun --overlap` with timeout):
- both evaluators in state Dl, wchan os_acquire_rwlock_read (NVIDIA driver lock); both trainers in futex_do_wait;
- nvidia-smi did not return, and the overlap step had to be aborted;
- another user's process on the node was also in D state.
This is the I-X8 signature (babel-o9-16, babel-o9-28): a driver lock at the first 250K checkpoint. Neither run has a
complete checkpoint, so the loss is ≈ 230K steps per run (≈ 4 min of training).
Actions:
- 08:53:57 `ae slurm cancel 11322837`; it stays COMPLETING on the hung node, as in I-X8.
- babel-n5-24 excluded: AE_DBG_EXCLUDE, cluster card, ExcNodeList of all 12 pending upper-tail jobs (now 14 nodes each,
  babel-w9-22 included), recipe arx-p1-ut-plain-qbert-s2 (exclusions only; body unchanged).
- 08:55:28: the next plain upper-tail job, 11322838 (seaquest-s1), was moved to general with hold/update/release. It is
  pending on Resources.
- The stall monitor ignores job 11322837 from now on.
Resubmission of qbert-s2: only after 11322837 has left COMPLETING. The hung processes still hold the NFS trainer locks,
and the I-X8 code finding means run_pack would quarantine before the lock check. A new job would then fail with
DuplicateWriter after moving files. The run restarts from step 0, because no checkpoint is complete. It keeps its
place in the D-X23 order: the next plain upper-tail start after it is resubmitted.
I-X8 rule ("if a third hang occurs, pause new layernorm starts and examine the checkpoint device-to-host path on a GPU
standby") is now triggered.
- This hang hit a plain job, not a layernorm job. It came 3 minutes after start, on a node that ran a layernorm job for
  19 h without trouble, while another user's process on the node was also blocked. These facts point to node or driver
  faults more than to our checkpoint path, but the cause is unknown.
- No new layernorm job is due to start before ≈ Tuesday 01:30 (the layernorm upper-tail canary, after the plain jobs).
- So: no layernorm upper-tail job starts until the device-to-host checkpoint path has been examined on a GPU standby
  (checklist 4.7). If the GPU standby does not start in time, the canary waits, and the decision is recorded then.
Update (09:40): 11322837 left the queue (sacct CANCELLED, end 08:53:59). At 09:31:57 the administrators set babel-n5-24 to
DRAIN with a reboot request, reason "ADMIN:Failed systemd: gpu_health_check.service". The node's own GPU health check
failed, which supports the node/driver-fault reading of I-X9. All four run locks of ars-{c51,pdc}-ut-qbert-s2 tested
free (fcntl, 09:37). Neither run has a checkpoint generation, so both restart from step 0.
Resubmitted (sacct Submit 09:32:58): `ae submit arx-p1-ut-plain-qbert-s2` → job 11338203 at cdd1915 (src identical to 31c5b70; run_pack.py,
env.sh and run_manifest.json identical to c23d529); recipe 7a6a02c49eff (exclusions only). ExcNodeList holds all 14
nodes. It is PENDING on preempt and moves to general at the next free general GPU, in its D-X23 place.
Update (09:39): job 11325249 (layernorm seaquest-s1) COMPLETED 09:34:45 (exit 0:0). Its three runs were verified:
TRAIN_DONE at 50M with every counter identity exact; restarts 1 each (I-X8 restore at 4.75M); 74 + 74 points;
100 + 100 at 10M and 50M; PDC aux 16; EVAL_DONE; no missing.json. Harvested. 09:36:56: 11338203 moved to general (same
settings); PENDING (Priority) at 09:38, waiting for a node. Phase 1: 38/80 complete.
Update (10:23): 11338203 (plain ut qbert-s2) started 09:40:04 on babel-q5-24. Job 11313928 (layernorm asterix-s2)
COMPLETED 10:20:51 (exit 0:0); its three runs were verified (all checks pass; no restart; PDC aux 16). Harvested.
10:22:00: 11322841 (arx-p1-ut-plain-seaquest-s2) moved to general (same settings, 14 exclusions); PENDING at 10:22,
waiting for a node. Phase 1: 41/80 complete.
Update (10:25): job 11325763 (layernorm breakout-s2) COMPLETED 10:23:05 (exit 0:0); its three runs were verified (all
checks pass; restarts 1 each from I-X8; PDC aux 16). Harvested. 10:24:40: 11322843 (arx-p1-ut-plain-asterix-s1) moved to
general (same settings, 14 exclusions). 11322841 and 11322843 are PENDING on general (Resources: the partition has no free
node that meets the constraints; our QOS limit is not reached, 6 of 8 in use). Phase 1: 44/80 complete.
Update (12:29): job 11313911 (layernorm qbert-s1) COMPLETED 12:26:54 on babel-p5-24 (exit 0:0); its three runs were
verified at 12:28 (fin3.py: TRAIN_DONE at 50M, every counter identity exact, no restart, 74 + 74 points, 100 + 100 at 10M
and 50M, PDC aux 16, EVAL_DONE, no missing.json). Harvested 12:28. 12:28: 11322845 (arx-p1-ut-plain-asterix-s2, the last
plain upper-tail job) moved to general (same settings, 14 exclusions, read back with scontrol). PENDING at 12:28:41.
Phase 1: 47/80 complete. The 8 layernorm upper-tail jobs stay on preempt until checklist 4.7 is done.
Update (12:33): 11322845 started 12:29:05 on babel-p5-24 (the GPU freed by 11313911). 8/8 general GPUs in use.

## D-X26 2026-11-30 (recorded 15:14) — Paper files in git history: no rewrite (owner)
The Stop Regressing figure PDF and tex files committed in e4f19bc and untracked in 2e8807a stay in history. Owner:
"It is alright - you may ignore it and not rewrite the history." Closed; no force-push.
Owner also asked to keep verifying claims deliberately against primary sources (e.g. the subagent's wrong "Dopamine
C51 uses n-step 3", refuted by the pinned gin). Rule kept: every subagent or extracted claim is checked against the
source file before it enters a report.

## D-X27 2026-11-30 (recorded 23:00; executed 23:02) — Move ut plain qbert-s2 off babel-q5-24
Evidence (deep review 30): job 11338203 trained at 591–651 steps/s per run for 12 h. It fell to 522–554 (21:32–22:32)
and 381–405 (22:32–22:55). The other six upper-tail jobs kept their rates. Inside the job: trainers at ≈ 119% CPU each
(unchanged), GPU 36% busy, no throttling; the shared node runs other users' vLLM workers. At 381 steps/s, PDC
qbert-s2 reaches 50M ≈ 14:00 Tuesday, not ≈ 08:20. Free L40S GPUs existed at 22:56.
Proposed action (D-X24 procedure): `scancel --signal=USR1 --batch 11338203` (signal checkpoints, exit 143, self-requeue,
same job id and commit), then `ae slurm hold`, `ae slurm update 11338203 ExcNodeList=<current list>,babel-q5-24`,
`ae slurm release`. Expected cost: one restore and restart (≈ minutes); expected gain ≈ 4–5 h for 2 runs.
Status: the local permission check denied the signal at 22:57. Nothing was sent. Waiting for the owner. If the rate
recovers on its own, the proposal lapses.
Owner approval 23:01 ("You are allowed."). EXECUTED: 23:02:36 `scancel --signal=USR1 --batch 11338203`; both trainers
wrote signal checkpoints (c51 gen-0030631070, pdc gen-0029551423, COMPLETE, 23:02:37–38; no locks left); the job
requeued itself 23:02:58 (sacct REQUEUED 0:0); held 23:03:02; ExcNodeList += babel-q5-24; released 23:03:36; RUNNING
23:05:12 on babel-t5-28 (L40S), same job id and commit cdd1915. Restore check 23:09: both runs resumed beyond their signal
checkpoints (30.83M, 29.74M), restarts 1, no new quarantine (the only recovery record is the 09:40 start after I-X9),
first-attempt rate ≈ 794–807 steps/s per run. New ETA for PDC qbert-s2 ≈ 06:30–07:00 Tuesday.

## D-X28 2026-12-01 (recorded 00:56) — Checklist 4.7: how the checkpoint path is examined before the layernorm upper-tail canary
Context: job 11313924 (last layernorm controls) COMPLETED 00:49:01; 3 runs verified and harvested; phase 1 50/80. One
general slot is free, and D-X23 gives it to the layernorm upper-tail canary 11322851. The I-X8 rule (triggered by I-X9)
blocks that start until the checkpoint device-to-host path is examined on a GPU standby. The preempt GPU standby
11311263 has had no grant since Saturday.
Code reading (31c5b70): the path has two device-to-host copies: CheckpointManager.write_chunk reads the device replay
in 16,384-frame blocks through fastpath._DeviceRows (jax.device_get), and write_checkpoint/save_model call
jax.device_get on the learner state. Both are the same for plain and layernorm runs. All 3 hangs (I-X8 ×2, I-X9) came at
a job's first 250K checkpoint, when the evaluator processes first start GPU work. I-X9's node failed its own GPU health
check afterwards (admin drain).
Test: stress47.py on one GPU (general standby 11346780, L40S, 1 h, same exclusions plus babel-q5-24 and babel-w9-22):
2 trainers (c51 and pdc, layernorm, upper_tail, mem fraction 0.25), each with a 1M-frame device replay, 14 iterations
of 1,000 updates + 250K-frame chunk copy with the production write_chunk + state device_get + model save; 2 evaluator
loops that start a new process (new CUDA context) per iteration and run q_values on the newest model. Watchdog limits
120–300 s per operation; on a stall it dumps ps stat/wchan and nvidia-smi and kills its children by PID. Scratch only
in ~/ae-pdc/run/stress47 (chunks deleted each iteration). CPU dry run (00:53, small scale): PASS.
Decision rule: PASS (no operation over its limit, no failure) → move canary 11322851 to general (hold/update/release,
same exclusions). A stall → no layernorm upper-tail start; record the evidence and report to the owner. The test
cannot prove the absence of a node fault; it checks that our path does not hang on a healthy node.
Standby submitted directly with sbatch (same arguments as `ae pool gen`, but 1 standby and 1 h), because `ae pool gen`
would submit AE_DBG_GEN_POOL = 2 standbys and only one general slot is free.

## I-X10 2026-12-01 (recorded 01:30) — Storage write errors on /data/user_data stopped two plain upper-tail jobs
Symptom: the job watcher reported 11322836 (ut plain qbert-s1, babel-m5-28) FAILED 01:24:09 and 11322843 (ut plain
asterix-s1, babel-w5-24) FAILED 01:25:35, both exit 1:0 after 17.3 h and 15.0 h.
Evidence (read 01:27–01:32): run_pack exit records: qbert-s1 bad = {pdc trainer 1, c51 worker 1, pdc worker 1};
asterix-s1 bad = {pdc trainer 1}. Trainer logs: both PDC trainers and the asterix C51 trainer died with
`OSError: [Errno 512] Unknown error 512` (kernel ERESTARTSYS surfacing from the NFS client) on a write or fsync to
/data/user_data (train.py:141 `log`, train.py:146 `flush_logs`). Before that, scheduled checkpoints slowed on both
nodes between ≈ 01:16 and 01:21 (pdc-ut-asterix-s1 33.5M: 278 s, chunk 105 s; pdc-ut-qbert-s1 41.25M: 80 s; normal
≈ 2–3 s). The qbert evaluators died with `KeyError: 'target'`: they reloaded old 1M models, which retention (D-X3)
had rewritten online-only. They do that only when an output file looks absent, which fits the same storage fault.
Two different nodes failed within 86 s, so the shared storage, not a node, is the likely cause.
Integrity (01:29–01:31, read-only): each run has 2 checksum-verified generations and no tmp directories
(c51-qbert-s1 signal gen 44,222,037; pdc-qbert-s1 41.25M; c51-asterix-s1 34.0M; pdc-asterix-s1 33.5M); no model or
evaluation beyond the restore points; evaluation points complete to the restore point (53, 50, 43, 42 against the
finished canary's schedule); probes complete; no missing.json. The other 6 GPU jobs kept training (liveness ≤ 25 s),
including two on babel-w5-24.
Action: one recorded retry per job (transient infrastructure error rule): `ae submit arx-p1-ut-plain-qbert-s1` and
`ae submit arx-p1-ut-plain-asterix-s1` (same recipes; src identical to 31c5b70), then moved to general in D-X23
order before the layernorm upper-tail jobs (they continue runs at 33.5M–44.2M). Loss: progress since each restore
point (≤ ≈ 0.25M steps per run). A second failure of either job stops for judgement.
Code note (open, not changed mid-phase): Worker.load requires `target` even for evaluations, so a transient
false "missing" reading of an output on a thinned model crashes the worker; candidate fix with the next code change
(checklist 4.6 batch).
Update (01:31): resubmitted 01:30:48 / 01:30:58 as 11347230 (qbert-s1) and 11347233 (asterix-s1) at 36ced51 (src/atari_rescale
identical to 31c5b70; run_pack.py, env.sh and run_manifest.json identical to c23d529); moved to general (hold/update/
release; TimeLimit 2-00:00:00; the 14-node ExcNodeList); PENDING at 01:31:23.
Outcome D-X28 (01:22): stress runs 1–4 PASS (run 1 on /home had one ≈ 100 s stall in all four processes; runs 2–4 on
node-local disk had none: chunk ≤ 2.2 s, model save ≤ 0.1 s). Reading: the stall followed the network filesystem,
not the GPU device-to-host path (likely, not proven). Standby 11346780 cancelled 01:21:51; canary 11322851 moved to
general (TimeLimit 2-00:00:00, 14 exclusions), RUNNING 01:25 on babel-q9-20.
Update (01:38): both retries RUNNING since 01:35 (11347230 on babel-x9-20; 11347233 on babel-m5-28). run_pack quarantine
records: restore points 44,222,037 / 41,250,000 / 34,000,000 / 33,500,000, 0 files moved for every run (exact restore).
At 01:38 all four runs were past their restore points (44.40M, 41.42M, 34.15M, 33.64M), restarts 1, liveness ≤ 29 s,
first-attempt 560–698 steps/s. 8/8 general GPUs in use.

## D-X29 2026-12-01 (recorded 01:53) — Layernorm upper-tail canary PASS; family released in D-X23 order
Evidence (01:53, read-only): canary 11322851 (babel-q9-20, since 01:25) — both runs past their first three scheduled
checkpoints (250K, 500K, 750K; write 1.8–2.1 s each), where I-X8/I-X9 hung; evaluations at 0, 250K, 500K on schedule;
probes 3–4; no missing.json; nonfinite counters 0; 26–28 `ut/` and 40 `ln/` diagnostic keys present. Resolved configs:
arch layernorm, behavior upper_tail, β 1, ρ 0.5, PDC level 4 (C51 None, as in every plain C51 upper-tail run).
First-attempt rate 491–526 steps/s per run (includes start-up; to be measured over a full hour).
My canary watcher reported TIMEOUT because it waited for the 250K checkpoint and model files, which pruning (2
generations kept) and retention (D-X3) remove by design; the runs were healthy. The check was wrong, not the runs.
Decision: the remaining 7 layernorm upper-tail jobs (11322852, -53, -58, -59, -62, -64, -66) stay pending on preempt and
move to general one by one as general GPUs free, after the plain upper-tail jobs, with the same settings (TimeLimit
2-00:00:00, 14-node ExcNodeList). No other change.
- Move 1 (05:39 Tue): ut plain seaquest-s2 11322841 COMPLETED 05:37 (both runs 50M, TRAIN_DONE identities exact, 100+100
  final evaluations, EVAL_DONE, no missing; harvested). 11322852 (ln-ut breakout-s2) moved to general with the D-X29
  settings; PENDING (Resources) at 05:39.
- 11322852 started 05:41 on babel-q5-16.
- Move 2 (05:46 Tue): ut plain qbert-s1 retry 11347230 COMPLETED 05:43 (both runs 50M, identities exact, restarts 1 from
  I-X10, 100+100 final evaluations, EVAL_DONE, no missing; harvested). 11322853 (ln-ut qbert-s1) moved to general.
- 11322853 started 05:48 on babel-o9-24.
- Move 3 (06:38 Tue): ut plain qbert-s2 11338203 COMPLETED 06:34 (both runs 50M, identities exact, restarts 1 from D-X27,
  100+100 final evaluations, EVAL_DONE, no missing; harvested). 11322858 (ln-ut qbert-s2) moved to general; PENDING
  (Resources) at 06:38.
- 11322858 started 06:44 on babel-o9-24, sharing the node with 11322853; rate check in review 71 (deep 34 §5).
- Review 71: both o9-24 jobs at or above the canary rate; no move.
- Move 4 (08:15 Tue): ut plain asterix-s1 retry 11347233 COMPLETED 08:11 (both runs 50M, identities exact, restarts 1 from
  I-X10, 100+100 final evaluations, EVAL_DONE, no missing; harvested). 11322859 (ln-ut seaquest-s1) moved to general.
- 11322852 FAILED 08:51 (I-X11); 11322862 (ln-ut seaquest-s2) moved to general 09:02 (ExcNodeList + babel-q5-16),
  RUNNING 09:03 on babel-o5-16. Retry 11350928 queued on general next.

## I-X11 2026-12-01 (recorded 09:04) — Storage write errors on babel-q5-16 stopped ln-ut breakout-s2
Symptom: the job watcher reported 11322852 (ln-ut breakout-s2, babel-q5-16) FAILED 08:51:22, exit 1:0 after 3.2 h.
Evidence (08:59–09:02, read-only): both trainers died within 7 s while writing liveness.json to /data/user_data
(train.py:375 → checkpoint.py atomic_write_bytes): C51 at 08:48:06 with `OSError: [Errno 512]` on fsync (as in I-X10);
PDC at 08:47:59 with `OSError: [Errno 18] Invalid cross-device link` on os.replace of a tmp file in the same directory.
A rename within one directory cannot be cross-device, so this is an NFS client fault, not a code fault. No other job
failed: the 7 other GPU jobs on 6 other nodes kept writing (liveness ≤ 12 s at 09:01). Unlike I-X10 (two nodes), only
one node is affected, so the fault is likely local to babel-q5-16's NFS client (likely, not proven).
Integrity (09:01–09:02, read-only): each run has 2 checksum-verified generations and no tmp directories (C51 6.0M and
5.75M; PDC 5.75M and 5.5M); no model or evaluation after the restore points; evaluation points complete to the restore
point against the finished canary's schedule (9 and 8, 0 gaps); probes complete (25, 24); no missing.json.
Action: one recorded retry (transient infrastructure error rule): `ae submit arx-p1-ut-ln-breakout-s2` → 11350928 at
9fb323f (src/atari_rescale, scripts/ars/run_pack.py, env.sh and run_manifest.json identical to c23d529; only analysis
scripts added). Moved to general (hold/update/release; TimeLimit 2-00:00:00; the 14-node ExcNodeList plus babel-q5-16),
PENDING at 09:03. Loss: progress since each restore point (≈ 0.14M C51, ≈ 0.06M PDC steps). A second failure stops
for judgement. babel-q5-16 is excluded for this study's remaining moves (11322862 already carries it).
Update (09:14): ut plain breakout-s2 11322835 COMPLETED 09:10 (both runs 50M, identities exact, 100+100 final evaluations,
16 PDC level readouts, EVAL_DONE, no missing; harvested). Retry 11350928 RUNNING 09:11 on babel-w5-28; run_pack quarantine
records: restore points 6,000,000 / 5,750,000, 0 files moved (exact restore); at 09:13 both runs past their restore
points (6.01M, 5.76M), restarts 1. Stall monitor fired at 09:04 for the two failed runs (expected); re-armed 09:14.
Update (09:38, review 73): the storage problem was not confined to babel-q5-16. Checkpoint spacing grew from ≈ 7 to
10–12 min on all six nodes between ≈ 08:40 and ≈ 09:25, and one checkpoint took 180 s (09:22). Only babel-q5-16 turned
it into write errors. Storage recovered by ≈ 09:25 (64 MiB write + fsync 0.28 s at 09:37). The q5-16 exclusion stays as
a precaution.
- Move 6 (10:15 Tue): ut plain asterix-s2 11322845 COMPLETED 10:12 (both runs 50M, identities exact, 100+100 final
  evaluations, 16 PDC level readouts, EVAL_DONE, no missing; harvested). 11322864 (ln-ut asterix-s1) moved to general
  (exclusions + babel-q5-16); PENDING (Priority) at 10:15.
- 11322864 RUNNING 10:16 on babel-w5-16.
- Move 7 (10:33 Tue): ut plain seaquest-s1 11322838 COMPLETED 10:32 (both runs 50M, identities exact, 100+100 final
  evaluations, 16 PDC level readouts, EVAL_DONE, no missing; harvested). All 8 plain upper-tail jobs complete. 11322866
  (ln-ut asterix-s2, the last pending job) moved to general (exclusions + q5-16).

## D-X30 2026-12-01 (recorded 12:05) — Preliminary report (0.21) completed
Analysis over the 64 finished runs (all 48 phase-1 controls, 16 plain upper-tail) in results/interim-20261201/, verified
by an independent script. Analysis-only additions (no change to training code): behavior_effects.py (analysis plan §2
items 5–7, counters, coverage proxy), curve_grid.py (owner 11:30, 0.22), architecture_interaction.py,
consistency_all_measures.py, truncated_episodes.py, final_reward_scale.py. Post-hoc items are labelled in the report
(IQM summaries, PDC − C51 interaction). report.md rewritten per report_writing_instructions.md; detailed tables in
report_appendix.md. Twelve critique rounds by fresh sub-agents (internal quality control only; not external review,
no certification); every factual critic claim was checked against artifacts before acting; rounds 1–11 found
substantive problems that were fixed (e.g. IQM trimming caveat, legacy Dopamine C51 baseline, curve-area reversals,
run-origin and pairing disclosure, per-pair reward scales, a wrong stated cause for the Rainbow/C51 ranking); round 12
found none. Disclosed in the report: truncated final-evaluation episodes (15 runs), borderline consistency labels,
pending analyses (discovery, mechanism measures, 10M matched-budget behavior comparison, LayerNorm upper-tail runs).
The push does not start phase 2 (D-X14 requires the audited interim after all 80 phase-1 runs).

## I-X12 2026-12-01 (recorded 12:16) — Storage write error on babel-m5-20 stopped ln-ut seaquest-s1
Symptom: the job watcher reported 11322859 (ln-ut seaquest-s1, babel-m5-20) FAILED 12:12:24, exit 1:0 after 3.95 h.
Evidence (12:13–12:15, read-only): the C51 trainer died with `OSError: [Errno 512]` writing train_diag.jsonl
(train.py:141 `log`), as in I-X10 and I-X11; run_pack then stopped the PDC trainer, which wrote a checkpoint at
7,922,523 before exiting (exit record 12:12:20: bad = {c51 trainer}). The other 7 GPU jobs kept writing (liveness 17 s).
Integrity: 2 checksum-verified generations per run, no tmp directories (C51 8.0M / 7.75M; PDC 7,922,523 / 7.75M); no
model or evaluation after the restore points; evaluations complete to the restore points against the canary schedule
(11 and 10, 0 gaps); probes complete (33, 32); no missing.json.
Action: one recorded retry (transient infrastructure rule): `ae submit arx-p1-ut-ln-seaquest-s1` → 11352210 at 0178eb3
(run path identical to c23d529; only analysis scripts and report files changed); moved to general with the 14-node
exclusions plus babel-q5-16 and babel-m5-20; PENDING 12:15. A second failure of this job stops for judgement.
Pattern: third /data/user_data write failure today (I-X10 01:24, I-X11 08:48, I-X12 12:12), each killing a trainer on a
write or fsync. A bounded retry on EIO-class errors in the log and atomic-write helpers would make runs survive this;
it is a training-code change, so it is NOT made mid-phase. Proposed for the owner's decision (checklist 4.6 batch).
Update (12:20): a second job failed in the same event. 11322851 (ln-ut breakout-s1 canary, babel-q9-20) FAILED
12:15:30: the PDC trainer died with `Errno 512` on fsync in flush_logs (train.py:146); the C51 trainer wrote a stop
checkpoint at 22,282,233. Two nodes failed within 3 min, and checkpoint writes on other jobs slowed at ≈ 12:06–12:12
(pdc-ln-ut-asterix-s1 303 s, pdc-ln-ut-seaquest-s1 39 s; normal ≈ 2 s), so the shared storage is the likely cause, as
in I-X10. Storage normal again at 12:16 (64 MiB write + fsync 0.65 s; checkpoints ≈ 2 s). Integrity: 2 verified
generations per run, no tmp directories (C51 22,282,233 / 22.25M; PDC 21.0M / 20.75M); no model or evaluation after the
restore points; evaluations complete (31, 30; 0 gaps); probes complete; no missing.json. Loss ≈ 0.24M PDC steps.
Action: one recorded retry, `ae submit arx-p1-ut-ln-breakout-s1` → 11352220 at 3dd9d91 (run path identical to
c23d529); moved to general (exclusions + q5-16, m5-20, q9-20). A second failure of either retried job stops for
judgement. Six GPUs keep training; two retries queue for the two freed GPUs.
Update (12:42): 11352220 (canary retry) started 12:18 on babel-m5-16 but in 20 min wrote no Slurm output file and no
liveness, and `srun --overlap` into it hung; the node's file-system mount was likely stuck after the storage event. It
never ran run_pack (no system/*.jsonl record, no quarantine record), so the run directories were untouched. Cancelled
12:38 (`ae slurm cancel`; the job stayed COMPLETING on the stuck node) and resubmitted with `ae submit --replace` →
11352455 at 958c80f (run path identical to c23d529), moved to general with babel-m5-16 also excluded; PENDING 12:41.
This is still the single recorded retry for this job, because the cancelled attempt never executed. The Babel login
node was unresponsive ≈ 12:32–12:38 (load average ≈ 106); hourly review 76 is partial for that reason.

## D-X31 2026-12-01 (recorded 12:47) — Phase 2 cancelled by the owner; storage fix ordered after phase 1
Owner instruction (original_prompt.md, last part): cancel phase 2 entirely (80 runs out of scope), preserve artifacts,
finish phase 1 and its report/audit, then implement and validate the storage-write retry without launching study runs
and without applying it to phase-1 runs. Verified 12:47: no phase-2 job queued or running (squeue); the 9 phase-2-era
ledger rows (arx-gen-*, 2026-11-28) are FAILED/CANCELLED, so no cancel was needed. Done: run_manifest.json phase-2
entries marked status 'cancelled' (160 entries kept; analysis scripts filter on phase 1 already); recipes
arx-p2-* moved to exp/cancelled-phase2/ (workspace and study copies; 32 each) so they cannot be submitted by accident;
the 4 early phase-2 C51 run directories on compute are left untouched. project.md §0, state.md, checklist (0.1, 0.12,
0.14, new 0.23, §6, §7.1) updated. Supersedes D-X14 (automatic phase-2 launch) and the eight-game aggregate requirement.
The hourly/deep review prompts still mention 160 cells and phase 2; they are re-created with the 80-run scope.
Update (12:54): 11352455 (canary retry, babel-s9-32, RTX A6000) training from 12:53; quarantine records: C51 restore
22,282,233, 0 files moved; PDC restore 21,000,000, 2 files moved to discarded/ (outputs after the checkpoint). Stall
monitor re-armed.

## D-X32 2026-12-01 (recorded 13:36) — Graceful move of the canary retry off an RTX A6000 (owner approved 13:33)
Evidence: 11352455 (ln-ut breakout-s1 canary retry) on babel-s9-32 (RTX A6000) trained at 256–272 steps/s per run
(13:25–13:29), against 539–689 for the 7 other jobs on L40/L40S nodes; at that rate it would end ≈ Wed 20:30, about
9 h after the next-latest job. Owner approved one graceful move for this job only (AskUserQuestion 13:33).
Action (D-X15/D-X27 procedure): 13:34:04 `scancel --signal=USR1 --batch 11352455`; both trainers wrote signal
checkpoints (C51 22,854,379; PDC 21,501,460) and exited 143 (exit record: signal 10, bad = {}); the job self-requeued
(PENDING 13:35:07); `ae slurm hold/update/release` added the 5 general A6000 nodes (babel-n5-16, s9-32, v9-24, w9-22,
w9-32; w9-22 was already excluded) to ExcNodeList. Restarts 1 → the restore follows the usual quarantine check.
Placement rule for this study's remaining requeues: exclude A6000 nodes (the general partition also has L40, L40S,
6000Ada and A100 nodes; L40/L40S runs measure 540–690 steps/s).
Outcome (13:47): 11352455 RUNNING 13:42 on babel-q5-24 (L40S); quarantine records: C51 restore 22,854,379, PDC
21,501,460, 0 files moved (exact); 600–611 steps/s per run over 13:42–13:46 (A6000: 256–272). Canary ETA ≈ Wed 03:00;
phase 1 now ends with seaquest-s2 ≈ Wed 11:35 (current rates).


## D-X33 2026-12-02 (recorded 12:22) — Phase 1 complete; final report and final four-pass audit done
- Phase 1: 80/80 runs finished 11:09; job-end checks pass for all 80 (`results/fin80.out`).
- Final analysis on compute, 11:13–11:25: `results/final-20261202/`. The independent verifier agrees on every value.
  Added analysis-only scripts: `scripts/ars/pending_analyses.py` (matched 10M, discovery, mechanism, projection,
  diagnostics), `build_appendix_tables.py`, `target_all.py`, `audit/audit_recompute.py`.
  Post-hoc definitions are dated in analysis_plan.md §7.
- report.md and report_appendix.md were rewritten for all 80 runs. Six critique rounds by fresh sub-agents (internal QC,
  not external review) found errors that were fixed. Round 6 found no substantive problem.
- Final four-pass audit (`audits/2026-12-02-final-four-pass-audit.md`): 43 rows, 39 verified, 2 claimed, 2 unknown.
  It found two errors, both fixed: an unbacked appendix claim, replaced by the 80/80 target check; and 5.0a/5.0b
  observations missing from the report.
- Reason for proceeding: 0.23 step 2 is complete, so step 3 (storage-write fix, no study runs) is next.

## D-X34 2026-12-02 (recorded 13:02) — Storage-write retry implemented, validated and committed (0.23 step 3)
- Change, merged into main as b65f85f (developed on branch `storage-retry`; final commit 6fe445b):
  - `checkpoint.retry_transient`: bounded retry, 7 retries over about 91 s, on errno 512 (ERESTARTSYS from the NFS
    client, I-X10), EIO, ESTALE, EXDEV and EINTR. Other errors raise at once; exhausted retries re-raise.
  - `atomic_write_bytes` and `_fsync_write`: every attempt rewrites the tmp file from scratch. The tmp file is removed
    when the write finally fails.
  - Trainer metric logs (`train.Run.log` and `flush_logs`): pending lines are written in 64 KiB pieces. Each attempt
    truncates back to the last good size, so a torn write leaves no partial line. Retry notices go to stderr only, so
    the metric files stay byte-identical.
- Validation on GPU standby 11311263 (CPU JAX, Xeon Silver 4314), outputs in `results/tests/storage-retry/`:
  - `test_storage_retry.py` 30/30 pass. Its first run found a real defect, a tmp file left behind after exhausted
    retries; fixed in 6fe445b.
  - Bitwise check: old (6db23e2) against new (a2fa6c4, then 6fe445b), the four control-regression cases. All 18
    fields are equal in every case: parameters, optimizer, replay, RNG states, counters and the records of all six
    metric logs.
  - Full `tests/ars`: 246 pass, 11 skipped, 2 fail. Both failures are LayerNorm PDC float-tolerance tests
    (max |diff| 1.5e-6 > atol 1e-6). The same two fail on the old code on this CPU model, so they are pre-existing
    and unrelated to this change.
- Scope: no study run was launched, and no phase-1 run uses this code (all 80 finished before it existed).
