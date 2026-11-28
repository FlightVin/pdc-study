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
