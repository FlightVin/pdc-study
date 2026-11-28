# Resolution of independent audit B (execution, continuation, recovery), 2026-11-28

Audit report: `2026-11-28-audit-B-execution.md` (auditor subagent, read-only, no job control; code at 2982291;
production data read on CPU standby 11309978). Its scripts and raw outputs are in the session scratchpad `auditB/`.
The auditor independently verified: milestone byte-identity (3,532 files vs the stat manifest; none writable),
frozen seed lists in all 608 milestone evaluation files, original-game probes equal to the completed study's files
(sha256), no stale output after any current restore point, and the recipe layout (96 cells once, seeds 1–2, no phase
mixing). Status: FIXED (code + test; rerun pending/recorded in validation.md), ACCEPTED (reason given), OPEN.

| id | severity | resolution | evidence | status |
|---|---|---|---|---|
| B1 | major | Per-run single-writer locks: `src/atari_rescale/locks.py` (exclusive non-blocking `fcntl.lockf`, released by the OS when the process dies); the trainer takes role `trainer` in `Run.run`, the evaluation worker role `evaluator` in `Worker.loop`; a second writer fails at once with `DuplicateWriter`. `run_pack.py` refuses duplicate run specs. Superseded mixed-layout recipes moved out of the harness `exp/` (to `exp/superseded-arx-mixed-layout/`), so `ae submit` can no longer find them. Lock behavior on the NFS data root is checked on compute before use (validation.md). | test_writer_lock_refuses_second_process | FIXED |
| B2 | major | `recovery.quarantine` keeps `EVAL_DONE` whenever `TRAIN_DONE` is kept (run complete at its restore point); the second quarantine call in `Run.run` is removed, so quarantine runs only in `run_pack` before any process of the run starts (no race with the worker; also removes the duplicate generation verification of B15). | test_quarantine_keeps_eval_done_of_complete_run | FIXED |
| B3 | major (low probability) | With no verified generation, quarantine also moves the dead lineage's replay chunks, unverified generation directories and temporary directories aside. | test_quarantine_moves_dead_lineage_chunks | FIXED |
| B4 | minor | `restore()` sets `last_ckpt_step` to the restored step (no rewrite of the restored generation); `write_generation` replaces an existing same-step generation by rename-aside (`.old-*`), never deleting before the new one is in place; `prune` removes stale `.old-*`. | test_generation_rewrite_never_loses_a_verified_generation | FIXED |
| B5 | minor | After the loop, a missing signal checkpoint is written when `stop_flag` is set. | train.py `run()`; covered by the real USR1 test (arx-test-pack-resume) | FIXED |
| B6 | minor | ACCEPTED, no code change. The common probe is a frozen set of 1,024 states used identically by every run of a game; which lineage's replay supplied them does not affect comparability. Its provenance (run id, env step, add_count, RNG) is stored in the file. New-game probes are built by the plain c51 seed-1 run in phase 2; if that run is ever restarted from scratch after building the probe, the event will be recorded. The disagreement (the auditor proposes provenance checks during quarantine) stays visible here. | train.py `maybe_build_probe` | ACCEPTED (disagreement recorded) |
| B7 | minor | ACCEPTED for now: general jobs have a 48 h wall; measured phase-1 durations are 15–23 h (continuations at 600 steps/s: about 18.5 h), far from the limit; preempt jobs have 7 days. A run approaching its wall would lose at most 250K steps or 30 min, and the hourly review checks job age against the wall. A harness change (preamble) would require the harness self-tests and is deferred unless a job nears its limit. | measurements in reviews | ACCEPTED |
| B8 | minor | run_manifest.json will be regenerated at the production commit with phase, expid and pool per run before the remaining phase-1 jobs are released. | — | OPEN → fixed at release |
| B9 | minor | `Worker.expected_complete()` lists every expected probe, evaluation and PDC readout (continuations from 10.25M); `EVAL_DONE` is written only when the list is empty; otherwise `eval/missing.json` records what is missing and the worker keeps waiting (visible stall, never a false completion). | test_eval_done_requires_every_expected_output | FIXED |
| B10 | note | GPU memory with PDC at a probe and a checkpoint: read on the canary job (nvidia-smi 34,985 MiB of 46,068 MiB, read between 11:17 and 11:19, with three runs and the PDC step-0 probe/evaluations) and will be re-read for the layernorm canary before the layernorm jobs are released. | review 2026-11-28 deep | MONITORED |
| B11 | note | `migration.check` now also requires the restored generation's name and COMPLETE sha256 to equal CONTINUATION.json. | test_migration_rejects_other_generation | FIXED |
| B12 | note | Quarantine destinations are unique per call (pid suffix, `exist_ok=False`); the manifest is written first with `complete: false`, then rewritten with `complete: true`. `eval/retention.jsonl` is an append-only action log and is not moved; entries for discarded steps are identified by the quarantine records. | recovery.py | FIXED (log kept by design) |
| B13 | note | Restart counts in reports will be taken from `system/*.jsonl` quarantine and exit records and Slurm `sacct`, not only from the `restarts` counter. | — | ACCEPTED (reporting rule) |
| B14 | note | `retention.apply` refuses paths inside the milestone tree. | retention.py | FIXED |
| B15 | note | Removing the duplicate quarantine (B2) removes one of the three verifications at start-up. | — | FIXED (partly) |

Auditor's open questions:
1. Full suite at 2982291 after the recovery tests: the CPU attempt was OOM-killed (11:09:57, not evidence); a GPU run at
   2b8f7ff (same code as 2982291 plus documents) was started on standby 11310302; the fixed commit gets its own run.
   Results in validation.md.
2. Real packed interruption test: in progress (USR1 path passed its first stage at 11:19:26; hard requeue next).
3. Jobs ending TIMEOUT or exit 0 without every EVAL_DONE: the hourly review checks every arx job's final state and every
   run's EVAL_DONE; no automatic resubmission exists by design (agent.md: no auto-retry).
