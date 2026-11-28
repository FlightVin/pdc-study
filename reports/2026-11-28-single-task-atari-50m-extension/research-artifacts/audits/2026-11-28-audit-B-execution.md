# Audit B: execution (continuation, restart recovery, evaluation bookkeeping, launch layout)

Purpose: find errors in how study `arx` runs, restarts and records its outputs. Scope: code at commit 2982291 and the
production data under `/data/user_data/vineethb/pdc-study/arx/runs`, read on 2026-11-28 between 11:05 and 11:16 EST.
The auditor read code and data only. No job was submitted, changed or cancelled. Nothing under `/data/user_data`
was written. Inspection scripts and their raw output are in
`/private/tmp/claude-501/-Users-vineethbhat-Desktop-Research-pdc-study-slurm-agentic-engineering/748c41bb-37db-40cc-9d7c-bce8c18740ba/scratchpad/auditB/`
(`inspect1.py`–`inspect4.py`, `out1.txt`–`out3.txt`).

Main result: the continuation logic, milestone protection, seed lists and recipe layout are correct. The restart
recovery has two real gaps: there is no guard against two writers on one run directory, and the double quarantine
can delete a valid `EVAL_DONE` so that a job ends with exit 0 but fails its done-predicate. A third gap, stale replay
chunks after a restart from scratch, can corrupt replay silently. Its probability is low, and production shows no
case so far.

## Findings

| id | severity | file:line | what is wrong | evidence | suggested fix |
|---|---|---|---|---|---|
| B1 | major | `src/atari_rescale/train.py:74-117`, `scripts/ars/run_pack.py:58-96`; harness `exp/arx-gen-*.sh`, `exp/arx-pre-*.sh`, `exp/arx-ln-*.sh` | No protection against two processes writing one run directory. Extension §8 requires it ("protection against duplicate writers"). The superseded D-X9 recipes are still in the harness `exp/` and list the same run ids as the phase recipes. For example, `arx-gen-breakout-s1` and `arx-p1-plain-breakout-s1` both contain `ars-c51-breakout-s1` and `ars-hlgauss-breakout-s1`. `ae submit` refuses only a live job with the same expid (`bin/ae:322-324`). `run_pack` does not reject a run that appears twice in `--runs`. | `ls slurm-agentic-engineering/exp` shows 32 superseded `arx-gen/pre/ln-*` recipes beside the 32 `arx-p*` recipes. No lock, lease or owner file exists in `train.py`, `evaluate.py`, `run_pack.py` or `recovery.py` (grep). | The trainer takes an exclusive lock on `<run>/WRITER.lock` (`fcntl.flock`, or an O_EXCL lease that holds the job id and a heartbeat) before quarantine and restore, and exits non-zero if it cannot. The worker takes the same kind of lock. Move the superseded recipes out of the harness `exp/`. Assert unique run ids in `run_pack`. |
| B2 | major | `src/atari_rescale/recovery.py:66-73`; `src/atari_rescale/train.py:358-361`; `scripts/ars/run_pack.py:83-96`; `src/atari_rescale/evaluate.py:277-281` | When a verified checkpoint exists, quarantine always moves `EVAL_DONE`, even when `TRAIN_DONE` is kept because it matches the restore point. Every restart of a pack therefore moves the valid `EVAL_DONE` of a run that is already complete. Quarantine also runs twice: `run_pack` runs it, then starts the evaluation worker, and the trainer runs it again in `Run.run()` some seconds later. The worker of a complete run rewrites `EVAL_DONE` at once because no work is pending. If the trainer's quarantine runs after that write, it moves the new `EVAL_DONE`. The worker has already exited 0, so `run_pack` exits 0, the job ends COMPLETED without a requeue, and the done-predicate stays false. | Code path traced line by line. This case occurs whenever a requeued pack (preemption or walltime) holds one run that is already complete, which is common when PDC runs slower than C51 in the same pack. Not yet seen in production: no run has reached 50M. | Keep `EVAL_DONE` when `TRAIN_DONE` is kept (the run is complete at the restore point). Remove the second quarantine in `Run.run()` when `run_pack` started the trainer (pass a flag), or start the worker only after the trainer has finished its quarantine and restore. |
| B3 | major (low probability) | `src/atari_rescale/train.py:256-258, 265`; `src/atari_rescale/recovery.py:53-59`; `src/atari_rescale/checkpoint.py:88-114, 161-175` | A restart from scratch leaves the replay chunks of the killed lineage on disk. `restore()` returns before `discard_chunks_after`, and quarantine never touches `ckpt/`. Case: the old lineage wrote `frames-0-X.zst`, then died before its first generation was COMPLETE. The new lineage's first checkpoint is at `Y < X`, for example a 30-minute checkpoint. Its chunk sorts before the stale one in `chunks()`, so a later `load_frames` overwrites rows `[0, Y)` with frames from the dead lineage. This is silent replay corruption while `add_count` is below capacity. If `X` is greater than the restored `add_count`, the restore instead fails with "straddles". | Code path traced. Production now has no stale chunk in any of the 21 run directories: `out1.txt` shows `stale_chunks: []` for all, and `ars-c51-spaceinvaders-s1`, the only run restarting from scratch, has 0 chunks. | When no generation verifies, move `ckpt/chunks/*` and `ckpt/.tmp-*` aside in the scratch branch of quarantine. Alternatively, `restore()` calls `discard_chunks_after(0)` before it returns False. Add a test that kills a run during its first checkpoint. |
| B4 | minor | `src/atari_rescale/train.py:113, 255-300, 427-429`; `src/atari_rescale/checkpoint.py:132-134` | `restore()` does not set `last_ckpt_step`. A trainer restarted after `TRAIN_DONE` therefore writes gen-50M again. `write_generation` removes the existing directory before the rename, so a kill between `rmtree` and `os.replace` loses gen-50M. The next restart then falls back to the older generation. Quarantine moves `TRAIN_DONE`, the 50M model, its 100-episode evaluations and the PDC readouts, and the run trains its last 250K steps again. Each such restart also counts as a restart and rewrites a state file of several hundred MB for no purpose. | Code read: `last_ckpt_step = -1` after restore, and the condition at line 428 is true when `env_steps == total`. | Set `self.last_ckpt_step = c["env_steps"]` in `restore()`, or return at once when a valid `TRAIN_DONE` matches the restored step. In `write_generation`, rename the old directory aside, then remove it after the replace. |
| B5 | minor | `src/atari_rescale/train.py:351-353, 384, 473` | Window in the graceful stop. If SIGTERM or USR1 sets `stop_flag` after the `stop_flag` check in `end_of_step_bookkeeping` and before the `while` condition, for example during the 30-second `liveness` write, the loop exits without a signal checkpoint. `main()` still returns 143, as for a graceful stop. The run then loses its progress since the last scheduled generation, and the logs say it stopped cleanly. | Code read. The window is small: the end of each step. | After the loop: `if self.stop_flag and self.last_ckpt_step != c["env_steps"]: self.write_checkpoint("signal")`. |
| B6 | minor | `src/atari_rescale/train.py:314-340`; `src/atari_rescale/recovery.py:44-91` | The common probe `runs/probes/<game>.npz` is outside the run directory, so quarantine never moves it. Phase-2 case: the plain c51 seed-1 builder builds the probe at 250K and is killed before its 250K generation is COMPLETE. The restarted lineage skips the build because the file exists. All runs still share one probe. But the probe's provenance (run_id, env_steps, add_count) then points to a lineage that no longer exists. | Pong probe checked: provenance `add_count 250837` equals the `add_count` of `ars-c51-pong-s1` gen-0000250000, so the existing Pong probe comes from a surviving lineage (`inspect4.py`). | In the builder's quarantine, move `probes/<game>.npz` aside if its provenance `add_count` exceeds the restore point's `add_count` and no other run has read it yet. If other runs have read it, keep it and record it as an incident. At minimum, log the case. |
| B7 | minor | `slurm-agentic-engineering/lib/preamble.sh:91-93`; `config.sh:34` (`AE_SIGNAL="B:USR1@120"`); `scripts/ars/run_pack.py:107-112, 149` | At the walltime notice (120 s before the limit), the preamble calls `scontrol requeue` at once. The requeue kills the job, and `run_pack` polls the notice file only every 5 s. The 120-second notice therefore never produces a signal checkpoint. A general job that reaches its 48 h limit loses up to 250K steps or 30 minutes per run. | Code read. PDC throughput in a 3-run general pack has not been measured over a full run. At 774 steps/s in the first minutes of job 11310211, a fresh 50M run needs about 18 h, so this case is unlikely but possible. | Let the preamble wait for the child (or for a short delay) before it requeues, or poll the notice file every second in `run_pack`. This is a harness change: run the harness self-tests after it. |
| B8 | minor | `reports/.../research-artifacts/run_manifest.json`; `scripts/ars/make_manifest_arx.py:46-52` | The manifest is out of date. `frozen_git_commit` is a017c94, but production runs at 2982291, which adds quarantine to the training path and the GPU memory policy. Every `expid` and `pool` comes from the superseded D-X9 layout (24 `arx-gen`, 24 `arx-pre`, 48 `arx-ln`). The `phase` field is absent. Example: `ars-pdc-breakout-s1` is listed as `arx-pre-pong-s1`/preempt, but it runs in `arx-p1-plain-breakout-s1`/general (job 11310211). | `python3` read of `run_manifest.json`. The file was last committed in b2c7cec. | Regenerate the manifest at the production commit with the current generator. Record the code commit of each run segment, for example from `config.json` and the `git_commit` fields in the model metadata. |
| B9 | minor | `src/atari_rescale/evaluate.py:271-281` | `EVAL_DONE` means only that no work is pending for the model files that exist. It does not check that all expected points exist: 74 evaluation points and 201 probe steps for a fresh run, and 55 evaluation points and 160 probe steps after 10M for a continuation. A model that is missing for any reason would pass unnoticed. | Code read. | Before writing `EVAL_DONE`, check the expected step set against the `model-*.msgpack.json` files that exist. A deleted model keeps its `.json`. |
| B10 | note | `scripts/ars/run_pack.py:71-77` | The GPU memory policy is plausible but not yet shown for a pack with PDC or LayerNorm at a probe point and at a checkpoint. A trainer cap of 0.25 × 46,068 MiB is about 11.2 GiB. The estimated trainer peak is 6.6 GiB of device replay plus a chunk slice of about 1.65 GiB (one 250K chunk, `_DeviceRows` slice or gather, `fastpath.py:24-31`) plus parameters, Adam state and workspace. That is about 9 GiB, under the cap. Evaluation workers have no cap (platform allocator). | Measured samples with the policy: job 11310076, max 28,721 MB, 2 samples, c51/hlgauss/c51. Job 11310211 (c51, hlgauss, pdc plain), latest sample 28,757 MB of 46,068 MB at 11:15:28. Its first PDC probe at 250K was still ahead (pdc at 209,243 steps). The 6 earlier samples of 11310211 read 0 MB during start-up. `arx-test-pack-resume` (pdc plain, ln c51, ln pdc) never ran. | Keep the D-X13 canary rule. Before releasing the LayerNorm packs, read the GPU maximum from `system/arx-p1-plain-breakout-s1.jsonl` after the 250K probe and checkpoint of `ars-pdc-breakout-s1`. |
| B11 | note | `src/atari_rescale/migration.py:3-10, 59-63` | The docstring says that `CONTINUATION.json` must name "this checkpoint's hash, generation and source path". `check()` compares only `source_config_hash`, `run_id` and `new_config_hash`. Together with "exactly 10M" and "legacy schema", this still identifies the checkpoint uniquely, but the docstring claims more than the code enforces. | Code read. | Also compare the restored generation's `COMPLETE` sha256 with `source_complete_sha256`, or correct the docstring. |
| B12 | note | `src/atari_rescale/recovery.py:26-27, 76-90` | Bookkeeping gaps: (a) `eval/retention.jsonl` is never moved, so it keeps retention records from discarded lineages. (b) The destination name has 1-second resolution, so two quarantines in the same second share a directory and the second overwrites `MANIFEST.json`. (c) A kill during the moves leaves a destination without a manifest and without a `recovery.jsonl` line. No output is credited wrongly in any of these cases. | Code read. | Move or annotate `retention.jsonl` records whose step is after the restore point. Add the pid or microseconds to the destination name. Write the manifest before the moves. |
| B13 | note | `src/atari_rescale/train.py:250-253, 283-300` | Restart accounting. `counters.restarts` does not count restarts from scratch. Truncation removes the `checkpoint` event of the restored generation. A `restart` event stays only in the output buffer until the next checkpoint, so a second kill loses it. Example: `ars-c51-pong-s1` shows `restarts 1` in `liveness.json` but no `restart` event (`out1.txt`). The only durable record of every restart is the `quarantine` line in `system/<label>.jsonl`. `recovery.jsonl` is written only when files move. | `out1.txt`. | Count restarts from `system/*.jsonl` quarantine events in the reports. Flush `events.jsonl` right after the `restart` or `config_migration` record. |
| B14 | note | `src/atari_rescale/retention.py:32-55`; `src/atari_rescale/evaluate.py:261-265` | Retention has no milestone guard in code, unlike `recovery.py:46-48`. Today only the read-only permissions protect the milestone: 0 writable entries. | `inspect2.py`. | Add the same `MILESTONE_MARK` refusal to `retention.apply`. |
| B15 | note | `src/atari_rescale/recovery.py:34-41`; `src/atari_rescale/train.py:256` | Every generation is sha256-verified three times at start-up: by quarantine in `run_pack`, by quarantine in `Run.run`, and by `restore`. Job 11310211 needed about 400 s from quarantine to the first training step. | `system/arx-p1-plain-breakout-s1.jsonl` quarantine time 1795881839, and the trainers' first `liveness.json` near 1795882255 (`out2.txt`). | Remove the duplicate quarantine (see B2), or reuse the verified list. |

## Verified items

1. **The milestone was never written (verified).** The 3,532 entries of `arx/milestone/ars-runs-stat-before.json`
   match the current size, mtime_ns and inode exactly: 0 differences, 3,532 files now. There are 0 writable entries
   under `ars/runs` (`inspect2.py`, about 11:12). By code: `seed_continuation.py` only reads SRC (`copytree`,
   `copy2`, `os.link`; lines 77-95) and asserts `src != dst` (line 114). `prune` and `discard_chunks_after` unlink
   only DST links (`checkpoint.py:110, 166, 175`). Quarantine refuses the milestone tree (`recovery.py:46-48`).
   Retention acts only inside `Worker.dir`, which is under the arx root (`evaluate.py:157, 263`).
2. **Migration accepts only the intended checkpoints (verified by code).** It requires `is_continuation` (plain
   c51/hlgauss, original games, seeds 1-2; `config.py:131-134`), a stored hash equal to the recomputed legacy hash, no
   `horizon` key, exactly 10,000,000 steps, and a `CONTINUATION.json` that matches the run id and both hashes
   (`migration.py:41-63`). All 16 `CONTINUATION.json` files name `gen-0010000000`, 10,000,000 steps, distinct
   old→new hashes and 4 linked chunks (`out3.txt`). A restart before the first extension checkpoint passes migration
   again, and truncation to the legacy offsets removes the earlier `config_migration` event. Production confirms
   this: `ars-c51-breakout-s1` has 1 `config_migration`, 1 `horizon_continuation` and 1 `restart` event after three
   lineages.
3. **The pending action at the horizon matches an uninterrupted run (verified by code; claimed by test).** At the
   horizon, the legacy loop at 52a714b stores the last transition. It then runs `train_and_act(select=False)`
   mid-episode, or skips `begin_episode` at an episode end (`git show 52a714b:src/atari_rescale/train.py`). The
   current loop has the same order (`train.py:402-420`). `legacy_pending` derives the skipped work from
   `episode_end|terminal` of row `(add_count-1) % capacity`. This is the row `_write` filled last
   (`replay.py:45-56`), so the test is equivalent to `next_is_episode_start`. On continuation, `select` uses
   `epsilon_at(training_steps)` after the train-check increment, as the uninterrupted path does (`train.py:142-147`;
   `fastpath.py:117-126`), and draws `act_rng` in the same order. `begin_episode` calls the same
   `train_and_act(select=True)`. The parametrized bitwise test covers ref/fused × mid-episode/episode-end
   (`tests/ars/test_continuation.py:80-136`). The auditor did not run it.
4. **No schedule is reset or stretched (verified by code).** Epsilon, the update period (4), the target period (8,000)
   and the warm-up (`add_count > 20,000`) use only `training_steps` and `add_count`, which restore from the
   checkpoint (`train.py:149-175, 266, 272`). `total_env_steps` enters none of them. The shared settings are proven
   equal by the hash check. The model, checkpoint and diagnostic schedules continue from the restored
   `next_model_step`, `env_steps` and `updates`.
5. **Continuations do not re-run evaluations at or before 10M (verified).** `seed_continuation.py` copies no models.
   The worker reads only its own `models/` (`evaluate.py:167-172`). In production, every continuation's models start
   at 10,250,000.
6. **Seed lists (verified).** All 608 milestone evaluation files (16 runs × 19 points × 2 modes) have exactly the
   seeds of `eval_seeds(game, mode, kind)`, with `final` at 10M and 100 episodes, and `intermediate` elsewhere with
   10 episodes (`out3.txt`). The 10M list is the completed study's list. In the manifest, the lists `intermediate`,
   `final`, `final50m` and `aux50m` hold 220 distinct seeds per game and mode, so `final50m` is disjoint from `final`.
   The lists depend only on (kind, game, mode, index), never on method, architecture or seed (`evaluate.py:49-50`).
   There are 74 evaluation points (`config.py:16-21`).
7. **Probe (verified).** Only plain c51 seed 1 builds the probe (`train.py:320-322`). The original-game probes in
   `arx/runs/probes` have the same sha256 as the milestone files (Asterix, Breakout, Qbert, Seaquest; `out1.txt`).
   The Pong probe has provenance `add_count 250837`, equal to the add_count of `ars-c51-pong-s1` gen-0000250000.
8. **Quarantine ordering in `run_pack` (verified by code).** For each run, quarantine runs before that run's trainer
   and worker start (`run_pack.py:80-96`). B2 describes the one remaining race.
9. **Kill during a write (verified by code).** Models, evaluations, probes, `TRAIN_DONE` and `EVAL_DONE` use atomic
   rename (`checkpoint.py:46-53`). A kill between a model's `.msgpack` and its `.json` leaves a step after the restore
   point, which quarantine moves (the regex matches `.tmp.*` and `.json`; `recovery.py:26, 61-65`). A kill during
   `write_checkpoint` leaves a chunk that starts at the restored `add_count` (`discard_chunks_after` removes it) and a
   `.tmp-gen-*` directory (`prune` removes it). Generations without a valid `COMPLETE` are skipped
   (`checkpoint.py:137-152`). B3 is the one exception, before the first checkpoint.
10. **Buffered logs (verified by code).** Logs use a 64 KB buffer (`train.py:120-124`) and are fsynced inside
    `log_offsets()` before the offsets are stored (`train.py:126-134, 238`). A SIGKILL loses only records after the
    checkpoint, and restore truncates those anyway (`train.py:283-287`). This is consistent.
11. **Recipes (verified).** 32 recipes cover 96 unique cells, seeds 1-2 only. No recipe mixes phases. Plain runs go to
    general, LayerNorm runs to preempt. The labels match the file names. Each done-predicate lists the recipe's 3 run
    ids and keeps `\$USER` escaped (a text parse of `exp/arx-p*.sh`). The preamble `eval`s the predicate at run time
    (`preamble.sh:113-115`). `run_pack` refuses seeds outside `SEEDS=(1,2)` (`run_pack.py:64-66`).
    `is_continuation` excludes seed 3.
12. **Retention order (verified by code and data).** A model is thinned only after its probe, its evaluations and (for
    PDC at 50M) the auxiliary readouts are DONE (`evaluate.py:248-265`). Production agrees. `ars-hlgauss-breakout-s1`
    and `ars-c51-breakout-s1` model-10250000 were deleted only after `probe-0010250000.json` existed (`inspect4.py`).
    `ars-c51-spaceinvaders-s2` keeps both models because no SpaceInvaders probe exists yet.
13. **Restart state in production (verified).** No directory has a stale model, evaluation or probe after its newest
    generation. Episode numbers are contiguous in every `episodes.jsonl` (`out1.txt`). Job 11310211 quarantined 0
    files for c51-breakout-s1 (restore point 10,250,000), hlgauss-breakout-s1 (10,262,435) and pdc-breakout-s1 (none).

## Open questions

1. The full test suite (134 tests) last ran at a017c94. The three recovery tests were added at 2982291. Did the full
   suite run at 2982291? Unknown.
2. Real interruption and resume of a packed job with PDC and LayerNorm runs (`arx-test-pack-resume`) is still OPEN in
   `validation.md` Pass 3. The quarantine path has run in production only with 0 files moved.
3. What is the peak GPU memory of a 3-run pack at a PDC probe and a PDC checkpoint under the 0.25 cap (B10)? Job
   11310211 answers this soon after `ars-pdc-breakout-s1` reaches 250K.
4. Who resubmits a general job that ends TIMEOUT, or that ends 0 without all `EVAL_DONE` files (B2)? No automatic
   path exists, by design. The hourly review must check each run's `EVAL_DONE` against its job state.
