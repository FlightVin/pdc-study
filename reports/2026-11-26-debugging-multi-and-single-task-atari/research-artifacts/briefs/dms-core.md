# Brief dms-core — single-game trainer for study 3 (Groups A, B and PDC)

## Objective
Extend the tested study-2 trainer `src/pdc_mta/` so that ONE command trains K packed independent single-game
learners for study 3, with either network (Group A = study-2 IMPALA network; Group B = study-1 Nature-DQN network),
the study-3 evaluation schedule, per-episode evaluation records, two retained recovery checkpoints, milestone
parameter files and explicit step/update counters. Every study-2 default must keep its old behaviour (new behaviour
only behind new flags), so the study-2 tests still pass.

The requirement is `reports/2026-11-26-debugging-multi-and-single-task-atari/research-artifacts/project.md`
(sections 4–13). Read it fully first. The study-2 spec is
`reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts/mta-spec.md`.
Read `slurm-agentic-engineering/inv/p1d-common.md` (common rules) and follow it, with these differences: your dev name
is `dms-core`; you MAY read `src/pdc_initial/nets.py` (the Group B source; re-implement it, do not import it);
you may edit only the paths in Scope.

## Scope
Touch only: `src/pdc_mta/{config.py,net.py,anchors.py,train.py,envs.py,replay.py,logging_utils.py}`,
new tests under `tests/pmt/` (names `test_dms_*.py`), new `scripts/study3/` (bench script, env script).

Required changes:
1. **Single game.** `--games Breakout` (one game; also comma lists). With one game: `n_tasks=1`, `per_game=256`, the
   embedding table is 1×32, still L2-normalised (project.md §5.1). Replay capacity 100,000 transitions for that game.
   Check every place that assumes 26 games (batch stratification, Gbar arrays, logs, HNS tables, horizon check).
2. **Group B network** `--net nature` (default `impala`): conv 32 8×8/4 → ReLU → conv 64 4×4/2 → ReLU → conv 64 3×3/1
   → ReLU → flatten → Dense 512 → ReLU, SAME padding, input uint8/255, xavier-uniform kernels, zero biases (as
   `src/pdc_initial/nets.py`). No LayerNorm, no residual, no task embedding. Output heads: one plain linear layer per
   head (A·size outputs, xavier-uniform, reshaped to (B, 18, size)), NOT dueling — the study-1 head structure. PDC on B:
   base head + 8 level heads, each its own linear layer on the shared 512 features. Group A keeps the study-2 network
   exactly (flax default init). Keep the `{"trunk","heads"}` parameter split so per-head gradient code works for both.
   Write into `config.py` a `net` field that enters the shape key and the resolved config.
3. **Evaluation schedule** `--eval-schedule dms`: steps 25k, 50k, …, 500k (every 25k) and 550k, 600k, …, 1.25M (every
   50k): 35 points. Assert the count. 10 complete episodes per point, ε = 0.001, sticky 0.25, separate env pools and
   RNG, nothing enters replay, counters, Gbar or optimiser state.
4. **Evaluation records.** Per episode, one JSON line in `eval_episodes.jsonl`: run seed, game, eval index, eval step,
   episode index, eval env seed, raw score, length, termination reason (`game_over` | `truncation`), head, config hash,
   commit, attempt/restart count. The eval seed schedule is a fixed function of (run seed, game, eval index, episode);
   write it into the resolved config. A resumed run must not duplicate an evaluation that already completed (record
   completed eval indices in the checkpoint) and must redo one that did not complete. Keep the existing summary
   `eval.jsonl` too.
5. **Counters.** Log training transitions, optimiser updates and replay samples drawn, separately, in curve bins and
   eval records. Assert at each eval point and after restore: updates == 2·max(0, t − 1600). At 1.25M this is
   2,496,800.
6. **Checkpoints.** Keep the TWO newest validated recovery checkpoints (write new, verify, switch LATEST, then delete
   only checkpoints older than the previous one). Save at every eval point and every `--ckpt-secs` wall seconds
   (default 1800) besides `--ckpt-every`. The checkpoint must hold everything in project.md §12 (it mostly does; add
   counters, completed-eval records, eval seed schedule, the replay-sample counter, attempt count). On restore, verify
   counters and schedules. Separately, at every eval point write online+target parameters only (no optimiser, no
   replay) to `<ckpt>/milestones/step-<N>.npz` (never rotated).
7. **Diagnostics hook.** At each eval point, after evaluation, call `self.run_diagnostics(eval_index)` if a
   `--diag-module MODULE` is given: `importlib.import_module(MODULE).run(trainer, eval_index)`. Another agent writes
   that module; you only add the hook, pass it the trainer, and make sure it can draw replay windows with its OWN key
   (expose a method `sample_windows(k, n, key)` returning the same batch structure the update uses, with Gbar
   applied) without touching training RNG. Also record the actual parameter change over the first training step after
   each eval point (2 updates), per top-level module (encoder/conv trunk, torso, each head) as L2 norm, plus the
   parameter L2 norm before it, into `diag_update.jsonl`.
8. **Bench script** `scripts/study3/bench.py`: for `--net impala|nature`, `--anchor hl|c51|pdc_hl_c51`, K in a list,
   one game: run warm-up (learning_starts small via TEST flag) then time N joint steps; print per K: joint steps/s per
   learner, aggregate, optimiser updates/s, peak GPU memory (jax memory stats), host RSS. One JSON line per K.
9. **Env script** `scripts/study3/env.sh`: same as `scripts/env_study2.sh` but `export S3=$PROJ_DATA/study3`.

## Success criterion
```
AE_DEV_CPUS=8 scripts/study2/devrun.sh dms-core 'python -m pytest -q -x tests/pmt'
```
→ all old tests pass and new `test_dms_*` tests pass. New tests must cover: Group B layer shapes and parameter count
(print both networks' counts per head type); single-game batch and embedding shape; eval schedule = 35 points with the
exact values; eval isolation (training RNG/state identical with and without an eval); counters at 1600/1601/… ;
two-checkpoint retention; interrupt-and-resume on a tiny run (`--stop-after`, then resume) gives the same counters
and no duplicate eval records; a REAL generated configuration test: build the config exactly as the CLI would for
each of the 6 families (A/B × hl/c51/pdc_hl_c51, game Breakout) and assert m=101, support [−10,10], sigma 0.75·20/101,
lr 1e-4, batch 256, utd 2, learning_starts 1600, n_step 3, L 8, replay 100k, eps schedule, gamma 0.99, tau 0.005,
AdamW wd 1e-4 eps 1.5e-4, sticky 0.25, steps 1,250,000.
Then run the bench on the GPU standby and report the numbers:
```
AE_DEV_CPUS=8 scripts/study2/devrun.sh dms-core 'python scripts/study3/bench.py --net nature --anchor c51 --K 1,2,4,8 && python scripts/study3/bench.py --net impala --anchor c51 --K 1,2 && python scripts/study3/bench.py --net impala --anchor pdc_hl_c51 --K 1'
```

## Do NOT
- Do not change any numerical setting of the protocol (project.md §6–§9), the losses or the targets in `losses.py`/
  `heads.py`, or study-2 defaults. Do not switch to bf16/mixed precision.
- Do not write the §14 diagnostics themselves (only the hook and `sample_windows`).
- Do not submit Slurm jobs, run anything longer than 20 minutes, or use more than 8 CPUs.
- Do not commit, push or run state-changing git commands. Do not touch `reports/` or `slurm-agentic-engineering/`.

## Report back (final message, ≤ 60 lines)
Changed files; the exact test command and its final pytest summary line; the bench JSON lines; parameter counts of
both networks; every SPEC-QUESTION and every choice the spec did not fix; anything not verified.
