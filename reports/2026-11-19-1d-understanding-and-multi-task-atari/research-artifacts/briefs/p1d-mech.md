# Brief p1d-mech — code for the Part B mechanism checks C1–C3 (owner amendment H2)

## Objective
Add the options, outputs, tests and one analysis script that the Part B mechanism checks need. The checks test three
explanations of the Part B results (report 00 §8, "Part B"): lock-in of the mean critic (C1), the explorer only
re-ranks candidates drawn from π (C2), and spurious spread and deep-level lag in learned levels (C3). The design and
the predictions are fixed in `RA/DECISIONS.md` (entries 2026-11-20 13:30 and the correction after it). Read them
first. Do not change the design; if it cannot be implemented as written, stop and say why.

Paths are relative to the root of your worktree (abbreviation `RA` =
`reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts`). `<SCRATCH>` is the scratch folder
named in your prompt.

## Read first
1. `RA/DECISIONS.md`, the two entries above (design, predictions, correction).
2. `src/pdc_toy1d/explore/critic.py` (`TabularCritic`, `ExactLevels`), `agents.py` (`_Scorer`, `run_control`,
   `run_policy_evaluation`, `RunStreams`, `stream_keys`, `evaluate_snapshots`, `discovery_commitment`),
   `run_partB.py` (measures 1–3, parser), `tasks.py`, and `tests/p1d/test_explore.py`.
3. Report 00 §3.2 and §7 (what the registered measurements are).

## What to build (every default must give bit-identical results to the current code)
1. `TabularCritic`:
   - `q_step="const"` (default, step 0.1 as now) or `"1/n"`: Q0's step at (run, s, a) is 1/n, where n counts that
     pair's active updates including the current one. Applies to Q0 only.
   - `level_step=None` (default: equal to `step`): the step of the level-logit update only.
   - `fixed_q_target=None` or an array [R, S, A]: when given, the target table Qt is set to it at construction and
     is never overwritten by the target copies. The online Q0 keeps learning as now, but no target reads it.
2. `run_policy_evaluation` and `run_control`: pass `q_step`, `level_step`, `fixed_q_target` (evaluation only) through.
3. `run_control`:
   - `n_cand=4` (default). For `n_cand > 4`, the first 4 candidates are drawn exactly as now (same stream columns);
     the extra `n_cand − 4` come from a separate stream `RunStreams(stream_keys(seeds, *stream_key, 2), n_cand − 4)`,
     drawn with the same rule (`sample_actions` from π). So the 16 candidates are a superset of the 4 at every step
     until the trajectories diverge, and the default draws no extra numbers. Raise for `n_cand < 4`. The evaluation
     (`evaluate_snapshots`) keeps 4 candidates in every case.
   - New outputs, always returned, consuming no random numbers: `choice_block` [R, V] float32, the share of active
     steps whose candidates hold at least 2 distinct actions (per block of `eval_every` episodes, like
     `disagree_block`); `q_snap` [R, V, S, A] float32 (already computed inside; return it).
   - For `kind == "learned"` with `warmup > 0`: at the step each run finishes its warm-up episode count, record
     `warm_levels` [R, A, K, n] (online level probabilities at `task.start`) and `warm_w1` [R, A, K]: the W1 between
     each learned level-k law and the exact level-k law at (`task.start`, a) under that run's current Q0 and π,
     computed as the data-consistent oracle does (the run's own outcome counts; track them for this arm). Use
     `ExactLevels` exactly as `_Scorer` uses it for `oracle`, and `pdc_wdist` for W1 (learned law on `grid.z`).
     Also record `warm_w1_model` with the true model (as `oracle_model`). If the exact law is not defined for a
     pair (no data), store NaN and say so in the report.
4. `run_partB.py`: options `--q-step {const,1/n}`, `--level-step`, `--fixed-q-target {none,exact}` (measure 1 only:
   the exact Q^π of each run's fixed policy, which measure 1 already computes as `q_true`), `--n-cand`, and `--tag`.
   A non-default option requires `--tag`; the tag is appended to every output file name and stored in `meta` with
   all option values. With no new option, file names and contents stay exactly as now. Add to the compact files
   of measures 2 and 3: `choice_mean` (like `disagree_mean`); in measure 3 also, per run, the Q0 gap trace at the
   fork, `q_gap_fork` [P, n, V] = Q0(start, coin_action) − Q0(start, other action) at each snapshot, and
   `warm_w1`, `warm_w1_model` for the learned arm. Keep the compact files small (float32; no per-step arrays).
   Measure 2 also needs `--k` filtering like measure 3 if that is simpler than running all registered k.
5. `scripts/study2/analyze_mech.py` (runs on the laptop: numpy and json only; it must not import `pdc_*`). Inputs:
   the registered compact files (`--ref`: folders of `p1d-b-m13` m1/m3 and `p1d-b-m2` m2) and the new ones
   (`--new`). Output `mech_tables.md` and `mech_tables.json`:
   - reproduction: for each default-option new file, exact equality of every array with the registered file
     (ignore `meta` fields `wall_s` and any clock field; list them);
   - one table per prediction P1.1–P3.5 in DECISIONS: the measured value, the paired difference against the
     baseline with a 95 % bootstrap interval over seeds (2,000 resamples, fixed seed), the threshold from
     DECISIONS, and the verdict word (supported / refuted / undecided) by the rule written there. Put each rule in
     one small function with a docstring that quotes the DECISIONS text;
   - descriptive tables for P1.3 and P3.2.
6. Tests in `tests/p1d/test_mech.py` (pytest):
   - defaults bit-identical: `run_control` (task B N 10 and B2a, 2 arms, 3 seeds, 60 episodes, warm-up 20) and
     `run_policy_evaluation` give identical arrays with every new option passed at its default value and with none
     passed; the old keys are unchanged;
   - `n_cand = 16`: the first 4 candidates equal the default draw (test the draw function directly);
   - `q_step = "1/n"`: with a constant target, Q equals the running mean of the targets after each update;
   - `fixed_q_target`: Qt equals the given array after many target-copy intervals;
   - `level_step=None` equals `level_step=step`;
   - `disagree_block ≤ choice_block` in every block; `choice_block = 0` when π puts all mass on one action;
   - `warm_w1`: shapes; 0 when a learned law equals the exact law (test the helper); NaN handling;
   - `run_partB` naming: no tag → old names; non-default option without `--tag` → error.
   - analysis script: verdict functions on hand-made inputs at, above and below each threshold.

## Do NOT
- Do not run project code, tests or experiments on this laptop (no `python -m pytest`, no imports of `pdc_*`).
  `python3 -m py_compile <file>` is allowed. The orchestrator runs the tests on the cluster.
- Do not use ssh, the cluster, `ae`, Slurm, W&B or the network.
- Do not change any default behaviour, random-stream layout, registered file name or registered constant.
- Do not edit anything outside `src/pdc_toy1d/explore/`, `scripts/study2/analyze_mech.py` and
  `tests/p1d/test_mech.py` (plus `tests/p1d/test_explore.py` only if an existing test must learn a new key).
- Do not touch `src/pdc_mta/`, reports, research artifacts, the harness folder, the vault or the OGPO repo.
- Do not push, merge, rebase or switch branches. Commit on your branch only, in small commits.
- Do not add dependencies. Do not write personal names, usernames or home paths into any file.

## Success
- `python3 -m py_compile` passes for every changed file.
- The orchestrator's run on the cluster: `env CUDA_VISIBLE_DEVICES= PYTHONPATH=src <venv2 python> -m pytest -q
  tests/p1d/test_explore.py tests/p1d/test_mech.py` passes.
- Rerunning measures 1–3 with defaults gives files identical to the registered ones (checked by the analysis script).

## Report (your final message)
Short and plain: the commits (`git log --oneline main..HEAD`); every option and output added, with file and function;
how the 16-candidate superset and the warm-up W1 are implemented; each verdict rule as coded; what you could not
implement as written and why; anything in the existing code that looked wrong (report it, do not fix it).
