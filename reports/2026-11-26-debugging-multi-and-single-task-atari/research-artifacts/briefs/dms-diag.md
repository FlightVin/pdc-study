# Brief dms-diag — study-3 checkpoint diagnostics (project.md §14)

## Objective
Write `src/pdc_mta/diag3.py`: the diagnostics that study 3 computes in-process at each of its 35 evaluation points
for every learner. Output must be compact, reproducible and complete for project.md §14. Another agent (`dms-core`)
is concurrently adapting `src/pdc_mta/train.py` to single-game runs and adding a hook that calls
`diag3.run(trainer, eval_index)` after each evaluation, plus `trainer.sample_windows(k, n, key)` that returns the same
batch dict the training update uses (Gbar applied) for learner k, drawn with the given key only.

Read first: `reports/2026-11-26-debugging-multi-and-single-task-atari/research-artifacts/project.md` (§5, §8, §9,
§14 in full), `reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts/mta-spec.md`,
`slurm-agentic-engineering/inv/p1d-common.md` (common rules; follow them; your dev name is `dms-diag`).
Then read `src/pdc_mta/{anchors.py,losses.py,heads.py,net.py,train.py}` and `src/pdc_mta/diag/measure.py` (study-2
measurements: reuse definitions where they exist, especially the dormant-unit threshold and effective-rank code).

## Scope
Touch only: new `src/pdc_mta/diag3.py`, new `tests/pmt/test_dms_diag.py`.

Design:
- Pure core: `compute(anchor, cfg, params, target_params, opt_state, batch, gbar, key, probe_obs=None) -> dict` for ONE
  learner (no vmap), plus `run(trainer, eval_index)` that loops over the trainer's K learners (use `tree_index` on
  the stacked learner state as train.py does), draws `n = cfg.diag_windows` (default 1024; add the field to the dict
  you write, not to config.py — read it with `getattr(cfg, "diag_windows", 1024)`) windows per learner with key
  `fold_in(PRNGKey(seed), 0xD1A6 + eval_index)`, calls `compute`, and appends one JSON line per learner to
  `<out>/s<seed>.../diag.jsonl` (use the trainer's per-run output folder) plus a compact `.npz` of the per-state
  arrays needed to reproduce report quantiles (float16 where enough; keep each file < 300 KB).
- Must not change training state or training randomness: no optimiser step, no Gbar update, no replay write; gradients
  are computed with `jax.grad` on the diagnostic batch only. Must work for heads of `hl`, `c51` and `pdc_hl_c51` and
  for both networks (Group A IMPALA: modules encoder / embedding / torso / heads; Group B Nature: conv trunk / dense /
  heads). Find module groups from the parameter tree names; record the grouping in the output.
- Quantities (all of §14; distributions as median, p10, p90, max where it says so):
  - Reward scale Gbar (current) — the history is already in train logs; just record current.
  - C51 heads (and PDC levels): target mass below/above [−10, 10] BEFORE projection (from shifted discounted atoms
    r + γⁿ(1−d) z_j weighted by target probs), target mean before and after projection, signed and absolute
    projection-induced mean change.
  - HL-Gauss heads: fraction of scalar targets clipped and the clipped magnitude |y − clip(y)|.
  - Every categorical head: predicted mass in the end atoms/bins (first and last).
  - Loss per head; per-module gradient L2 norm and RMS (before any update); per-module parameter L2 norm; nonfinite
    counts for losses, activations, gradients, parameters.
  - PDC: gradient on shared (trunk) parameters from the base loss alone, from each level loss, and from the sum of
    level losses; their norms; cosine(base, level k) for k = 1..8 and cosine(base, sum of levels); count zero-norm
    cases separately instead of dividing by zero.
  - Activations per module (use flax `capture_intermediates` or sow): mean, std, RMS, fraction exactly zero; per-state
    L2 norm of the 512-d feature; dormant fraction in the 512-d layer with study 2's threshold definition (write the
    definition into the output); effective rank = exp(entropy of normalized singular values) of centered features
    (record sample count). Group A: stats before and after each LayerNorm and the task-embedding norm.
  - Values: expected value per state and action; top-1 minus top-2 action value; per head: predictive std, IQR and
    categorical entropy, for the acting (base) head's greedy action and averaged over actions; predicted vs target
    spread on the same samples. PDC: each level's mean-value difference from the base, greedy-action disagreement
    rate with the base, spread per level. Label head semantics in the output (e.g. `hl_base_3step_smoothed`,
    `c51_level_k_1step_recursive`).
  - Runtime: diagnostic wall time; GPU memory if available.
- Optional `probe_obs` (fixed shared observation set, (N, 84, 84, 4) uint8): when given, also compute the feature
  and output statistics on it and store them under a separate key `probe`. Look for study 1's probe states under
  `/data/user_data/$USER/pdc-study/probes/` (from a cluster job via devrun only; inspect format, count, provenance);
  write a loader `load_probe_obs(game)` returning ≤ 1024 stacks or None, and document the provenance in the module
  docstring.

## Success criterion
```
AE_DEV_CPUS=4 scripts/study2/devrun.sh dms-diag 'JAX_PLATFORMS=cpu python -m pytest -q tests/pmt/test_dms_diag.py'
```
→ passes. Tests (small networks/fixtures allowed, but also one test on the real anchor built by `anchors.make` with the
real study-3 settings m=101, [−10,10]): projection mass-below/above on a hand-made target with known answer; HL clip
fraction on known targets; cosine/zero-norm handling; effective rank of a known matrix; diagnostics leave params,
opt_state and a training key-derived sample bitwise unchanged; runs for hl, c51, pdc_hl_c51 on both networks (if the
Group B network is not yet present in `net.py`, mark that test skipped with a clear reason and say so).
Also report the measured wall time of `compute` for n = 1024 on the GPU standby for the IMPALA pdc_hl_c51 anchor:
```
AE_DEV_CPUS=4 scripts/study2/devrun.sh dms-diag 'python -c "<your timing snippet>"'
```

## Do NOT
- Do not edit `train.py`, `anchors.py`, `losses.py`, `heads.py`, `net.py`, `config.py` or any existing file.
- Do not change any protocol setting. Do not submit jobs, commit, push, or touch `reports/` /
  `slurm-agentic-engineering/`. Do not use more than 4 CPUs or run anything longer than 15 minutes.

## Report back (final message, ≤ 50 lines)
Files; exact test command + pytest summary line; GPU timing; output schema (keys) in brief; study-1 probe provenance
found (or not); SPEC-QUESTIONs and choices the spec did not fix; anything unverified.
