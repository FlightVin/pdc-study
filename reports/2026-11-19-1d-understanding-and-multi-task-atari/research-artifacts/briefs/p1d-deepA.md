# Brief p1d-deepA — code for the Part A deep check (owner amendment H3)

## Objective
Write the code for the Part A deep check: exact fixed points of every tabular learner, an error decomposition
against them, an independent recomputation of the stored distances, representation-sensitivity tables, two small
runner options, tests and one laptop analysis script. The design and the predictions are fixed in
`RA/DECISIONS.md`, entry 2026-11-20 19:19 ("H3 Part A deep check"). Read it first. Do not change the design; if a
part cannot be implemented as written, stop that part and say why in your report.

Paths are relative to the root of your worktree (`RA` = `reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts`).

## Read first
1. `RA/DECISIONS.md`, entry 2026-11-20 19:19 (items D, N, V, S, M and the predictions).
2. `src/pdc_toy1d/chain.py` (`outcomes`, `make_variant`, `true_values`, reward noise R2), `gt.py` (`Grid`,
   `ground_truth`, `level_k_laws`, `_NoiseConv`, `_project`), `heads.py` (`Support`, `make_support`,
   `project_np`, `c51_atoms`, `hl_encode`, `hl_mean`, `pc51_direction`, `quantile_taus`, `qr_grad_np`,
   `build_targets`, `head_law`), `tabular.py` (`directions`, `_loop`), `run_partA.py` (`LawRef`, `pred_law`,
   `GTContext`, `measure`, `report_learner`, `parse_args`, the stored `.npz` layout), `mlp.py` (only for item M).
3. Report 00 (`reports/2026-11-19-1d-understanding-and-multi-task-atari/00 — 1d-understanding.md`) §3.1 and §6.

## What to build
1. **`src/pdc_toy1d/fixedpoint.py`.** For a `LearnerSpec`, a `Support` and a variant, return the fixed point (FP)
   of the learner's expected tabular update, in the same parametrisation as a learned table (value; logits for
   `hl`/`cat` heads, any constant offset; quantiles θ for `quant` heads), with a leading axis of length 1, so the
   existing measurement code accepts it. The expected update at state s averages the update direction of
   `tabular.directions` over the exact outcomes of `chain.outcomes(variant, s)` and, for G and T, over the reward
   noise (R2: added to every transition). Use disc = γ(1 − done). States are sampled uniformly, so the FP is the
   point where the expected direction is zero at every state, head by head:
   - value head: V = `chain.true_values` (check that the expected MSE direction is ≤ 1e-12 there);
   - `cat` (C51, C51 levels): p(s) = E[Π(target)] — the C51 projection is linear in the input measure, so this is
     Π applied to the law of r + n + γZ(s′). For G and T build that law on the GT grid (reuse the GT noise
     convolution; the same truncation as the GT) and project the grid points with their masses;
   - preconditioned C51 (`pc51`): the same FP as C51 (CᵀC is invertible). Return C51's FP and verify that
     `pc51_direction` averaged over outcomes is ≤ 1e-9 there;
   - `hl` (HL-Gauss base): p(s) = E[hl_encode(r + n + γ·hl_mean(p(s′)))]; integrate over the noise numerically;
   - `quant` (QR, QR levels): θ_i(s) is the root of the expected `qr_grad_np` direction (mean over the J target
     samples, the outcomes and the noise); it is monotone in θ_i, so use bisection to 1e-10; for G and T integrate
     over the noise law numerically. Respect κ (registered 1, control 0.01; item S also 0.1);
   - PDC levels: base first; level 1's target is built from the base value at s′ (`build_targets`: the y of the
     base head), level k ≥ 2 from level k − 1 at s′ (C51 levels: projected; QR levels: J = M samples, J = 1 at k = 1);
   - variant S has a self-loop (slip): iterate each state's equation to convergence (contraction, γ = 0.9);
     process the chain from the terminal end leftwards.
   Report each FP's residual (max |expected direction|) per head; it must be ≤ 1e-8 (1e-6 for noise-integrated
   heads, stating the integration error).
2. **Representation floors** (same module or a small helper): per state, for the GT law (and for each level-k
   target law): the nearest-atom law on the head's support, the Cramér (C51) projection, and the W1-optimal
   M-quantile law (quantiles of the GT at τ_i = (2i − 1)/(2M)). For HL-Gauss use its bin centres as atoms.
3. **`src/pdc_toy1d/deep_partA.py`** (driver, run on Babel only), sub-commands or flags:
   - `--decompose`: for every variant × learner (κ = 1: 9 learners; κ = 0.01: QR, PDC MSE+QR L4, L8) read the stored
     tables (`$S2/p1d/tab200_results/<run>/<V>/partA*/report_tabular_<V>_<learner>.npz`, keys `table_<head>`,
     `per_seed`, `metrics`, `seeds`), compute the FP, and per head × state: e_rep, e_fp, e_sgd (per seed; mean and
     95 % percentile bootstrap interval over seeds, 2,000 resamples, fixed seed), e_tot (recomputed). Use the
     registered W1 code (`measure`/`pdc_wdist`) for these. PDC levels: also against the own level-k target with the
     registered definition (read `measure`); for the FP use the level-k target built from the FP base value.
   - `--verify-w1` (item V1): an **independent** W1 for 1-D laws (merge the two supports, integrate |F − G|), written
     in this module, importing neither `pdc_wdist` nor the `run_partA` measurement functions; recompute every stored
     final-checkpoint W1 (variant × learner × head × state × seed; the `per_seed` array, metric "w1" to the full GT)
     from the stored tables and the GT; report max |Δ| and every entry with |Δ| > 1e-3. The head-to-law rules
     (which atoms or points a head represents) must follow `run_partA.pred_law`; re-implement them, do not call it.
   - `--per-state` (item V4): exact per-state tables (seed mean and interval) of A1 (own-target W1 of each level),
     A2 (level k's W1 to the full GT against γ^(10 − s) for s ≤ 10 − k and 0 beyond), A4 (MSE W1 − mean absolute
     deviation) for every variant.
   - `--sensitivity` (item S): FPs only, variants C, S, G, T: C51 and PDC HL+C51 L8 levels with m ∈ {51, 101, 201};
     QR with M ∈ {32, 200} × κ ∈ {1, 0.1, 0.01}; HL-Gauss σ/bin ∈ {0.5, 0.75, 1.0}; tables of e_rep and e_fp
     (state means, and per state for C).
   - Outputs: compact JSON and Markdown tables under `--out` (float32 or rounded to 6 digits; total ≤ 1.5 MB); any
     large array under `--raw`.
4. **`run_partA.py`, two options (defaults leave every output unchanged):** `--report-updates N` overrides the
   report phase's update count (item N); `--rep-seeds` already exists. Write outputs of a run with a changed option
   only under the `--out`/`--raw` given (no name change needed; the recipe gives new folders).
5. **`scripts/study2/analyze_deepA.py`** (laptop; numpy and json only; must not import `pdc_*`): reads the compact
   outputs and writes `deepA_tables.md` and `deepA_verdicts.json`: one table and one verdict word (supported /
   refuted / undecided) per prediction P-D1…P-D6, P-N1, P-S1, P-M1 and V1–V4, each rule in one small function whose
   docstring quotes the DECISIONS text.
6. **Tests, `tests/p1d/test_fixedpoint.py`** (pytest; fast, < 2 min on 4 CPUs):
   - variant D: every head's FP equals the GT up to its representation (W1 ≤ 1e-9 where 0 is an atom);
   - variant C: value FP = true values; C51 FP satisfies p = E[Π(target)] to 1e-12; pc51 FP = C51 FP and the
     averaged pc51 direction ≤ 1e-9; QR FP residual ≤ 1e-8 for κ = 1 and 0.01;
   - as κ → 0 (0.001) with M = 200 the QR FP's W1 to the W1-optimal 200-quantile law of the GT is small (≤ 0.01 in C);
   - noise integration (G): the C51 FP's expected direction, re-estimated by Monte Carlo with 10⁶ noise draws at
     three states, is ≤ 3 standard errors from 0;
   - the independent W1 agrees with `pdc_wdist` on random discrete laws to 1e-12, and with the stored metric for one
     hand-built table;
   - `--report-updates`: absent → the report phase's update count and outputs are unchanged.

## Do NOT
- Do not run project code, tests or experiments on this laptop (no `python -m pytest`, no imports of `pdc_*`).
  `python3 -m py_compile <file>` is allowed. The orchestrator runs the tests on the cluster.
- Do not use ssh, the cluster, `ae`, Slurm, W&B or the network.
- Do not change any default behaviour, random stream, registered constant, file name or stored-array layout.
- Do not edit anything outside `src/pdc_toy1d/fixedpoint.py`, `src/pdc_toy1d/deep_partA.py`,
  `src/pdc_toy1d/run_partA.py` (the one option only), `scripts/study2/analyze_deepA.py`,
  `tests/p1d/test_fixedpoint.py`.
- Do not touch `src/pdc_mta/`, `src/pdc_toy1d/explore/`, reports, research artifacts, the harness folder, the vault
  or the OGPO repo.
- Do not push, merge, rebase or switch branches. Commit on your branch only, in small commits.
- Do not add dependencies (numpy, scipy and the venv's packages only). Do not write personal names, usernames or
  home paths into any file.

## Success
- `python3 -m py_compile` passes for every changed file.
- The orchestrator's run on Babel: `env CUDA_VISIBLE_DEVICES= PYTHONPATH=src <venv2 python> -m pytest -q
  tests/p1d/test_chain_gt.py tests/p1d/test_heads_learn.py tests/p1d/test_wdist.py tests/p1d/test_fixedpoint.py` passes.

## Report (your final message)
Short and plain: the commits (`git log --oneline main..HEAD`); every function and option added, with file; how each
head's FP is computed (formula, integration, tolerance); the CLI of `deep_partA.py` with one example command per
item; the verdict rules as coded; what you could not implement as written and why; anything in the existing code
that looked wrong (report it, do not fix it).
