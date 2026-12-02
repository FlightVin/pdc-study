# Final four-pass audit — 2026-12-02 12:05–12:21 EST (ARX, 80 phase-1 runs)

Purpose: the final four-pass audit that project.md §14 and checklist 0.14 require before the final report. It covers
the 80 phase-1 runs, the analysis outputs in `results/final-20261202/`, and report.md and report_appendix.md at draft 7
(commit 8b7d282) plus the edits listed in §5. It is an internal audit. It is not an external review, and external
certification remains PENDING (checklist 3b.8).

Each row is labelled **verified** (checked against ground truth today or in a cited review, with the evidence named),
**claimed** (rests on a record I did not re-check), or **unknown**. Row counts are at the end and were counted by script.

## Pass 1. Scope and instruction fidelity

| # | requirement (source) | status | evidence |
|---|---|---|---|
| 1.1 | Exactly 80 phase-1 runs: 48 mean-behavior controls + 32 upper-tail (owner 2026-12-01 12:47; checklist 0.1) | verified | run_manifest.json phase 1 = 80 with the stated split; 80 run directories with TRAIN_DONE and EVAL_DONE (`results/fin80.out`) |
| 1.2 | Phase 2 cancelled: no phase-2 job, submission or run; artifacts untouched (0.1, D-X31) | verified | ledger: 0 `arx-p2*` rows; `squeue`: no study job; the 4 preserved phase-2 directories have newest file 11-28 10:49–10:50 (deep 48, 11:03) |
| 1.3 | Seeds 1–2 only | verified | 0 directories matching `*-s[3-9]` (deep 48) |
| 1.4 | 50M agent steps per run, warm-up included (0.3) | verified | every final checkpoint is gen-0050000000 with training_steps 50,000,001 (`target_all.out`; fin3 identities) |
| 1.5 | 10M milestone byte-identical and read-only (0.4, D-X2) | verified | all 3,532 entries of `arx/milestone/ars-runs-stat-before.json` match size, mtime_ns and inode; 3,532 files now; 0 writable entries (`milestone_check.py`, about 12:19 EST) |
| 1.6 | No `src/pdc_mta` dependency (0.8) | verified | `grep -rl pdc_mta src/atari_rescale scripts/ars`: 2 files, both comments stating it is not used |
| 1.7 | Upper-tail behavior only for training non-random actions; targets mean-greedy; evaluation mean-based; β 1, ρ 0.5, level 4 (0.15) | verified | independent numpy recomputation of the score at the final checkpoint for all 16 LayerNorm upper-tail runs (deeps 44–48) and plain upper-tail runs during training (deeps 38–43) and at the final checkpoint for 2 (deep 48); every config has β 1.0, ρ 0.5, level 4; final evaluation records have no behavior fields and ε 0.001 |
| 1.8 | Storage-write fix NOT applied to phase-1 runs (0.23) | verified | the fix is not implemented; grep for errno 512/ESTALE in checkpoint.py and train.py of the running commits = 0 (deep 46) |
| 1.9 | Report file is report.md only, updated in place (0.16) | verified | no interim-report.md exists; report.md and report_appendix.md updated in place (git history) |
| 1.10 | Learning-curve grid under report §3.3, rows games, 4 columns, shared axes, seeds thin, mean thick only for complete sets, separate grids per sticky setting (0.22) | verified | report §3.3.4 Figures 5–6; `grid/curve_grid_status.json`: 80 panels with mean, 0 incomplete; figure sha256 equals the analysis output |
| 1.11 | HNS + IQM from final 50M evaluations, unclipped, fixed cited table (0.18) | verified | `hns/`; DQN Zoo reference at 359945d; verifier reproduces 160 HNS and 20 IQMs (diff ≤ 6e-17) |
| 1.12 | Comparisons with published results and "Stop Regressing" (0.19, 0.20) | verified | report §4, appendix B; comparison verifier reproduces 5 aggregates (diff ≤ 1.1e-8) |
| 1.13 | Order of work: phase 1 → report and audit → storage fix (0.23) | verified | storage fix not started; this audit precedes it |
| 1.14 | Analysis plan followed; post-hoc items dated and labelled (analysis_plan §7) | verified | §7 lists 2026-12-01 and 2026-12-02 entries; report §1 lists the same post-hoc items |
| 1.15 | Hourly and two-hourly reviews active until the final audit (0.11) | verified | reviews 80–99 and deeps 39–48 this session; review table in state.md; gaps G1, G2 recorded earlier |
| 1.16 | External review | unknown | not received; certification PENDING (3b.8) |

## Pass 2. Implementation, PDC targets and gradients, continuation correctness

| # | check | status | evidence |
|---|---|---|---|
| 2.1 | All training code segments use identical training code after the move | verified | `git diff --stat <commit> 31c5b70 -- src/atari_rescale` is empty for 9b988e0, 114d790, c23d529, 9fb323f, 0178eb3, 958c80f, 36ced51, cdd1915 |
| 2.2 | The move of the 24 plain controls to the final code left mean-behavior training unchanged | claimed | bitwise control regression against pre-amendment 908baec on babel-v5-32 (decisions.md D-X22–D-X23, the 908baec fixture test); not re-run today |
| 2.3 | Target network synchronized for every head | verified | at 50M, target == online in every module of all 80 runs, including the 8 PDC level heads (`target_all.out`, 80/80) |
| 2.4 | Update, sampled-transition and target-copy counts | verified | 80/80: target copies 6,248; sampled = 32 × updates (`target_all.out`; fin3 identities 5/5 for 80 runs) |
| 2.5 | PDC base-only evaluation acting, target-base bootstrap action, level recursion, summed loss, gradient routing | verified | code checks in deeps 38–48 and the independent score check (PDC Q from the base head; level 4 from head 4); per-head losses and trunk-gradient diagnostics present in every PDC run (A.12) |
| 2.6 | Continuations trace to the 10M checkpoint | verified | 16/16 continuations: the sha256 of the source state.pkl and COMPLETE files matches CONTINUATION.json, and config-10m.json equals the milestone config (deeps 39, 43–47) |
| 2.7 | LayerNorm forward pass (axes, affine) | verified | independent numpy forward pass matches the network output to ≤ 1.4e-5 for 10 LayerNorm C51 runs (deeps 44–48) |
| 2.8 | Configuration hashes | verified | stored config hash equals the run's config_hash in every run checked in deeps 44–48 (both networks, all methods) |

## Pass 3. Diagnostics, evaluation and recovery

| # | check | status | evidence |
|---|---|---|---|
| 3.1 | Evaluation schedule: 74 points per sticky setting; 100 episodes at 10M (fresh runs) and 50M; PDC aux readouts at 50M (0.9) | verified | fin3 sweep: 64 fresh runs 74 + 74 points, n = 100 at 10M and 50M; 16 continuations 55 + 55 here plus 19 in the milestone, n = 100 at 50M; 32 PDC runs 16 aux files; independent recomputation: 74 points for all 160 run-setting pairs |
| 3.2 | No missing evaluation; missing ≠ zero (0.10) | verified | 0 `eval/missing.json` in 80 runs |
| 3.3 | No non-finite value | verified | 0 runs with any non-finite flag in train_diag (`pending/pending.json`) |
| 3.4 | Diagnostics present for every run | verified | train_diag, coverage, reward_stats, episodes, probes (201 per run) read for all 80 runs by `pending_analyses.py` without a missing file |
| 3.5 | Recovery: restarts resumed from verified checkpoints | verified | 45 runs restarted (35 × 0, 39 × 1, 4 × 2, 1 × 3, 1 × 4); fin3 identities hold in all 80 |
| 3.6 | Plain controls' counter and code-record start disclosed (7.1a) | verified | report §2.5 and appendix C state the start at 11.8–24.1M and the identity r + g = env − start − 1 |
| 3.7 | Two anomalous runs recorded (5.0a, 5.0b) | verified | report §3.1 (PDC Seaquest seed 2 collapse, gradient growth from about 30M, cause unknown) and §3.3.3 (upper-tail PDC Breakout seed 1 behavior collapse, evaluation unaffected) |

## Pass 4. Analysis, report and reproducibility

| # | check | status | evidence |
|---|---|---|---|
| 4.1 | Analysis pipeline reruns from preserved data | verified | `results/final-20261202/run_final.sh` ran 11:13–11:17 on compute; outputs committed |
| 4.2 | Independent verifier | verified | `verify_interim.py` (no shared code): 160 HNS, 20 IQMs, 10 training-return IQMs, 64 behavior differences, counters, all agree |
| 4.3 | Independent recomputation of the per-run table from raw files (this audit) | verified | `audit/audit_recompute.py`: final score, SE, 10M score, curve area and late-training mean for all 160 run-setting pairs equal summary.csv (max diff 0); all 32 paired method rows and their consistency labels equal paired.csv; 13 consistent method differences |
| 4.4 | Matched-10M table (A.8) | verified | recomputed from the raw 10M evaluations: 64 values, max diff 0.05 (rounding) |
| 4.5 | Mechanism, projection and coverage tables (A.6, A.10, A.11) | verified | independent spot check of 4 runs from raw train_diag and coverage files: premium, changed share, sacrifice, level-4 projection change and coverage equal the tables |
| 4.6 | "Borderline" labels | verified | recomputed: 4 of 13 consistent method differences have a seed-by-setting difference below 2 SE (z 0.08–1.90), exactly those labelled; the behavior effect LayerNorm PDC Qbert has z ≥ 7.8 |
| 4.7 | Report figures equal analysis outputs | verified | sha256 of all 6 figures used in report.md equals the files in `analysis/figures/` and `grid/` |
| 4.8 | Links | verified | 7 relative links in report.md and 1 in the appendix resolve |
| 4.9 | Ledger vs Slurm | verified | 32 `arx-p1-*` expids, latest attempt COMPLETED for all 32 in sacct; all harvested |
| 4.10 | Report numbers checked by critique rounds | verified | 6 rounds by fresh sub-agents (internal QC); each checked 40–75 numbers; round 6 found no substantive problem; every critic claim was checked against artifacts before acting |
| 4.11 | Numbers read from figures, not from tables | claimed | report labels them: D growth in the first 5–15M, C51 support mass 0.24–0.35%, PDC Seaquest s2 training return 3,000 → 600; PDC s2 gradient growth and PDC upper-tail Breakout s1 collapse values come from deeps 15, 16 and 20 |
| 4.12 | Tables A.8–A.12 independently recomputed in full | unknown | only spot-checked (4.4, 4.5); the report states this limitation in §6 |

## Errors found and fixed during the audit

1. **Appendix C claim (fixed, verified).** Draft 1 stated that target equals online "in all 32 upper-tail and 22
   mean-behavior runs checked". That number was not backed by a record. Fix: checked all 80 runs (`target_all.py`, 80/80).
   The appendix now cites that file.
2. **Missing anomaly records (fixed).** Checklist items 5.0a and 5.0b had observations that were not in the final
   report. Added to §3.1 and §3.3.3.
3. **Critique-round errors (fixed before the audit).** These include:
   - the Seaquest HNS bound;
   - the IQM trimming count;
   - the PDC Qbert plateau;
   - the late-mean cell count;
   - the training-return generalization;
   - the 10M persistence claim;
   - the borderline definition and its application;
   - the reward-scale factor order;
   - one rounding error (6,395 → 6,394).

   The commit messages of drafts 2–7 list them.

## Open items after this audit

- 4.6 (quarantine only under the trainer lock) and 4.10 (evaluator should not need `target`) are robustness findings in
  run management. They did not affect any phase-1 result. They are deferred to the next code change; no further study
  runs are planned.
- 3b.8 external review: PENDING.
- 0.23 step 3 (storage-write fix) starts after this audit; it must not touch phase-1 runs.

## Verdict

After the two fixes above, the audit found no correctness error, no unverified number in the sampled set, and no
scope deviation. The final report may be published as final, labelled "not externally reviewed".

Row counts (by script): Rows: 43 total; claimed 2, unknown 2, verified 39.
