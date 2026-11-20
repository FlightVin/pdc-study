# Audit G1 — report 00 (Phase 1, 1-D understanding)

**Date:** 2026-11-20. **Auditor:** an independent sub-agent that did not write the analysis. **Brief:**
`RA/briefs/p1d-audit-g1.md`.

## Purpose

This audit checks report 00 at gate G1, as project.md §10 and §5.4 require. It looks for numbers, statuses, labels,
identifiers and claims that are wrong, unsupported or untraceable. It does not fix the report. The orchestrator fixes
the report from the findings below and re-verifies each fix.

## Object

`reports/2026-11-19-1d-understanding-and-multi-task-atari/00 — 1d-understanding.md` at commit `8cbc802`
(2026-11-20 07:48 EST, `git log -1 --format=%h -- <report path>`). The working tree equals that commit for the
report (`git status --porcelain` is empty for it). Line numbers below refer to that version.

## Sources

| source | use |
|---|---|
| `slurm-agentic-engineering/results/p1d-*/` (harvested JSON, CSV, Markdown, npz, `job.sh`, `tail.log`) | ground truth for every recomputation |
| `RA/results/a6_control_cells.json` | A6 control mean errors of C51, PC51 and QR (extraction on the cluster; *claimed*) |
| Slurm records of the Phase 1 jobs (`sacct`, taken 2026-11-20 08:31 EST) and the ledger rows of the `p1d-*` expids | job IDs, states, times, partitions, commits |
| project git history (read-only: `git log`, `git show`, `git diff --stat`) | commits, test files, analysis code versions |
| project source `src/pdc_toy1d/` and `scripts/study2/` (read only, to learn formats and definitions) | file formats, KM rule, task B2 structure, self-check rule |
| `RA/project.md` (§0.1, §1.3, §4.3, §5, §10, §11), `RA/FINDINGS.md`, `RA/DECISIONS.md`, `RA/CHECKLIST.md` | requirements and cross-references |

`RA` = `reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts`.

## Method

1. Each "Phase 1 is complete when" item (project.md §1.3) and the H1 changes C2, C4 and C7 were checked against the
   report and the files.
2. More than 300 reported numbers were recomputed from harvested values with my own numpy/scipy code; about 60 more
   were checked by transcription against harvested tables that the cluster built from npz. No script imports `pdc_toy1d`, `pdc_mta`,
   `pdc_wdist` or `scripts/study2`. The scripts are in `<SCRATCH>/audit-g1/work/` (`<SCRATCH>` = the session
   scratchpad):

   | script | what it recomputes |
   |---|---|
   | `r01_partA_tab.py` | §6.2–§6.3 from the tab200 report and sweep JSON: seed means of the selection metric, R7 extensions, edges, κ table, selection-seed curves, coverage |
   | `r02_a6.py` | §6.3 A6 control: argmin step sizes, edges, extraction cross-check, own bootstrap of the MSE intervals, ratios, verdicts, step-size ratios |
   | `r03_mlp.py` | §6.5 MLP: R5 values, neighbours, per-seed spreads, sweep dips |
   | `r04_tables.py` | §6.3–§6.4 transcription and range checks of the harvested per-variant tables (built on the cluster from npz) |
   | `r05_analytic.py`, `r05b_rollout_sd.py` | closed forms: γ¹⁰, MAD of the return for C, S, G, HL-Gauss σ floor, exact rollout W1 for C; a simulation of the C51 noise floor at the coin state |
   | `r06_exact_spread.py` | own exact solver of task B (all 2ᵏ paths, top-half mean); the §2 table and §7.1 |
   | `r07_partB.py` | §7.2–§7.3 from the m2 and m3 npz: own Kaplan–Meier median, own bootstrap, Fisher exact tests, steps per episode, coin-share blocks |
   | `r08_coverage.py` | §5 coverage counts |
   | `r09_count.py` | the counts at the end of this file |

   The W1 in `r05_analytic.py` is my own: the integral of \|F − G\| on the merged support.
3. Every denominator, label, status word, job ID, commit and relative link was checked against the files, `sacct`, the
   ledger and git.
4. Each interpretation claim in §8 was matched to the number that supports it.

**Labels.** *verified*: I checked it against a file or command output myself. *claimed*: the report's source says
so, but I could not check it. *claimed (cluster-only)*: only arrays on the cluster can verify it. *unknown*: no
source was available.

**Severity.** *high*: a wrong number, status or conclusion. *medium*: an unsupported or untraceable claim, or a
wrong label, denominator or ID. *low*: wording or an edge case. *—*: no defect found (with *verified*, the item is
correct; with *claimed*, nothing contradicts it).

## Findings

| id | location (§, line) | claim | check (method, file) | label | severity | finding |
|---|---|---|---|---|---|---|
| R01 | §5 coverage, l. 134–144 | Runs done / planned: κ 1 1,836; κ 0.01 510 + 102; A6 680; rollout 150; m1 80; m2 4,320; m3 780 | `r01`, `r08`: counted from sweep and report JSON, npz meta | verified | — | All seven counts match the files. κ 1 = 1,530 tabular + 306 MLP; the edge extension adds 36 tabular and 9 MLP runs. |
| R02 | §5 coverage, l. 134–144 | The coverage table lists every Part A block | `p1d-a-reading/mlpnbr/`: 24 folders, 240 runs | verified | low | The 240 MLP step-size neighbour runs (12 learners × 2 neighbours × 10 seeds) and the R7 selection-seed extension reruns are not in the table. |
| R03 | §4, l. 108–117 | Every prediction has a status (project.md §1.3 item 2: supported, not supported or undecided) | read §4 against the three status words | verified | medium | Six statuses use other words: A1 "weaker in G and T"; A3 shape "the σ floor holds only in D" (no status word); A5 "supported, but weakly tested"; B2 and B4 "mixed"; B3 "not supported as stated". Give a status per part. |
| R04 | whole report; §6.3 l. 199–200; §6.4 l. 265 | The report holds the figures (project.md §1.3 item 3) | grep for image links: none. `p1d-ab-analyze/NOT_COPIED.txt` lists all ladder figures, all six Part B figures and the κ 0.01 mean-error figure | verified | medium | Report 00 shows no figure. The ladder heat maps and the Part B figures exist only on the cluster. |
| R05 | §5 P1.1, l. 124; project.md §0.1 C2 | `pdc_wdist` first (C2) | `git log`: cc43347 (23:40) precedes aa480ed (23:51) and befc076 (01:00) | verified | — | C2 order holds. |
| R06 | §5 P1.8, l. 131; project.md C4 | Part B in scope at registered sizes, no fallback | m1/m2/m3 npz meta: N ∈ {10, 20, 40}, 30 seeds, 2,000 episodes | verified | — | C4 holds; the fallback was not needed. |
| R07 | §3.1, l. 78–79; project.md C7 | Tabular on D, C, S, G, T; MLP on C only | `p1d-a-tab200/{D,C,S,G,T}`, `p1d-a-mlp-C*` (variant C only) | verified | — | C7 holds. |
| R08 | §10, l. 475; §5, l. 147–148 | E3 applied because "the CPU queue gave no start after 2 hours" | `sacct`: p1d-a-tab-C (11220754) submitted 01:01:41, cancelled 02:06:34 (65 min); DECISIONS 02:07 "applied early" | verified | medium | Only m2 and m13 waited about 2 hours (moved 66 s before the mark, DECISIONS 04:28). p1d-a-tab-C moved after 65 min; p1d-a-tab200 and p1d-a-mlp-C were submitted straight to `general` (`sacct`); k001 moved after 1 h 28 min. State the early applications. |
| R09 | §5 P1.4, l. 127 | p1d-a-tabg-C, job 11221390, commit 91967f9 | ledger, `sacct` (COMPLETED) | verified | — | Matches. |
| R10 | §5 P1.5, l. 128; l. 146 | p1d-a-tab200, job 11221576, commit 7447e41; 2 h 08 min on 16 cores | ledger; `sacct` elapsed 02:08:23; `job.sh` `-c 16` | verified | — | Matches. |
| R11 | §5 P1.6, l. 129; §6.3, l. 201 | p1d-a-mlp-C 11221653 / 8ff0f05; k001g 11222923 / 31c30f0; p1d-a-reading 11223049 / 170c08f | ledger, `sacct` (all COMPLETED) | verified | — | Matches. The earlier p1d-a-reading attempt 11223046 (8ba6b6b) failed in 2 s and is not cited. |
| R12 | §5 P1.7, l. 130; §6.6, l. 314 | p1d-a-rollout, job 11222985, commit eba7ed5 | ledger, `sacct` | verified | — | Matches. |
| R13 | §5 P1.8, l. 131; l. 146 | m2 11221702, m13 11221703, commit 8ff0f05; 8 min 49 s and 10 min 29 s on `general` | ledger; `sacct` (general, normal) | verified | — | Matches. |
| R14 | §5 P1.8, l. 131; §7, l. 334 | Analysis p1d-ab-analyze, job 11222806, commit 7b21caa | `sacct`: 11222806 FAILED; `tail.log`: phase collect failed (`du` on a missing figure); `NOT_COPIED.txt`: "manual collect"; phases stage and partA were skipped (done earlier, per DECISIONS 04:52 by job 11222749, FAILED in phase conv, commit fcb5c58); `git diff --stat fcb5c58 7b21caa`: only `partA_convergence.py` changed | verified | medium | The report cites a FAILED job as the analysis source and does not say that the harvested folder came from a manual collect. The Part A tables come from job 11222749 at fcb5c58 (same Part A code). CHECKLIST says this; report 00 does not. |
| R15 | §6.3, l. 225; coverage l. 140 | A6 control p1d-a-a6, job 11223696, commit bf4433a; 10 min 53 s on 16 cores; `preempt` | ledger; `sacct` (preempt_qos, 00:10:53); `job.sh` `-c 16`, `CUDA_VISIBLE_DEVICES=` | verified | — | Matches. |
| R16 | §5 P1.1–P1.3, l. 124–126 | 26, 32 and 33 tests | `git show`: test functions plus parametrize cases give 26 (test_wdist), 32 (test_chain_gt), 33 (test_heads_learn) | claimed | — | The collection counts match. That they passed is claimed (commit messages); tests were not re-run (brief). |
| R17 | status line, l. 3–5; §5 P1.5, l. 128; §6.3, l. 201–202 | Only the audit is not done | read | verified | medium | The status line says the reading checks are done. P1.5 says "reading in progress" and §6.3 says "Reading of A1, A3 and A5: in progress". The labels contradict each other. |
| R18 | §4, l. 103–104 | "Provisional" means not yet audited | read §4 | verified | low | A1–A3 and B1–B4 carry "provisional"; A4–A6 do not, although none is audited. |
| R19 | links, l. 8–9, 37–40; cited paths | Relative links and cited files exist | `test -e` from the report folder | verified | low | All 4 Markdown links and the cited scripts and results exist. The κ 0.01 `distance_vs_state_tabular_abs_mean_err.png` named in §6.3 was not harvested (`NOT_COPIED.txt`). "pilot: `results/p1d-a-tabg-C/`" (l. 196) omits the `slurm-agentic-engineering/` prefix. |
| R20 | §2, l. 37 | First study: C51 levels lowered the score in 24/24 pairs; QR levels raised it in 21/24; harm through the trunk | `../2026-11-17-pdc-atari/research-artifacts/HANDOVER.md` l. 19–21 | verified | — | Matches. |
| R21 | §2, l. 35, 38 | PDC draft Definition 2.1; vault note 09 quotes | vault (out of scope for this audit) | unknown | — | Not checked: the brief forbids reading the vault. |
| R22 | §2, l. 39; §6.3 A6 table, l. 240–250 | Literature cells per regime | project.md §4.3 | verified | — | The A6 "literature" column matches project.md §4.3 in all 9 cells. |
| R23 | §2 table, l. 46–51; §7.1, l. 339 | Exact spread table (32 cells); the package reproduces it | `r06`: own exact solver | verified | — | All 32 cells match to 3 decimals. The package's `exact_gap` arrays equal my solver to 6e-15 (N = 10 and 20). |
| R24 | §3.2, l. 90 | A random walk reaches the far end first with probability 2/(N − 1): 0.22, 0.11, 0.05 | arithmetic (gambler's ruin from state 2) | verified | — | 2/9, 2/19, 2/39 = 0.222, 0.105, 0.051. |
| R25 | §3.1, l. 72 | The GT grid adds at most 0.005 to W1 | Δ/(2(1 − γ)) = 0.001/0.2 | verified | — | 0.005. |
| R26 | §3.1, l. 62 | "From state s ≤ 10 the return's randomness lies exactly 10 − s steps ahead" | project.md §5.2: the coin is the (11 − s)-th reward | verified | low | Ambiguous: the coin is the (11 − s)-th reward, so A2's edge is s ≥ 11 − k. Use project.md's wording. |
| R27 | §6.1, l. 161–167 | GT vs 10⁶ MC: C, D, S, G 20/20 (max 0.0018, 0.0000, 0.0014, 0.0029); T unclipped 18/20 (0.0133); clipped 20/20 (0.0066) | `gt_<V>.json` `mc_check`; `tclip/t_clip10_1e6.txt` | verified | — | All values match. T fails at states 5 and 14. |
| R28 | §6.1, l. 168 | "T, both laws clipped to [−10, 10] (registered rule)" | project.md l. 440 and R3: clip to the grid range (T grid ±200); DECISIONS 2026-11-19 23:53 | verified | medium | The registered rule clips to the grid range. The ±10 rule was set after the grid-range check failed 2/20 states. Label it as a post-hoc rule (DECISIONS 23:53), not as registered. |
| R29 | §6.2, l. 175–176 | R7 extension for 23 of 48 runs (C 6/12, S 7/12, G 10/12, T 0/12) | `r01`: `extension.triggered` in sweep JSON | verified | — | Matches. |
| R30 | §6.2, l. 176 | In D the metric is ≤ 3e-5 for every learner | `convergence.md`: PDC HL+C51 L8 3.02e-5 at T, 3.37e-5 at 0.9 T | verified | low | Slightly above 3e-5. Write ≤ 3.4e-5. |
| R31 | §6.2, l. 177 | Only MSE on G and T stays at the lowest step size (9.8e-4) | `r01`: `still_at_edge` | verified | — | Matches outside D (5 D runs stay at the high edge; §6.2 says D edges mean nothing). |
| R32 | §6.2, l. 178–180 | Still falling > 5 %: 10 of 45 (κ 1), 4 of 15 (κ 0.01), 4 of 9 (MLP) | counted `convergence.md` rows | verified | — | Matches. |
| R33 | §6.2, l. 180–184 | "For most of these the selection-seed curve ... goes up and down"; a downward trend remains only for MSE on C and G and PDC MSE+QR L4 κ 0.01 on G | `r01`: last three selection-seed checkpoints at the chosen step size | verified | medium | Of the 14 tabular runs, 4 go up and down; 8 are non-increasing, also C HL-Gauss (0.0079, 0.0079, 0.0046), S MSE, S PDC HL+C51 L4 and L8, T HL-Gauss (0.0724, 0.0476, 0.0459); 2 rise (S PDC MSE+QR L4/L8 κ 0.01, 0.0128 → 0.0201). The "upper bound" caveat applies to more runs than the three named. The quoted examples are correct (S HL-Gauss last value 0.0079, quoted 0.0080). |
| R34 | §6.2 κ table, l. 188–193 | 16 values (QR κ 1 / κ 0.01; PDC MSE+QR L4, L8 κ 1 → 0.01) | `r01`: seed mean of `selection_metric_final.per_seed` | verified | — | All 16 match. |
| R35 | §6.2, l. 195–196 | "The comparison table goes into §6.3" (budget sensitivity, pilot vs 200,000 updates) | read §6.3 | verified | medium | §6.3 has no such table. The pilot result is cited but not reported. |
| R36 | `convergence.md` (source of §6.2) | "self-check passed for all 45 (largest relative difference 1.0e+00)" | `git show 7b21caa:scripts/study2/partA_convergence.py` l. 54–57: `isclose(rtol=1e-5, atol=1e-12)` | verified | low | The 1.0 comes from D's numerical zeros, which pass on the absolute tolerance. The printed line reads like a failure; the analysis should print the largest difference over non-zero metrics. |
| R37 | §6.3 base table, l. 208–212 | The selection-metric half: MSE and HL-Gauss mean error; C51, PC51 and QR W1 (30 values) | `r01`: per-seed means from report JSON | verified | low | All match to rounding. Two roundings differ: S QR κ 1 W1 0.22349 is "0.224" here and "0.223" in §6.2; G HL-Gauss mean error 0.02449 is "0.025". |
| R38 | §6.3 base table, l. 208–212 | The other half: MSE and HL-Gauss W1; C51, PC51 and QR mean error | `r04`: `partA_tabular_<V>.md` (built on the cluster from npz) | claimed (cluster-only) | — | The transcription matches the harvested tables. The npz in `$S2/p1d/tab200_results/` would verify the values. |
| R39 | §4 A3, l. 110; §6.3, l. 214 | HL-Gauss mean error 0.005–0.044, "close to MSE's" | `r04` | verified | low | G: 0.0245 against MSE 0.0152 (1.6×). D (0.000) is outside the stated range. |
| R40 | §4 A3, l. 110; §6.3, l. 215; §8 item 3, l. 408–409 | In C–T HL-Gauss W1 (0.25–1.06) "is close to MSE's" | `r04`: HL-Gauss / MSE W1 = 0.86 (C), 0.87 (S), 0.51 (G), 0.56 (T) | verified | high | False in G and T: there HL-Gauss halves MSE's W1 because it learns the one-step reward noise. The report's own mechanism predicts this gap. Restrict "close" to C and S. |
| R41 | §4 A5, l. 112; §6.3, l. 214–215 | HL-Gauss sits at its σ floor in D (W1 0.016) | `r05` #3: analytic W1 of the HL-Gauss encoding of 0 (101 bins on ±1.5, σ = 0.75 bin widths) = 0.0164 | verified | — | Matches. |
| R42 | §4 A5, l. 112; §6.3 D row | Categorical and quantile heads exact in D (W1 0.000) | `r04` (D table) | verified | — | Transcription matches. The status word is in R03. |
| R43 | §4 A4, l. 111; §6.3, l. 220–221 | MSE W1 = MAD at every state; largest differences 0.0000, 0.0008, 0.0003, 0.0015 | `partA_reading.md`; `r05` #2: closed-form MAD state means C 0.3431, S 0.2930, G 0.8843 | verified | low | The closed forms equal the reading's mean MAD. Per-state values are cluster-only. W1(δ_v, P) = E\|X − v\|, so the second half of A4 follows almost by identity from the first; say that the test adds little. |
| R44 | §6.3, l. 223; §8 item 4, l. 410–411 | At the R5 step sizes MSE has the lowest mean error in every variant | `r04`: mean error at R5 | verified | high | False in C and S. C: QR κ 0.01 0.0040 < MSE 0.0058. S: QR κ 0.01 0.0025 and HL-Gauss 0.0048 < MSE 0.0050. The report's own base table shows this. |
| R45 | §6.3 A6 table, MSE column, l. 232–235 | MSE mean error and 95 % interval (C, S, G, T) | `r02`: own bootstrap (20,000 resamples) of the per-seed values in `report_tabular_<V>_mse.json` | verified | — | Means match; intervals match within 0.0004 (bootstrap noise). |
| R46 | §6.3 A6 table, C51 / PC51 / QR columns, l. 232–235 | 16 means and intervals | `RA/results/a6_control_cells.json`; cross-check `r02`: for all 20 cells the report-JSON selection metric equals the extracted W1 (MSE: mean error) to 1e-5; `state_mean_metrics` order confirms index 2 = abs_mean_err | claimed (cluster-only) | — | Transcription matches the extraction. The non-MSE mean errors exist only in `agg_report_*.npz` on the cluster; the W1 cross-check supports the extraction. |
| R47 | §6.3 match table, l. 240–250; §4 A6, l. 113 | Ratios to MSE and verdicts (non-overlapping intervals); A6 status | `r02` from the table values; project.md §4.3 | verified | — | All ratios and verdicts reproduce. The A6 status follows from them. |
| R48 | §6.3, l. 228 | No chosen step size is at the edge | `a6_select_<V>_<L>.json`: `edge` = "no" for 20 of 20; index 1–5 of 0–7 | verified | — | Matches. |
| R49 | §6.3, l. 258–259 | Mean-optimal step size ≈ 4× (C51), 13–70× (PC51), 370–1,900× (QR κ 1) below R5's | `r02` | verified | — | 4.4×; 13.5–69.8×; 367–1,931×. |
| R50 | §6.3, l. 259–261 | At the mean-optimal step size PC51 W1 > MSE W1 in C (0.376 vs 0.343) and T (2.90 vs 1.90) | `r02`: report-JSON W1 | verified | — | Matches. |
| R51 | §6.3, l. 226–228 | A6 control verdicts at 200,000 updates | `r02`-style read of the A6 sweep JSON: selection-seed metric at the chosen step size, 180,000 → 200,000 | verified | medium | The A6 control ran with the extension rule off and has no convergence check. Its MSE comparator still falls by 19 % (C), 22 % (G) and 6.5 % (T); C51 W1 by 10–13 % (C, S, G). State that the verdicts hold at a fixed 200,000-update budget, or check convergence. |
| R52 | §6.4 table, l. 269–274 | A2 per-state values (0.345–0.346; 0.098–0.099 at s = 10; 0.348; 0.017–0.028; 0.346–0.349; 0.029–0.044; 0.329–0.341; 0.39–0.62 at s = 8–10) | `partA_reading.md`; γ¹⁰ = 0.3487 (`r05` #1) | claimed (cluster-only) | — | Transcription matches the harvested reading. The per-state npz on the cluster would verify the values. |
| R53 | §4 A2, l. 109; §6.4, l. 277–279 | C51 levels' largest deviation (0.099 at the coin state) is step-size noise, "about 0.1" | `r05` #5: own simulation of logit SGD at lr 0.0688, visit rate 1/20, 400,000 updates: mean W1 0.108 (10 seeds, 0.025–0.25) | verified | low | My estimate supports the 0.1. The report gives no source or derivation; add one. A2 then holds up to this floor, which is about 28 % of the s = 0 distance. |
| R54 | §6.4, l. 276–277 | Full-return W1 falls with k for C51 and κ 0.01 QR levels in every variant (C: 0.293, 0.180, 0.078); "barely" for κ 1 QR (0.305 → 0.281) | `r04` | verified | low | The values match. "Barely" holds in C and S only: in G and T κ 1 QR levels fall 21–33 % (G 0.584 → 0.462; T 1.289 → 0.860, L8). |
| R55 | §4 A1, l. 108; §6.4, l. 279–281 | Own-target W1 0.011–0.03 (C, S), 0.02–0.09 (G), 0.19–0.29 (T); κ 1 QR 0.037 → 0.126 | `r04`: own-target W1 (true V) | verified | — | All ranges match the harvested tables. |
| R56 | §4 A1, l. 108; §6.4, l. 280 | A1 is "weaker in G and T" | `config_report_tabular_<V>.json`: atom spacing 0.03 (C, S), 0.12 (G), 0.4 (T) | verified | medium | Competing explanation not stated: the supports widen with the variant. In atom spacings the errors are 0.36–0.94 (C, S), 0.19–0.79 (G), 0.49–0.74 (T), so G and T are not weaker on that scale. |
| R57 | §4 A1, l. 108 | A1 ("at every state") supported for C51 and κ 0.01 QR levels in C and S | §6.4 cites state means only | claimed (cluster-only) | medium | A1 is a per-state prediction, but the evidence is state means. Per-state own-target W1 (for example at the coin state) is in the npz on the cluster and is not reported. |
| R58 | §6.4 table, l. 271; §8 item 1 | "L4 and L8" ranges | `r04`: L4 and L8 learners give identical shared heads when their step sizes match (C and T HL+C51; S κ 0.01 MSE+QR) | verified | low | The two learners are not independent replications in these cells. Say so. |
| R59 | §6.5, l. 284–288 | MLP κ 0.01: QR 0.0089, L8 0.0076, L4 0.065; L4 bimodal (4 seeds ≈ 0.15, 6 at 0.003–0.008); 4.2e-3 gives 0.11 on the selection seeds | `r03` | verified | — | All match. |
| R60 | §6.5, l. 288 | MLP HL-Gauss 0.0013 between 0.0059 and 0.0069 | `r03`: `sweep_mlp_C_hlgauss.json` `mean_final` | verified | — | Matches. |
| R61 | §6.5 table, l. 293–304 | 30 robustness values | `r03`: seed means of `report_mlp_C_*.json` in `mlp200k`, `mlp200k_k001` and `mlpnbr` | verified | — | All 30 match. |
| R62 | §6.5 table, l. 302 | QR κ 0.01, higher neighbour 0.085 "(1 seed at 0.39)" | `r03`: per-seed values 0.007–0.013 (8 seeds), 0.387, 0.388 | verified | high | Two seeds are at 0.39, not one. |
| R63 | §6.5, l. 306–307 | "The order between learners does not change" | `r03` | verified | medium | It changes. MSE vs HL-Gauss (both mean error): lower 0.0047 vs 0.0042, R5 0.0040 vs 0.0057. C51 vs PDC HL+C51 L8: lower 0.0165 vs 0.0194, R5 0.0151 vs 0.0127. |
| R64 | §6.5, l. 306 | Away from a stability edge the result moves by about ±30 % | `r03` | verified | low | Range −26 % to +53 % (PDC HL+C51 L8 lower +53 %; PC51 higher +42 %; MSE higher +34 %). |
| R65 | §6.5, l. 283–285 | "Per-state distances, MLP stage" | `p1d-ab-analyze/partA/mlpC200k/partA_mlp_C.md` (harvested) | verified | medium | §6.5 reports only selection metrics. No per-state, ladder or A1–A4 reading for the MLP, which is H1's minimum answer for variant C. The harvested table has the data (for example MLP C51 W1 0.0151; PDC HL+C51 own-target W1 0.0074–0.0180). |
| R66 | §3.1, l. 78–81 | MLP protocol | `config_report_mlp_C.json`: `init` = "zero"; tabular uses "random" (DECISIONS 01:00: a zero start is exact in the mean and biases mean-error selection) | verified | low | The report does not state the MLP initialisation or why it differs from the tabular stage. |
| R67 | §6.6 table, l. 318–322; l. 324–325 | 15 rollout values; ratios 1.7–2.3 (C, S, G), 1.7 (T) | `rollout_check.json`; `r05` #4 and `r05b`: exact expectation for C 0.0553, 0.0273, 0.0137 | verified | — | All match. C at K = 25 (0.062) is 1.6 SE above its exact expectation; K = 100 and 400 agree. |
| R68 | §8 item 5, l. 413–414 | Rollout W1 (0.024–0.50) "equals or exceeds" the learned heads' errors | §6.6 table: C rollout 0.027 vs C51 head 0.039 | verified | low | In C the rollout error is 0.7× the C51 head's. §6.6's "same size" is the accurate wording. |
| R69 | §7.1 table, l. 343–347; l. 349 | 32 values; 88 % of pairs above one atom spacing at p = 0.5 | `r06`: medians from the m1 npz arrays; exact gaps from my solver | verified | low | All match except p = 0.7, k = 1 exact gap 0.01846, shown as 0.019 (§2 shows 0.018). |
| R70 | §7.1, l. 351 | Learned error is 3 to 30 times the projection floor | `r06` (N = 10, k = 1 and 8) | verified | low | Range 2.4–30. |
| R71 | §4 B1, l. 114; §7.1, l. 349–350 | B1 first half supported: the learned gap matches the exact gap where it exceeds one atom spacing | `r06`: median learned/exact ratio over pairs with exact gap > 0.01 | verified | high | Supported only at p = 0.5 (ratio 0.99–1.21). At p = 0.7 the ratio is 1.18–1.58 (N = 10) and 1.24–1.87 (N = 20); at p = 0.9 it is 1.1–4.9 (2.3–4.9 except N = 20, k = 1). The report's own table shows p = 0.7, k = 8: 0.083 vs 0.051. |
| R72 | §4 B1, l. 114; §7.1, l. 350; §8 Part B 3, l. 427–428 | Below one atom spacing the learned gap stays at 0.006–0.020 (0.6–2 atom spacings) | `r06` | verified | medium | Holds for N = 10 only. At N = 20, p = 0.99 the learned gap is 0.0105–0.046 (up to 4.6 spacings). State both lengths. |
| R73 | §7.2 table, l. 360–365 | Discovered, KM median, committed, final success, final return [CI] | `r07`: own KM (smallest t with S ≤ 0.5) and own bootstrap from `m2_*.npz` | verified | — | All match. The N = 10, T = 0.02 oracle upper bound (0.41) sits on a bootstrap discreteness boundary (0.380 or 0.408 by resampling noise). The table omits N = 20, T = 0.05 without saying rows are selected. |
| R74 | §7.2, l. 367–369; §4 B3 | Other commitments: learned k = 2 (0.23; 0.294 [0.182, 0.433]), k = 1 (0.03), oracle k = 4 (0.03); oracle k = 2 never | `r07`: all runs with final success > 0 | verified | — | Matches; no other arm or setting commits. |
| R75 | §7.2, l. 370–371 | Oracle k ≤ 4 discovers less often than the exploiter at N = 10 (0.27–0.60 vs 0.90–1.00), because "their level laws see the 0.1 reward two steps from the start before they see the far end" | `r07` | verified | medium | Numbers match (k = 8 also: 0.27–0.40). The cause is stated as fact without a test. Mark it as a candidate explanation. |
| R76 | §7.2, l. 372–374 | At T = 0.02 and 0.05 the learned explorer gives identical numbers at k = 2, 4 and 8 | `r07` | verified | medium | False at N = 20: k = 2 discovers 0.43 (T 0.02) and 0.53, KM 19 (T 0.05), against 0.33 and 0.43 at k = 4 and 8. It holds at N = 10 and 40. The explanation ("deeper levels equal level 2") then fails at N = 20. |
| R77 | §7.2, l. 375–376 | The exploiter averages 1.9–4.0 steps per episode (`partB_summary.md`, "Measured cost") | `r07`: m2 `steps` / 2,000 episodes; the same table's "env steps" / (30 × 2,000) | verified | high | Per run 2.03–2.42; per setting 2.04–2.27. 1.9 is impossible: the shortest episode has 2 steps. The cited table gives 122,511–136,017 env steps per 60,000 exploiter episodes. The source of "1.9–4.0" is unknown. |
| R78 | §4 B2, l. 115 | "The learned explorer discovers more often than the exploiter at N = 20, T = 0.2" | `r07`: Fisher exact test, 30 seeds each | verified | medium | Only k = 2 supports it (30/30 vs 13/30, p < 1e-4). k = 4 and 8 (the k shown in §7.2): 20/30 vs 13/30, p = 0.12; k = 1: p = 0.30. Name k = 2. |
| R79 | §4 B2, l. 115 | Discovery falls with N for every arm; count bonus fastest at N = 10 and fails at N = 40 | `r07` | verified | — | Matches (count β 0.1: KM 3 at N = 10; 0/30 at N = 40). |
| R80 | §4 B3, l. 116 | Commitment only at N = 10: oracle k = 8 at every T (success 0.20–0.40), learned k = 2 at T = 0.2 | `r07` | verified | — | Matches. The status word is in R03. |
| R81 | §7.3 table, l. 385–388 | Coin shares, intervals, return lost (B2a, B2b) | `r07`: own bootstrap from `m3_*.npz` | verified | — | All match. |
| R82 | §7.3, l. 390–391 | After the warm-up the exploiter's coin share decays from 0.5 (blocks: 0.50, 0.29, …) | `r07`: `coin_share_blocks` = 0.48, 0.50 (warm-up), 0.29, 0.12, 0.09, 0.10, 0.02, 0.02, 0.00 | verified | low | The first listed 0.50 is the second warm-up block, not a post-warm-up block. |
| R83 | §7.3, l. 392–393 | The true-model oracle gives the same numbers as the data-consistent oracle | `r07` | verified | — | Point values equal; intervals differ by ≤ 0.002. |
| R84 | §4 B4, l. 117; §7.3 table, l. 388 | Actions-only = exploiter | `r07`: per-seed coin shares identical for k = 1, 2, 4 in B2a and B2b; m2 discovery shares identical in all 36 settings. `src/pdc_toy1d/explore/tasks.py`: after the fork every move is forced (one valid action) | verified | medium | In B2 this clause holds by construction: with one action per path state, the top-half over π adds no spread, so U_k ranks the fork like Q⁰. The report presents it as evidence. In task B the actions-only arm also never changed a decision; the report does not say so. |
| R85 | §8 Part A item 2, l. 406–407; §8 Phase 2, l. 441–442 | The Atari anchors use κ = 1, so their QR heads "cannot be read as return distributions on that scale" | the evidence is the toy (returns within ±1 in C and S) | verified | medium | Extrapolation beyond the evidence. The κ effect depends on the TD-error scale relative to κ, which Phase 1 did not measure for Atari's normalised returns. State it as a hypothesis for the Phase 2 diagnostic. |
| R86 | §8 Part A item 4, l. 410–412 | Mean accuracy depends on the step size more than on the head | `r04`, `r02`: QR κ 1 mean error 0.144 (R5) vs 0.0023 (A6) in C, 63×; heads at their A6 step sizes span 0.0023–0.0093 in C, 4× | verified | — | Supported. Quote the numbers. (The first clause of item 4 is wrong; see R44.) |
| R87 | §8 Part B 1, l. 419–423 | "The safe path absorbs every seed" | `r07`: `coin_share_last` > 0 for 9/30 (B2a) and 7/30 (B2b) exploiter seeds; mean 0.001 | verified | low | Nearly all, not every: 9 of 30 B2a seeds still take the coin path in the last 500 episodes (mean share 0.001). |
| R88 | §8 Part B 2, l. 424–426 | The explorer re-ranks 4 candidates from π | `src/pdc_toy1d/explore/agents.py`: candidates sampled from π, best of 4 by the score | verified | — | True by design. |
| R89 | §8 Part B 3, l. 428–429 | "This spread comes from learning noise, for example a moving Q⁰ target" | numbers 0.39 vs 0.03 and 0.23 vs 0 verified (`r07`) | verified | low | The paragraph lead says the mechanisms are untested, but this sentence states the cause as fact. |
| R90 | §8 reading, l. 434–438 | Closest outcome row: "oracle faster, learned not" | R73, R74 | verified | — | Consistent with the numbers. |
| R91 | §8 Part A opener, l. 398 | "Yes, with two exceptions that matter for Atari" | read items 1–5 | verified | low | The two exceptions are not named. Items 2, 3 and 5 all read as exceptions. |
| R92 | §9, l. 453–454; project.md R3, R8 | "the cut mass is reported" | grep report 00: no clipped or outside mass. Files: head-support outside mass T 3.43e-3, G 1.65e-6 (`config_report_tabular_<V>.json`); GT grid outside mass T 1.25e-4; clipped target mass up to 1.37e-3 (`partA_tabular_<V>.md`) | verified | medium | Report 00 states none of these, although R3 requires it. Add them to §6.1 and §6.3. |
| R93 | §10, l. 476 | κ 0.01 control added at 01:00 because "QR at κ = 1 sat at W1 ≈ 0.26 for every step size" | DECISIONS 01:00 (fixed before the first sweep; the first tabular job started 02:07) | verified | low | The 01:00 reason in DECISIONS is a loss argument; the flat ≈ 0.26–0.27 came later (MLP, 03:00). |
| R94 | §10, l. 478 | The MLP κ 0.01 CPU run was more than 30 times slower | DECISIONS 05:18: > 24 min vs 47 s | verified | — | ≥ 30.6×. |
| R95 | §3.2, l. 95–96; §10, l. 473 | Part B design | DECISIONS 00:22 (R14 data-consistent oracle, R15 warm-up) | verified | low | §3.2 does not say that the oracle is data-consistent or that m3 has a 200-episode warm-up; only §7.3 and §10 do. |
| R96 | FINDINGS 2026-11-20 05:58 | A6 reading: "QR beats MSE in C, S, T" (3 seeds) | FINDINGS 07:48 (A6 control: S, G, T) | verified | low | The 07:48 entry supersedes 05:58 without a dated CORRECTION line, which FINDINGS' rule requires. |
| R97 | FINDINGS vs report | Numbers that appear twice (κ table, rollout, Part B, A6, MLP κ 0.01) | compared FINDINGS 04:37, 05:32, 05:33, 07:48 with §6–§7 | verified | — | All equal. |

## Counts

Command (run from the project root):

```
python3 -I <SCRATCH>/audit-g1/work/r09_count.py \
  "reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts/audits/2026-11-20-audit-G1-report00.md"
```

Output:

```
rows: 97
by label: claimed 1, claimed (cluster-only) 4, unknown 1, verified 91
by severity: high 5, medium 20, low 24, — 48
high: R40, R44, R62, R71, R77
medium: R03, R04, R08, R14, R17, R28, R33, R35, R51, R56, R57, R63, R65, R72, R75, R76, R78, R84, R85, R92
```

## Recommended fixes (correctness → critical path → missing evaluations → tracking)

**Correctness (wrong numbers, statuses or conclusions).**
1. R71: change B1's first half to "supported at p = 0.5 only; on pairs above one atom spacing the learned gap is 1.2–1.9× the exact gap at p = 0.7 and up to 4.9× at p = 0.9". Quote the ratios.
2. R44: delete "MSE has the lowest mean error in every variant" (§6.3 l. 223, §8 item 4). Say that at the R5 step sizes QR κ 0.01 has the lowest mean error in C and S, and MSE in G and T.
3. R40: restrict "HL-Gauss W1 close to MSE's" to C and S (ratio 0.86–0.87). In G and T it is about half (0.51, 0.56). Fix §4 A3, §6.3 and §8 item 3.
4. R77: replace "1.9–4.0 steps per episode" with 2.04–2.27 (setting means; runs 2.03–2.42). Cite the "env steps" column.
5. R62: "2 seeds at 0.39".
6. R76: limit "identical at k = 2, 4 and 8" to N = 10 and 40; report the N = 20 difference.
7. R63: delete "the order between learners does not change", or restrict it to learner pairs that do not swap.

**Critical path (statuses and labels that G1 needs).**
8. R03: give every prediction, per part, one of supported / not supported / undecided.
9. R57, R56: either add per-state own-target W1 for A1 or weaken A1 to "supported in the state mean"; relate the G and T errors to their atom spacing.
10. R72, R78: state B1's second half for both lengths; name k = 2 in B2.
11. R84: say that "actions-only = exploiter" holds by construction in B2; record the task-B result.
12. R17, R18: make the status line, P1.5 and §6.3 agree; apply "provisional" consistently.
13. R14: say that job 11222806 ended FAILED in its collect phase and that the harvest was collected by hand; name job 11222749 (fcb5c58) for the Part A tables.
14. R28, R08: label the T ±10 clipping as a post-hoc rule; say the Part A E3 move came after 65 min.

**Missing evaluations.**
15. R65: add the MLP per-state and level reading from `partA_mlp_C.md`.
16. R35: add the promised budget-sensitivity table.
17. R51: add a convergence check for the A6 control or state its fixed-budget scope.
18. R04: add the figures (harvest them under the cap, or a compact subset).
19. R92: report the outside and clipped masses (R3).

**Tracking and wording.**
20. R33, R75, R85, R89: correct the convergence description; mark the untested mechanisms and the Atari extrapolation as hypotheses.
21. Low rows R02, R19, R26, R30, R36, R37, R39, R43, R53, R54, R58, R64, R66, R68, R69, R70, R82, R87, R91, R93, R95, R96: fix as listed.

## What this audit did not check

- **Cluster-only arrays.** Per-state values behind the §6.3 non-selection columns, A2, A4 per state, A1 per state, the A6
  non-MSE mean errors and all ladder figures live in npz files under `$S2` on the cluster. I checked their harvested
  summaries and transcriptions only (R38, R46, R52, R57).
- **Training and tests.** I did not re-run any training, GT computation or test (brief). Test pass counts are claimed
  (R16).
- **The vault and the first study's sources** beyond `HANDOVER.md` (R21). I did not open `distributional_td_regimes.md`
  or `initial-pondering-on-exploration.md`; §2 rows 5–6 were checked only against project.md §4.3.
- **MLP protocol details** (batch 64, target copy every 100 updates, LayerNorm): the harvested configs do not record
  them.
- **The MLP selection-seed curves** behind the 4 still-falling MLP runs (R33 covers the tabular runs only).
- **Code correctness.** I read source only to learn formats and definitions. Audits 1–3 covered Phase 2 code; no
  audit has reviewed the Phase 1 learners line by line.

This audit does not guarantee the absence of all errors. It reduces the chance that a wrong number, status or label
in report 00 goes unnoticed.
