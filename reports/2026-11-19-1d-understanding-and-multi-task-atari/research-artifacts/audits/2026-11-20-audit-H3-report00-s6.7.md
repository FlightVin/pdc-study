# Audit H3 — report 00 §6.7 (Part A deep check) and its corrections

**Date:** 2026-11-20. **Auditor:** an independent sub-agent that did not write the code, the analysis or the section.
**Brief:** `RA/briefs/p1d-audit-h3.md`.

## Purpose

This audit checks the new §6.7 of report 00 (owner amendment H3) and the dated corrections it caused in §6.4 and §8
item 2. It looks for numbers, verdicts, rules, identifiers and claims that are wrong, unsupported or untraceable. The
most important check is whether each computed fixed point is the zero of the expected update that the tabular learner
actually performs. The audit does not fix the report; the orchestrator fixes it from the findings below.

## Object

`reports/2026-11-19-1d-understanding-and-multi-task-atari/00 — 1d-understanding.md` at commit `10f759b`
(2026-11-20 23:21 EST, `git log -1 --format=%h -- <report path>`). The working tree equals that commit
(`git status --porcelain` is empty). Line numbers below refer to that version.

## Sources

| source | use |
|---|---|
| `slurm-agentic-engineering/results/p1d-a-deep/` (`deepA/*.json`, `deepA/*.md`, `v2_pytest.txt`, `m_r5/`, `m_lower/`, `job.sh`, `tail.log`) | ground truth for every recomputation |
| `slurm-agentic-engineering/results/p1d-a-tab200/<V>/partA*/` (sweeps and report JSONs) and `…/p1d-ab-analyze/convergence/convergence.md` | the post-hoc QR κ = 1 check; the runs §6.2 flags as still falling; §6.3 values |
| `slurm-agentic-engineering/state/LEDGER.jsonl` (line 58) | job ID, commit, submission time |
| `RA/results/deepA/` (`deepA_tables.md`, `deepA_verdicts.json`) | the analysis output under audit |
| `RA/DECISIONS.md` (2026-11-20 19:19, 20:02, 22:35, 23:20), `RA/project.md` (Amendment H3), `RA/FINDINGS.md` | requirements, registered rules, cross-references |
| source, read only: `src/pdc_toy1d/{tabular,heads,chain,gt,fixedpoint,deep_partA}.py`, `scripts/study2/analyze_deepA.py`, `tests/p1d/test_fixedpoint.py`; recipe `RA/exp/p1d-a-deep.sh` | equations, formats, rules |
| git history (read only) | commit times; whether the registration and the rules changed after the run |

`RA` = `reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts`.

## Method

1. **Numbers.** Every number in §6.7, in the §6.4 corrections and in the §8 item 2 note was recomputed from the
   harvested JSON with my own code. No script imports `pdc_toy1d`, `pdc_mta`, `pdc_wdist` or `scripts/study2`; the
   scripts use numpy and json only. They are in `<SCRATCH>/audit-h3/` (`<SCRATCH>` = the session scratchpad):

   | script | what it does |
   |---|---|
   | `a1_numbers.py` | every §6.7 number, residuals, D results, the triangle inequality, V1–V4 counts, the §6.4 corrections |
   | `a2_table_check.py` | parses the §6.7 decomposition table and the §6.3 base-head table and compares each printed value with the rounded state mean |
   | `a3_fp_indep.py` | an independent fixed-point solver for D, C and S, written from the learner's update rules; W1 to an independently built GT; per-state comparison with the harvested e_fp, e_rep and own-target e_fp |
   | `a4_fp_G.py` | the same for variant G (HL-Gauss, C51, QR at κ 1 and 0.01), with my own noise integration; bounds the effect of non-unique quantile roots in S |
   | `a5_verdicts.py` | re-derives all 13 verdicts from the DECISIONS text; the runs §6.2 flags against their fixed points; the post-hoc sweep check |
   | `a6_count.py` | counts the rows of the findings table below per label and per severity |

2. **Verdicts.** Each rule in `analyze_deepA.py` was read against DECISIONS 19:19 and the 20:02 coded readings, then
   re-coded in `a5_verdicts.py` from the DECISIONS text.
3. **Method.** For each head type I wrote down the expected-update equation from the learner code
   (`tabular.py` `_loop` and `directions`; `heads.py` `build_targets`, `project_np`, `hl_encode`, `qr_grad_np`) and
   compared it with the equation `fixedpoint.py` solves. I then solved the same equations with my own code (`a3`,
   `a4`) and compared the per-state W1 values with the harvested ones.
4. **Consistency.** Job ID, commit and times against the ledger, `job.sh` and `tail.log`; paths; denominators; numbers
   that appear in §6.7 and in §6.3–§6.5, §8, §10 and FINDINGS.

**Severity scale.** high = a wrong number, verdict or conclusion; medium = an unsupported or untraceable claim, a wrong
label, denominator or ID, or a rule that differs from its registration; low = wording, a rounding slip of one unit in
the last digit, or an edge case; — = no finding. **Labels.** verified = checked against harvested files, git or code;
claimed = not checkable here; claimed (cluster-only) = needs files that stay on the cluster (named in the row);
unknown = no evidence either way.

## Findings

| id | location (§, line) | claim | check (method, file) | label | severity | finding |
|---|---|---|---|---|---|---|
| H01 | header, l.6–7 | 13 checks: 11 supported, 1 undecided (P-D3), 1 refuted (V4) | `a5`: all 13 verdicts re-derived from the DECISIONS rules | verified | — | All 13 verdicts reproduce. |
| H02 | §6.7 l.431–432 | job 11229404, commit fe774d1 | ledger line 58 (jobid, sha `fe774d1c…`, expsha `a1c6ded8be4c`); `job.sh` header; git | verified | — | Submission 01:02:53Z = 20:02:53 EST, as DECISIONS 20:02 says. |
| H03 | §6.7 l.432 | ran 22:35–23:11 | `tail.log`: end 23:11:53 after 2,205 s, so start 22:35:08 | verified | — | |
| H04 | §6.7 l.432 | ran on `general` | `job.sh` was generated for `preempt`; the move is recorded only in DECISIONS 22:35 | claimed (cluster-only) | — | Verify with `sacct -j 11229404 -o Partition,Start,End,State`. |
| H05 | §6.7 l.431 | design and predictions fixed before the run | git: the 19:19 entry was committed in `861190f` (19:19:53) and is byte-identical in `10f759b`; the code commits are 19:48–19:57; the 20:02 entry (`fe774d1`) is unchanged; the job started 22:35 | verified | — | |
| H06 | §6.7 l.432–434 | analysis script and output paths | files exist; `analyze_deepA.py` is unchanged since `20423ea` (before the run) | verified | — | |
| H07 | §6.7, whole section | results come with their source path (report rule, l.20) | text search | verified | low | §6.7 names the job and the analysis output, but not the harvested job outputs (`slurm-agentic-engineering/results/p1d-a-deep/deepA/`) or the sweep files used in item 5 (see H48). |
| H08 | §6.7 l.436–438 | FP of the value head (MSE; PDC MSE base) is the zero of its expected update | equation v(s) = E[r + disc·v(s′)]. Learner: `tabular.py` l.131 (direction v − y), `heads.py` l.407–410 (y = r + disc·v(s′)), `tabular.py` l.169–170 (terminal: row N − 1, disc 0). FP: `fixedpoint.py` l.764–766 → `chain.true_values` l.205–210. `a3` for D, C, S | verified | — | Same equation. Independent per-state e_fp equals the harvested value to 5.0e-7. |
| H09 | §6.7 l.436–438 | FP of HL-Gauss | equation p(s) = E[enc(clip(r + ε + disc·Σᵢ pᵢ(s′)cᵢ))], cᵢ the bin centres. Learner: `heads.py` l.411–415 (mean at the bin centres; `hl_encode` l.256–272 clips y), `tabular.py` l.132–137 (p − q). FP: `fixedpoint.py` l.319–326, 461–468, 490–504; noise l.226–247. `a3` (D, C, S), `a4` (G, own quadrature over ε) | verified | — | Max per-state difference in e_fp: 4.2e-7 (C), 3.8e-7 (S), 5.7e-7 (G). T: see H62. |
| H10 | §6.7 l.436–438 | FP of C51 | equation p(s) = E[Π(Σⱼ pⱼ(s′) δ(r + ε + disc·zⱼ))], Π the clipped linear split. Learner: `heads.py` l.416–420 and `project_np` l.220–237, `tabular.py` l.137. FP: `fixedpoint.py` l.295–316, 444–458, 507–518 (S self-loop iterated). `a3`, `a4` | verified | — | Max per-state difference 1.2e-7 (D, C, S, G); the sensitivity rows m = 51 and 201 (C) match to 4e-8. T: see H62. |
| H11 | §6.7 l.436–438, 499 | FP of preconditioned C51 equals the C51 FP | E[c_m CᵀC(p − q)] = c_m CᵀC(p − E q), zero iff p = E q because CᵀC is invertible (smallest singular value 0.25, `a3`). Learner: `tabular.py` l.134–135, `heads.py` l.279–287. Residual through `pc51_direction` (`fixedpoint.py` l.649–673, 706–709): ≤ 9.4e-17 (C, S); 4.5e-17 / 5.6e-18 solved and 1.8e-9 / 4.8e-10 against the exact noise law (G, T) | verified | — | The claim is right; see H33 for the evidence the report cites. |
| H12 | §6.7 l.436–438 | FP of QR (κ 1, 0.1, 0.01; M 32, 200) | equation Σₒ pₒ meanⱼ E_ε[\|τᵢ − 1{u < 0}\| clip(u, −κ, κ)] = 0, u = r + ε + disc·θⱼ(s′) − θᵢ. Learner: `heads.py` l.326–381 (gradient), l.421–424 (M targets; a terminal transition gives M copies of r), `tabular.py` l.138–139. FP: `fixedpoint.py` l.329–343 (closed form; valid because Gaussian and t₂ noise are symmetric), 471–483, 521–547. `a3` (D, C, S), `a4` (G) | verified | — | Max per-state difference 5.4e-7 (D, C, S) and 6.3e-7 (G); T: see H62. Analytic check, C, s = 10, κ = 1: θ_τ = (2τ − 1)/τ for τ > ½, matched to 4e-16. |
| H13 | §6.7 l.513–517 | FP of PDC C51 levels and their own targets | L1 = Π(δ(r + ε + disc·m_HL(s′))), Lk = Π(Law(r + ε + disc·Z_(k−1)(s′))). Learner: `heads.py` l.428–435. FP: `fixedpoint.py` l.550–559, 778–787 (base value = the FP's bin-centre mean, l.620–621). Own target from the FP base value: `deep_partA.py` l.196–209. `a3` | verified | — | e_fp and own-target e_fp per state match to 5.0e-7 (D, C, S). G, T: see H62. |
| H14 | §6.7 l.483, 517 | FP of PDC QR levels and their own targets | L1: single target r + ε + disc·v₀(s′); Lk: r + ε + disc·θ_(k−1)(s′). Learner: `heads.py` l.436–441. FP: `fixedpoint.py` l.562–574. `a3` (κ 1 and 0.01) | verified | — | Match to 5.3e-7 (D, C, S; G, T: see H62). Own-target e_fp grows at every level, not only L1 < L4 < L8 (C and S recomputed here; G and T from the harvested JSON). |
| H15 | §6.7 l.436–438 | the FP is "the table at which the update … is zero at every state" (one table) | `fixedpoint.py` l.400–424 takes the midpoint when the expected update is zero on an interval. `fp.info` in `deepA_decompose_main.json`: S QR κ 0.01 has 14 such roots (widest 0.043); S PDC MSE+QR κ 0.01 L4 18 and L8 106 (widest 0.765). `a3` reproduces the counts; `a4` puts every root at either end of its interval | verified | low | The FP is not unique for these three runs; e_fp and e_sgd use the midpoint. The effect on state means is ≤ 0.0006 (L8 own-target e_fp 0.0050 at the midpoint, 0.0056 at the ends); S QR κ 0.01 e_fp is unchanged to 6 digits. Say so in Method. |
| H16 | §6.7 l.437–440 | largest residual 2.2e-11 in D, C, S (tolerance 1e-8); 5.0e-8 in G, T (tolerance 1e-6) | `a1`: 2.16e-11 (C PDC MSE+QR L8 κ 0.01); 5.02e-8 (T PDC HL+C51 L8, level 1); all 60 FPs within tolerance; the 60 sensitivity FPs too (max 5.2e-8) | verified | — | |
| H17 | §6.7 l.443 | e_sgd "is the optimisation noise at the chosen step size" | e_sgd = W1(learned, FP) also contains the drift of runs that have not converged: `convergence.md` flags 14 tabular runs still falling by > 5 % over the last tenth (§6.2). P-N1 tested √α scaling for 3 learners only | verified | low | Write "the optimisation error at the chosen step size and budget (noise, plus drift in the runs §6.2 flags)". |
| H18 | §6.7 l.444 | \|e_fp − e_sgd\| ≤ e_tot ≤ e_fp + e_sgd | `a1`: every head and state, seed means | verified | — | 0 violations. |
| H19 | §6.7 l.441, 489 | e_rep is "the best law the head can represent"; MSE: "a point mass at the mean" | the registered e_rep of a value head is the point mass at V; the W1-best point mass is at the median | verified | low | Edge case without numerical effect: every GT here is symmetric about V = 0. Write "point mass at V (here also the median)". |
| H20 | §6.7 l.450 | V1: 48,000 values; largest difference 2.9e-7; none above 1e-3 | `deepA_v1_main.json`: 48,000 = 48 heads × 20 states × 10 seeds × 5 variants; max 2.936e-7; 0 over tolerance, 0 NaN mismatches, 0 missing runs | verified | — | |
| H21 | §6.7 l.450 | the V1 code "imports neither `pdc_wdist` nor the run code" | `deep_partA.py`: the V1 path (l.371–478) uses numpy only; the module imports `chain.make_variant` and `heads.LEARNERS`, `SUPPORTS` (l.60–61); no `pdc_wdist`, no `run_partA` | verified | low | True for `pdc_wdist` and `run_partA`. V1 shares the supports and head list (`heads.py`) and the stored GT with the run, so it checks the W1 code and the head-to-law mapping, not those inputs. Write "imports neither `pdc_wdist` nor `run_partA`". |
| H22 | §6.7 l.451 | V2: 127 passed (88.6 s), FP tests included | `v2_pytest.txt` ("127 passed in 88.55s"); `job.sh` runs the three Phase 1 files and `test_fixedpoint.py` | verified | — | |
| H23 | §6.7 l.452 | V3: every stored array bit-identical | `deepA_v3_v3_C_c51.json`, `deepA_v3_v3_G_pdc_mseqr_L8.json`: `tables_identical` and `all_identical` true (6 and 14 arrays) | verified | — | |
| H24 | §6.7 l.453 | V4: 18 statements; 16 hold; 2 off | `deepA_tables.md` (18 rows); `a5` recomputes the two off rows | verified | — | |
| H25 | §6.7 l.455–457 | 0.32845; 0.04–0.06, and 0.060–0.061 at s = 9 | `deepA_v4_per_state_main.json`: 0.328454 (L4 learner, level 4); 0.0406–0.0609 between the diagonal and the coin; 0.0601–0.0609 at s = 9 (L2–L8) | verified | — | |
| H26 | §6.4 l.357 (a V4 statement) | "below about 0.02 at states left of s = 10 − k" holds | `analyze_deepA.py` l.499–500 accepts values ≤ 0.04 (0.02 absolute); exact values from the V4 JSON | verified | low | It passes the registered tolerance, but the exact values are 0.022–0.035 at the one or two states next to the diagonal (L1 s = 8: 0.022 … L8 s = 1: 0.035). With the precision now applied to "0.04–0.06": "below 0.02, rising to 0.022–0.035 at the one or two states next to s = 10 − k". |
| H27 | §6.7 l.461–469 | decomposition table (84 numbers) | `a2`: each printed value against the state mean in `deepA_decompose_main.json` | verified | low | 81 equal. Three rounding slips: C51 G e_sgd 0.054 (0.05348 → 0.053); C51 G e_tot 0.063 (0.06249 → 0.062); QR κ 1 S e_tot 0.224 (0.22349 → 0.223, as §6.3 prints). |
| H28 | §6.3 l.259, repeated in §6.7 l.465 | G, C51 W1 0.063 | `p1d-a-tab200/G/partA/report_tabular_G_c51.json` `selection_metric_final` 0.062488; e_tot 0.062488 | verified | low | 0.062 in both places (pre-existing in the certified §6.3). |
| H29 | §6.7 l.471–472 | D: e_sgd ≤ 6.2e-5; FP = GT except the HL-Gauss heads (0.016) | `a1`: largest state-mean e_sgd 6.21e-5 (per state 7.1e-5); e_fp > 0 only for the three HL-Gauss bases (0.0164) | verified | — | |
| H30 | §6.7 l.478 | P-D1: 1.10, 1.05, 1.00, 1.06; κ 0.01: 0.008, 0.008; supported | 1.0977, 1.0463, 0.9957, 1.0595; 0.0084, 0.0084. Rule `analyze_deepA.py` l.123–145 = DECISIONS | verified | — | |
| H31 | §6.7 l.479 | P-D2: 0.25, 0.31; supported | 0.2510, 0.3055; rule l.148–161 = DECISIONS | verified | — | |
| H32 | §6.7 l.480 | P-D3 result and verdict | e_sgd C51 against pc51: C 0.0298 [0.0231, 0.0376] / 0.0621 [0.0509, 0.0768]; S 0.0203 [0.0147, 0.0263] / 0.0406 [0.0309, 0.0504]; G overlapping; T 0.1819 / 0.1196. Higher 3 of 4, disjoint 2 of 4 → undecided | verified | — | The verdict follows from the harvested intervals; the intervals themselves bootstrap per-seed values in `$S2/p1d/raw/deepA/deepA_decompose_main_<V>_{c51,pc51}.npz`. |
| H33 | §6.7 l.480, 499 | "same FP (largest probability difference 0)"; "exactly C51's FP" | `fixedpoint.py` l.770–772: the c51 and pc51 FPs both come from `_solve_cat_base`, so the difference is 0 by construction. `analyze_deepA.py` l.180 also requires `residual_solved` ≤ 1e-9, which DECISIONS does not register | verified | medium | The cited evidence cannot fail: the registered code check compares one solver with itself. The evidence that tests the claim is the pc51 residual (H11). Replace with "the pc51 expected update vanishes at the C51 FP (residual ≤ 1e-16 in C, S; ≤ 1.8e-9 in G, T)" and record the extra coded condition. |
| H34 | §6.7 l.481 | P-D4: 0.99, 1.00, 1.01, 1.08; supported | 0.9886, 1.0031, 1.0128, 1.0771; rule = DECISIONS | verified | — | |
| H35 | §6.7 l.482 | P-D5: e_fp 0.013; e_sgd 0.086–0.087; supported | own-target e_fp 0.01333 at every level; e_sgd 0.0858–0.0867; rule = DECISIONS | verified | — | |
| H36 | §6.7 l.483 | P-D6: C 0.019 < 0.110 < 0.214 | 0.019314, 0.109484, 0.214003 | verified | low | 0.109, not 0.110 (rounding slip). The verdict holds. |
| H37 | §6.7 l.484 | P-N1: 1.79, 1.61, 1.96; levels 1.68–1.70; supported | 1.791, 1.612, 1.956; 1.681–1.700; step ratio 4.000 and 4 × the updates (`deepA_decompose_N.json`) | verified | low | Two coded readings are not in DECISIONS 20:02: the s = 10 condition holds per level, with the true-V target. The verdict holds under the alternatives (e_sgd factor at s = 10: 1.88–1.91; PDC base head alone: 1.66). |
| H38 | §6.7 l.485 | P-S1: κ effect 0.26, 0.23, 0.42; M effect 0.001, 0.001, 0.040; supported | 0.2627, 0.2255, 0.4176; 0.0011, 0.0011, 0.0398; κ 1 > κ 0.01 in all 8 (variant, M) cells; rule = DECISIONS with the 20:02 reading | verified | — | |
| H39 | §6.7 l.486 | P-M1: 15 of 40 (0.375; 0.24–0.53); 0 of 40 (0–0.09); supported | `m_r5`, `m_lower` report JSONs: seeds 100–139, step 1.5538e-3 and 5.792e-4; Wilson recomputed 0.242–0.530 and 0–0.088 | verified | — | |
| H40 | §6.7 l.450–452 | V1–V3 verdicts | rules `analyze_deepA.py` l.393–432 = DECISIONS (V2 last-line reading) | verified | — | |
| H41 | §6.7 l.453 | V4 refuted | "refuted if any statement is off" is a coded reading; DECISIONS gives no verdict rule. The statement list and precisions were committed before the run (`0973342`) | verified | low | Record the reading in DECISIONS or §6.7. |
| H42 | §6.7 l.489–490 | MSE: e_tot = e_fp = e_rep within 0.001; e_sgd ≤ 0.041 | largest \|e_tot − e_fp\| 0.0006 (T); e_fp = e_rep exactly; e_sgd ≤ 0.0411 | verified | — | |
| H43 | §6.7 l.491–493 | HL-Gauss: 0.99–1.08; e_rep ≤ 0.03 in C–G; e_fp 0.2934, 0.2933, 0.2932 at σ/bin 0.5, 0.75, 1.0; one step of randomness | 0.989–1.077; 0.0038–0.0297; `a3` independently 0.293383, 0.293276, 0.293228; target from the next state's mean (`heads.py` l.412) | verified | — | |
| H44 | §6.7 l.494–498 | C51: about 3 × e_rep; 0.0196, 0.0097, 0.0048; e_sgd 0.030, 0.020 against e_tot 0.039, 0.025; ÷ 4 → 0.039 to 0.026; G 0.030 = floor; T 0.165 against 0.145 | 2.89; `a3` independently; N e_tot 0.02591; G 0.0301 / 0.0300; T 0.1654 / 0.1450 | verified | low | "With the step size ÷ 4" omits "and 4 × the updates" (800,000). |
| H45 | §6.7 l.499–500 | pc51: e_sgd about twice C51's in C, S; T 0.120 against 0.182 | 2.08, 2.00; 0.1196, 0.1819 | verified | — | |
| H46 | §6.7 l.501–506 | QR κ 1: FP 0.23–0.80; 0.271, 0.084, 0.0084; M changes it by 0.001; R5 steps C 3.0 (6.78 blows up), S, T 1.33, G 0.59; e_sgd 0.055–0.52; below the FP in C, S, T; lower at s = 0–9 and higher at s = 10 in C, S | `a1`; `sweep_tabular_<V>_qr.json` (chosen 3.0, 1.328, 0.588, 1.328; 6.776 gives 1.061); per-state e_tot − e_fp: C −0.006 to −0.134 at s = 0–9, +0.254 at s = 10; S −0.006 to −0.048, +0.006 | verified | — | |
| H47 | §6.7 l.505–506, 524 | "This noise lowers the error"; "differ from the FP error by the step-size noise" | the deviation is systematic: lower at every s = 0–9 in C and S; in the sweep W1 falls steadily with the step size (C: 0.2785 at 0.01 to 0.2341 at 3.0); P-N1 did not test QR κ 1 | verified | low | Call it a step-size effect, not noise. |
| H48 | §6.7 l.507–510 | post-hoc check: "at moderate step sizes the learned error equals the FP error (C 0.2714 at step 0.115 against 0.2711; S 0.2332 against 0.2338; G 0.4604 against 0.4588; T 0.7991 against 0.7982)" | `sweep_tabular_<V>_qr.json` `mean_final` (seeds 0–2, 200,000 updates): C 0.27141 (step 0.1152), S 0.23319 (0.1152), G 0.46041 (0.0510), T 0.79913 (0.2603) | verified | medium | Labelled as not registered, and the numbers are right. But only C names its step size, and no source file is named. In T the sweep falls steadily (1.073 at 0.01, 0.848 at 0.115, 0.799 at 0.26, 0.761 at 0.59): it crosses the FP value once and does not level at it. C and S stay within 0.003 of the FP over steps 0.05–0.26, and G within 0.0023 over 0.023–0.115. Give the step per variant and the source; restrict "equals" to C, S and G; say that in T the sweep only crosses the FP value. |
| H49 | §6.7 l.511–512 | QR κ 0.01: 0.008–0.015; T 0.18; 0.10 from 200 quantiles; noise ÷ 1.96 | 0.0084, 0.0084, 0.0146; 0.1785; 0.1011; 1.956 | verified | — | |
| H50 | §6.7 l.513–517 | C51 levels: 0.294, 0.174, 0.065; own ≤ 0.007; coin state 0.013 against 0.099; ÷ 4 lowers it 1.70 times; κ 1 QR levels further at each level | 0.2938, 0.1738, 0.0647; max own 0.0064; 0.0133; learned own-target 0.0983–0.0993; factors 1.681–1.700; own e_fp increases at every level in all 4 variants | verified | low | 1.70 is level 1 only: write "1.68–1.70" (as the P-N1 row does) and "0.098–0.099". |
| H51 | §6.7 l.518–520 | MLP: 15 of 40 fail; L4 sticks at 0.26 (0.86 at the coin state); none of 40 at the lower step | `deepA_m_r5.json`: L4 is the worst head in all 15; state mean 0.262–0.266; coin state 0.854–0.859 | verified | low | Write "0.85–0.86". "Sticks" rests on the final checkpoint only. |
| H52 | §6.7 l.522–524 | κ 1 QR e_tot − e_fp: −0.024, −0.010, +0.002, −0.045 | −0.0241, −0.0103, +0.0020, −0.0449 | verified | — | |
| H53 | §6.7 l.522 (effect on certified results); §6.2 l.208–209; §9 l.696–697 | the certified statements changed by the new evidence are the two §6.4 corrections; §6.2 and §9: "the reported distances of the falling runs are upper bounds of the fixed point" | `a5`: learned W1 against FP W1 for the 14 runs `convergence.md` flags | verified | high | For W1 the §6.2/§9 statement is false in 5 of the 14 flagged runs, with the 95 % interval wholly below the FP value: T HL-Gauss 1.0576 [1.0521, 1.0632] against 1.1391; S PDC HL+C51 L4 and L8 (levels L1–L3, and the L8 base); S PDC MSE+QR L4 and L8 at κ 0.01 (levels L1–L4), up to 0.0055 below. The S cases rest on fixed points this audit recomputed (H13, H14); the T HL-Gauss fixed point is claimed (H62). §6.7 does not state the contradiction, although H3 reading (3) requires it. Correct §6.2 and §9 with a dated note ("this holds for the selection metric at most; the learned W1 can lie below the FP's, e.g. T HL-Gauss 1.058 against 1.139, §6.7") and list the change under "Effect on the certified results". |
| H54 | §6.4 l.339 | 0.328–0.341 (corrected) | V4 JSON: 0.328454–0.340619 | verified | — | |
| H55 | §6.4 l.358–359 | 0.04–0.06, 0.06 at s = 9 (corrected) | 0.0406–0.0609 | verified | — | |
| H56 | §6.4 l.353–354 | L4 learner 0.037 to 0.126; L8 learner 0.043 to 0.122 (added) | V4 JSON A1 state means: 0.0366, 0.1255; 0.0427, 0.1217 | verified | — | |
| H57 | §8 l.634–635 | note: "(an argument from the loss, not measured here; measured on 2026-11-20 in §6.7: … 0.23–0.80 … 0.271, 0.084 and 0.0084 …)" | numbers as H46; κ 1 FP at C, s = 10 from `a3` | verified | low | The numbers are right, but the sentence says "not measured" and "measured". §6.7 measures the size of the bias, not the expectile mechanism. At C, s = 10, the FP is θ_τ = (2τ − 1)/τ for τ > ½ (0.67 at τ = 0.75), between the expectile 2τ − 1 (0.5) and the quantile +1, because errors reach 2 > κ. Write "(an argument from the loss; §6.7 measured the resulting bias: …)". |
| H58 | §10 l.716 | the 23:20 row | DECISIONS 23:20; §6.7 | verified | — | |
| H59 | FINDINGS (entry 2026-11-20 23:20) | the H3 summary | same numbers as §6.7 | verified | — | |
| H60 | §6.7 l.430 | the section "re-verifies the certified numbers" | V1–V4 cover the final-checkpoint W1 to the full GT, two report reruns and 18 per-state statements | verified | low | W2, mean errors, own-target W1, the A6 control and the MLP numbers were not re-verified. Write "re-verifies the stored final-checkpoint W1 values and the per-state statements". |
| H61 | §6.7 l.459–469, 480 | per-seed e_sgd, e_tot and their intervals | not harvested: `$S2/p1d/raw/deepA/deepA_decompose_main_<V>_<L>[_k001].npz` (per-seed e_sgd, e_tot; FP tables) and `$S2/p1d/raw/tab200_<V>[_k001]/report_tabular_<V>_<L>.npz` | claimed (cluster-only) | — | State means rebuilt from the harvested per-state seed means agree with the stored state means to 4.8e-6 (relative). |
| H62 | §6.7 l.461–469, 513–517 | the T fixed points (all heads) and the G fixed points of pc51 and the PDC levels | not recomputed independently; equations verified by code reading (H08–H14); accuracy rests on residuals ≤ 5.0e-8 | claimed | — | |

## Summary of counts

Counted by `<SCRATCH>/audit-h3/a6_count.py` from the table above.

62 rows (H01–H62). No row has an unknown label.

| label | rows |
|---|---|
| verified | 59 |
| claimed | 1 |
| claimed (cluster-only) | 2 |
| unknown | 0 |

| severity | rows | ids |
|---|---|---|
| high | 1 | H53 |
| medium | 2 | H33, H48 |
| low | 17 | H07, H15, H17, H19, H21, H26, H27, H28, H36, H37, H41, H44, H47, H50, H51, H57, H60 |
| — | 42 |  |

## High and medium findings, with the proposed correction

1. **H53 (high) — §6.2 l.208–209, §9 l.696–697, §6.7 l.522.** The new evidence contradicts "the reported distances of
   the falling runs are upper bounds of the fixed point" for W1 in 5 of the 14 flagged runs. Proposed correction:
   - §6.2, after "upper bounds of the fixed point": "(corrected 2026-11-20, §6.7: this holds at most for the selection
     metric; for W1 the learned table can lie below its fixed point: T HL-Gauss 1.058 [1.052, 1.063] against 1.139,
     and some PDC levels in S by up to 0.0055)".
   - §9, the same limitation: "their selection metric may still fall; their W1 is not a bound on the fixed point's W1
     (§6.7)".
   - §6.7 "Effect on the certified results": add "The §6.2/§9 statement that the distances of still-falling runs bound
     the fixed point is corrected for W1".
2. **H33 (medium) — §6.7 l.480 and l.499.** Replace "same FP (largest probability difference 0)" with "same FP: the
   preconditioned expected update vanishes at the C51 FP (residual ≤ 1e-16 in C and S, ≤ 1.8e-9 in G and T); the
   registered Δp check compares one solver with itself and is 0 by construction". Record in DECISIONS that
   `analyze_deepA.py` also requires the solved residual ≤ 1e-9.
3. **H48 (medium) — §6.7 l.507–510.** Replace the post-hoc sentence with: "A check not registered in advance, on the
   existing step-size sweep (`p1d-a-tab200/<V>/partA/sweep_tabular_<V>_qr.json`; seeds 0–2, 200,000 updates): at
   moderate step sizes the learned error is close to the FP error in C (0.2714 at step 0.115 against 0.2711), S
   (0.2332 at 0.115 against 0.2338) and G (0.4604 at 0.051 against 0.4588). In T the sweep falls steadily with the step
   size and only crosses the FP value (0.7991 at 0.26 against 0.7982)." Keep the conclusion for C, S and G.

## What this audit did not check

- The per-seed learned tables, the per-seed e_sgd and e_tot and the fixed-point tables stay on the cluster (H61). The
  bootstrap intervals (P-D3, H53) are read from the harvested JSON, not recomputed.
- The T fixed points were not recomputed independently (H62). The G check covers HL-Gauss, C51 and QR only, not pc51 or
  the PDC levels.
- The partition and Slurm state of job 11229404 (H04): `sacct` is cluster-only.
- The test suites were not re-run (no `pytest`, as the brief requires); V2 rests on `v2_pytest.txt`.
- The ground truth itself; my GT for D, C, S and G is an independent construction of the same definition.
- The MLP runs beyond the item M counts and profiles.

This audit lowers the chance of errors in §6.7; it does not guarantee that none remain.

## Re-check of fixes (report 00 at 53fa1d3)

**Date:** 2026-11-20. **Object:** report 00 at commit `53fa1d3`, read with
`git diff 10f759b 53fa1d3 -- <report path>`, and the DECISIONS entry 2026-11-20 23:49. **Method:** each of the 20
findings was checked against its fix; every new number was recomputed from the harvested JSON
(`<SCRATCH>/audit-h3/a7_recheck.py`); the status header, the dated notes, the §10 row and the §11 note were read for new
errors. Line numbers refer to `53fa1d3`. Same rules as the brief: read only, numpy and json only.

| id | fix location | status (fixed / partly / not fixed / new issue) | note |
|---|---|---|---|
| H07 | §6.7 l.438 (harvested outputs), item 5 l.523 (sweep path) | fixed | Both source paths are named. |
| H15 | §6.7 Method l.449–451 | partly | Present, but the widest zero set is 0.7647, so "up to 0.77 wide" should read "up to 0.76 wide". "Any other point of the set moves a state mean by ≤ 0.0006" overstates the test: only the two ends were tried. Write "putting every root at either end of its set moves a state mean by ≤ 0.0006". |
| H17 | §6.7 Method l.455–456 | fixed | |
| H19 | §6.7 item 1 l.504–505 | fixed | |
| H21 | §6.7 V1 row l.463 | fixed | |
| H26 | §6.4 l.361–362 | fixed | Values ≥ 0.02 left of the diagonal are 0.0204–0.0352, all within two states of it (`a7`). |
| H27 | §6.7 table l.480, 482 | fixed | 0.053, 0.062, 0.223. |
| H28 | §6.3 l.263, §6.6 l.422, §6.7 l.548 | fixed | 0.06249 → 0.062 in all three places; no 0.063 is left for this value. |
| H33 | §6.7 P-D3 row l.495; DECISIONS 23:49 | fixed | Residuals 6.1e-17, 9.4e-17 (C, S); 1.8e-9, 4.8e-10 (G, T), below the integration errors 1.6e-8 and 5.0e-8. The extra coded condition is recorded in DECISIONS. |
| H36 | §6.7 P-D6 row l.498 | fixed | |
| H37 | DECISIONS 23:49 | fixed | The P-N1 readings are recorded, with the alternatives. |
| H41 | §6.7 l.470–472; DECISIONS 23:49 | fixed | `0973342` was committed at 19:59:40 (author time 19:56:42); `fe774d1` at 20:02:18. |
| H44 | §6.7 items 3 and 6, l.512, 530 | fixed | |
| H47 | §6.7 item 5 l.521; Effect l.550 | fixed | |
| H48 | §6.7 item 5 l.522–528 | partly | The steps, source, values and the T crossing are right (C, S, G within 0.003 of the FP at 0.05–0.59, 0.05–0.26, 0.023–0.115). The new last sentence restricts "R5 partly selects this step-size effect" to C, S and G. But R5 also selects it in T: 0.744 at its step 1.33 against the FP's 0.798, and the reported 0.753. In G the reported error is above the FP (+0.002), so the effect shows only on the selection seeds (0.4426 against 0.4588). Write: "So R5, which picks the lowest W1, partly selects this step-size effect (in T too: 0.744 at its step 1.33 against 0.798; in G only on the selection seeds: 0.4426 against 0.4588)." |
| H50 | §6.7 item 7 l.534–535 | fixed | |
| H51 | §6.7 item 8 l.538 | fixed | |
| H53 | §6.2 l.211–213; §9 l.724–725; §6.7 Effect l.543–547 | partly | Present in all three places with dated notes. The numbers are right: 5 of 14 runs; 1.058 [1.052, 1.063] against 1.139; up to 0.0054 (0.005435; my 0.0055 came from 4-digit values). Two problems remain. (1) The cause is stated as fact, but the drift of runs that have not converged fits equally well, and these runs are by definition still drifting. (2) §9's "are not upper bounds" reads as "never", yet 9 of the 14 runs are above their FP. Write in §6.2: "that is wrong: the learned W1 can lie below the FP's, through the table's spread at a constant step size or through drift in a run that has not converged (5 of these 14 runs; the cause is not tested)". Use the same cause wording in §6.7 Effect. Write in §9: "Their distances are not necessarily upper bounds of the fixed point's (5 of the 14 are below it; §6.7)". |
| H57 | §8 item 2 l.660–663 | fixed | The formula and its location are right. |
| H60 | §6.7 Purpose l.435–436 | partly | The exclusion list omits own-target W1 (V1 covered W1 to the full GT only; V4 read the stored own-target values). Write "(not W2, own-target W1, the mean errors, the A6 control or the MLP numbers)". |
| N1 | §6.7 Purpose l.442–444; §11 note l.795–796 | new issue | "The audit solved every fixed point of D, C and S … they match to 6.3e-7" overstates what was checked. The audit compared per-state W1, not the FP tables. It covered the main-decomposition learners (L4 learners through the shared heads of the L8 learners) and the C sensitivity rows except PDC HL+C51, not the S sensitivity rows. Write "The audit recomputed, with its own code, the fixed points of every main-decomposition learner in D, C and S and of HL-Gauss, C51 and QR in G; their per-state W1 values agree with the harvested ones to 6.3e-7." Low. |
| N2 | §10 row 2026-11-20 23:49 (l.745) | new issue | The rounding list names only C51 in G. Write "rounding (C51 in G 0.062 in §6.3, §6.6, §6.7; 0.053, 0.223, 0.109 in §6.7)", as DECISIONS 23:49 does. Low. |

The status header (l.3–15) is correct: 62 rows, 1 high, 2 medium, 17 low; re-check pending; updated 23:49. The dated
notes in §6.2, §6.3, §6.4, §6.6, §9 and the DECISIONS 23:49 entry carry correct numbers apart from the points above.

**Counts of the re-check** (computed by `<SCRATCH>/audit-h3/a8_count_recheck.py`):

rows: 22 (20 audit findings re-checked, 2 new issues)

| status | rows | ids |
|---|---|---|
| fixed | 16 |  |
| partly | 4 | H15, H48, H53, H60 |
| not fixed | 0 |  |
| new issue | 2 | N1, N2 |

The new issues are low. This re-check does not guarantee that no error remains.
