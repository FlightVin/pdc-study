# Final audit supplement — 2026-11-18

Purpose: check the final report's observability manipulation, evaluation-read counts, `tables.md`, `manifest.csv` and
form against raw `curves.json` files, the ledger and Slurm, with code that imports nothing from the project.

Audited version: `reports/2026-11-17-pdc-atari/report.md` sha256 `431996fa31dac11d…` (03:46:13),
`deviations.md` `3c9f768821b7f23c…` (03:45:54). The report changed during the audit (03:43 → 03:46: §1 items 2–3,
Figures 3 and 5 added). Every row below is against the 03:46 version.

Method: `drafts/audit_final_recompute.py` (numpy, scipy, standard library). Slurm input: one read-only
`bin/ae slurm sacct -j <30 ledger job IDs> -X -n -P -o JobID,JobName,State,ExitCode,NodeList,Start,End` at
≈ 03:48 EST. Git: one read-only `git diff --name-only`. Figures: each referenced PNG opened and read. Verdicts and
counts are made by the script; rows 112–118 carry verdicts from visual inspection of the PNGs.
Decision rule used for "(rule)" rows: the report's own rule (3/3 seeds, 5/6 or 10/12 pairs in one direction).
Rows marked "seed-index pairing" pair seed *s* of one condition with seed *s* of another; these are separate runs,
so the pairing is a convention, not a shared random stream.

## Mismatches, with the correct value

1. **D11 and `tables.md` misplace 3 of the 5 short reads (rows 53–55).** D11 says the 5 short reads are in "Step 2
   Breakout and Step 3 Seaquest" and "The 72 manipulation reads all have 5". Three short reads are in the Breakout
   stack-1 manipulation (seed 2: `c51` 4 episodes, `pdc-mse-c51-base` 3, `pdc-hlg-c51-base` 3). Correct: 69 of 72
   manipulation reads have 5 episodes. Only 2 of the 780 standard-condition Step 2 + Step 3 reads are short (Step 2
   Breakout `pdc-mse-c51-base` s1, 3 episodes; Step 3 Seaquest `pdc-mse-c51-base` s0, 4). `tables.md` header "5 of
   the 780 Step 2 and Step 3 reads have 3–4" should read "2 of the 780". The totals 852 / 847 / 5 in §7 and D11 are
   correct.
2. **D12 submission time (row 86).** "submitted late (22:44)". The ledger has `2026-11-18T03:33:30Z` = 22:33 EST,
   and Slurm started the job at 22:37:07, so 22:44 is impossible. Correct: 22:33.
3. **Manifest coverage (rows 79, 81, 82).** `results/pdc-canary-pong-s1/curves.json` (Pong canary, status
   `partial_time_limit`) has no row. 13 of 29 `pdc-*` ledger expids are absent: the 5 cancelled E4 runs other than
   `pdc-s3-gate2`, the Pong canary, the 6 probe expids (`pdc-p-*`, 7 ledger rows incl. FAILED 11184893), and the held
   `pdc-x-ctrl-breakout`. E4 says the cancelled runs are "Marked in manifest.csv"; none of the 5 is. Every column of
   the 32 existing rows agrees with the files, the ledger and Slurm (row 80). PROJECT §9 also asks for one row per
   run with arm, seed and resumes; the manifest has one row per process and no resume column.
4. **Manifest header `arms` (row 85).** For the six `s012` rows it holds 18 = 6 arms × 3 seeds (learners), not arms.
5. **F4 range against Figure 6 (row 108).** "every other arm stays within −0.9 to +4.2" holds for Step 2 (−0.89 to
   +4.23). Figure 6 also plots Step 3 (SDE read); there Qbert `pdc-hlg-c51-base` s1 is −2.36. State "Step 2".
6. **Caption length (row 91).** Figure 5's caption has two sentences; PROJECT §9 asks for one.
7. **"Asterix, 1-frame stack: MSE drops" under the rule (row 35).** The mean drops (1424 → 1063), but seed 1 rises
   (1259 → 1394): 2/3 by seed index. HL-Gauss rises 3/3. Mild; the report's rule is for "beats/helps", not "drops".

Cannot verify (row 92): the status line and §7 cite `audit.md`; it does not exist in the report folder at 03:50.

## Manipulation claims that pass, and what a careful reader would still object to

- Every manipulation number and seed count in §1 item 5, §2, the §5 table and bullets, and §6 R7 / Fig. 15
  reproduces (rows 1–47). D13's timing statement is truthful (row 110). The Asterix manipulation code (82f910a) is
  identical in `pdc/` to the Step 2 Asterix s2 commit 33f1e9a (row 109).
- **The eval read contradicts two Asterix statements per seed.** No sticky: training says MSE ahead 3/3, but the
  eval read has HL-Gauss ahead in 2/3 seeds (gaps −660, +390, +60). Stack 1: HL-Gauss training rises 1618 → 1856,
  but its eval mean falls 1967 → 1517. §6 "agrees: MSE ahead (3/3)" rests on the training return alone; the report
  discloses this choice (D13, §7), but the §6 cell does not.
- **R7 tests every critic, the §6 row tests only HL-Gauss.** R7: "Under frame stack 1 no critic gains relative to
  MSE." On Breakout `pdc-mse-c51-base` gains on MSE in 3/3 seeds (+6.1); on Asterix HL-Gauss gains 3/3 (+599).
  The Breakout cell "partly" is defensible; strictly, R7 fails on both games.
- **The `tables.md` "95 % CI" over 3 seeds is the seed min–max** in 104 of 104 intervals (row 78). With 3 seeds a
  percentile bootstrap cannot give anything else; call it the seed range.
- Word count: 1,146 by the script (1,190 whitespace tokens incl. symbols); within 1,200 but with little margin.

## Stale expected values in `drafts/audit_recompute.py`

Re-run offline (its `ssh` call replaced by the saved sacct output). Items 1–150 and every supporting value are
unchanged, so the Asterix data changed nothing in Steps 2 and 3; item 151 changes 816 → 852 and one ledger row is
added (183 items). Its hard-coded expectations no longer match the final text:
- items 40–42: five top arms "0.131–0.161" (final: four arms, 0.145–0.161); item 48: overlap of five arms;
- item 46: "48" (final: "9–49"); item 151: "608" (final: 852); item 182: "18:54" (final: 18:56);
- items 109–117: manipulation on the eval read "40 / 4 / 62", "5–12", "92.9 / 100.3 / 31.3" (final: training
  return 35.1 / 3.5 / 53.1, 4.6–11.6, 77.6 / 98.5 / 24.5); item 3: "36" learners (final: 72, two games);
- item 123: Qbert C51 cell "agrees (2/3)" (final: "unclear (2/3)"); item 173: E2 file list (final E2 lists
  `flow.py` and `probes.py`); item 178: "24/24 implied" (final names only `pdc-mse-c51-base`).
Its mismatches on items 46, 151, 173, 178 and 182 are therefore stale; the final text is correct on each.

## Verdict counts (generated by audit_final_recompute.py)

- items: 118; cannot verify: 1; match: 106; mismatch: 11

## Item table

| # | section | claim | report | recomputed | verdict |
|---|---|---|---|---|---|
| 1 | §2 | manipulation learners complete (Breakout + Asterix, 6 arms x 3 seeds x 2 conditions) | 72 / 72 | 72 / 72 | match |
| 2 | §2 | arms per manipulation condition = the 6 listed arms (no extra arm) | 6 | 6 | match |
| 3 | §5 manip table | Breakout HL-Gauss − MSE, training return, standard (mean of 3 seeds) | +35.1 | +35.1 | match |
| 4 | §5 manip table | Breakout HL-Gauss − MSE > 0, seeds, standard | 3/3 | 3/3 | match |
| 5 | §5 manip table | Breakout HL-Gauss − MSE, training return, stack 1 (mean of 3 seeds) | +3.5 | +3.5 | match |
| 6 | §5 manip table | Breakout HL-Gauss − MSE > 0, seeds, stack 1 | 3/3 | 3/3 | match |
| 7 | §5 manip table | Breakout HL-Gauss − MSE, training return, no sticky (mean of 3 seeds) | +53.1 | +53.1 | match |
| 8 | §5 manip table | Breakout HL-Gauss − MSE > 0, seeds, no sticky | 3/3 | 3/3 | match |
| 9 | §5 manip table | Asterix HL-Gauss − MSE, training return, standard (mean of 3 seeds) | +193.9 | +193.9 | match |
| 10 | §5 manip table | Asterix HL-Gauss − MSE > 0, seeds, standard | 3/3 | 3/3 | match |
| 11 | §5 manip table | Asterix HL-Gauss − MSE, training return, stack 1 (mean of 3 seeds) | +793.0 | +793.0 | match |
| 12 | §5 manip table | Asterix HL-Gauss − MSE > 0, seeds, stack 1 | 3/3 | 3/3 | match |
| 13 | §5 manip table | Asterix HL-Gauss − MSE, training return, no sticky (mean of 3 seeds) | −175.9 | -175.9 | match |
| 14 | §5 manip table | Asterix HL-Gauss − MSE > 0, seeds, no sticky | 0/3 | 0/3 | match |
| 15 | §1.5 | Breakout lead, standard (rounded) | 35 | 35.1 | match |
| 16 | §1.5 | Breakout lead, stack 1 | 3.5 | 3.52 | match |
| 17 | §1.5 | Asterix lead, standard (rounded) | 194 | 193.9 | match |
| 18 | §1.5 | Asterix lead, stack 1 (rounded) | 793 | 793.0 | match |
| 19 | §1.5 | Breakout lead, no sticky (rounded) | 53 | 53.1 | match |
| 20 | §1.5 | Asterix no sticky: MSE ahead, seeds | 3/3 | 3/3 | match |
| 21 | §1.5/§6 R7 (rule) | Breakout stack 1: lead shrinks, seeds with smaller gap than standard (seed-index pairing) | shrinks | shrinks | match |
| 22 | §1.5/§6 R7 (rule) | Asterix stack 1: lead grows, seeds with larger gap (seed-index pairing) | grows | grows | match |
| 23 | §1.5/§6 Fig.15 (rule) | Breakout no sticky: lead grows, seeds with larger gap (seed-index pairing) | grows | grows | match |
| 24 | §5 bullet | Breakout stack 1: range of the six arm means (training) | 4.6–11.6 | 4.59–11.55 | match |
| 25 | §5 bullet | Breakout stack 1: every arm drops (arm means lower; per-seed drops) | 6/6 | 6/6 (per seed 18/18) | match |
| 26 | §5 bullet | Breakout no sticky, pdc-hlg-c51-base training mean | 98.5 | 98.50 | match |
| 27 | §5 bullet | Breakout no sticky, hlgauss training mean | 77.6 | 77.59 | match |
| 28 | §5 bullet | Breakout no sticky, mse training mean | 24.5 | 24.51 | match |
| 29 | §5 bullet | Asterix mse training mean, standard | 1424 | 1424.3 | match |
| 30 | §5 bullet | Asterix mse training mean, stack 1 | 1063 | 1062.7 | match |
| 31 | §5 bullet | Asterix hlgauss training mean, standard | 1618 | 1618.2 | match |
| 32 | §5 bullet | Asterix hlgauss training mean, stack 1 | 1856 | 1855.7 | match |
| 33 | §5 bullet | Asterix mse training mean, no sticky | 1926 | 1925.6 | match |
| 34 | §5 bullet | Asterix hlgauss training mean, no sticky | 1750 | 1749.7 | match |
| 35 | §5 bullet (rule) | Asterix stack 1: MSE drops / HL-Gauss rises, seeds (seed-index pairing) | drops / rises | 2/3 drop / rises | mismatch |
| 36 | §5 bullet | Asterix no sticky: MSE gains more than HL-Gauss (mean gains) | MSE gains more | MSE gains more (+501 vs +132) | match |
| 37 | §5 bullet | Breakout eval read: HL-Gauss > MSE, seeds, in each condition (std / k1 / ns) | 3/3 each | 3/3 each | match |
| 38 | §5 bullet; D13 | Asterix eval per-seed gaps, standard condition (range) | −500 to +570 | -500 to +570 | match |
| 39 | §5 bullet; D13 | Asterix eval: no condition passes the rule (HL-Gauss > MSE seeds std / k1 / ns) | none passes | none passes | match |
| 40 | §5 bullet | pdc-mse-c51-base lowest training mean in every condition on both games | 6/6 | 6/6 | match |
| 41 | §6 R7 | Breakout: 'partly: lead shrinks 35 → 3.5, still 3/3' | 35 → 3.5, 3/3 | 35 → 3.5, 3/3 | match |
| 42 | §6 R7 | Asterix: 'disagrees: lead grows 194 → 793' | 194 → 793 | 194 → 793 | match |
| 43 | §6 Fig.15 | Breakout: 'disagrees: lead grows (3/3)' (HL-Gauss > MSE seeds, no sticky) | 3/3 | 3/3 | match |
| 44 | §6 Fig.15 | Asterix: 'agrees: MSE ahead (3/3)' | 3/3 | 3/3 | match |
| 45 | D13 | Breakout: both scores HL-Gauss > MSE 3/3 in every condition | 3/3 x 3 x 2 | 3/3 x 3 x 2 | match |
| 46 | D13 | Asterix: same sign of the mean gap on both scores in each condition | yes | yes | match |
| 47 | D13 | Asterix: only training return passes the rule (train std/k1/ns; eval std/k1/ns) | train 3/3, 3/3, 0/3; eval none | train 3/3, 3/3, 0/3; eval none | match |
| 48 | §7; D11 | eval reads, complete dqn + passenger, excl. Pong | 852 | 852 | match |
| 49 | §7; D11 | reads with n_eval < 5 | 5 | 5 | match |
| 50 | D11 | reads with 5 episodes | 847 | 847 | match |
| 51 | D11 | short reads have 3–4 episodes | 3–4 | 3–4 | match |
| 52 | D11 | all short reads are greedy reads of c51 or C51-level arms | yes | yes | match |
| 53 | D11 | short reads lie in Step 2 Breakout and Step 3 Seaquest (standard condition) | 5 (std) | 2 std (dqn Breakout, passenger Seaquest); 3 in Breakout stack-1 manipulation | mismatch |
| 54 | D11 | 'The 72 manipulation reads all have 5' | 72/72 have 5 | 69/72 have 5 | mismatch |
| 55 | tables.md header | '5 of the 780 Step 2 and Step 3 reads have 3–4' | 5 of 780 | 2 of 780 | mismatch |
| 56 | tables.md | Breakout Step 2 mse train | 19.4 | 19.38 | match |
| 57 | tables.md | Breakout Step 2 pdc-hlg-c51-rand hns | 2.189 | 2.189 | match |
| 58 | tables.md | Breakout Step 2 hlgauss greedy | 63.2 | 63.20 | match |
| 59 | tables.md | Breakout Step 3 pdc-hlg-c51-base sde | 91.8 | 91.80 | match |
| 60 | tables.md | Breakout Step 3 twohot ode | 66.5 | 66.47 | match |
| 61 | tables.md | Qbert Step 2 pdc-hlg-qr-rand train | 1656.7 | 1656.67 | match |
| 62 | tables.md | Qbert Step 2 qr greedy | 931.7 | 931.67 | match |
| 63 | tables.md | Qbert Step 3 hlgauss sde | 2701.7 | 2701.67 | match |
| 64 | tables.md | Qbert Step 3 pdc-mse-qr-base greedy | 1583.3 | 1583.33 | match |
| 65 | tables.md | Qbert Step 3 twohot bo8 | 2195.0 | 2195.00 | match |
| 66 | tables.md | Seaquest Step 2 pdc-hlg-c51-base hns | 0.054 | 0.054 | match |
| 67 | tables.md | Seaquest Step 2 twohot greedy | 1349.3 | 1349.33 | match |
| 68 | tables.md | Seaquest Step 3 pdc-hlg-c51-rand sde | 2392.0 | 2392.00 | match |
| 69 | tables.md | Seaquest Step 3 qr ode | 180.0 | 180.00 | match |
| 70 | tables.md | Seaquest Step 3 pdc-mse-c51-base train | 201.1 | 201.12 | match |
| 71 | tables.md | Asterix Step 2 c51 train | 765.5 | 765.49 | match |
| 72 | tables.md | Asterix Step 2 mse greedy | 1790.0 | 1790.00 | match |
| 73 | tables.md | Asterix Step 2 pdc-hlg-c51-rand hns | 0.221 | 0.221 | match |
| 74 | tables.md | Asterix Step 3 hlgauss greedy | 1176.7 | 1176.67 | match |
| 75 | tables.md | Asterix Step 3 pdc-mse-qr-rand bo8 | 1946.7 | 1946.67 | match |
| 76 | tables.md | Asterix Step 3 mse sde | 1353.3 | 1353.33 | match |
| 77 | tables.md | all point cells (train, HNS, eval reads; 4 games, Steps 2 and 3) | 416 cells | 416/416 equal at printed precision | match |
| 78 | tables.md | Step 2 '95 % CI' cells equal the seed min–max (3 seeds) | 104 intervals | 104/104 equal [min, max] of the 3 seeds | match |
| 79 | manifest | every harvested curves.json has exactly one row | 32 rows | 33 files; 32 with one row; missing: pdc-canary-pong-s1/curves.json | mismatch |
| 80 | manifest | every column (job, sha, recipe, meta, status, steps, modes, Slurm state/node/start/end, used) agrees | agrees | all agree | match |
| 81 | manifest | every pdc-* ledger expid accounted for in manifest.csv | 16 expids | 29 ledger expids; absent: pdc-canary-pong-s1, pdc-canary-pong-s3, pdc-p-breakout, pdc-p-breakout-s3, pdc-p-breakout2, pdc-p-breakout3, pdc-p-others-s2, pdc-p-others-s3, pdc-s2-sqax-c, pdc-s3-canary-b, pdc-s3-gate, pdc-s3-gate-g, pdc-x-ctrl-breakout | mismatch |
| 82 | D/E4 | 'Cancelled runs ... Marked in manifest.csv' (E4 list other than pdc-s3-gate2) | 5/5 marked | 0/5 in manifest | mismatch |
| 83 | D/E4 | E4 runs are CANCELLED in Slurm | 6/6 | 6/6 | match |
| 84 | manifest | rows used = yes / learners in them (log 03:44: 32 rows, 28 used) | 28 / 384 | 28 / 384 | match |
| 85 | manifest | header 'arms' holds the learner count (arms x seeds) for s012 rows | arms | learners (18 = 6 arms x 3 seeds) | mismatch |
| 86 | D12 | pdc-s4m-asterix submitted at 22:44 (EST) | 22:44 | 22:33 (ledger 2026-11-18T03:33:30Z; Slurm Start 22:37) | mismatch |
| 87 | D12 | pdc-s4m-asterix completed 2026-11-18 03:38 | 03:38 | 03:38 | match |
| 88 | form | sections 1–8 present, in order | 1–8 | 1–8 | match |
| 89 | form | main-text words (excl. tables, figure lines, captions; headings counted) | ≤ 1,200 | 1146 (1100 body + 46 headings; 1190 whitespace tokens incl. symbols) | match |
| 90 | form | figures referenced ≤ 8, every file exists | ≤ 8 | 8 referenced; missing: none | match |
| 91 | form | one sentence under each figure (PROJECT §9) | 8 captions | 8 captions; multi-sentence: 1 (Breakout (lead game), Step 2 checkpoints, probe-state set v2) | mismatch |
| 92 | form | status line cites audit.md | audit.md | absent | cannot verify |
| 93 | form | §1 'Answer in five sentences' (PROJECT §9) | 5 items | 5 items, 5 sentences | match |
| 94 | §1.2 (rule) | HL-Gauss base beats MSE base on Breakout, Seaquest (12/12 each), not clearly on Qbert 9/12, Asterix 8/12 | Breakout, Seaquest | Breakout, Seaquest (Breakout 12/12, Qbert 9/12, Seaquest 12/12, Asterix 8/12) | match |
| 95 | §1.3 | Step 3 SDE-N1 order vs Step 2 training order, Spearman range over games | 0.70–0.98 | 0.698–0.984 | match |
| 96 | partial #7/#8 | Breakout HL-Gauss base − MSE base, HNS (pairs > 0 12/12) | +1.28 | +1.279 | match |
| 97 | partial #14 | Qbert C51 > MSE seeds | 2/3 | 2/3 | match |
| 98 | partial #26 | Seaquest HL-Gauss base − MSE base pairs > 0 | 12/12 | 12/12 | match |
| 99 | partial #37 | Asterix random − base head, HNS | +0.055 | +0.055 | match |
| 100 | partial #53 | QR levels on MSE base raise score, pairs | 21/24 | 21/24 | match |
| 101 | partial #56 | Breakout Step 3 SDE-N1 − greedy, mean over 39 runs | −0.7 | -0.7 | match |
| 102 | partial #60 | Qbert Step 3 SDE-N1 − greedy, mean over 39 runs | +284.5 | +284.5 | match |
| 103 | partial #69 | Asterix Spearman SDE-N1 vs greedy arm order | 0.61 | 0.610 | match |
| 104 | partial #98/#99 | Breakout pdc-mse-c51-base F4 bias range (Step 2, head 0) | +2.6 to +4.1 | +2.64 to +4.10 | match |
| 105 | partial #134 | Breakout HL-Gauss − MSE, mean HNS (R3) | 1.22 | 1.220 | match |
| 106 | partial #1/#2 | Step 2 / Step 3 standard learners | 156 / 156 | 156 / 156 | match |
| 107 | partial (scope) | pdc-s4m-asterix holds no standard-condition learner (cannot change Steps 2–3) | none | none | match |
| 108 | §5 F4 vs Figure 6 | 'every other arm stays within −0.9 to +4.2' (Figure 6 also plots Step 3 SDE-N1 panels) | −0.9 to +4.2 | Step 2 -0.89 to +4.23; Step 3 (sde) -2.36 (Qbert pdc-hlg-c51-base s1) to +4.15 | mismatch |
| 109 | E2 (manip) | Asterix manipulation (82f910a) runs the same pdc/ code as Step 2 Asterix s2 (33f1e9a) | (not stated) | identical (no pdc/ file differs) | match |
| 110 | D13; §7 | choice of training return made after the Asterix eval reads were seen | after | Slurm End 03:38:45, harvested 03:39:31, DECISIONS 03:41; earlier draft stated Breakout on the eval read (partial audit items 109–111) | match |
| 111 | Figure 5 | probe-state set shown is v2 (reward-5 means mse / hlgauss / pdc-mse-c51-base) | v2 | v2 0.79/0.86/0.62; v3 0.57/0.79/0.40; figure ≈ 0.79/0.86/0.62 | match |
| 112 | Figure 1 | fig1_aggregate_dqn: IQM / optimality gap, 13 arms; top four 0.145–0.161 overlap; pdc-mse-c51-base 0.021 | caption | checked against PNG | match |
| 113 | Figure 2 | fig3_factors_dqn: paired HNS differences, 5 factors x 4 games; Breakout base loss ≈ +1.28 | caption | checked against PNG | match |
| 114 | Figure 3 | fig8_curves_dqn: training return vs frames (M), 4 games x 3 arm groups, n=3 | caption | checked against PNG | match |
| 115 | Figure 4 | fig_s3_reads: SDE-N1, ODE, BO8, greedy per arm and game; title says '5 episodes each' (1 Seaquest greedy read has 4) | caption | checked against PNG | match |
| 116 | Figure 6 | fig_f4_bias: 8 panels = Step 2 (greedy read) and Step 3 (SDE read); caption names neither step nor read | caption | checked against PNG | match |
| 117 | Figure 7 | fig_manip_Breakout: training (left) / eval (right), 6 arms x 3 conditions; values = recomputed means | caption | checked against PNG | match |
| 118 | Figure 8 | fig_manip_Asterix: same layout; values = recomputed means | caption | checked against PNG | match |

## Supporting values

- Breakout standard: HL-Gauss − MSE per seed, training [30.4, 36.4, 38.6], eval [55.4, 21.2, 43.2] (eval mean +39.9)
- Breakout stack 1: HL-Gauss − MSE per seed, training [2.5, 3.1, 5.0], eval [6.6, 1.2, 3.2] (eval mean +3.7)
- Breakout no sticky: HL-Gauss − MSE per seed, training [53.1, 50.6, 55.5], eval [54.0, 52.0, 78.6] (eval mean +61.5)
- Breakout arm means (training / eval): mse: standard 19.4/23.3, stack 1 8.0/8.3, no sticky 24.5/31.3; hlgauss: standard 54.5/63.2, stack 1 11.6/11.9, no sticky 77.6/92.9; c51: standard 17.0/19.5, stack 1 5.4/6.2, no sticky 16.5/18.3; qr: standard 23.1/28.2, stack 1 8.1/8.6, no sticky 27.1/28.7; pdc-mse-c51-base: standard 9.9/8.3, stack 1 4.6/5.4, no sticky 11.9/11.8; pdc-hlg-c51-base: standard 62.6/59.6, stack 1 11.5/10.3, no sticky 98.5/100.3
- Asterix standard: HL-Gauss − MSE per seed, training [69.3, 404.8, 107.6], eval [-500.0, 460.0, 570.0] (eval mean +176.7)
- Asterix stack 1: HL-Gauss − MSE per seed, training [1055.6, 606.4, 717.0], eval [780.0, 510.0, -130.0] (eval mean +386.7)
- Asterix no sticky: HL-Gauss − MSE per seed, training [-60.1, -230.2, -237.3], eval [-660.0, 390.0, 60.0] (eval mean -70.0)
- Asterix arm means (training / eval): mse: standard 1424.3/1790.0, stack 1 1062.7/1130.0, no sticky 1925.6/2143.3; hlgauss: standard 1618.2/1966.7, stack 1 1855.7/1516.7, no sticky 1749.7/2073.3; c51: standard 765.5/1016.7, stack 1 572.3/733.3, no sticky 792.0/1070.0; qr: standard 1591.6/1936.7, stack 1 869.6/1066.7, no sticky 1698.7/1890.0; pdc-mse-c51-base: standard 378.3/400.0, stack 1 286.9/423.3, no sticky 349.4/476.7; pdc-hlg-c51-base: standard 1496.7/1600.0, stack 1 1406.8/1623.3, no sticky 1643.7/1586.7
- R7 all critics, change of (arm − mse) under stack 1 vs standard (mean, seeds with a gain): Breakout hlgauss -31.6 (0/3); Breakout c51 -0.2 (1/3); Breakout qr -3.6 (0/3); Breakout pdc-mse-c51-base +6.1 (3/3); Breakout pdc-hlg-c51-base -39.8 (0/3); Asterix hlgauss +599.1 (3/3); Asterix c51 +168.4 (2/3); Asterix qr -360.4 (1/3); Asterix pdc-mse-c51-base +270.2 (2/3); Asterix pdc-hlg-c51-base +271.7 (2/3)
- pdc-mse-c51-base lowest on the eval read: fails in no condition
- short reads: [('dqn', 'Breakout', (4, 0.25), 'pdc-mse-c51-base', 1, 'greedy', 3), ('dqn', 'Breakout', (1, 0.25), 'c51', 2, 'greedy', 4), ('dqn', 'Breakout', (1, 0.25), 'pdc-mse-c51-base', 2, 'greedy', 3), ('dqn', 'Breakout', (1, 0.25), 'pdc-hlg-c51-base', 2, 'greedy', 3), ('passenger', 'Seaquest', (4, 0.25), 'pdc-mse-c51-base', 0, 'greedy', 4)]
- tables.md point-cell mismatches: none; CI mismatches: none
- manifest problems: ['pdc-canary-pong-s1/curves.json: 0 manifest rows']
- E4 Slurm states: {'pdc-canary-pong-s3': 'CANCELLED by 6010497', 'pdc-s3-gate': 'CANCELLED by 6010497', 'pdc-s2-sqax-c': 'CANCELLED by 6010497', 'pdc-s3-gate-g': 'CANCELLED by 6010497', 'pdc-s3-canary-b': 'CANCELLED by 6010497', 'pdc-s3-gate2': 'CANCELLED by 6010497'}
- word count: body 1100, headings 46
- Asterix per-seed training means mse std / k1: s0 1509/859, s1 1259/1394, s2 1504/934; hlgauss std / k1: s0 1579/1915, s1 1664/2001, s2 1612/1651
- Step 3 SDE-N1 vs Step 2 training rho per game: {'Breakout': np.float64(0.934), 'Qbert': np.float64(0.698), 'Seaquest': np.float64(0.984), 'Asterix': np.float64(0.835)}
- report.md sha256 audited: 431996fa31dac11d

## Re-check — 2026-11-18 03:55–04:05 EST

Purpose: re-check only the parts changed after the 03:46 snapshot (report.md 03:54:58; deviations.md 03:54:30;
manifest.csv and tables.md 03:54:51). Script: `drafts/audit_recheck_0355.py` (own loader, numpy/scipy only).
Slurm input: one read-only `bin/ae slurm sacct -j <30 ledger job IDs> -X -n -P -o
JobID,JobName,State,Restarts,NodeList,Start,End,Eligible,Submit` and one `bin/ae slurm squeue -j 11183210`
(PENDING, reason Priority) at ≈ 03:56. Rows R12–R13 use visual inspection of the PNGs as well as code.

### Remaining mismatches

1. **R21 — §6 R7 restates the registered prediction.** Row text: "under a 1-frame stack no critic beats MSE (tested
   on HL-Gauss only)". Registered R7 (DECISIONS, 2026-11-16 23:10): "Under frame stack 1 no critic gains relative
   to MSE"; `pomdp-analysis.md` P-b: "no critic's advantage over `mse` should grow". Under the registered wording,
   Breakout HL-Gauss **agrees** (its lead shrinks in 3/3 seeds, 35.1 → 3.5); Asterix HL-Gauss disagrees (grows 3/3).
   On Breakout `pdc-mse-c51-base` gains on MSE in 3/3 seeds, so R7 still fails on Breakout, but through that arm,
   not through HL-Gauss. Correct cell: Breakout "agrees for HL-Gauss (lead shrinks 3/3); fails for
   `pdc-mse-c51-base` (gains 3/3)", or keep the new wording and say it is not the registered one.
2. **R25 — main text is 1,211 words** (limit 1,200), counting headings and the status block; tables, figure lines
   and captions are excluded. Without headings it is 1,165. The 03:46 version had 1,146.
3. **R27 — manifest omits ledger job 11184893** (`pdc-p-breakout`, FAILED, 4 s). Every expid has a row, but this
   expid has two ledger rows and only job 11185207 is listed.

### Resolved since 03:46

D11 (2 of 780 + 3 of 72), the `tables.md` header (2 of 780; interval = seed range), D12 (22:33), E4 and the manifest
(401 learners once each; 29 expids; `used` 384 = 156 + 156 + 72; `resumes` = sacct Restarts, 0 for all 30 jobs), the
F4 Step 2 / Step 3 split, the Asterix "2 of 3" wording, the eval-read bullet, the Figure 5 caption, and the §2 / §7
offline sentences all match.

### Objection, not counted as a mismatch

§1 item 5 says "the Asterix evaluation reads confirm neither Asterix change". This holds under the 3/3 rule
(stack 1: eval lead widens in 2/3 seeds; no sticky: MSE ahead on eval in 1/3). But the eval means point the same
way as training in both cases (+176.7 → +386.7; −70.0), as D13 itself states ("same sign of the mean gap"). "Do not
confirm under the decision rule" is more exact than "confirm neither".

### Generated rows

Files re-checked: report.md fa06539eaf751e02, deviations.md dbc90f3b138af945, tables.md d20a5334f2aaf191, manifest.csv e6ee38569b11e6eb.

Verdict counts (generated by audit_recheck_0355.py): items 38; match: 35; mismatch: 3

| # | section | claim | report | recomputed | verdict |
|---|---|---|---|---|---|
| R1 | §1 form | five numbered items, one sentence each | 5 x 1 | 5 items, sentences [1, 1, 1, 1, 1] | match |
| R2 | §1.1 | HL-Gauss > MSE pairs; C51 > MSE pairs (rule: 10/12) | 12/12; 2/12 | 12/12; 2/12 | match |
| R3 | §1.2 | HL-Gauss base beats MSE base: Breakout 12/12, Seaquest 12/12; not clearly Qbert 9/12, Asterix 8/12 | B 12, S 12 beat; Q 9, A 8 unclear | B 12/12 (+), Q 9/12 (0), S 12/12 (+), A 8/12 (0) | match |
| R4 | §1.2 | C51 levels on MSE base lower score / QR levels raise it, pairs | 24/24; 21/24 | 24/24; 21/24 | match |
| R5 | §1.2 | pdc-mse-c51-base overestimates value on every game (Step 2 F4 bias > 0, game-seeds) | every game | 12/12 | match |
| R6 | §1.3 | Spearman ρ Step 3 SDE-N1 vs Step 2 order, range | 0.70–0.98 | 0.698–0.984 | match |
| R7 | §1.3 | HL-Gauss > MSE on SDE-N1 pairs; pdc-mse-c51-base lowest SDE-N1 mean, games | 12/12; 4/4 | 12/12; 4/4 | match |
| R8 | §1.5 | leads (training): Breakout 35 → 3.5, Asterix 194 → 793, Breakout no sticky 53, Asterix no sticky MSE ahead 3/3 | 35 → 3.5; 194 → 793; 53; 3/3 | 35.1 → 3.52; 193.9 → 793.0; 53.1; 3/3 | match |
| R9 | §1.5 | 'the Asterix evaluation reads confirm neither Asterix change' (rule 3/3) | neither confirmed | stack 1: eval lead widens 2/3 (seed index), HL-Gauss ahead 2/3, mean gap +176.7 → +386.7; no sticky: MSE ahead 1/3, mean gap -70.0 | match |
| R10 | figures | figures ≤ 8, all files exist, numbered 1–8 in order | ≤ 8 | 8 figures; missing none; numbers ['1', '2', '3', '4', '5', '6', '7', '8'] | match |
| R11 | figures | each caption is one sentence | 8 x 1 | captions not one sentence: none | match |
| R12 | Figure 5 | caption 'Breakout Step 2 probe scores ... probe-state set v2, one dot per seed, circle = mean' vs PNG | v2 | v2 reward-5 means 0.79, 0.86, 0.62; PNG circles ≈ 0.79, 0.86, 0.62; 3 dots per arm | match |
| R13 | Figure 3 | caption 'Step 2 training return against frames, mean of 3 seeds, per game and arm group' vs PNG | caption | PNG: 4 games x 3 arm groups, training return vs frames (M), legends n=3 (visual) | match |
| R14 | §5 F4 | Step 2: other arms −0.9 to +4.2 | −0.9 to +4.2 | -0.89 to +4.23 | match |
| R15 | §5 F4 | Step 3 (actor's evaluation episodes = SDE read): pdc-mse-c51-base +1.9 to +9.2 vs others −2.4 to +4.2 | +1.9 to +9.2; −2.4 to +4.2 | +1.93 to +9.16; -2.36 to +4.15 | match |
| R16 | §5 F4 | Step 3 'shows the same pattern': c51-base overestimates in every seed; its range lies above all other arms per game | same pattern | bias > 0 in 12/12; separated per game: Step 2 4/4, Step 3 4/4 | match |
| R17 | §5 Asterix | stack 1: MSE drops 2/3 (1424 → 1063), HL-Gauss rises 3/3 (1618 → 1856) | 2/3, 1424 → 1063; 3/3, 1618 → 1856 | 2/3, 1424.3 → 1062.7; 3/3, 1618.2 → 1855.7 | match |
| R18 | §5 Asterix | no sticky: both rise 3/3 (seed index), MSE 1424 → 1926 more than HL-Gauss 1618 → 1750 | 3/3 both; 1926; 1750 | MSE 3/3, HL-Gauss 3/3; 1925.6; 1749.7 | match |
| R19 | §5 eval | Breakout eval 3/3 each condition; Asterix no sticky HL-Gauss leads eval 2/3; stack-1 HL-Gauss eval 1967 → 1517 | 3/3 x3; 2/3; 1967 → 1517 | [3, 3, 3]; 2/3; 1966.7 → 1516.7 | match |
| R20 | §6 R7 | Breakout 'HL-Gauss still ahead 3/3 (+3.5, from +35)'; Asterix 'HL-Gauss ahead 3/3 (+793)' | 3/3 +3.5 from +35; 3/3 +793 | 3/3 +3.52 from +35.1; 3/3 +793.0 | match |
| R21 | §6 R7 | row restates R7 as 'no critic beats MSE'; registered text is 'no critic gains relative to MSE' (P-b: advantage should not grow) | beats MSE | registered wording found: True; under the registered reading HL-Gauss gain at stack 1: Breakout 0/3 (agrees), Asterix 3/3 (disagrees); other critics gaining 3/3: Breakout pdc-mse-c51-base | mismatch |
| R22 | §6 Fig. 15 | Breakout 'lead grows (3/3)'; Asterix 'MSE ahead 3/3 training; evaluation 1/3' | 3/3; 3/3; 1/3 | Breakout ahead 3/3, grows 3/3; Asterix MSE ahead training 3/3, eval 1/3 | match |
| R23 | §2, §7 | A2: one sentence in 'What was run' and in 'Limits' that offline learning was deferred and not run | 1 + 1 | §2 1, §7 1 | match |
| R24 | §7, §8 | x-ctrl (11183210) 'released at 03:44', not part of this report | released 03:44 | Slurm PENDING, Eligible 03:44:21, Start Unknown | match |
| R25 | form | main-text words (excl. tables, figure lines, captions; headings and status lines counted) | ≤ 1,200 | 1211 words incl. 46 heading words; 1165 without headings; 1199 whitespace tokens without headings | mismatch |
| R26 | manifest | every pdc-* ledger expid has a row | 29 expids | 29 ledger expids; absent none | match |
| R27 | manifest | every ledger job ID has a row (pdc-p-breakout has 2 ledger rows) | 29 job IDs | 30 ledger job IDs; absent ['11184893'] (FAILED) | mismatch |
| R28 | manifest | every curves.json learner exactly once | 401 learner rows | 401 learners in 33 files; duplicates 0; missing 0; extra 0 | match |
| R29 | manifest | 'used' = yes exactly for complete dqn/passenger non-Pong learners | 384 yes | wrong: 0; game/algo/condition/status disagreements: 0; yes = 156 + 156 + 72 = 384 | match |
| R30 | manifest | slurm_state, resumes (= sacct Restarts), node, start, end agree with sacct | agree | 0 disagreements ; Restarts in sacct: Counter({'0': 30}) | match |
| R31 | manifest | expid, sha and recipe agree with the ledger row of the job ID | agree | 0 disagreements | match |
| R32 | D11 | 847 of 852 have 5; 2 of 780 std (Breakout Step 2, Seaquest Step 3); 3 of 72 manipulation (Breakout stack 1); all greedy c51/C51-level | 847/852; 2/780; 3/72 | 847/852; 2/780 (Breakout dqn, Seaquest passenger); 3/72 (Breakout stack 1); all greedy c51: True | match |
| R33 | D12 | submitted 22:33 EST (ledger); completed 03:38 | 22:33; 03:38 | ledger 2026-11-18T03:33:30Z (= 22:33 EST); sacct Submit 22:33, End 03:38 | match |
| R34 | E4 | each cancelled run has a manifest row with used = no and a reason; all CANCELLED in Slurm | 6/6; 6/6 | 6/6; 6/6 | match |
| R35 | D13 | Figures 7–8; eval gaps −500 to +570; no condition passes on eval; same mean sign; after the eval reads were seen | unchanged claims | figure refs ok: True; gaps -500 to +570; eval ahead [2, 2, 2]; same sign True | match |
| R36 | tables.md header | '2 of the 780 Step 2 and Step 3 reads have 3–4' | 2 of 780 | 2 of 780 | match |
| R37 | tables.md header | 'with 3 seeds this interval equals the range of the seed values' | range | 104/104 intervals = seed [min, max] | match |
| R38 | tables.md | all point cells recomputed (file regenerated 03:54) | 416 cells | 416/416 equal | match |

Supporting: Asterix eval gaps per seed std [-500, 460, 570], stack 1 [780, 510, -130], no sticky [-660, 390, 60]; R7 registered-reading gains (seeds with a gain on MSE, stack 1 vs standard): {('Breakout', 'hlgauss'): 0, ('Breakout', 'c51'): 1, ('Breakout', 'qr'): 0, ('Breakout', 'pdc-mse-c51-base'): 3, ('Breakout', 'pdc-hlg-c51-base'): 0, ('Asterix', 'hlgauss'): 3, ('Asterix', 'c51'): 2, ('Asterix', 'qr'): 1, ('Asterix', 'pdc-mse-c51-base'): 2, ('Asterix', 'pdc-hlg-c51-base'): 2}

## Final pass — 2026-11-18 04:01–04:10 EST

Purpose: check the three pass-C fixes, report §9 "Certification", and `audit.md`, against the current files
(report.md 04:00:51, audit.md 04:00:58, manifest.csv 03:59:39). Script: `drafts/audit_finalpass_0401.py`. Slurm
input: the sacct read of ≈ 03:56 (Restarts, Eligible). `drafts/audit_recheck_0355.py` re-run on the current files
gives 37/38 match; its one mismatch (R21) is stale, because its check is hard-coded and does not read the new row.
Row F1 replaces it.

### Mismatches

1. **F9 — report §9 "checked every deviation and caption"; audit.md §3 step 4 "D1–D13 and E1–E4 checked
   against DECISIONS, ledger and git (passes A–C)".** The auditor passes checked D11, D12, D13, E2 and E4, and D1
   only partly (`--frames 5e6` in every `job.sh`, pass A). D2–D10, E1 and E3 were never checked. Correct: "checked
   the deviations that state numbers or times (D11–D13, E2, E4) and every caption".
2. **F7 — audit.md §2, pass A row "HL-Gauss Breakout HNS '10–40×' the other games".** The audited draft said
   "9–48 times" (partial audit item 46, finding 7). "10–40×" was an earlier draft value, fixed before pass A.
3. **F8 — audit.md §2 "the two 'criterion-dependent' §6 cells (R4 on Qbert, R5)".** They were R4 on Breakout
   (item 138) and R4 on Asterix (item 141). Both cells now follow the stated rule (MSE base 6/6 one way, HL-Gauss
   base 6/6 the other way).

### Confirmed

All three pass-C fixes hold: the R7 row uses the registered wording, and its numbers reproduce (F1). The word count
is 1,182 by the pass-B/C method (F2). The 11184893 row agrees with sacct (F3). §9's 338 / 314 / 20 / 4 totals equal
the three scripts' own counts (F5). The cuts made after 03:55 leave no dangling text (F15–F18). The four highest
IQM intervals overlap (F14). Note: `audit/` holds copies made at 04:00; this section is not in them.

### Generated rows

Files: report.md a3fdfec6e913cceb, audit.md 25508af4f69a31ee, manifest.csv 7d5c0bc48409c5b8.

Verdict counts (generated by audit_finalpass_0401.py): items 19; match: 16; mismatch: 3

| # | section | claim | report | recomputed | verdict |
|---|---|---|---|---|---|
| F1 | pass C R21 → §6 R7 | registered wording; Breakout 'pdc-mse-c51-base gains 3/3 (−9.5 → −3.4)'; 'HL-Gauss lead shrinks 3/3 (35 → 3.5)'; Asterix 'HL-Gauss gains 3/3 (+194 → +793)' | as quoted | wording = registered: True; c51-base gains 3/3 (-9.50 → -3.45); HL-Gauss shrinks 3/3 (35.1 → 3.52); Asterix gains 3/3 (+193.9 → +793.0) | match |
| F2 | pass C R25 → form | main text ≤ 1,200 words (headings and status counted; tables, figure lines, captions excluded); audit.md says 1,182 | 1,182 | 1182 (48 heading words) | match |
| F3 | pass C R27 → manifest | row for job 11184893 (pdc-p-breakout, FAILED, superseded) | row added | 1 row; state FAILED vs sacct FAILED; used 'no: superseded submission (Slu' | match |
| F4 | audit.md §3 step 3 | 30 ledger jobs of 29 pdc-* expids all in manifest.csv; 401 learners; 384 used | 30 / 29 / 401 / 384 | 30 / 29 / 401 / 384 | match |
| F5 | audit.md §1; report §9 | pass counts A 182/173/6/3, B 118/106/11/1, C 38/35/3/0; total 338/314/20/4 | 338 / 314 / 20 / 4 | 338 / 314 / 20 / 4 (A {'items': 182, 'cv': 1, 'cd': 2, 'match': 173, 'mismatch': 6}, B {'items': 118, 'cv': 1, 'match': 106, 'mismatch': 11}, C {'items': 38, 'match': 35, 'mismatch': 3}) | match |
| F6 | audit.md §2 | mismatch table covers the 20 mismatches (grouped rows) plus objections | 19 rows | 19 rows, 3 objections; A rows 6 (6 mismatches), B non-objection rows 7 (11 mismatches grouped), C rows 3 (3) | match |
| F7 | audit.md §2 | pass A 'HL-Gauss Breakout HNS "10–40×"' (before text) | 10–40× | partial audit item 46 records the draft value 48 ("9–48 times", finding 7) | mismatch |
| F8 | audit.md §2 | pass A criterion-dependent cells were 'R4 on Qbert, R5' | R4 Qbert, R5 | item 138: R4 Breakout; item 141: R4 Asterix | mismatch |
| F9 | report §9; audit.md §3 step 4 | 'checked every deviation' / 'D1–D13 and E1–E4 checked' | all 17 | named in an auditor check: ['D11', 'D12', 'D13', 'E2', 'E4']; never checked: ['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8', 'D9', 'D10', 'E1', 'E3'] | mismatch |
| F10 | report §9 | 'checked every run against the ledger and Slurm' | every run | pass B: 32 process rows vs ledger + sacct; pass C: 30 jobs, 401 learners, states, restarts; final pass: job 11184893 | match |
| F11 | report §9 | 'checked ... every caption' | 8 captions | 8/8 against PNGs (pass B rows 112–118, pass C R12–R13) | match |
| F12 | report §9 | 'every mismatch found was fixed' (spot-check of 11 fixes in the current text; others in R1–R38 rerun) | all fixed | A inflate ok, A 852 ok, A overlap 4 arms ok, A 9–49 ok, A 18:56 ok, B 22:33 ok, B F4 split ok, B MSE 2 of 3 ok, C R7 wording ok, C words ok, C 11184893 ok | match |
| F13 | report §9 | open items: x-ctrl, C1, Asterix evaluation noise (= audit.md §5) | 3 items | audit.md §5 bullets: 3; x-ctrl sacct PENDING | match |
| F14 | §3 (pass A fix) | four highest arms by IQM 0.145–0.161; their intervals overlap | overlap | pdc-hlg-c51-rand 0.161 [0.137, 0.176]; pdc-hlg-qr-rand 0.151 [0.136, 0.163]; hlgauss 0.150 [0.144, 0.157]; pdc-mse-qr-rand 0.145 [0.132, 0.158]; common overlap: True | match |
| F15 | §1 item 5 | 'the Asterix evaluation means point the same way but meet the seed rule for neither change'; §1 still 5 x 1 sentence | same way; neither | sentences [1, 1, 1, 1, 1]; eval mean gaps std +176.7, stack 1 +386.7 (wider), no sticky −70.0; seeds 2/3, 1/3 (recheck R9) | match |
| F16 | §4 | 'On Qbert the greedy read is a weak reference (§7)' — §7 holds the reason | §7 | §7: "Qbert's greedy read agrees poorly with its training return (ρ 0.55)" | match |
| F17 | §7 | Design B limit moved into §7; C1 confound still stated after the §3 bullet was cut | present | Design B: True; C1: True | match |
| F18 | §5 | Breakout no-sticky values cut: no dangling reference | none | remaining: none | match |
| F19 | audit.md §1 | 'Their full item tables and scripts are in audit/' (copies identical to drafts/ at 04:00) | identical | identical at 04:01 for 5 auditor files; this Final pass section is appended later, so audit/ copy will lack it | match |
