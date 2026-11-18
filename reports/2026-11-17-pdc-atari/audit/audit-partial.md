# Independent audit of the final report draft — 2026-11-18

Object: `drafts/final-report.md` (FINAL draft, data time `<DATA-TIME>`) and
`reports/2026-11-17-pdc-atari/deviations.md` (draft 00:26). The auditor did not write either document.
Method: `drafts/audit_recompute.py` reads the raw `curves.json` and probe files with numpy/scipy only. It imports
nothing from `analysis/` or `audit/`. It queries Slurm with one read-only `sacct` and git with read-only commands.
The Asterix manipulation (`pdc-s4m-asterix`, job 11195803, RUNNING) is out of scope.
This audit recomputes a sample of numbers. It does not prove that the report has no errors.

## 1. Findings, ranked by severity

Labels: **verified** = checked against raw files, Slurm or git; **claimed** = stated in the report, not checkable
from the inputs; **unknown** = the evidence to decide is not available.

1. **§1 item 2 over-states the value inflation (verified, mismatch).** The sentence says C51 levels on an MSE base
   "inflate the value estimate". Only `pdc-mse-c51-base` does: its F4 bias exceeds MSE's in 12/12 game–seed pairs.
   `pdc-mse-c51-rand` exceeds MSE's bias in 5/12. Fix: name the base-head arm, as §5 does (item 178).
2. **§7 and deviations D11 use a stale denominator (verified, mismatch).** The 5 reads with 3–4 episodes are
   correct (4 Step 2 Breakout greedy reads, 1 at stack 4 and 3 at stack 1; 1 Step 3 Seaquest greedy read; all C51 or
   C51-level arms). The total is 816 reads, not 608: 156 Step 2 + 624 Step 3 (4 modes × 156) + 36 Breakout
   manipulation. 608 matches Step 3 with 8 of 12 game–seeds done. D11 "603 of 608" has the same error (item 151).
3. **Figures and companion files do not match the final data (unknown).** Every file under
   `reports/2026-11-17-pdc-atari/figures/` is dated 2026-11-17 14:58, before Step 2 finished (18:56) and before any
   Step 3 Qbert/Seaquest/Asterix run. Its `numbers.json` holds interim aggregates (for example `hlgauss` IQM 0.953).
   `audit.md`, `manifest.csv` and `tables.md`, cited in the status block, do not exist yet. The draft links
   `figures/...` relative to `drafts/`, where no figures exist. Regenerate and re-check before release.
4. **§3 "their intervals overlap" is not reproduced (verified for this method; unknown for the figure's).** A
   stratified bootstrap (seeds resampled within each game, 5000 draws) gives `hlgauss` 0.144–0.157 and
   `pdc-hlg-c51-base` 0.121–0.138: no overlap. The final Figure 1 intervals are not available (finding 3) (item 48).
5. **"Reward 5 steps ahead follows score on every game" (§1 item 4, §5) is stronger than the evidence
   (verified).** All 8 cells are positive, but with 13 arms 2 of 8 are weak: Qbert v2 ρ +0.50 (p 0.08), Seaquest v2
   ρ +0.41 (p 0.16). In Step 3, Seaquest v2 gives ρ +0.04 against the SDE-N1 read, so "Step 3 gives the same probe
   pattern" holds only partly.
6. **§1 item 4 omits Qbert from feature rank (verified, wording).** Qbert srank ρ is +0.66 / +0.63, at least as
   high as Asterix (+0.56 / +0.52; Asterix v3 p 0.067).
7. **§3 "9–48 times" (verified, mismatch).** Breakout/other-game ratios of HL-Gauss mean HNS are 19.0 (Qbert),
   48.7 (Seaquest) and 9.0 (Asterix). Write "9–49" (item 46).
8. **§8 "Step 2 on all games at 18:54 (+294 min)" (verified, mismatch).** Slurm End of the last Step 2 job,
   `pdc-s2-seaquest-a` 11182671, is 18:56:24 (+296 min). Its `DONE` file is also 18:56. Breakout 13:47 and Step 3
   01:00 match Slurm (items 180–182).
9. **Deviation E2 lists fewer changed files than git shows (verified; its conclusion holds).**
   `git diff 7eedb0f 33f1e9a -- pdc` also changes `pdc/flow.py` and `pdc/probes.py`. `pdc.flow` is imported only
   inside `FlowPacked` methods, and the `learner.py` / `train_online.py` hunks touch only `FlowPacked` and the
   `flow`/`passenger` branches. So the `dqn` path is unchanged. E2 also omits two runs: Asterix s2 Step 2
   (`pdc-s2-asterix-c`) ran at 33f1e9a, and Qbert s0 Step 2 ran inside `pdc-s4m-breakout-ns` (8d0355b). The verified
   code identity covers both. Step 3: `9054027..82f910a` changes only `pdc/probes.py` (verified). The recipes pass
   the same `--frames 5e6`, `--stack` and `--sticky` values to every run used (verified from `job.sh`).
10. **§6 cells R4 and R5 do not state their criterion (verified, criterion-dependent).** R4 "disagrees" holds on
    every game when the MSE-base C51 and QR arms are compared (6/6 pairs one way). With all 12 pairs pooled, the 95 %
    interval covers 0 on Breakout and Asterix. R5 "agrees" on Breakout although the mean is +0.038 HNS; it holds only
    under "interval covers 0". The §3 bullet "the random head helps on Qbert and Asterix only" holds under the same
    rule; the mean is positive on all four games (items 47, 138–145).
11. **§4 "on Qbert the greedy read repeats one path" (unknown).** The distillates do not show it: 2 of 78 Qbert
    greedy reads (Steps 2 and 3) have 5 equal episode returns. Step 2 Qbert greedy vs training order gives ρ +0.55.
    Checking the claim needs the evaluation traces (item 179).
12. **Ledger, Slurm and git (verified).** All 19 experiments the report uses are COMPLETED in Slurm. Their ledger
    commits exist in the project repo. Every `curves.json` `meta.job` and `meta.git` equals its ledger row. Jobs that
    are not COMPLETED: 6 CANCELLED (exactly the E4 list), `pdc-p-breakout` 11184893 FAILED (rerun as 11185207),
    `pdc-x-ctrl-breakout` PENDING (held), `pdc-s4m-asterix` RUNNING. The report uses none of them. The Breakout v2
    probe numbers come from `pdc-p-breakout2` (current probe code); the superseded `pdc-p-breakout` file, built with
    the old probe code, would give ρ +0.88 instead of +0.93. `pdc/probes.py` is identical in all 5 probe commits used.
13. **Coverage (verified).** Step 2 156/156 and Step 3 156/156 (13 arms × 3 seeds × 4 games, stack 4, sticky
    0.25), each exactly once. Breakout manipulation 36 learners. Probes: 39 rows per game, per step, per state set;
    312 distinct checkpoints. No duplicate learner, no arm outside the 13.

Placeholders (known gaps, not filled): `<DATA-TIME>`, `<ASTERIX-MANIP>`, `<AST-N>`, `<FIG-MANIP-ASTERIX>`,
`<ASTERIX-MANIP-DETAIL>`, `<AST-R7>`, `<AST-F15>`.

## 2. Definitions used by the script

- Score = `score_last10`; HNS with the random/human values in the brief. Standard condition: stack 4, sticky 0.25.
- Step 2 = `dqn`; Step 3 = `passenger` (actor read `sde`, critic read `greedy`). F4 bias = head 0 of the read's `f4`
  (all heads give the same range).
- Arm-order ρ: Spearman over 13 arms of 3-seed means. Probe ρ: probe metric against score; Step 2 Qbert uses
  training score, other games the greedy read. Step 3 srank range uses SDE-N1 (Qbert: training score) — that is the
  definition that reproduces 0.51–0.93.
- "≈" checks (§6, §3 bullet): 95 % percentile bootstrap of the mean paired HNS difference, 10 000 draws; a cell
  "disagrees" when the interval excludes 0. R6 "disagrees" when either `pdc-mse-*-base` arm differs from MSE in
  3/3 seeds.
- Verdict "match": equal at the report's printed precision (half a unit in the last digit).

## 3. Script output

### Summary (generated by audit_recompute.py)

- checked items: 182; cannot verify: 1; criterion-dependent: 2; match: 173; mismatch: 6
- duplicate (algo, game, condition, arm, seed) learners: 0; arms outside the 13: 0
- probe rows per (game, algo) per set: dqn/v2: {('Breakout', 'dqn'): 39, ('Qbert', 'dqn'): 39, ('Seaquest', 'dqn'): 39, ('Asterix', 'dqn'): 39}; dqn/v3: {('Breakout', 'dqn'): 39, ('Qbert', 'dqn'): 39, ('Seaquest', 'dqn'): 39, ('Asterix', 'dqn'): 39}; passenger/v2: {('Breakout', 'passenger'): 39, ('Qbert', 'passenger'): 39, ('Seaquest', 'passenger'): 39, ('Asterix', 'passenger'): 39}; passenger/v3: {('Breakout', 'passenger'): 39, ('Qbert', 'passenger'): 39, ('Seaquest', 'passenger'): 39, ('Asterix', 'passenger'): 39}
- distinct probed checkpoints (game, algo, arm, seed): 312
- short reads (n_eval < 5): [('dqn', 'Breakout', (4, 0.25), 'pdc-mse-c51-base', 1, 'greedy', 3), ('dqn', 'Breakout', (1, 0.25), 'c51', 2, 'greedy', 4), ('dqn', 'Breakout', (1, 0.25), 'pdc-mse-c51-base', 2, 'greedy', 3), ('dqn', 'Breakout', (1, 0.25), 'pdc-hlg-c51-base', 2, 'greedy', 3), ('passenger', 'Seaquest', (4, 0.25), 'pdc-mse-c51-base', 0, 'greedy', 4)]
- Slurm states other than COMPLETED among ledger jobs: {'11182084': ('ae-pdc-canary-pong-s3', 'CANCELLED by 6010497'), '11182547': ('ae-pdc-s3-gate', 'CANCELLED by 6010497'), '11182673': ('ae-pdc-s2-sqax-c', 'CANCELLED by 6010497'), '11182680': ('ae-pdc-s3-gate-g', 'CANCELLED by 6010497'), '11182986': ('ae-pdc-s3-gate2', 'CANCELLED by 6010497'), '11183210': ('ae-pdc-x-ctrl-breakout', 'PENDING'), '11183809': ('ae-pdc-s3-canary-b', 'CANCELLED by 6010497'), '11184893': ('ae-pdc-p-breakout', 'FAILED'), '11195803': ('ae-pdc-s4m-asterix', 'RUNNING')}
- placeholders in the report (not filled): ['<AST-F15>', '<AST-N>', '<AST-R7>', '<ASTERIX-MANIP-DETAIL>', '<ASTERIX-MANIP>', '<DATA-TIME>', '<FIG-MANIP-ASTERIX>']
- pdc.flow imports in learner.py at 33f1e9a: ['from pdc.flow import Velocity', 'from pdc.flow import sample_chain, ppo_loss', 'from pdc.flow import sample_chain']

### Item table

| # | section | item | report | recomputed | verdict |
|---|---|---|---|---|---|
| 1 | §2 | Step 2 runs complete (13 arms x 3 seeds x 4 games, std) | 156 / 156 | 156 / 156 | match |
| 2 | §2 | Step 3 runs complete (13 arms x 3 seeds x 4 games, std) | 156 / 156 | 156 / 156 | match |
| 3 | §2 | Breakout manipulation learners (6 arms x 3 seeds x 2 conditions) | 36 | 36 | match |
| 4 | §3 table | HL-Gauss > MSE seeds, Breakout | 3/3 | 3/3 | match |
| 5 | §3 table | C51 > MSE seeds, Breakout | 0/3 | 0/3 | match |
| 6 | §3 table | QR > MSE seeds, Breakout | 3/3 | 3/3 | match |
| 7 | §3 table | HL-Gauss base - MSE base, mean HNS, Breakout | +1.28 | +1.279 | match |
| 8 | §3 table | HL-Gauss base - MSE base, pairs > 0, Breakout | 12/12 | 12/12 | match |
| 9 | §3 table | C51 levels on MSE base lower score, pairs, Breakout | 6/6 | 6/6 | match |
| 10 | §3 table | random head - base head, mean HNS, Breakout | +0.038 | +0.038 | match |
| 11 | §3 table | random head - base head, pairs > 0, Breakout | 6/12 | 6/12 | match |
| 12 | §3 table | best / worst arm (3-seed mean score), Breakout | pdc-hlg-c51-rand / pdc-mse-c51-base | pdc-hlg-c51-rand / pdc-mse-c51-base | match |
| 13 | §3 table | HL-Gauss > MSE seeds, Qbert | 3/3 | 3/3 | match |
| 14 | §3 table | C51 > MSE seeds, Qbert | 2/3 | 2/3 | match |
| 15 | §3 table | QR > MSE seeds, Qbert | 1/3 | 1/3 | match |
| 16 | §3 table | HL-Gauss base - MSE base, mean HNS, Qbert | +0.040 | +0.040 | match |
| 17 | §3 table | HL-Gauss base - MSE base, pairs > 0, Qbert | 9/12 | 9/12 | match |
| 18 | §3 table | C51 levels on MSE base lower score, pairs, Qbert | 6/6 | 6/6 | match |
| 19 | §3 table | random head - base head, mean HNS, Qbert | +0.024 | +0.024 | match |
| 20 | §3 table | random head - base head, pairs > 0, Qbert | 10/12 | 10/12 | match |
| 21 | §3 table | best / worst arm (3-seed mean score), Qbert | pdc-hlg-qr-rand / pdc-mse-c51-base | pdc-hlg-qr-rand / pdc-mse-c51-base | match |
| 22 | §3 table | HL-Gauss > MSE seeds, Seaquest | 3/3 | 3/3 | match |
| 23 | §3 table | C51 > MSE seeds, Seaquest | 0/3 | 0/3 | match |
| 24 | §3 table | QR > MSE seeds, Seaquest | 2/3 | 2/3 | match |
| 25 | §3 table | HL-Gauss base - MSE base, mean HNS, Seaquest | +0.032 | +0.032 | match |
| 26 | §3 table | HL-Gauss base - MSE base, pairs > 0, Seaquest | 12/12 | 12/12 | match |
| 27 | §3 table | C51 levels on MSE base lower score, pairs, Seaquest | 6/6 | 6/6 | match |
| 28 | §3 table | random head - base head, mean HNS, Seaquest | +0.002 | +0.002 | match |
| 29 | §3 table | random head - base head, pairs > 0, Seaquest | 8/12 | 8/12 | match |
| 30 | §3 table | best / worst arm (3-seed mean score), Seaquest | pdc-hlg-c51-base / pdc-mse-c51-base | pdc-hlg-c51-base / pdc-mse-c51-base | match |
| 31 | §3 table | HL-Gauss > MSE seeds, Asterix | 3/3 | 3/3 | match |
| 32 | §3 table | C51 > MSE seeds, Asterix | 0/3 | 0/3 | match |
| 33 | §3 table | QR > MSE seeds, Asterix | 2/3 | 2/3 | match |
| 34 | §3 table | HL-Gauss base - MSE base, mean HNS, Asterix | +0.054 | +0.054 | match |
| 35 | §3 table | HL-Gauss base - MSE base, pairs > 0, Asterix | 8/12 | 8/12 | match |
| 36 | §3 table | C51 levels on MSE base lower score, pairs, Asterix | 6/6 | 6/6 | match |
| 37 | §3 table | random head - base head, mean HNS, Asterix | +0.055 | +0.055 | match |
| 38 | §3 table | random head - base head, pairs > 0, Asterix | 11/12 | 11/12 | match |
| 39 | §3 table | best / worst arm (3-seed mean score), Asterix | pdc-hlg-c51-rand / pdc-mse-c51-base | pdc-hlg-c51-rand / pdc-mse-c51-base | match |
| 40 | §3 bullets | five highest arms by IQM (set) | hlgauss, pdc-hlg-c51-base, pdc-hlg-c51-rand, pdc-hlg-qr-rand, pdc-mse-qr-rand | hlgauss, pdc-hlg-c51-base, pdc-hlg-c51-rand, pdc-hlg-qr-rand, pdc-mse-qr-rand | match |
| 41 | §3 bullets | IQM of 5th-highest arm (low end of 0.131-0.161) | 0.131 | +0.131 | match |
| 42 | §3 bullets | IQM of highest arm (high end of 0.131-0.161) | 0.161 | +0.161 | match |
| 43 | §3 bullets | lowest IQM arm | pdc-mse-c51-base | pdc-mse-c51-base | match |
| 44 | §3 bullets | IQM pdc-mse-c51-base | 0.021 | +0.021 | match |
| 45 | §3 bullets | HL-Gauss HNS Breakout / other game, min ratio | 9 | 9.0 | match |
| 46 | §3 bullets | HL-Gauss HNS Breakout / other game, max ratio | 48 | 48.7 | mismatch |
| 47 | §3 bullets | random head helps on Qbert and Asterix only (games whose 95% paired bootstrap CI of rand-base excludes 0) | Qbert, Asterix | CI>0: Qbert, Asterix (mean>0 on: Breakout, Qbert, Seaquest, Asterix) | match |
| 48 | §3 bullets | IQM intervals of the five highest arms overlap (stratified bootstrap, all pairs) | yes | no: hlgauss 0.144-0.157 vs pdc-hlg-c51-base 0.121-0.138 | mismatch |
| 49 | §1.1 | HL-Gauss > MSE, game-seed pairs (Step 2 score) | 12/12 | 12/12 | match |
| 50 | §1.1 | C51 > MSE, game-seed pairs (Step 2 score) | 2/12 | 2/12 | match |
| 51 | §1.2 | HL-Gauss base > MSE base on all four games (per-game mean > 0) | 4/4 | 4/4 | match |
| 52 | §1.2 | C51 levels on MSE base lower score, seed pairs | 24/24 | 24/24 | match |
| 53 | §1.2 | Quantile levels on MSE base raise score, seed pairs | 21/24 | 21/24 | match |
| 54 | §1.3 | Step 3 HL-Gauss > MSE on SDE-N1, pairs | 12/12 | 12/12 | match |
| 55 | §1.3 | pdc-mse-c51-base lowest SDE-N1 3-seed mean, games | 4/4 | 4/4 | match |
| 56 | §4 table | SDE-N1 - greedy, mean over 39 runs, Breakout | −0.7 | -0.7 | match |
| 57 | §4 table | Spearman SDE-N1 vs greedy (13 arms), Breakout | 0.93 | 0.929 | match |
| 58 | §4 table | HL-Gauss > MSE on SDE-N1 seeds, Breakout | 3/3 | 3/3 | match |
| 59 | §4 table | Spearman Step 3 SDE-N1 vs Step 2 training score, Breakout | 0.93 | 0.934 | match |
| 60 | §4 table | SDE-N1 - greedy, mean over 39 runs, Qbert | +284.5 | +284.5 | match |
| 61 | §4 table | Spearman SDE-N1 vs greedy (13 arms), Qbert | 0.55 | 0.549 | match |
| 62 | §4 table | HL-Gauss > MSE on SDE-N1 seeds, Qbert | 3/3 | 3/3 | match |
| 63 | §4 table | Spearman Step 3 SDE-N1 vs Step 2 training score, Qbert | 0.70 | 0.698 | match |
| 64 | §4 table | SDE-N1 - greedy, mean over 39 runs, Seaquest | −53.3 | -53.3 | match |
| 65 | §4 table | Spearman SDE-N1 vs greedy (13 arms), Seaquest | 0.94 | 0.944 | match |
| 66 | §4 table | HL-Gauss > MSE on SDE-N1 seeds, Seaquest | 3/3 | 3/3 | match |
| 67 | §4 table | Spearman Step 3 SDE-N1 vs Step 2 training score, Seaquest | 0.98 | 0.984 | match |
| 68 | §4 table | SDE-N1 - greedy, mean over 39 runs, Asterix | +24.4 | +24.4 | match |
| 69 | §4 table | Spearman SDE-N1 vs greedy (13 arms), Asterix | 0.61 | 0.610 | match |
| 70 | §4 table | HL-Gauss > MSE on SDE-N1 seeds, Asterix | 3/3 | 3/3 | match |
| 71 | §4 table | Spearman Step 3 SDE-N1 vs Step 2 training score, Asterix | 0.84 | 0.835 | match |
| 72 | §4 bullets | Asterix Step 3 greedy read ranks MSE above HL-Gauss, seeds | 3/3 | 3/3 | match |
| 73 | §5 probe table | rho F2_rew_next5_r2 vs score, Breakout, v2 | +0.93 | +0.929 | match |
| 74 | §5 probe table | rho F2_rew_next5_r2 vs score, Breakout, v3 | +0.97 | +0.973 | match |
| 75 | §5 probe table | rho F2_rew_next5_r2 vs score, Qbert, v2 | +0.50 | +0.500 | match |
| 76 | §5 probe table | rho F2_rew_next5_r2 vs score, Qbert, v3 | +0.65 | +0.654 | match |
| 77 | §5 probe table | rho F2_rew_next5_r2 vs score, Seaquest, v2 | +0.41 | +0.412 | match |
| 78 | §5 probe table | rho F2_rew_next5_r2 vs score, Seaquest, v3 | +0.91 | +0.907 | match |
| 79 | §5 probe table | rho F2_rew_next5_r2 vs score, Asterix, v2 | +0.76 | +0.758 | match |
| 80 | §5 probe table | rho F2_rew_next5_r2 vs score, Asterix, v3 | +0.84 | +0.841 | match |
| 81 | §5 probe table | rho F2_life_next5_r2 vs score, Breakout, v2 | +0.84 | +0.835 | match |
| 82 | §5 probe table | rho F2_life_next5_r2 vs score, Breakout, v3 | +0.95 | +0.945 | match |
| 83 | §5 probe table | rho F2_life_next5_r2 vs score, Qbert, v2 | +0.41 | +0.407 | match |
| 84 | §5 probe table | rho F2_life_next5_r2 vs score, Qbert, v3 | +0.26 | +0.264 | match |
| 85 | §5 probe table | rho F2_life_next5_r2 vs score, Seaquest, v2 | +0.60 | +0.599 | match |
| 86 | §5 probe table | rho F2_life_next5_r2 vs score, Seaquest, v3 | +0.72 | +0.720 | match |
| 87 | §5 probe table | rho F2_life_next5_r2 vs score, Asterix, v2 | −0.13 | -0.132 | match |
| 88 | §5 probe table | rho F2_life_next5_r2 vs score, Asterix, v3 | −0.10 | -0.099 | match |
| 89 | §5 probe table | rho F3_srank vs score, Breakout, v2 | +0.08 | +0.082 | match |
| 90 | §5 probe table | rho F3_srank vs score, Breakout, v3 | +0.09 | +0.088 | match |
| 91 | §5 probe table | rho F3_srank vs score, Qbert, v2 | +0.66 | +0.659 | match |
| 92 | §5 probe table | rho F3_srank vs score, Qbert, v3 | +0.63 | +0.632 | match |
| 93 | §5 probe table | rho F3_srank vs score, Seaquest, v2 | +0.91 | +0.912 | match |
| 94 | §5 probe table | rho F3_srank vs score, Seaquest, v3 | +0.86 | +0.863 | match |
| 95 | §5 probe table | rho F3_srank vs score, Asterix, v2 | +0.56 | +0.560 | match |
| 96 | §5 probe table | rho F3_srank vs score, Asterix, v3 | +0.52 | +0.522 | match |
| 97 | §5 bullets | Step 3 srank rho range Qbert/Seaquest/Asterix x v2/v3 | 0.51–0.93 | train: 0.61–0.93; sde: 0.51–0.93; greedy: 0.59–0.86; mixed_sde: 0.51–0.93 | match |
| 98 | §5 F4 | pdc-mse-c51-base bias min (Step 2, head 0), Breakout | +2.6 | +2.64 | match |
| 99 | §5 F4 | pdc-mse-c51-base bias max (Step 2, head 0), Breakout | +4.1 | +4.10 | match |
| 100 | §5 F4 | pdc-mse-c51-base bias min (Step 2, head 0), Qbert | +4.4 | +4.40 | match |
| 101 | §5 F4 | pdc-mse-c51-base bias max (Step 2, head 0), Qbert | +5.5 | +5.48 | match |
| 102 | §5 F4 | pdc-mse-c51-base bias min (Step 2, head 0), Seaquest | +8.4 | +8.40 | match |
| 103 | §5 F4 | pdc-mse-c51-base bias max (Step 2, head 0), Seaquest | +9.7 | +9.65 | match |
| 104 | §5 F4 | pdc-mse-c51-base bias min (Step 2, head 0), Asterix | +6.4 | +6.35 | match |
| 105 | §5 F4 | pdc-mse-c51-base bias max (Step 2, head 0), Asterix | +7.4 | +7.44 | match |
| 106 | §5 F4 | other arms bias min (Step 2, head 0, all games/seeds) | −0.9 | -0.89 | match |
| 107 | §5 F4 | other arms bias max (Step 2, head 0, all games/seeds) | +4.2 | +4.23 | match |
| 108 | §5 F4 | pdc-mse-c51-base overestimates in every seed on every game | 12/12 | 12/12 | match |
| 109 | §1.5/§5 | Breakout HL-Gauss - MSE lead, standard (eval greedy) | 40 | 39.9 | match |
| 110 | §1.5/§5 | Breakout HL-Gauss - MSE lead, 1-frame stack | 4 | 3.7 | match |
| 111 | §1.5/§5 | Breakout HL-Gauss - MSE lead, no sticky actions | 62 | 61.5 | match |
| 112 | §5 manip | Breakout 1-frame stack, lowest arm mean (5–12) | 5 | 5.4 | match |
| 113 | §5 manip | Breakout 1-frame stack, highest arm mean (5–12) | 12 | 11.9 | match |
| 114 | §5 manip | every arm drops under 1-frame stack (arms with lower mean) | 6/6 | 6/6 | match |
| 115 | §5 manip | no-sticky HL-Gauss mean | 92.9 | 92.87 | match |
| 116 | §5 manip | no-sticky pdc-hlg-c51-base mean | 100.3 | 100.33 | match |
| 117 | §5 manip | no-sticky MSE mean | 31.3 | 31.33 | match |
| 118 | §6 | HL-Gauss > MSE agrees (3-seed score), Breakout | agrees | agrees | match |
| 119 | §6 | HL-Gauss > MSE agrees (3-seed score), Qbert | agrees | agrees | match |
| 120 | §6 | HL-Gauss > MSE agrees (3-seed score), Seaquest | agrees | agrees | match |
| 121 | §6 | HL-Gauss > MSE agrees (3-seed score), Asterix | agrees | agrees | match |
| 122 | §6 | C51 > MSE, Breakout | disagrees | disagrees | match |
| 123 | §6 | C51 > MSE, Qbert | agrees (2/3) | agrees (2/3) | match |
| 124 | §6 | C51 > MSE, Seaquest | disagrees | disagrees | match |
| 125 | §6 | C51 > MSE, Asterix | disagrees | disagrees | match |
| 126 | §6 | two-hot last of mse/twohot/hlgauss/c51, Breakout | disagrees | disagrees | match |
| 127 | §6 | two-hot last of mse/twohot/hlgauss/c51, Qbert | disagrees | disagrees | match |
| 128 | §6 | two-hot last of mse/twohot/hlgauss/c51, Seaquest | disagrees | disagrees | match |
| 129 | §6 | two-hot last of mse/twohot/hlgauss/c51, Asterix | disagrees | disagrees | match |
| 130 | §6 | QR vs C51 (R2), Breakout [QR>C51 seeds 3/3] | QR higher | QR higher | match |
| 131 | §6 | QR vs C51 (R2), Qbert [QR>C51 seeds 1/3] | ≈ | ≈ | match |
| 132 | §6 | QR vs C51 (R2), Seaquest [QR>C51 seeds 3/3] | QR higher | QR higher | match |
| 133 | §6 | QR vs C51 (R2), Asterix [QR>C51 seeds 3/3] | QR higher | QR higher | match |
| 134 | §6 | R3 HL-Gauss - MSE, mean HNS, Breakout | 1.22 | +1.220 | match |
| 135 | §6 | R3 HL-Gauss - MSE, mean HNS, Qbert | 0.037 | +0.037 | match |
| 136 | §6 | R3 HL-Gauss - MSE, mean HNS, Seaquest | 0.031 | +0.031 | match |
| 137 | §6 | R3 HL-Gauss - MSE, mean HNS, Asterix | 0.028 | +0.028 | match |
| 138 | §6 | R4 C51 levels ≈ QR levels, Breakout [pooled 12 pairs: c51-qr -0.246, CI -0.535..+0.049, 6/12 > 0 -> ≈; MSE base only: c51 < qr in 6/6 -> disagrees] | disagrees | pooled ≈; MSE-base disagrees | criterion-dependent |
| 139 | §6 | R4 C51 levels ≈ QR levels, Qbert [pooled 12 pairs: c51-qr -0.030, CI -0.053..-0.005, 3/12 > 0 -> disagrees; MSE base only: c51 < qr in 6/6 -> disagrees] | disagrees | disagrees | match |
| 140 | §6 | R4 C51 levels ≈ QR levels, Seaquest [pooled 12 pairs: c51-qr +0.012, CI +0.002..+0.022, 6/12 > 0 -> disagrees; MSE base only: c51 < qr in 6/6 -> disagrees] | disagrees | disagrees | match |
| 141 | §6 | R4 C51 levels ≈ QR levels, Asterix [pooled 12 pairs: c51-qr -0.036, CI -0.085..+0.010, 6/12 > 0 -> ≈; MSE base only: c51 < qr in 6/6 -> disagrees] | disagrees | pooled ≈; MSE-base disagrees | criterion-dependent |
| 142 | §6 | R5 random head ≤ base head, Breakout [rand-base mean +0.038, CI -0.099..+0.184] | agrees | agrees | match |
| 143 | §6 | R5 random head ≤ base head, Qbert [rand-base mean +0.024, CI +0.007..+0.040] | disagrees | disagrees | match |
| 144 | §6 | R5 random head ≤ base head, Seaquest [rand-base mean +0.002, CI -0.002..+0.004] | agrees | agrees | match |
| 145 | §6 | R5 random head ≤ base head, Asterix [rand-base mean +0.055, CI +0.037..+0.071] | disagrees | disagrees | match |
| 146 | §6 | R6 pdc-mse-*-base ≈ MSE, Breakout [c51-base - mse -0.330 HNS, lower in 3/3; qr-base - mse +0.445, higher in 3/3] | disagrees | disagrees | match |
| 147 | §6 | R6 pdc-mse-*-base ≈ MSE, Qbert [c51-base - mse -0.042 HNS, lower in 3/3; qr-base - mse +0.005, higher in 2/3] | disagrees | disagrees | match |
| 148 | §6 | R6 pdc-mse-*-base ≈ MSE, Seaquest [c51-base - mse -0.004 HNS, lower in 3/3; qr-base - mse +0.003, higher in 3/3] | disagrees | disagrees | match |
| 149 | §6 | R6 pdc-mse-*-base ≈ MSE, Asterix [c51-base - mse -0.151 HNS, lower in 3/3; qr-base - mse -0.008, higher in 2/3] | disagrees | disagrees | match |
| 150 | §7 | eval reads with 3–4 episodes (all modes, std + Breakout manipulation, Steps 2 and 3) | 5 | 5 | match |
| 151 | §7 | total eval reads in that set | 608 | 816 | mismatch |
| 152 | ledger/Slurm/git | pdc-p-breakout-s3: job 11189504 COMPLETED, sha in repo | COMPLETED, yes | COMPLETED, yes | match |
| 153 | ledger/Slurm/git | pdc-p-breakout2: job 11185290 COMPLETED, sha in repo | COMPLETED, yes | COMPLETED, yes | match |
| 154 | ledger/Slurm/git | pdc-p-breakout3: job 11186233 COMPLETED, sha in repo | COMPLETED, yes | COMPLETED, yes | match |
| 155 | ledger/Slurm/git | pdc-p-others-s2: job 11195810 COMPLETED, sha in repo | COMPLETED, yes | COMPLETED, yes | match |
| 156 | ledger/Slurm/git | pdc-p-others-s3: job 11196977 COMPLETED, sha in repo | COMPLETED, yes | COMPLETED, yes | match |
| 157 | ledger/Slurm/git | pdc-s2-asterix-a: job 11182672 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 158 | ledger/Slurm/git | pdc-s2-asterix-c: job 11186421 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 159 | ledger/Slurm/git | pdc-s2-breakout-a: job 11182546 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 160 | ledger/Slurm/git | pdc-s2-breakout-b: job 11182981 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 161 | ledger/Slurm/git | pdc-s2-qbert-b: job 11182669 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 162 | ledger/Slurm/git | pdc-s2-seaquest-a: job 11182671 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 163 | ledger/Slurm/git | pdc-s3-asterix-a: job 11193914 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 164 | ledger/Slurm/git | pdc-s3-asterix-b: job 11194096 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 165 | ledger/Slurm/git | pdc-s3-breakout-a: job 11183807 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 166 | ledger/Slurm/git | pdc-s3-breakout-b: job 11186420 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 167 | ledger/Slurm/git | pdc-s3-qbert-a: job 11189503 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 168 | ledger/Slurm/git | pdc-s3-qbsq-b: job 11192290 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 169 | ledger/Slurm/git | pdc-s3-seaquest-c: job 11193019 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 170 | ledger/Slurm/git | pdc-s4m-breakout-ns: job 11182982 COMPLETED, sha in repo, curves meta job+sha = ledger | COMPLETED, yes, yes | COMPLETED, yes, yes | match |
| 171 | E2 | pdc/ files differing d4591eb..7eedb0f | pdc/probes.py | pdc/probes.py | match |
| 172 | E2 | pdc/ files differing 7eedb0f..8d0355b | pdc/probes.py (stated: only probes.py differs) | none | match |
| 173 | E2 | pdc/ files differing 7eedb0f..33f1e9a (stated: learner.py FlowPacked + train_online.py branches) | pdc/learner.py,pdc/train_online.py | pdc/flow.py,pdc/learner.py,pdc/probes.py,pdc/train_online.py | mismatch |
| 174 | E2 | pdc/ files differing 9054027..82f910a | pdc/probes.py | pdc/probes.py | match |
| 175 | E2 | pdc.flow imported at module level of learner.py (33f1e9a) | no (implied) | no | match |
| 176 | E2/probes | pdc/probes.py identical in all probe jobs used (978d3a8, d5de777, 4cfca17, 82f910a, c4452db) | (not stated) | yes | match |
| 177 | §5 probe table | Breakout v2 numbers come from pdc-p-breakout2 (current probe code), not pdc-p-breakout | +0.93 | breakout2 +0.93; old file +0.88 | match |
| 178 | §1.2 | C51 levels on MSE base inflate value (F4 bias > mse bias, seed pairs, base head / random head arm) | 24/24 implied | 17/24 (base 12/12, rand 5/12) | mismatch |
| 179 | §4 bullets | Qbert greedy read 'repeats one path' (reads whose 5 episode returns are all equal, Steps 2+3) | (qualitative) | 2/78; Step 2 greedy vs training rho +0.55 | cannot verify |
| 180 | §8 | Breakout complete (last Breakout job End) | 13:47 | 13:47 (pdc-p-breakout-s3, 2026-11-17T13:47:13) | match |
| 181 | §8 | Step 2 on all games (last Step 2 job End) | 18:54 | 18:56 (pdc-s2-seaquest-a, 2026-11-17T18:56:24) | mismatch |
| 182 | §8 | Step 3 complete (last Step 3 job End) | 01:00 | 01:00 (pdc-s3-asterix-a, 2026-11-18T01:00:10) | match |

### Supporting values

- IQM (Step 2, score HNS): pdc-hlg-c51-rand 0.161, pdc-hlg-qr-rand 0.151, hlgauss 0.150, pdc-mse-qr-rand 0.145, pdc-hlg-c51-base 0.131, qr 0.128, twohot 0.120, mse 0.118, pdc-mse-qr-base 0.116, pdc-hlg-qr-base 0.099, pdc-mse-c51-rand 0.069, c51 0.068, pdc-mse-c51-base 0.021
- HL-Gauss mean HNS per game: Breakout 1.8335, Qbert 0.0966, Seaquest 0.0377, Asterix 0.2036; ratios Breakout/other: 19.0, 48.7, 9.0
- Step 3 lowest arm by SDE-N1: ['pdc-mse-c51-base', 'pdc-mse-c51-base', 'pdc-mse-c51-base', 'pdc-mse-c51-base']; by training score: ['pdc-mse-c51-base', 'pdc-mse-c51-base', 'pdc-mse-c51-base', 'pdc-mse-c51-base']; by greedy read: ['pdc-mse-c51-base', 'pdc-mse-c51-base', 'pdc-mse-c51-base', 'pdc-mse-c51-base']
- Step 3 Qbert greedy: 36 distinct values over 39 reads, most common (520.0, 2); Step 2: 39 distinct, most common (850.0, 1)
- probe p-values (Spearman, n=13): rew_next5_r2 Breakout v2: rho +0.93 p 0.000; rew_next5_r2 Breakout v3: rho +0.97 p 0.000; rew_next5_r2 Qbert v2: rho +0.50 p 0.082; rew_next5_r2 Qbert v3: rho +0.65 p 0.015; rew_next5_r2 Seaquest v2: rho +0.41 p 0.162; rew_next5_r2 Seaquest v3: rho +0.91 p 0.000; rew_next5_r2 Asterix v2: rho +0.76 p 0.003; rew_next5_r2 Asterix v3: rho +0.84 p 0.000; life_next5_r2 Breakout v2: rho +0.84 p 0.000; life_next5_r2 Breakout v3: rho +0.95 p 0.000; life_next5_r2 Qbert v2: rho +0.41 p 0.168; life_next5_r2 Qbert v3: rho +0.26 p 0.384; life_next5_r2 Seaquest v2: rho +0.60 p 0.031; life_next5_r2 Seaquest v3: rho +0.72 p 0.006; life_next5_r2 Asterix v2: rho -0.13 p 0.668; life_next5_r2 Asterix v3: rho -0.10 p 0.748; srank Breakout v2: rho +0.08 p 0.789; srank Breakout v3: rho +0.09 p 0.775; srank Qbert v2: rho +0.66 p 0.014; srank Qbert v3: rho +0.63 p 0.021; srank Seaquest v2: rho +0.91 p 0.000; srank Seaquest v3: rho +0.86 p 0.000; srank Asterix v2: rho +0.56 p 0.046; srank Asterix v3: rho +0.52 p 0.067
- Breakout v2 rew5 rho with superseded pdc-p-breakout file (probe code 9054027): +0.879
- Step 3 srank rho (Qbert, Seaquest, Asterix x v2, v3) by score definition: train: +0.77, +0.74, +0.92, +0.93, +0.61, +0.61; sde: +0.84, +0.80, +0.93, +0.93, +0.51, +0.51; greedy: +0.65, +0.59, +0.86, +0.86, +0.70, +0.70; mixed_sde: +0.77, +0.74, +0.93, +0.93, +0.51, +0.51
- Step 3 Breakout srank rho (v2 sde, greedy, train; v3 sde, greedy, train): -0.01, -0.05, +0.03, +0.04, -0.02, +0.07
- F1 arm order v2 vs v3 (Spearman of arm means): Breakout +0.30, Qbert -0.31, Seaquest +0.79, Asterix +0.01
- F1 rho with score (v2, v3): Breakout +0.32/+0.62, Qbert -0.23/+0.74, Seaquest +0.18/-0.09, Asterix +0.35/+0.65
- Step 3 probe rho with score (v2, v3; Qbert train, others SDE-N1): rew_next5_r2 Breakout (0.92, 0.93); rew_next5_r2 Qbert (0.45, 0.55); rew_next5_r2 Seaquest (0.04, 0.91); rew_next5_r2 Asterix (0.69, 0.72); srank Breakout (-0.01, 0.04); srank Qbert (0.77, 0.74); srank Seaquest (0.93, 0.93); srank Asterix (0.51, 0.51)
- F4 other-arm max: (4.2283563017705506, 'Seaquest', 'pdc-mse-qr-base', 2); all heads other arms range -0.89..+4.23; pdc-mse-c51-base all heads +2.48..+9.65
- F4 pdc-mse-c51-rand bias > mse bias (Step 2, head 0): 5/12
- F4 Step 3 (greedy read) pdc-mse-c51-base head 0: +2.25..+9.70
- Breakout manipulation means (eval greedy): c51: std 19.5, k1 6.2, ns 18.3; hlgauss: std 63.2, k1 11.9, ns 92.9; mse: std 23.3, k1 8.3, ns 31.3; pdc-hlg-c51-base: std 59.6, k1 10.3, ns 100.3; pdc-mse-c51-base: std 8.3, k1 5.4, ns 11.8; qr: std 28.2, k1 8.6, ns 28.7
- QR-C51 score diffs per seed: Breakout [3.1, 7.1, 8.1]; Qbert [-68.9, 252.4, -103.5]; Seaquest [81.7, 49.6, 113.1]; Asterix [1081.1, 851.1, 546.0]
- 3-seed mean training score per arm: Breakout: mse 19.4, twohot 52.2, hlgauss 54.5, c51 17.0, qr 23.1, pdc-mse-c51-base 9.9, pdc-mse-c51-rand 15.5, pdc-mse-qr-base 32.2, pdc-mse-qr-rand 35.6, pdc-hlg-c51-base 62.6, pdc-hlg-c51-rand 64.7, pdc-hlg-qr-base 60.0, pdc-hlg-qr-rand 53.2 | Qbert: mse 960.4, twohot 1214.0, hlgauss 1447.3, c51 896.2, qr 922.9, pdc-mse-c51-base 403.5, pdc-mse-c51-rand 486.6, pdc-mse-qr-base 1020.4, pdc-mse-qr-rand 1299.9, pdc-hlg-c51-base 1135.2, pdc-hlg-c51-rand 1448.0, pdc-hlg-qr-base 1072.1, pdc-hlg-qr-rand 1656.7 | Seaquest: mse 350.2, twohot 1407.8, hlgauss 1649.6, c51 267.8, qr 349.3, pdc-mse-c51-base 190.9, pdc-mse-c51-rand 319.5, pdc-mse-qr-base 467.8, pdc-mse-qr-rand 417.2, pdc-hlg-c51-base 2316.6, pdc-hlg-c51-rand 2246.4, pdc-hlg-qr-base 990.6, pdc-hlg-qr-rand 1243.0 | Asterix: mse 1424.3, twohot 1317.1, hlgauss 1618.2, c51 765.5, qr 1591.6, pdc-mse-c51-base 378.3, pdc-mse-c51-rand 994.3, pdc-mse-qr-base 1365.9, pdc-mse-qr-rand 1621.9, pdc-hlg-c51-base 1496.7, pdc-hlg-c51-rand 1740.5, pdc-hlg-qr-base 1108.5, pdc-hlg-qr-rand 1518.5

### Ledger rows used (expid, jobid, sha, Slurm state, sha in repo, curves meta = ledger, ledger rows)

- ('pdc-p-breakout-s3', '11189504', '4cfca17', 'COMPLETED', True, None, 1)
- ('pdc-p-breakout2', '11185290', '978d3a8', 'COMPLETED', True, None, 1)
- ('pdc-p-breakout3', '11186233', 'd5de777', 'COMPLETED', True, None, 1)
- ('pdc-p-others-s2', '11195810', '82f910a', 'COMPLETED', True, None, 1)
- ('pdc-p-others-s3', '11196977', 'c4452db', 'COMPLETED', True, None, 1)
- ('pdc-s2-asterix-a', '11182672', '7eedb0f', 'COMPLETED', True, True, 1)
- ('pdc-s2-asterix-c', '11186421', '33f1e9a', 'COMPLETED', True, True, 1)
- ('pdc-s2-breakout-a', '11182546', 'd4591eb', 'COMPLETED', True, True, 1)
- ('pdc-s2-breakout-b', '11182981', '8d0355b', 'COMPLETED', True, True, 1)
- ('pdc-s2-qbert-b', '11182669', '7eedb0f', 'COMPLETED', True, True, 1)
- ('pdc-s2-seaquest-a', '11182671', '7eedb0f', 'COMPLETED', True, True, 1)
- ('pdc-s3-asterix-a', '11193914', '66f73dc', 'COMPLETED', True, True, 1)
- ('pdc-s3-asterix-b', '11194096', '66f73dc', 'COMPLETED', True, True, 1)
- ('pdc-s3-breakout-a', '11183807', '9054027', 'COMPLETED', True, True, 1)
- ('pdc-s3-breakout-b', '11186420', '33f1e9a', 'COMPLETED', True, True, 1)
- ('pdc-s3-qbert-a', '11189503', '4cfca17', 'COMPLETED', True, True, 1)
- ('pdc-s3-qbsq-b', '11192290', 'b4c6f11', 'COMPLETED', True, True, 1)
- ('pdc-s3-seaquest-c', '11193019', 'b4c6f11', 'COMPLETED', True, True, 1)
- ('pdc-s4m-breakout-ns', '11182982', '8d0355b', 'COMPLETED', True, True, 1)
