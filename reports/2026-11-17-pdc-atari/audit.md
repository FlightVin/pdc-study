# Audit of the final report — 2026-11-18

Purpose: record what was checked in `report.md` and its companion files, by whom, with what result, and what was
not checked. Independent sub-agents did the checks. They did not write the analysis or the report, and their code
imports nothing from `analysis/` or `audit/`. Their full item tables and scripts are in `audit/` beside this file.
This audit recomputes a sample of numbers. It does not prove that the report has no errors.

## 1. Passes

| pass | object | items | match | mismatch | other |
|---|---|---|---|---|---|
| A. partial audit (01:33) | draft before the Asterix manipulation finished | 182 | 173 | 6 | 2 criterion-dependent, 1 cannot verify |
| B. final supplement (03:46) | report.md with Asterix filled in; manifest, tables, deviations | 118 | 106 | 11 | 1 cannot verify (audit.md absent) |
| C. re-check (03:55) | parts changed after pass B | 38 | 35 | 3 | — |
| D. final pass (04:01) | pass-C fixes, report §9, this file | 19 | 16 | 3 | — |
| total | | 357 | 330 | 23 | 4 |

Counts come from the scripts' own summaries (`audit/audit-partial.md` "Summary", `audit/audit-final-supplement.md`
"Verdict counts", "Re-check" and "Final pass"). Every mismatch was checked against the files by the orchestrator and fixed.
Pass D confirmed the pass-C fixes. The pass-D fixes (wording in report §9 and in this file) were not re-audited.

## 2. Mismatches and fixes

| pass | report text (before) | correct value | fixed in |
|---|---|---|---|
| A | C51 levels on an MSE base "inflate the value estimate" | only `pdc-mse-c51-base` (12/12 pairs); `-rand` 5/12 | §1, §5 |
| A | 5 of 608 eval reads short | denominator 816 at that time; 852 now | §7, D11 |
| A | `hlgauss` and `pdc-hlg-c51-base` intervals overlap | they do not | §3 |
| A | HL-Gauss Breakout HNS "9–48 times" the other games | 9–49× | §3 |
| A | Step 2 end time | 18:56:24 (+296 min) | §8 |
| A | E2 incomplete | Seaquest s2 and Asterix s2 Step 2 at 33f1e9a; dqn path unchanged | E2 |
| B | D11: short reads in "Step 2 Breakout and Step 3 Seaquest"; manipulation "all have 5" | 2 of 780 Step 2/3 reads, 3 of 72 manipulation reads | D11, tables.md |
| B | D12 submitted 22:44 | 22:33 EST (ledger) | D12 |
| B | manifest: no row for the top-level canary file or for 13 ledger expids; E4 "marked in manifest.csv" | rows added | manifest.csv, E4 |
| B | manifest column `arms` = 18 for three-seed rows | manifest is now one row per run | manifest.csv |
| B | F4 "every other arm within −0.9 to +4.2" | Step 2 only; Step 3 −2.4 to +4.2 | §5 |
| B | Figure 5 caption: two sentences | one sentence | §5 |
| B | Asterix stack 1: "MSE drops" | 2 of 3 seeds | §5 |
| B | (objection) Asterix eval does not support the training-return manipulation result | stated | §1 item 5, §5, D13 |
| B | (objection) R7 covers every critic, §6 tested HL-Gauss only | row rewritten | §6 |
| B | (objection) tables.md "95 % CI" equals the seed range with 3 seeds | stated in header | tables.md |
| C | R7 row reworded away from the registered wording | registered wording; Breakout disagrees through `pdc-mse-c51-base` (3/3) | §6 |
| C | 1,211 words with headings and status block | 1,182 after cuts, including the new §9 | whole report |
| C | manifest lacks the failed first job of `pdc-p-breakout` (11184893) | row added (superseded submission) | manifest.csv |
| D | report §9 "checked every deviation" | only D11–D13, E2, E4 (D1 in part) | §9, this file |
| D | this file: pass A ratio text "10–40×" | "9–48 times" | this file |
| D | this file: criterion-dependent cells "R4 on Qbert, R5" | R4 on Breakout and Asterix | this file |

Pass A also found the two "criterion-dependent" §6 cells (R4 on Breakout and on Asterix). The report now states its decision rule
(§3), and both cells follow it.

## 3. PROJECT §10 checklist

| step | what was done | label |
|---|---|---|
| 1. Trace every number and figure | `audit/trace_check.py` (orchestrator's tool, no import of analysis code): 298 numbers: 295 keyed to result files or numbers.json, 1 matched by value and traced by hand (−2.4, Step 3 F4), 2 in no file and recomputed by hand (852 reads; R7 gap −9.5). 8 figures exist; every caption was checked against its image by pass B or C. | verified |
| 2. Recompute a sample independently | passes A–D: 357 items from raw `curves.json` and probe files, numpy and scipy only | verified |
| 3. Manifest against Slurm and the ledger | 30 ledger jobs of 29 `pdc-*` expids, all in manifest.csv; 401 learners listed once each; 384 used (156 Step 2, 156 Step 3, 72 manipulation); resumes = Slurm restart count (0 for all jobs); job states from `sacct` | verified (passes C–D) |
| 4. Deviations and captions | All 8 captions checked against their images (passes B–C). Deviations tied to results checked against data, ledger and git: D11, D12, D13, E2, E4 (passes A–C); D13 says its choice was made after the Asterix eval reads were seen. D1 checked in part. D2–D10, E1, E3 not checked. | verified for the listed items |
| 5. Certification statement | report §9 | — |

## 4. Not checked

- The learner, loss and simulator code. Passes A–C check results, not the code that produced them; the code was
  tested before the runs (log and IMPLEMENTATION-LOG, 16–17 Nov).
- An independent recompute of every number. Passes A–D sampled 357 claims across all sections. The other report
  numbers were traced only by `trace_check.py`, which the orchestrator wrote.
- The checkpoints and evaluation traces on Babel. Only the harvested distillates were read.
- Deviations D2–D10, E1 and E3 against their records (D1 in part only).
- The pass-D wording fixes (report §9; this file).

## 5. Open items

- `pdc-x-ctrl-breakout` (11183210, stop-gradient control for the C51-level value inflation): released 03:44, not
  part of the report.
- No learning-rate control for the base-loss factor (confound C1, D10).
- Asterix evaluation reads (5 episodes) are too noisy for the decision rule in the manipulation (D13).

## 6. Revision A4 (2026-11-18, owner amendment A4)

The owner asked for a task section (§2.1), explanations for a reader new to Atari, redrawn Figures 2 and 4 (now 4
and 6), and `pomdp-analysis.md` merged into §5. An independent sub-agent audited the changed parts
(`audit/audit-revision-a4.md`, scripts `audit_revision_a4.py`, `audit_revision_a4_pass2.py`).

| pass | object | items | match | mismatch | cannot verify |
|---|---|---|---|---|---|
| A4-1 | §2.1, §5.1, Figures 1–4 and 6 and their text, renumbering, header | 104 | 92 | 6 | 6 |
| A4-2 | the fixes, and every HNS-based number after the correction below | 46 | 43 | 2 | 1 |

**Error found in the audited original.** `analysis/analyze.py` used 7,127.7 as the Asterix human score; that is
Alien's. The correct value is 8,503.3 (Badia et al. 2020; DeepMind DQN Zoo `atari_data.py`). Passes A–D did not find
it: their scripts (`audit_recompute.py`, `audit_recheck_0355.py`, `audit_final_recompute.py`,
`audit_finalpass_0401.py`) and `trace_check.py` copied the constant from the analysis code instead of an outside
source. Those scripts are kept as records of what was checked; `trace_check.py` now has the correct value. Every
Asterix HNS was 1.199 times too large and every four-game IQM too high; raw scores, pair signs and pair counts were
not affected. Numbers in this file that came from HNS (for example "9–49×" in §2) describe the report before the
correction; the corrected value is 11–49×.

**Snapshots.** `partial-0600/` and `partial-0630/` are interim snapshots kept as history; their `numbers.json` uses
the old Asterix value.

**Not checked.** The pass-2 fixes (the `c51` support wording, the P-a life-loss wording, and four objections: Figure
3 named in the header, the §3 IQM bullet, §9, the snapshot note). The action names in §2.1. The audit does not prove
that the report has no errors.
