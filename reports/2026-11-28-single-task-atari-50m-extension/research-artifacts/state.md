# ARX state (ARS 50M extension)

Updated 2026-12-02 12:21 EST (from `date`). Stage: **PHASE 1 COMPLETE (80/80); final report and final four-pass audit
DONE; next: storage-write fix (0.23 step 3)**. Phase 2 CANCELLED (owner 2026-12-01 12:47). External certification PENDING.

## Scope (original_prompt.md; project.md §0)
- 80 runs on Breakout, Qbert, Seaquest, Asterix: 48 mean-behavior controls ({c51, hlgauss, pdc} × {plain, layernorm} ×
  seeds 1–2) + 32 upper-tail runs (c51, pdc; both networks); 50M agent steps each; 16 plain c51/hlgauss runs are
  10M→50M continuations of the read-only milestone. Phase-2 artifacts preserved, marked cancelled.
- Order (0.23): phase 1 → report + audit → storage-write retry fix (validated, committed; no new study runs; never
  applied to phase-1 runs).

## Established (final report.md, audited 2026-12-02; FINDINGS-level results)
- Plain network: HL-Gauss strongest (all 4 consistent final-score differences favor it); PDC lowest IQM, never above HL-Gauss.
- LayerNorm: largest effect (24/24 pairs higher at sticky 0.25); C51 gains most; method order depends on the network.
- Upper-tail policy: no consistent final-score gain in 16 cells; one consistent loss (LayerNorm PDC Qbert); C51 faster
  on two cells by curve area; no measured mechanism (near-tie swaps for C51, lower PDC training reward, no coverage or
  discovery gain, negligible head-4 projection error).
- PDC: auxiliary-head gradients 9.9–33× the base gradient in the shared layers (cos 0.71–0.89).
- Integrity: 80/80 runs at 50M with full evaluation schedule; target == online in every module of all 80; 0 non-finite;
  milestone byte-identical (3,532/3,532 entries); 45 runs restarted from verified checkpoints.

## Evidence locations
- Analysis: `results/final-20261202/` (run_final.sh, pending/, audit/, verification_output.txt); report.md,
  report_appendix.md; audit `audits/2026-12-02-final-four-pass-audit.md` (43 rows: 39 verified, 2 claimed, 2 unknown).
- Report critique: 6 rounds by fresh sub-agents (internal QC only); round 6 found no substantive problem.

## Uncertain / open
- Two seeds, four games; run-origin and code-move asymmetry of the plain runs (report §2.5); no clipped-reward control.
- A.8–A.12 tables spot-checked, not fully recomputed independently.
- Open code findings 4.6 and 4.10 (run management; no effect on results), deferred to the next code change.
- External review (3b.8): not requested yet; certification PENDING.

## Compute
- No study job in the queue. GPU standby 11311263 kept for the 0.23 bitwise validation; W&B sync job 11321268 hosts
  read-only checks.

## Review schedule (session crons; restore from this text if missing — memory rule `ars-review-restore`)
| review | task id | schedule | created | last run | next due | failures |
|---|---|---|---|---|---|---|
| ARX HOURLY REVIEW | 2a0d4d3b (re-created 12:50 Tue with the 80-run scope) | minute 17, hourly | 2026-11-28 13:13 | 11:23 Wed (review 99) | 12:17 slot (session busy) | gaps G1 |
| ARX DEEP REVIEW | 47af2408 (re-created 12:50 Tue with the 80-run scope) | minute 47, every 2 h | 2026-11-28 13:13 | 11:03 Wed (deep 48) | 12:47 slot | gap G2 |
Prompt texts: `reviews/cron_prompts.md`. Reviews stay active until the storage fix is committed; then close with a
recorded final status (project.md completion list).

## Next actions
1. 0.23 step 3: implement the storage-write retry (train.py log/flush_logs, checkpoint.py atomic_write_bytes; bounded
   retry on transient errno incl. 512/EIO/ESTALE/EXDEV/EINTR; tmp rewritten from scratch; partial log line truncated;
   re-raise when exhausted), fault-injection tests and a bitwise check on standby 11311263; commit. No study runs;
   never applied to phase-1 runs.
2. Handover document; close the review crons with a final status after step 1.
3. External-review package (3b.8) when the owner asks.
