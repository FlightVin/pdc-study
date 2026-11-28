# ARX checklist (ARS 50M extension + scope amendment + two phases + independent review)

Live execution plan. Status: [x] done, [~] active, [!] blocked, [ ] pending. Every [x] names its evidence.

## 0. Owner obligations (NON-NEGOTIABLE; original_prompt.md)
- [ ] 0.1 Exactly 96 production runs: 8 games × {c51, hlgauss, pdc} × {plain, layernorm} × seeds {1, 2}.
- [x] 0.2 No seed-3 or seed-4 work; seed 3 cancelled with nothing to stop (D-X5); run_pack refuses seeds ∉ {1,2}.
- [ ] 0.3 50,000,000 total training agent steps per run, warm-up included (continuations: 10M → 50M).
- [~] 0.4 10M milestone byte-identical (stat manifest; read-only tree, D-X2); re-verify at the audits.
- [x] 0.5 Plain c51/hlgauss settings unchanged (test_legacy_hash_reproduces_milestone; plain network bitwise check).
- [x] 0.6 PDC per extension §4 (test_pdc gates; orchestrator code read) — independent audit A pending.
- [x] 0.7 LayerNorm per amendment §5–§7 (test_layernorm) — independent audit A pending.
- [~] 0.8 No `src/pdc_mta` dependency; no extra conditions.
- [ ] 0.9 Evaluation schedule (74 points; 100 episodes at 10M fresh runs and 50M; PDC aux readouts at 50M).
- [ ] 0.10 All diagnostics present; missing ≠ zero.
- [~] 0.11 Hourly and two-hourly reviews active through both phases until the final audit (6b134ce6, e44b5e0c; G1).
- [ ] 0.12 Two phases (D-X14): phase 1 (48 runs, original games) → audited interim report → phase 2 (48 runs).
- [~] 0.13 Independent audits (D-X16): findings and resolutions recorded; disagreements visible; claims traceable.
- [ ] 0.14 Final four-pass audit; final report; handover.

## 1. Setup and continuation (done)
- [x] 1.1 Extension directory, verbatim owner instructions (4 parts), project.md §0, decisions D-X1–D-X16.
- [x] 1.2 Continuation: migration + pending action + seeding (16 runs) + bitwise tests + real-data check (D-X2, D-X7).
- [x] 1.3 New games verified (results/game_checks_2026-11-28.jsonl).
- [x] 1.4 PDC + LayerNorm implemented; 134 tests PASS on GPU at a017c94 (validation.md).

## 2. Incidents and fixes
- [x] 2.1 I-X1 GPU OOM at the first probe (3 packed runs) → per-process allocator policy (D-X13).
- [x] 2.2 I-X2 killed processes leave stale outputs → recovery.quarantine before restart (D-X15); 3 tests PASS (CPU).
- [~] 2.3 Full suite at 2982291 (CPU standby; changes since a017c94 are launch/recovery logic only).
- [ ] 2.4 Real resume test on general (arx-test-pack-resume): USR1 graceful path, then hard requeue path.

## 3. Independent audits (D-X16)
- [~] 3.1 Audit A — algorithm correctness (plain unchanged vs e072643; PDC; LayerNorm; diagnostics; test adequacy).
- [~] 3.2 Audit B — execution: continuation, restart/quarantine, evaluation bookkeeping, probe, layout, duplicate writers.
- [ ] 3.3 Resolve every finding (fix + revalidate, or record the disagreement); pause affected work if needed.
- [ ] 3.4 Later audits: diagnostics/analysis before the interim report; again before the final report.

## 4. Phase 1 production (48 runs; original four games)
- [~] 4.1 Canary arx-p1-plain-breakout-s1 (general): passes first probe + first evaluation + still RUNNING.
- [ ] 4.2 Release the other 7 phase-1 plain jobs (general).
- [ ] 4.3 After 2.4: layernorm canary arx-p1-ln-breakout-s1 (preempt), then the other 7 layernorm jobs.
- [ ] 4.4 Regenerate run_manifest.json for the phase layout (expid, phase per run).
- [ ] 4.5 All 48 at 50M; all evaluations, aux readouts, diagnostics; checkpoints verified.

## 5. Interim report (phase 1)
- [ ] 5.1 analyze.py for 4 games × 3 methods × 2 archs × 2 seeds; interactions; 10M milestone comparison.
- [ ] 5.2 Interim report labelled "original-four-game subset; full study incomplete"; results, seed variability,
      normalization effects, PDC diagnostics, incidents, limitations.
- [ ] 5.3 Audit of the interim report (four passes + independent auditor); push.

## 6. Phase 2 production (48 runs; added four games) — automatic after 5.3 is pushed
- [ ] 6.1 Launch arx-p2-* (plain on general, layernorm on preempt); restored runs: c51-pong-s1/s2, c51-spaceinvaders-s2
      from their checkpoints; c51-spaceinvaders-s1 from scratch (old outputs quarantined).
- [ ] 6.2 All 48 at 50M; evaluations and diagnostics.

## 7. Final
- [ ] 7.1 Final report (96 runs); final four-pass audit; independent audit; handover; close reviews.
