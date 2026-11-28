# ARX checklist (ARS 50M extension + scope amendment)

Live execution plan. Status: [x] done, [~] active, [!] blocked, [ ] pending. Every [x] names its evidence.

## 0. Owner obligations (NON-NEGOTIABLE; original_prompt.md)
- [ ] 0.1 Exactly 96 production runs: 8 games × {c51, hlgauss, pdc} × {plain, layernorm} × seeds {1, 2}.
- [x] 0.2 No seed-3 or seed-4 work; seed 3 cancelled with nothing to stop (D-X5, 09:32 reconciliation).
- [ ] 0.3 50,000,000 total training agent steps per run, warm-up included (continuations: 10M → 50M).
- [~] 0.4 Preserve the 10M milestone byte-identical (stat manifest before; read-only tree, D-X2); re-verify at audit.
- [ ] 0.5 Plain c51/hlgauss: every scientific setting unchanged (legacy-hash test PASS; plain-path regression tests).
- [ ] 0.6 PDC exactly per extension §4 (base acts; target-base a*; level 1 = Π_C(δ_y); level k from target level k−1;
      summed loss, coefficient 1; one optimizer step; all-head target sync).
- [ ] 0.7 LayerNorm exactly per amendment §5–§7 (4 modules, channel/feature axes, eps 1e-5, +1,344 params, paired init).
- [~] 0.8 No `src/pdc_mta` dependency; no extra conditions (no clipped baseline, QR, norms other than LN, etc.).
- [ ] 0.9 Evaluation schedule (74 points; 100 episodes at 10M fresh runs and 50M; PDC aux-head readouts at 50M).
- [ ] 0.10 All existing diagnostics + PDC per-head/trunk-gradient + LayerNorm diagnostics; missing ≠ zero.
- [~] 0.11 Hourly and two-hourly reviews active until final report and audit (6b134ce6, e44b5e0c; gap G1).
- [ ] 0.12 Four-pass preflight before PDC/LayerNorm production; final four-pass audit; report; handover.
- [ ] 0.13 Full general + preempt allocation within rules; balance methods/architectures; measured optimization.

## 1. Setup
- [x] 1.1 Extension directory, verbatim prompts (extension + amendment), project.md §0, decisions D-X1–D-X8.
- [x] 1.2 Memory rule replaced (reviews must run; milestone read-only).
- [x] 1.3 Review crons created and re-created for the amendment (state.md table; reviews/cron_prompts.md).

## 2. Continuation (16 plain runs)
- [x] 2.1 Inspect all 16 milestone checkpoints (08:57): counters, pending segment, episode state, hashes.
- [x] 2.2 Migration (migration.py) + pending-action at horizon + wall_train_s fix; tests PASS (test_continuation.py).
- [x] 2.3 Seed 16 continuation directories (CONTINUATION.json; hard-linked chunks; copies of gen-10M).
- [x] 2.4 Real-data validation: 3 runs × 100K steps (fused, packed 3/GPU); found + fixed restore OOM (D-X4).
- [ ] 2.5 Re-run continuation tests after the PDC/LayerNorm merge (same commit as production).

## 3. New games
- [x] 3.1 ROM/MD5, action sets, preprocessing, raw rewards, lives/segments (results/game_checks_2026-11-28.jsonl).
- [ ] 3.2 Record ROM MD5s and action meanings per run in run_manifest.json.

## 4. PDC and LayerNorm implementation (subagent; orchestrator verifies)
- [~] 4.1 PDC network/learner/targets/diagnostics/evaluation; tests/ars/test_pdc.py (extension §5 gates).
- [~] 4.2 LayerNorm network for all methods; tests/ars/test_layernorm.py (amendment §9 checks 3–15).
- [ ] 4.3 Orchestrator review: diff scope, read code against spec, rerun full suite (deterministic kernels).
- [ ] 4.4 Wire retention.apply into the evaluation worker; test it.

## 5. Preflight (validation.md, four passes) and optimization (optimization_log.md)
- [ ] 5.1 Pass 1 scope; Pass 2 implementation + continuation; Pass 3 measurement/evaluation/recovery (real requeue of
      a packed job incl. pdc and layernorm); Pass 4 performance (benchmark 3 methods × 2 archs, packing per GPU).
- [ ] 5.2 Freeze configuration; run_manifest.json for 96 runs (hashes, versions, ROM MD5, seeds lists).

## 6. Production
- [ ] 6.1 Recipes for 96 runs (packing, pools, constraints); canary per new run family (pdc, layernorm).
- [ ] 6.2 Launch plain continuations + plain fresh c51/hlgauss once 2.5 and 4.3 pass.
- [ ] 6.3 Launch PDC and LayerNorm after their gates; balance pools.
- [ ] 6.4 All 96 runs at 50M; all evaluations and diagnostics; checkpoints verified.

## 7. Analysis, report, audit
- [ ] 7.1 analyze.py for 8 games × 3 methods × 2 archs × 2 seeds; interactions; 10M milestone comparison; paper context.
- [ ] 7.2 report.md; final four-pass audit; handover; close reviews at completion.
