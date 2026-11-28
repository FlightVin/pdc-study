# Resolution of the upper-tail audits UT-M, UT-I, UT-F (code at 1ee3331)

Reports: `2026-11-28-audit-UT-M-math.md`, `2026-11-28-audit-UT-I-implementation.md`, `2026-11-28-audit-UT-F-fidelity.md`
(independent subagents, read-only, no job control). Status: FIXED (code/test/doc changed and verified), IN PROGRESS
(change being implemented; verification pending), ACCEPTED (no change, reason given), OPEN. Release of the upper-tail
runs and the layernorm controls is blocked until every IN PROGRESS item that affects code is FIXED and the suite passes.
No production upper-tail data exists; no finding affects any production run so far.

## UT-M (mathematics): no critical or major finding
| id | sev | resolution | status |
|---|---|---|---|
| M1 | minor | add `ut/mass_violation_count` (rows with \|Σw−ρ\| > 1e-5 or \|Σp−1\| > 1e-5) to training/probe summaries; tolerances recorded in metrics.md/validation.md; `w_min` documented as detecting only non-finite values | IN PROGRESS |
| M2 | note | assert strictly increasing C51 support in `Learner.__init__` | IN PROGRESS |
| M3 | note | fix config.py comment (C51: S = U_ρ at β = 1) | IN PROGRESS |
| M4 | note | gate-2 cases catch the variants the hand-check misses; no change needed | ACCEPTED |
| M5 | note | non-default β/ρ/k reachable only through test overrides; they change the config hash (so any such run is distinguishable) and production recipes never pass overrides (`test_recipe_layout_and_run_pack_guard` checks the specs); no guard added | ACCEPTED |

## UT-I (implementation)
| id | sev | resolution | status |
|---|---|---|---|
| I-1 | High | probe builder requires `behavior == "mean"`; upper-tail case added to the probe-builder test. Production unaffected (no upper-tail run; Pong probe built by its control). Phase-2 games SpaceInvaders/MsPacman/Frostbite get probes from their plain c51 seed-1 controls in phase 2. | IN PROGRESS |
| I-2 | Medium | coverage label built from the stats constants; test added. No coverage record exists in production yet (proxy code not deployed). | IN PROGRESS |
| I-3 | Medium | keys stored as 64-bit blake2b hashes in a sorted uint64 array merged per 250K window (8 bytes/key); memory and checkpoint cost measured synthetically now and on the canary (≥ 1M steps) before full release | IN PROGRESS |
| I-4 | Low | behavior fields in model metadata and as top-level config.json fields outside the hash (hashes unchanged) | IN PROGRESS |
| I-5 | Low | bench.py `--behavior`, timing the actual training action functions; benchmark c51-ut and pdc-ut vs controls before release | IN PROGRESS |
| I-6 | Low | control regression test against pre-amendment code 908baec (digests fixture); coverage no-effect test on a control and on the fused path | IN PROGRESS |
| I-7 | Info | fused resume gate compares RNG states, replay actions and log records | IN PROGRESS |
| I-8 | Info | one device read for action and changed flag | IN PROGRESS |

## UT-F (experimental and analysis fidelity)
| id | sev | resolution | status |
|---|---|---|---|
| F1 | High | history-independent `distinct_cells_in_window` added; plain-arm coverage comparisons use only it; D-X19 corrected in D-X21; analysis_plan.md §3 | IN PROGRESS (code) / FIXED (docs) |
| F2 | High | analysis_plan.md written before any comparative result (committed 16:47); project §0.2 completion → 160; checklist expanded | FIXED |
| F3 | High | manifest regenerated at the release commit (160 runs, behavior, initial-parameter digest, paired control id); generator text fixed | OPEN (at release) |
| F4 | Medium | validation.md upper-tail pass with saved test logs (results/tests/); release requires the pinned suite (11313568 or a GPU run) to pass | OPEN (at release) |
| F5 | Medium | controls' probe upper-tail values before their move: backfill from retained 1M models into `probe_ut_backfill/` (never overwriting) or disclose; analysis_plan.md §4 | OPEN (analysis time) |
| F6 | Medium | = I-3 (canary measurement over ≥ 1M steps; extrapolate to 50M) | IN PROGRESS |
| F7 | Medium | candidate scripts and output committed: results/coverage_candidates/ (covcand.py, covcand2.py, output_2026-11-28.txt); D-X20 cites them | FIXED |
| F8 | Low | = I-2 | IN PROGRESS |
| F9 | Medium | dated amendment section project.md §0.3; handover written (handovers/) | FIXED |
| F10 | Low | review P3.2 corrected: training-batch upper-tail diagnostics for upper-tail runs only; arms compared on probes | FIXED |
| F11 | Low | metrics.md upper-tail section after the fixes land (definitions incl. sacrifice averaging) | OPEN (with the code) |
| F12 | Low | per-state bonus vs top-2 gap quantity added | IN PROGRESS |
| F13 | Low | state.md and checklist.md updated | FIXED |
| F14 | Low | current cron prompts stored verbatim in reviews/cron_prompts.md | FIXED |
| F15 | Low | held layernorm jobs (125de74) cancelled by id and resubmitted at the release commit | OPEN (at release) |
| F16 | Low | pairing lists and hardware difference documented (project §0.3); paired-init test over all c51/pdc × plain/layernorm | FIXED (docs) / IN PROGRESS (test) |
| F17 | Low | P3.3 time corrected (before 13:14; commit 8d6dd7f 13:14:02) | FIXED |
| F18 | Low | three-scenario forecast for 80 + 80 runs in state.md | FIXED |
| F19 | Low | analysis joins the milestone (0–10M) and extension trees per run id (analysis_plan.md §1) | FIXED |
