# ARX analysis plan (written 2026-11-28, committed at 16:47 EST, before any comparative result)

Purpose: fix, before results are read, how the interim (phase 1) and final reports compare conditions, so that every
reported comparison is planned rather than chosen after seeing data. Governing text: original_prompt.md (extension §10;
scope amendment §14; upper-tail amendment §10, §11, §14). At the time of writing no layernorm or upper-tail run has
started; the plain controls have evaluation curves to about 22M (continuations) and 11.5M (PDC), which have not been
compared with any other condition.

## 1. Units, budgets and data sources
- Unit of replication: the training seed (2 per cell). Evaluation episodes are within-seed samples, never seeds.
- Matched budgets: every comparison is made at identical training agent steps (the 74 evaluation points; final 50M).
- Primary score: mean-policy evaluation return (raw game score), sticky 0.25 primary and sticky 0 secondary,
  ε = 0.001; 10 episodes per intermediate point, 100 at 10M (fresh runs; list `final`) and 50M (list `final50m`).
  Upper-tail runs are evaluated with the mean policy like every other run (never with the behavior score).
- Learning-curve area: trapezoidal area of the mean evaluation return over training steps, normalized by the step
  span, reported over [0, 50M], [0, 10M] and [10M, 50M]; continuations' 0–10M part comes from the read-only milestone
  tree (`ars/runs`), joined with the extension tree (`arx/runs`) per run id (audit UT-F F19).
- Late-training stability: mean and standard deviation of the evaluation return over the last 5M steps (the 20
  points 45.25M–50M) per seed.
- Training returns (episodes.jsonl) are reported separately and labelled as behavior-policy returns; they never
  answer the mean-policy question.
- No pooling of raw scores across games. Cross-game summaries, if any, use per-game ranks or per-game normalized
  differences and are labelled secondary.

## 2. Primary comparisons (each by game, architecture, seed and sticky mode, at matched budgets)
Mean-behavior controls (scope amendment §14):
1. C51 − HL-Gauss, within each architecture.
2. PDC base − HL-Gauss, within each architecture.
3. PDC base − C51, within each architecture.
4. Architecture interactions: (C51 − HL-Gauss)_layernorm − (C51 − HL-Gauss)_plain; (PDC − HL-Gauss)_layernorm −
   (PDC − HL-Gauss)_plain.
Behavior policy (upper-tail amendment §14):
5. Upper-tail C51 − mean C51 (same game, architecture, seed: paired by initial parameters and environment seed).
6. Upper-tail PDC − mean PDC (same pairing).
7. Difference of behavior effects: (5) − (6), per game, architecture, seed and sticky mode.
For each: final score difference (50M), learning-curve-area difference, and the per-seed values (both seeds shown;
with two seeds, findings are limited empirical evidence; no significance claims; an effect is called consistent only
if both seeds agree in sign in both sticky modes).

## 3. Discovery followed by improvement (upper-tail amendment §11, §14)
- Discovery measures per run: best training score so far; first env step at which each distinct per-step raw reward
  value is observed (`first_reward_events`); coverage proxy (D-X20: 7×7 grid of 12×12 blocks, floor(mean/8), 64-bit
  hashed keys).
- Coverage comparisons: layernorm arm — cumulative distinct cells and new cells per 250K window (both arms record
  from step 0). Plain arm — ONLY the history-independent `distinct_cells_in_window` at matched windows, because the
  plain controls' coverage history starts at their restart onto the amendment code (audit UT-F F1); their first-reward
  events before that restart are taken from reward_stats.jsonl (per-250K maxima; coarser) and labelled as such.
- "Discovery followed by sustained improvement": for each paired comparison, report whether an increase in a discovery
  measure (new reward values, coverage) precedes an increase of the mean-policy evaluation return that persists over
  the following ≥ 5M steps; reported descriptively per seed, never as causal evidence.

## 4. Mechanism-relevant measurements (descriptive; no mechanism inferred from correlation)
- Better data collection vs risk-seeking: behavior counters (`greedy_changed_by_bonus` / `greedy_actions`), probe and
  training-batch upper-tail quantities (premium U − μ, scores, decision changes, mean-value sacrifice, bonus vs
  top-2 gap, premium relative to atom spacing 0.4), training vs evaluation return gap.
- Approximation/projection error: C51 preprojection mass outside the support and projection-induced mean change; PDC
  per-level projection changes; HL-Gauss encoding error; PDC level-4 mean − base mean.
- Normalization history: scale trajectories (D over steps, scale-change events) per run; comparisons note when paired
  runs end with different D.
- Controls' probe upper-tail values exist only from their move to the amendment code; a backfill from retained models
  (1M multiples, online parameters) may be computed into separate files (`probe_ut_backfill/`), never overwriting
  probes; if not done, the gap is stated (audit UT-F F5).

## 5. Diagnostics reported for every primary comparison
Support/boundary mass, scale history, PDC per-head losses and trunk-gradient ratios/cosines, LayerNorm activation and
affine statistics (layernorm runs), feature effective rank and action gap on probes.

## 6. Figures and tables (separation rules)
Every figure/table separates method × architecture × behavior and shows both seeds individually plus their mean;
phase 1 (original four games) and phase 2 (added four games, not preregistered) are labelled; the interim report is
labelled "original-four-game subset; full study incomplete". Contextual comparison with the paper and the 10M report
comes after the main results, with the standing limitation that no matched clipped-reward control exists.

## 7. Changes to this plan
Any change after the first comparative result is read must be dated here with its reason and marked as post hoc.

- 2026-12-01 (preliminary report, D-X30), post hoc: IQM-of-HNS summaries (owner instruction 2026-11-30) and the
  (PDC − C51) architecture interaction were added after comparative results were read. Both are labelled post hoc.
- 2026-12-02 11:20 (final analysis, `scripts/ars/pending_analyses.py`), post hoc operationalization of §3 "discovery
  followed by sustained improvement". This was defined after the per-run curves had been seen, but before the event
  analysis was run.
  - An event is a 250K window in which the running maximum single-step raw reward rises (reward_stats.jsonl; this
    record exists from step 0 for every run, with continuations joined to the milestone for steps ≤ 10M).
  - Only events in [1M, 45M] count.
  - The pre level is the mean evaluation return (sticky 0.25) over the points in [t − 2M, t).
  - The event counts as "sustained" when each of the five 1M blocks in (t, t + 5M] has a higher mean evaluation return
    than the pre level.
  - The analysis is descriptive. Distinct reward values (first_reward_events) are counted only for runs that record
    them from step 0, which excludes the plain mean-behavior controls.
  - The matched-10M behavior comparison uses the 100-episode 10M evaluations (§1 budgets). The mechanism quantities
    use medians over the last 5M steps.
- 2026-12-02 (final report), descriptive additions, labelled in the report's §1 as post hoc or descriptive:
  - the comparison of C51 with PDC within the upper-tail runs;
  - the 50M evaluation of PDC's auxiliary heads as actors (10 episodes per head and setting);
  - the 10M-to-50M change in IQM ranking;
  - the label "borderline": a consistent difference where at least one of the four seed-by-setting differences is
    below two standard errors of that difference;
  - the coverage summary over the 40–50M windows.
