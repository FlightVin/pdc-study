# ARS metric dictionary

Purpose: units, denominators, windows and sampling rules for every recorded metric (project.md §11). Missing values
are JSON `null` (never 0). "Agent step" = one action decision and its transition; "frame" = one emulator frame
(4 per agent step unless a game over ends the repeat early). All files are under
`/data/user_data/vineethb/pdc-study/ars/runs/<run_id>/`.

## Counters (`liveness.json` every ≤30 s; model `.json`; checkpoint `state.pkl`)
| name | unit / definition |
|---|---|
| env_steps | training agent steps (transitions) executed; the 10M horizon; excludes evaluation |
| frames | emulator frames executed in training (ALE `act` calls) |
| training_steps | Dopamine counter: +1 per begin_episode and per non-final step; drives epsilon and the update/target schedule |
| updates | Adam updates; sampled_transitions = 32 × updates |
| target_copies | hard target copies |
| episodes, segments_ended | completed training episodes; completed normalization segments |
| first_update_training_step / env_step, first_target_copy_training_step | schedule boundary record |
| checkpoints, restarts | generations written; resumes from a checkpoint (lineage in events.jsonl) |
| steps_per_s_attempt | (env_steps − env_steps at attempt start) / wall seconds of the attempt |
| max_rss_mb, cpu_user_s | process peak resident memory (MB), user CPU seconds |

## Event records (`metrics/events.jsonl`, one JSON per line)
`scale_change` (env_step, updates, cause ∈ {fallback_reward, segment_end:<life_loss|game_over|truncation>[:first]},
old_d, new_d, segments), `checkpoint` (reason, env_steps, path, seconds, chunk_seconds, chunk_bytes), `restart`
(from_generation, env_steps, job, host, impl), `probe_built`. Times are Unix seconds.

## Training episodes (`metrics/episodes.jsonl`)
Per completed training episode: env_steps at end, length (agent steps), return_raw (sum of raw per-step rewards),
return_clipped (sum of clip(r, −1, 1) per agent step; diagnostic only), termination ∈ {game_over, truncation}, frames.

## Reward statistics (`metrics/reward_stats.jsonl`, every 250k agent steps, cumulative since step 0)
Two levels: `agent_step` (per-step raw reward = 4-frame sum) and `frame` (per-frame raw reward). Fields: count;
nonzero_frac, pos_frac, neg_frac (denominator = count); mean, std (over all values incl. zeros); min, max;
clip_altered_frac (|r| > 1, fraction of all values hypothetical [−1,1] clipping would change); nonzero_mean, nonzero_std
(over nonzero values); nonzero_abs_quantiles {q50, q90, q99, max_in_sample} from a 4,096-value reservoir of |nonzero r|
with its own RNG (`seed_key('ars-diag-step'|'ars-diag-frame', run_id)`), never the training RNG.

## Training-minibatch diagnostics (`metrics/train_diag.jsonl`, every 1,000 updates; heavy fields every 10,000)
Computed on the actual 32-transition training minibatch of that update, inside the update. `*_q` = quantiles at
[0, .05, .25, .5, .75, .95, 1] over the 32 transitions (or 32 × actions for Q).
- loss (batch-mean cross-entropy; not comparable between C51 and HL-Gauss), alpha, denominator.
- r_raw_q, r_scaled_q, scalar_target_q (C51: Σ p·(r̃ + γ m z) before projection; HL-Gauss: y before encoding).
- q_pred_q (all actions), action_gap_q (best − second best), pred/target entropy means (nats; HL-Gauss output is not a
  return distribution), pred/target mass in first and last category (means), label_mass_sum_maxabs_err.
- C51: c51_mass_below/above (probability-weighted mass of pre-projection atoms outside [−10, 10], mean over batch),
  target mean before/after projection (quantiles), projection mean error signed/abs mean and quantiles.
- HL-Gauss: hl_frac_below/above, hl_count_below/above, hl_excess_below/above_mean (mean excess over the out-of-range
  targets on that side; null when that side has no target), encoding mean error signed/abs and
  quantiles, hl_label_nonfinite, hl_scalar_clip_count (always 0: no clamp exists).
- Per layer {conv1, conv2, conv3, fc, out} and all: grad_l2, grad_rms (gradient before Adam), param_l2 (before the
  update), update_l2 (Adam update applied), update_ratio = update_l2 / param_l2 (null when param_l2 == 0).
- nonfinite/grads, nonfinite/params, nonfinite/loss_inputs (counts).
- Heavy (every 10,000 updates): per layer and all: grad_abs_q at [.5, .9, .99, .999], grad_abs_max, grad_zero_frac,
  grad_nonfinite_frac, update_std; logit_std_mean, logit_range_mean.

## Fixed probe (`probe/probe-<step>.json`, every 250k agent steps, offline from saved models)
Probe: 1,024 transitions per game, `ars/runs/probes/<Game>.npz`, provenance inside (decision D7). Per model: per-layer
activation mean, std, zero_frac, feature_spread (mean over units of the std over probe states); fc covariance
effective rank (exp of the entropy of normalized eigenvalues), top 10 eigenvalues, trace; logit_std_mean; q_mean, q_std,
action_gap_mean; scalar_target_q and C51/HL-Gauss support metrics computed with the model's saved alpha.

## Evaluation (`eval/eval-<step>-sticky<mode>.jsonl` + `.DONE`)
Per episode: seed, episode index, return_raw (primary: raw undiscounted game score), return_clipped (secondary
diagnostic), length, termination, frames, sticky, epsilon 0.001, kind (intermediate: 10 episodes; final: 100 at 10M).

## System (`../system/<job-label>.jsonl`, every 60 s)
GPU index/name/utilization %/memory MB (nvidia-smi), per-process user/system CPU seconds and RSS MB, load average,
host, job. Throughput: steps/s from liveness; updates/s from updates; evaluation seconds and steps in `.DONE` files;
checkpoint seconds in events.jsonl; startup in the first liveness record.

## Known defect (2026-11-28, deep review 2)
`counters.wall_train_s` is unpopulated (always 0.0) in production commit 13f2ba3. It is a missing value, not a zero.
Use liveness `time`/system records or sacct elapsed time for training wall time (D15).
