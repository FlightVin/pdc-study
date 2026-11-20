# FINDINGS — append-only durable results

<!-- `ae harvest` appends one line per harvested experiment. Add a dated entry for every durable
     conclusion, with the evidence (result path, numbers, SE) and how it was verified. Correct an
     entry by appending a dated CORRECTION; never edit history silently. -->
- 2026-11-19 23:53 [verification, not a research result] Variant T GT vs 10⁶ Monte Carlo episodes per state, both
  clipped to [−10, 10]: W1 0.0017–0.0066 (all 20 states ≤ 0.005 + 3·SE, SE 0.0005–0.0022); MC-vs-MC baseline
  0.0023–0.0074. Script scripts/study2/t_mc_check.py at aa480ed+; run on standby 11219885 (devrun). Unit tests at
  aa480ed: C, S, G pass the unclipped rule at n = 2×10⁵ (max W1 0.0027 / 0.0026 / 0.0052).
