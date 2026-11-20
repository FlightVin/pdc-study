"""pdc_toy1d.explore: Part B of Phase 1, "does the explorer do anything?" (project.md §5.3; 1-D sketch §8).

Modules
-------
- :mod:`.tasks`: task B (the deceptive line) and task B2 (choice or luck); softmax policies; exact Q^pi.
- :mod:`.critic`: the categorical grid and C51 projections, the top-half mean, the exact level-k laws (the oracle),
  the projected categorical fixed point, and the tabular critic (Q0, levels 1..8, the actions-only chain U_k).
- :mod:`.agents`: the six arm kinds, the lock-step training loop, the batched exploiter evaluation, policy
  evaluation with a fixed pi, and the discovery / commitment times.
- :mod:`.run_partB`: the command line for measurements 1, 2 and 3.
- :mod:`.analyze_partB`: Kaplan-Meier medians with bootstrap intervals, the spread-check table, coin-path shares,
  figures and a markdown summary.
"""
from .tasks import Task, exact_q, fixed_right_policy, softmax_policy, task_B, task_B2  # noqa: F401
from .critic import ExactLevels, Grid, TabularCritic, top_half_mean  # noqa: F401
