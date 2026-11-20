"""Per-state W1/W2 diagnostic on trained Atari networks (project.md §6.7, H1 C3; Atari sketch §7).

Modules (none imports JAX at import time except `standin`, `policy` and `adapter`):
- `ale_env`:   ale-py stepping wrapper that reproduces the envpool training preprocessing (mta-spec §1).
- `equivalence`: frame-by-frame comparison of `ale_env` with envpool, sticky actions off (§6.7 item 2).
- `readers`:   the HeadReader protocol: network outputs -> per-head means (jittable) and `pdc_wdist.Dist` (host).
- `targets`:   return and level-k ground-truth bookkeeping for one rollout (§6.7 items 3 and 5).
- `states`:    greedy episodes and the saved states (§6.7 item 1).
- `rollouts`:  K rollouts per saved state, emulators in worker processes, batched network forward (§6.7 item 3).
- `measure`:   per-state `pdc_wdist.summary` per head and the compact table (§6.7 items 4, 6, 7).
- `standin`, `policy`, `adapter`: stand-in random networks, the jitted policy, and the one coupling point to the
  real anchors (`adapter.load_run`).
- `run_diag`:  the command-line entry point.
"""
