# DECISIONS — study 2 (dated decisions and their reasons; open items at the end)

- 2026-11-19 23:20 Bootstrap per project.md §2.2; hourly review cron 9eedf91f at :07 (session-only; auto-expires after
  7 days, i.e. after the deadline). Reason: H0, initial prompt step 3.
- 2026-11-19 23:25 Start-up checks and venv2 build run on the `general` standby via `scripts/study2/devrun.sh` instead of
  the queued CPU job p1d-env (11219851, held, then cancelled 23:31). Reason: the CPU queue had 117 jobs pending and the
  job sat on Priority; the standby is needed for GPU development anyway. The checks are infrastructure, not results.
- 2026-11-19 23:27 `AE_DBG_GEN_POOL` 0 → 1 in config.sh while developing (first study's rule: "general pool 1 while you
  develop, then 0"). One general GPU counts against the 8.
- 2026-11-19 23:30 Correction to project.md R-P12: the first study's venv WAS built with `wandb` (and ale-py 0.8.1, gym,
  rliable, opencv) — see `~/ae-pdc/tmp/build_env.sh`; its code did not log to W&B. venv2 installs wandb 0.31.1 anyway.
- 2026-11-19 23:30 Harvested/committed outputs must not contain the account name: inventory and log outputs are passed
  through `sed s/$USER/USER/g`.
- 2026-11-19 23:45 mta-spec v1 decisions (open points O1–O10 there), each for audit 3:
  O1 life loss is terminal for bootstrapping (DrQ-ε gin `terminal_on_life_loss = True`); BRC says only "default episode
  lengths". O2 no reward clipping (BRC normalisation bounds targets). O3 Ḡ from completed segments only. O4 dueling per
  head. O5 critic depth 2 × 512 (BRC Table 4; the sketch's "dense 512" left depth to the build brief). O6 task embedding
  L2-normalised (owner) although BRC constrains L1. O7 stratified batch (R-P9). O8 learning starts 1,600 (DrQ). O9 Adam ε
  1.5e-4 (DrQ). O10 c_m = mean‖p−q‖/mean‖CᵀC(p−q)‖ over Dirichlet(1) pairs, seed 0.
- 2026-11-19 23:45 Defaults of project.md §11 R1–R13 and R-P1–R-P16 apply (recorded here as applied).
- 2026-11-19 23:45 Audit 4 (end-to-end vs BRC's published curve): BRC publishes no C51 learning curve for Atari (summary
  of App. G); the comparison point becomes BRC Table 5 (Atari-100k HNS, "Ours (MT)" mean 0.849, DrQ 0.465) against our
  C51 anchor's 100k score, recorded as approximate (sticky actions on; our C51 is not BRC's exact agent). R-P14.
- 2026-11-19 23:45 Code split for speed: four sub-agents (wdist, chain, heads, loop) with written briefs in
  `inv/*/brief.md`; Part A learners and Part B and the diagnostic follow once their dependencies pass.

## Open items
- Fix before the first Part A sweep: step-size ranges per head and stage; selection metric R5 as written.
- Fix before the grid (§6.4): tie-rule margin; storage threshold; W&B naming; selection script.
