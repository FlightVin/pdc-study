# IMPLEMENTATION-LOG — study 2

- 2026-11-19 23:25 **venv2.** Built with `scripts/study2/build_venv2.sh` on standby 11219885 (babel-w5-28, L40 46 GB).
  Installed: Python 3.11.17, jax 0.5.3 (cuda12), flax 0.10.4, optax 0.2.4, chex, envpool 0.8.4, numpy 1.26.4,
  scipy 1.17.1, ale-py 0.12.1, rliable, pandas, matplotlib, pytest, wandb 0.31.1, opencv-python-headless. Full freeze:
  `$PROJ_DATA/study2/venv2-freeze.txt`. envpool prints a gymnasium migration warning on import (harmless).
- 2026-11-19 23:2x **Start-up checks** (`scripts/study2/startup_checks.py`): envpool 26/26 games, 18 actions each;
  ale-py 26/26 ROMs, cloneState/restoreState ok; `wandb.login(verify=True)` ok (output suppressed); `jax.devices()` =
  [CudaDevice(id=0)].
- 2026-11-19 23:2x **Dev loop.** `scripts/study2/devrun.sh <name> '<cmd>'` rsyncs the working tree to
  `~/ae-pdc/work/dev-<name>/` and runs the command with `srun --jobid=<standby> --overlap -n1 -c N` on the running
  `ae-pdc-dbg-gen` standby; the GPU is visible inside the step. `PROJ_DATA` listing at 23:2x: ckpt, probes, uv-cache,
  uv-python, venv; /data/user_data 173 G used of 500 G.
- 2026-11-19 23:3x `ae slurm squeue` with no arguments fails ("Unrecognized option"); pass arguments (e.g. `-u $USER`)
  or use `ae status`.
- 2026-11-19 23:31 The account name appears in `df`/`du` paths and uv logs: sanitise with `sed s/$USER/USER/g` before
  any output is harvested or committed.
- 2026-11-19 23:38 **Storage step 0** (project.md §6.3, R-P6): `$PROJ_DATA/ckpt/` (15 GB, 174 files, 35 first-study
  subfolders, file dates 2026-11-16 23:31 – 2026-11-18 12:44) deleted with `rm -rf` on the standby. Kept: probes/
  (339 MB), venv/, venv2/, uv-cache/ (5.2 GB), uv-python/, study2/. `/data/user_data` now 164 G of 500 G (the quota also
  holds data outside pdc-study). First-study HANDOVER.md updated.
- 2026-11-19 23:37 Limits re-measured; unchanged (cluster/CARD.md project notes).
- 2026-11-19 23:42 `ae submit` treats untracked files as dirty (`git status --porcelain`). Parallel coding sub-agents
  writing into the main tree therefore block every submission until their files are committed. Use one git worktree
  per coding agent (`git -C ~/Desktop/Research/pdc-study worktree add ../pdc-study-wt-<name> main`; devrun.sh syncs
  from whichever tree it is called in), and copy verified files into the main tree.
- 2026-11-20 01:00 devrun.sh calls sometimes return with no output and a non-zero exit (twice tonight; once exit 255).
  An immediate retry worked both times: a transient ssh/srun failure. Rule: one retry, then investigate.
- 2026-11-20 02:37 **`ae slurm squeue` with no arguments fails** ("squeue: error: Unrecognized option: ''"): the
  wrapper passes an empty argument when none is given. Workaround: `ssh babel 'squeue -u $USER ...'` (read-only) or
  `ae slurm squeue -u <user>`. Not fixed (harness change needs all four suites and the Babel self-tests; low value now).

## 2026-11-20 04:29 Results over the harvest cap (p1d-a-tab200)
- Symptom: `ae harvest p1d-a-tab200` refused: 6,139 KB > 2,048 KB cap (apparent size; `du -sk` without
  `--apparent-size` shows more because /home uses 1 MB blocks).
- Cause: the job wrote 60 report_*.npz arrays (5.3 MB) into $AE_RESULTS. They are analysis inputs, so they belong on
  project storage.
- Procedure used (cap unchanged): inside a running allocation of this study (`srun --jobid=<id> --overlap -n1 -c1`),
  rsync the results folder to $S2/p1d/tab200_results/, compare md5 of every npz, then delete the npz from
  ~/ae-pdc/results/<expid>/ (login node) and leave NPZ_MOVED.txt; harvest pulled 799 KB.
- Rule: Part A/B recipes write arrays to $S2 directly and only JSON summaries to $AE_RESULTS.
- Also: `ae logs` prints the remote home path; pipe it through the $USER sed before any text leaves the terminal.

## 2026-11-20 06:26 A general job can preempt this study's own preempt jobs
- Observation: pmt-grid-c51-precond-lr3e-5 (preempt) ran 05:54–05:57 on babel-x9-32 and was requeued; at 05:58 this
  study's pmt-grid-hl-lr1e-4, just moved to general, started on babel-x9-32. Slurm took the GPU for the general job by
  preempting the preempt job (3 min of progress lost).
- Rule: when moving a pending run to general (`ae slurm update <id> Partition=general QOS=normal`), also set
  `ExcNodeList=<nodes running this study's preempt jobs>` (from `squeue -u $USER -p preempt -o %N`), so the move
  cannot preempt a run with hours of progress. Check the start node afterwards.

## 2026-11-20 08:33 Privacy slip: username in a pushed brief (fixed forward; history not rewritten)
- Symptom: commit 1c94770 (pushed 08:31) added briefs/p1d-audit-g1.md with absolute laptop paths that contain the
  local username (4 lines). Found by my own post-commit grep.
- Cause: the brief was written with Write and committed without the usual sed/grep check (the mirror loop sanitises
  state files, but briefs are written straight into RA).
- Fix: b2594d3 replaces the paths with placeholders; `git grep` over HEAD finds no occurrence. The auditing
  sub-agent got the real paths by message. History still holds 1c94770; rewriting main (force-push) waits for the
  owner. A local pre-commit hook was attempted and refused by the permission system; not installed.
- Rule: before every commit, run `git diff --cached -U0 | grep '^+' | grep -ci "$(whoami | cut -c1-8)"` and require 0.
  Write briefs with relative paths and a `<SCRATCH>` placeholder; give absolute paths only in the agent prompt.

## 2026-11-20 10:26 First preemption after a checkpoint: save-in-grace works
- pmt-grid-c51-precond-lr1e-4 (11221992, preempt) got the preemption notice at 10:15:13 at step ≈ 42,996. The
  preamble did not self-requeue ("Slurm requeues after the grace window"); the trainer wrote
  ckpt-000042996 (reason "preemption", with replay) in 22.4 s at 10:15:34; Slurm requeued the job at 10:15:59.
  The run resumes at step 42,996 (no lost steps). Earlier preemptions (04:09, 05:32, 05:57) came before the first
  10k checkpoint and restarted from step 0. Rule: none new; the §6.8 path is verified on a real preemption.
- 2026-11-20 13:25 **Git history rewrite to remove a username (owner H2).** Symptom: the username was in three pushed
  commits (1c94770 brief; ef9200f, 5911160 first-study audit scripts), each already fixed in a later commit. Change:
  `git filter-branch --index-filter` over ef9200f^..main; the filter rewrites only the three paths, and only blobs
  that contain the string, replacing it with `USER` (no other byte changes). Verification: no commit on main or
  origin/main adds or removes the string (`git log -S`); tip tree identical to the old tip; author, committer, dates
  and message identical for all 103 pairs; 99 of 103 trees identical, the other 4 differ only in the three paths;
  push with `--force-with-lease` on the old tip (4af2c9f → a7edf9a). Babel: the clone fetched the new main; the
  running and pending jobs keep their worktrees `~/ae-pdc/code/<expid>-<old sha>` (clean, HEAD at the old ID, commit
  object present), and the requeue path creates a worktree only when the folder is missing, so no job is affected.
  The local backup ref `refs/original/refs/heads/main` and the unpushed branch wt-report01 keep the old history on
  the laptop only. GitHub may serve the old commits by direct ID until it garbage-collects them. Rule: run the staged
  username grep before every commit (since 08:3x); a history rewrite needs the owner's approval.
- 2026-11-20 15:24 **First restart from a preemption checkpoint verified.** pmt-grid-c51-precond-lr1e-4 (11221992),
  preempted 10:15 on babel-x9-24 after writing ckpt-000042996 (replay=True, 22.4 s), restarted on general
  (babel-x9-20, RTX 6000 Ada) at 15:24:16; log: "resumed from ckpt-000042996: step 42996, replay count 42996, replay
  restored True" at 15:24:44 (28 s after start). The first progress row after restart is step 43,000. Rule confirmed:
  a preempted grid or final run loses no training steps; only the queue wait.

## 2026-11-20 17:29 — A `general` job recorded as PREEMPTED in the same second it completed
- **Symptom.** pmt-grid-hl-lr1e-4 (11221958, `general`, QOS normal, babel-x9-32) logged `done: step 100000`, `PHASE
  train -- ok` and `AE JOB END status=0` at 17:24:33. sacct shows that attempt as PREEMPTED, End 17:24:33, and the job
  returned to PENDING (BeginTime) on `general`. ae-watch did not report it (PREEMPTED is not terminal for the watcher).
- **Checks.** No `*** USR1` line in the log, so no preemption notice reached the preamble; the preamble self-requeues
  only on USR1 near the walltime. `sacctmgr show qos` (17:27): no QOS lists `normal` in its Preempt column.
  Cause: unknown.
- **Action.** Held, verified DONE and 4 evaluation rows on Babel, cancelled, harvested (DECISIONS 17:29).
- **Rule.** After a `general` run ends, check its sacct state. If a job that wrote DONE is requeued, hold it, verify
  DONE, cancel and harvest; do not let it take a general slot. Finals inherit this check.

## 2026-11-20 18:10 — ae-watch: a reused --when-complete label never fires again
- **Symptom.** A watcher re-armed at 17:38 with `--when-complete '...:2:general-slot-next'` did not report two
  general-slot completions (17:45:54, 17:48:28); it exited at 18:06 on another group (grid-c51).
- **Cause.** `bin/ae-watch` lines 72–74: the group key in `.ae-watch-wm` is `G:<label>`. The label general-slot-next
  had fired at 17:38, so the key was already present and the group was silent at any count.
- **Cost.** Two general GPUs idle ≈ 20 min, one ≈ 2 min (DECISIONS 18:10).
- **Rule.** Give every re-armed group event a new label (for example general-slot-3, -4, …). No harness change: the
  watermark works as documented ("records events already reported").

## 2026-11-20 19:08 — Second general job recorded as PREEMPTED at completion (hl-lr3e-5)
- Same symptom as 17:29: pmt-grid-hl-lr3e-5 (11221960, general, babel-x5-20) logged `AE JOB END status=0` at
  19:04:25; sacct shows PREEMPTED with End 19:04:25 and the job PENDING again. Handled by the 17:29 rule.
- Pattern so far: both affected jobs are hl grid runs that started on `preempt`, were requeued there once, and were
  moved to `general`. c51-lr3e-4 had the same history and ended COMPLETED (18:06), so the history alone does not
  explain it. Cause: unknown.
- Detection: ae-watch does not report PREEMPTED (non-terminal). A loop (bexo9zk8w) polls sacct every 120 s for an
  attempt with State PREEMPTED on partition general and wakes the orchestrator.

## 2026-11-20 19:21 — Third general job recorded as PREEMPTED at completion (qr-lr1e-4)
- pmt-grid-qr-lr1e-4 (11221987, general, babel-q9-28): `done: step 100000` 19:18:30, `AE JOB END status=0` 19:18:34;
  sacct PREEMPTED, End 19:18:34; requeued (BeginTime). The PREEMPTED watch (bexo9zk8w) reported it at once. Held,
  DONE and 4 evaluation rows verified on Babel, cancelled, harvested; its slot went to pmt-final-pdc-mse-qr-s1.
- Pattern: 3 of the 4 grid runs that were requeued on `preempt`, moved to `general` and finished there were recorded
  as PREEMPTED at completion (hl-lr1e-4, hl-lr3e-5, qr-lr1e-4); c51-lr3e-4 ended COMPLETED. No case among the runs
  that started on `general`. Cause: unknown. The final runs are also moved from `preempt`, so the same may happen at
  their end; the 17:29 rule (verify DONE, cancel, harvest) covers it. The watch is re-armed (bp0bd10dw).

## 2026-11-20 20:02 — A sub-agent worktree makes the project tree dirty
- Symptom: `ae submit p1d-a-deep` refused: "working tree is dirty". Cause: the untracked `.claude/worktrees/agent-…`
  folder of the code sub-agent (isolation: worktree) inside the project repo.
- Fix: after merging, check the worktree is clean and its tip is in main, then `git worktree remove`, `git branch -d`
  (refuses unmerged work), remove the empty `.claude/` folders. Then submit. Rule: do this right after each merge.

## 2026-11-20 21:55 — Fifth general job recorded as PREEMPTED at completion (c51-precond-lr3e-5)
- pmt-grid-c51-precond-lr3e-5 (11221993, general, babel-x9-32): `AE JOB END status=0` 21:52:09; sacct PREEMPTED, End
  21:52:09; requeued. The PREEMPTED watch (bm9z6fg15) reported it. Held 21:54, DONE and 4 evaluation rows (step
  100,000) verified on Babel, cancelled, harvested; its slot went to pmt-final-pdc-mse-qr-s3 (runs 21:55:34).
- Pattern: 5 of the 6 grid runs that were requeued on `preempt`, moved to `general` and finished there; c51-lr3e-4
  is the only exception. Cause: unknown. Rule unchanged; watch re-armed (bg13c6t2u).

## 2026-11-20 22:36 — Sixth case: c51-precond-lr1e-4 recorded PREEMPTED at completion
- pmt-grid-c51-precond-lr1e-4 (11221992, general, babel-x9-20): `AE JOB END status=0` 22:33:39; sacct PREEMPTED;
  requeued. Held 22:34, DONE and 4 evaluation rows (step 100,000) verified, cancelled, harvested; slot → p1d-a-deep
  (runs 22:35:32). Pattern now 6 of 7 moved grid runs (c51-lr3e-4 the exception). Watch re-armed (behpmgknz).

## 2026-11-20 22:45 — Harvest cap raised to 10 MB (owner amendment H4)
- Change: `config.sh` `AE_HARVEST_MAX_KB` 2048 → 10240, on the owner's instruction (PROJECT.md H4). The harness code
  is unchanged; `ae harvest` reads the value from `config.sh` (bin/ae line 42 default, line 615 check).
- Reason: p1d-a-deep had 1.15 MB of compact outputs after 2 of 6 phases, so the 2,048 KB cap was at risk.
- Rule: jobs still emit compact summaries; the cap is a limit, not a target.

## 2026-11-21 06:02 — Moved job ended COMPLETED (c51-lr1e-3): 2 of 8 moved jobs avoid the PREEMPTED record
- Observed: pmt-grid-c51-lr1e-3 (11228612; submitted to preempt, moved to general before it started) ended 05:56:29
  with sacct COMPLETED. Of 8 grid runs that moved from preempt and finished on general, 6 were recorded PREEMPTED at
  completion and requeued (entries 19:21–22:36), and 2 ended COMPLETED (c51-lr3e-4, c51-lr1e-3). Cause still unknown.
- Rule unchanged: the PREEMPTED-on-general watch stays armed for the finals (all moved from preempt).

## 2026-11-21 18:23 Idle general GPUs while the orchestrator was paused
- Symptom: two general GPUs idle 17:11–18:21 and 17:26–18:21 (about 2.1 GPU-h) while hl s3 and qr s3 waited on preempt.
- Cause: the orchestrator was paused by a usage limit from about 16:35 to 18:21; ae-watch reported the first end but
  nothing acted on it. By design (agent.md) a watcher only reports; it does not move jobs.
- Fix: none to the harness. On resume, the queue is read first and idle slots are filled before anything else.
- Rule: after any pause, check general RUNNING count against 8 before reading results.
