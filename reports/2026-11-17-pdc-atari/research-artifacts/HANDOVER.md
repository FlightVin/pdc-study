# Handover: pdc-study, first study (closed 2026-11-19)

**Question.** Do distributional (C51, QR) or pseudo-distributional critics (PDC) improve DQN-style agents and an
OGPO-style flow actor on Atari, and does any gain come from better features? A reduced-scale replication of
Farebrother et al. 2024 ("Stop Regressing"), Figure 4: 4 games (Breakout, Qbert, Seaquest, Asterix), 5M frames,
3 seeds, online only.

**What was run** (all complete; details in `../report.md` §2 and `../manifest.csv`):
- Step 2, critic only: 13 arms × 3 seeds × 4 games = 156 runs.
- Step 3, flow actor beside each critic (Design B): 156 runs. Design A (actor in the loop) failed its gate.
- Probes and value bias on 312 checkpoints; observability manipulation (1-frame stack, no sticky actions) on
  Breakout and Asterix: 72 runs.
- Controls after the report (`../addendum-2026-11-18.md`): stop-gradient and loss-weight controls (Breakout), and
  learning-rate swaps on all four games.

**What it found** (`../report.md` §1; the addendum qualifies point 1):
1. HL-Gauss beat MSE in 12/12 game–seed pairs at its own learning rate, but in only 5/12 at MSE's learning rate.
   So the HL-Gauss win depends on the learning rate. C51 beat MSE in 2/12.
2. PDC: the best level loss depends on the base loss. On an MSE base, C51 levels lowered the score in 24/24 pairs
   and inflated value on every game; QR levels raised it in 21/24. On an HL-Gauss base, C51 levels beat QR levels
   in 21/24. On Breakout, stopping the level gradients at the trunk removed the C51 harm, so it acts through the
   shared trunk.
3. The flow actor kept most of the critic ranking (Spearman ρ 0.70–0.98).
4. No single feature measurement explains the score differences; the probes give correlations, not causes.
5. The effect of observability on the HL-Gauss − MSE gap depends on the game (opposite on Breakout and Asterix).

**Artifacts.**
- In `../`: `report.md` (final report), `addendum-2026-11-18.md`, `audit.md` and `audit/` (audits),
  `deviations.md`, `PROJECT.md` (protocol and every owner amendment), `initial_prompt.md`. Local home paths in
  `PROJECT.md` and `initial_prompt.md` are shortened to `~` and `<notes-vault>`.
- Here, archived as the orchestrator left them: `STATE.md`, `CHECKLIST.md`, `FINDINGS.md` (append-only results
  log), `DECISIONS.md` (dated decisions and reasons), `pdc-spec.md` (the head/target/loss spec that the code and
  recipes cite as `context/pdc-spec.md`).
- `exp-representative/`: 4 of the 43 run recipes: Step 2 (`pdc-s2-breakout-a.sh`), Step 3
  (`pdc-s3-breakout-a.sh`), probes (`pdc-p-breakout.sh`), learning-rate control (`pdc-x-lr-breakout.sh`).
- Not in git: the harvested run distillates (35 experiments, 9.1 MB) remain on Babel in `~/ae-pdc/results`. The
  analysis scripts (`analysis/analyze.py`, `analysis/pdc_heads.py`) take that results folder as their first argument.
- Checkpoints: **deleted on 2026-11-19 at 23:38 EST** by study 2's build step 0 (owner decision, Atari sketch §4
  step 0; `reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts/project.md` §6.3). Before
  deletion `/data/user_data/$USER/pdc-study/ckpt/` held 15 GB in 174 files (35 subfolders: 27 `pdc-*` experiment
  folders and 8 development folders `conc_*`, `e2e*`, `manip_smoke_*`; file dates 2026-11-16 23:31 to 2026-11-18
  12:44). `probes/` (339 MB), `venv/` and the uv caches were kept.

**Rule for future PDC studies.** Keep every research artifact of a study (state, checklist, findings, decisions,
representative recipes, handover) in that study's folder under `reports/` of this repository, as done here. The
harness workspace (`slurm-agentic-engineering/`) is scratch: it was reset to a clean state on 2026-11-19 and holds
no study record.

**Code.** The study's package now lives at `src/pdc_initial/` (commit `cfa2d41`). Its tests were not re-run after
the move and are not maintained.

**Next.** Two sketches, not started: `../next_pdc_multi_task_atari_sketch.md` (26-game multi-task agent, six
anchors) and `../next_1d_task_pdc_sketch.md` (1-D toy task with exact ground truth, W1/W2 per state). Both are to be
written from scratch.
