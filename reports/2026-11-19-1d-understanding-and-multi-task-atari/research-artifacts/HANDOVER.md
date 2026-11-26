# Handover: pdc-study, second study (closed 2026-11-26)

**Question.** What do C51 and pseudo-distributional critics (PDC) learn, and do they help a multi-task Atari agent?
Phase 1 (report 00) uses a 1-D chain with exact return distributions. Phase 2 (report 01) compares six critic
designs in one DrQ(ε) + BRC agent trained on the 26 Atari-100k games; H7 (report 01 §9) extends three designs to
500,000 steps and adds a control without sticky actions.

**What it found** (abstracts of `../00 — 1d-understanding.md` and `../01 — multi-task-atari.md`):
1. 1-D chain: C51 learns the full return distribution; a scalar-target critic (HL-Gauss) learns only next-reward
   randomness. PDC level k learns the randomness within k steps; C51 levels are exact in expectation, quantile levels
   accumulate a bias.
2. Atari: tuned C51 scores highest (HNS IQM 0.49 vs 0.28 for HL-Gauss at 100k). The gain comes from the
   distributional backup, not from the loss or the learning rate.
3. PDC levels add +0.10 on an HL-Gauss base; QR levels on a squared-error base give the weakest agent. Level heads
   are poor policies because their errors compound over steps, not because single choices are worse.
4. At 500k (2 seeds): C51's lead over HL-Gauss grows (+0.16 → +0.34) and holds with sticky actions off (1 seed).
   The PDC gain over HL-Gauss holds but does not grow, and is partly due to seed selection.

**Artifacts in git** (this folder and `../`): both reports and their figures; `project.md` (protocol and every owner
amendment), `initial_prompt.md`, `STATE.md`, `CHECKLIST.md`, `FINDINGS.md`, `DECISIONS.md`,
`IMPLEMENTATION-LOG.md`, `log/` and `2026-11.md` (the research log), `audits/` (8 audits, 2026-11-20 to 2026-11-26), `briefs/`, `exp/` (152
files: run recipes and the 5 generators `make_*.sh`), `scripts/` (laptop analysis, standard library only), `results/` (small
report distillates), `commit-id-map.tsv`.

**Code.** In the project repository (branch `main`): `src/pdc_toy1d/` and `src/pdc_wdist/` (Phase 1),
`src/pdc_mta/` (Phase 2 agent; entry point `python -m pdc_mta.train`), `scripts/study2/` (cluster-side helpers),
`scripts/env_study2.sh` (activates the environment on a compute node).

## Files on the compute side (Babel)

`/data/user_data` is visible only on compute nodes; inspect it from a CPU job (`sbatch` on `preempt` with
`--qos=preempt_cpu_qos`; `srun` is refused on `preempt`). On 2026-11-26 `/data/user_data/$USER` used 298 GB of
500 GB. A full inventory was started and stopped by the owner, so the sizes below are not verified; the paths come
from the recipes in `exp/`.

| path | contents | status |
|---|---|---|
| `/data/user_data/$USER/pdc-study/study2/pmt/ckpt/<expid>/` | **Phase 2 checkpoints**, one folder per experiment (`ckpt-000NNNNNN/`, `LATEST` names the newest; replay buffer included). `pmt-final-<design>-s<seed>` hold the 100k networks; `pmt-h7-ext-*` and `pmt-h7-nosticky-*` the 500k networks; grid runs `pmt-grid-*` | most likely here; most of the 298 GB |
| `/data/user_data/$USER/pdc-study/study2/p1d/` | **Phase 1** data: ground truth (`gt200/`, `gtmlp/`), raw outputs (`raw/`), deep runs (`deepA/`), tabular results | from recipes |
| `/data/user_data/$USER/pdc-study/study2/du-log/` | disk-usage log every 3 h | from project.md |
| `/data/user_data/$USER/pdc-study/venv2/` | the study-2 Python environment (with `uv-cache/`, `uv-python/`) | in use; keep |
| `/data/user_data/$USER/pdc-study/venv/`, `probes/` (339 MB) | first study's environment and probe states | verified 2026-11-26 (`probes/`) |
| `~/ae-pdc/results/` (84 MB) | harvested distillates of every run (also on the laptop in `slurm-agentic-engineering/results/`, git-ignored) | verified |
| `~/ae-pdc/code/` (2.9 GB) | pinned worktrees, one per submitted commit | verified |
| `~/ae-pdc/work/` (6.1 GB) | tinker worktrees | verified; may be deleted |
| `~/ae-pdc/out/`, `jobs/`, `run/` | Slurm logs (read with `ae logs`), generated job scripts, per-run scratch | verified |
| `~/projects/pdc-study` | project clone on branch `main` | verified |

The harness config for this study: `AE_REMOTE_ROOT='$HOME/ae-pdc'`, `AE_REMOTE_REPO='$HOME/projects/pdc-study'`,
`AE_INV_PREFIX=pdc-inv`, `PROJ_DATA=/data/user_data/$USER/pdc-study`. Nothing was deleted at close.

**Next.** Study 3 starts in `reports/2026-11-26-debugging-multi-and-single-task-atari/` (skeleton only). Open
questions from report 01 §8–§9: does representation compression cause C51's gain; do QR levels harm a squared-error
base; why do level heads drift; does the PDC gain hold with seeds not selected by score.
