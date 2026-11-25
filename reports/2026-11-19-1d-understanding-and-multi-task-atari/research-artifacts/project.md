# PROJECT — pdc-study, study 2: 1-D understanding, then multi-task Atari

This file defines the second study of `pdc-study`. Read all of it before any other work. It states who you are and
what you may use, the two research programs and their order, what is already known, how to run and monitor work,
and how to document it. It answers the start-up questions, so you do not ask the owner anything at start.

Written 2026-11-19 (22:37 EST) by the first study's orchestrator, on the owner's instruction (Amendment H0 at the
end, verbatim); checked by an independent review and corrected at 22:58 EST; amended by H1 (Monday deadline,
§0.1) at 23:13 EST. All times are **EST (UTC−5)**. Take the clock from `date`.

Companion files (all in `reports/2026-11-19-1d-understanding-and-multi-task-atari/`):

| file | role |
|---|---|
| `research-artifacts/project.md` | this file: the authoritative definition of the study |
| `research-artifacts/initial_prompt.md` | the prompt that starts the incoming agent |
| `00 — 1d-understanding.md` | the evolving research report of Phase 1 |
| `01 — multi-task-atari.md` | the evolving research report of Phase 2 |
| `research-artifacts/scripts/toyB_exact_spread.py` | reproduces the exact spread table of §4.5 (arithmetic, run 2026-11-19 22:30) |

The two sketches this study executes are **read-only inputs**. Never edit them:
- `reports/2026-11-17-pdc-atari/next_1d_task_pdc_sketch.md` (cited as "the 1-D sketch");
- `reports/2026-11-17-pdc-atari/next_pdc_multi_task_atari_sketch.md` (cited as "the Atari sketch").

Where this file resolves a gap or an inconsistency in a sketch, §11 lists it with the default applied. Where this
file and a sketch disagree and §11 does not cover it, the sketch's owner decisions hold; record the conflict in
`state/DECISIONS.md`.

---

## 0. Authority, scope and budget (non-negotiable)

**You are the only agent executing within the owner's user scope** (owner, H0). No other agent runs jobs under this
Babel account. You own the research: you plan, run, monitor, interpret and document it.

| resource | limit (standby included) | source |
|---|---|---|
| `general` GPUs (QOS `normal`) | **8** at any time | H0; account MaxTRESPU, verified 2026-11-16 22:48 (`cluster/CARD.md`) |
| `preempt` GPUs (QOS `preempt_qos`) | **24** at any time | H0; account MaxTRESPU, same check |
| CPU cores on `preempt_cpu_qos` | **30** in total at any time | A3; unchanged by A5 and H0 (the QOS itself allows 64 per user) |
| `maxlab_qos`, `maxlab_cpu_qos` | never use | A5; card |

Cluster policies that bind you (card, verified 2026-11-16):

| | `general` | `preempt` | `preempt_cpu_qos` |
|---|---|---|---|
| max / default wall time | 2 days / 6 h | 31 days / 30 min (always set `time=`) | 31 days / 30 min |
| running / submitted jobs per user | 10 / 50 | 24 / 100 | 20 / 50 |
| CPUs per job | 128 | 256 | 32 (64 per user) |
| preemptible | no | yes (requeue, same job ID, 2-min grace, USR1) | yes |

Rules:
- `ae submit` does not enforce these limits. You do. Before every submission, count this project's GPUs that are
  RUNNING or PENDING-and-not-held, per pool (`ae slurm squeue`). CPU cores that a GPU job requests with `cpus=` do
  not count against the 30.
- **Use the GPUs efficiently.** No GPU idles while a runnable job of this study waits. Pack runs on a GPU when the
  canary shows it pays (§6.3). Move pending work between pools when one has free GPUs (`ae slurm hold|update|
  release`). Hold a GPU standby only while GPU development needs it. Phase 1 is CPU work: do not hold GPUs for it,
  except under the fallback of §5.6.
- **Other projects' jobs and files.** At 2026-11-19 22:24 EST `squeue -u $USER` listed 0 jobs. If a job that is not
  in this study's ledger appears, it is not yours: never cancel, hold, update or act on it. Other directories on
  Babel (`~/ae`, `~/ae-qis`, `~/projects/` other than `pdc-study`) are not yours: never write or delete there.
- **Scope.** This study is the two programs of §5 and §6, scheduled as §0.1 says. Anything else needs the owner's go-ahead,
  for example: the exploration note's step 2 (continuous control), its reading 2 (an optimistic target), pessimism
  in Phase 2, new anchors or games.
- **Deadline (Amendment H1): both reports, with an answer to every question, by Monday 2026-11-23, 11:00 EST.**
  Do not move it. §0.1 gives the plan that fits it; where §0.1 and §1–§6 differ, §0.1 holds. Forecast against it
  at every hourly review and in both reports.

**Standing rules from the owner (verbatim; they hold throughout):**
- "never present proposed or unexecuted work as results"
- "Do not force a positive result"
- "Do not claim that the audit guarantees the absence of all errors"
- "Please do not state the report as "done" unless all jobs are done."
- "Keep my name, email address and keys out of every external request and every log."
- "The vault and the OGPO repo are read-only. Run nothing there."
- "Do not move a deadline. Do not weaken a harness guard. Do not delete anything outside this project."

### 0.1 Amendment H1 — every answer by Monday 2026-11-23, 11:00 EST

The owner set the deadline on 2026-11-19 (Amendment H1 at the end, verbatim). The sketches' full plan needs about
2–3 weeks on `general` GPUs, so H1 changes scope and order as below. Everything in this section overrides §1–§6
where they differ.

**Compute assumption.** The plan needs only the 8 `general` GPUs, run 2 per GPU (16 run slots), plus the 30 CPU
cores. Every `preempt` GPU that starts is upside: it adds breadth (settings, seeds, diagnostic networks) and removes
waiting, under the priority rule below. It cannot make one run finish sooner: a run's speed is set by its GPU.

**Run-time basis.** The sketch's arithmetic gives 6–12 h for one 100k-step run alone on a GPU; with 2 runs per GPU
each run takes about 1.3× longer (the first study measured 1.54× total throughput for 2 processes), so about 8–16 h.
These numbers are not measured. A single compiled JAX step with replay on the GPU may well beat them; the canary
(Friday afternoon) replaces them, and any gain goes to the upside list below.

**Changes.**

| id | change | replaces |
|---|---|---|
| C1 | **Final comparison at 100k agent steps per game, 3 fresh seeds (1–3): 18 runs.** | 500k steps, 5 seeds (§6.6) |
| C2 | **Work by the critical path.** The Phase 2 build starts at once, by parallel sub-agents. Phase 1 runs on the CPUs and in the hours the agent waits for GPU runs. The W1/W2 library (`pdc_wdist`) comes first, because both phases use it. Priority for the agent's own attention: the Phase 2 critical path, then Phase 1 Part A, then Part B. Gate G1 still closes Phase 1, but no longer gates the start of Phase 2. | strict Phase 1 → Phase 2 order (§5.4, §6) |
| C3 | **Diagnostic (§6.7) on the 6 grid networks of seed 0 at each anchor's selected learning rate;** 100 states per game, K = 100 rollouts. It runs Saturday–Sunday, off the critical path. | all 30 final networks, about 200 states |
| C4 | **Part B stays in scope;** built and run Saturday–Sunday. Fallback if late: N ∈ {10, 20} and 10 seeds. | — |
| C5 | **Grid: learning rate only,** 3e-5, 1e-4, 3e-4 × 6 anchors = 18 runs at 100k, seed 0. Centre values for atoms (101), quantiles (200), levels (8) and σ/bin (0.75). | the 28-run grid (§6.5) |
| C6 | **Audits 1–3 run in parallel with the canaries;** the grid needs them passed and their findings fixed. Audit 4 (end to end against BRC's published curve) becomes part of the canary check: compare the C51 canary's early curve with the published one where comparable, and record the comparison. | audits as a separate stage (§6.3 step 4) |
| C7 | **Part A: tabular stage on all five variants; small-network stage on variant C only.** | both stages on every variant (§5.2) |
| C8 | **Release each anchor's final runs as soon as its learning rate is selected.** | release after the whole grid |

**Schedule (EST).** Friday is 2026-11-20; Monday is 2026-11-23.

| milestone | due | content |
|---|---|---|
| M1 | Fri 14:00 | Phase 2 code and reference tests pass; `pdc_wdist` and Phase 1 code in tests |
| M2 | Fri 20:00 | canaries read (speed, memory, packing, checkpoint size); audits 1–3 passed; **grid released (G2.4)** |
| M3 | Fri 24:00 | report 00 Part A (tabular, all variants) drafted from results |
| M4 | Sat 04:00–12:00 | grid ends; each anchor's learning rate selected; **its final runs released at once (C8)** |
| M5 | Sun 12:00 | Phase 1 complete: Part A small-network stage (variant C), Part B, report 00 audited (**G1**) |
| M6 | Sun 24:00 | diagnostic on the 6 grid networks complete (G2.7) |
| M7 | Mon 06:00 | final runs complete (G2.6); every job's time limit ends by then |
| M8 | Mon 10:30 | report 01 complete and audited (G2.8), written as results arrive |
| M9 | **Mon 11:00** | **both reports delivered** |

Slack: about 5–15 hours, depending on the measured run speed.

**Slot arithmetic.** The grid and the final each have 18 runs; `general` gives 16 slots. Place the 2 extra runs, in
this order: on a `preempt` GPU if one is running; as a third run on a `general` GPU whose memory allows it (three
replays need about 55 GB, so an 80 GB card); otherwise they start when the first slot frees, and the forecast says
when they end. The diagnostic needs little GPU memory: run it on a `preempt` GPU if one is running, else beside the
final runs on a `general` GPU (the canary checks the memory), with its emulators on that job's CPU cores.

**Fallbacks (decided now; apply them when the trigger is met, and record it).**

| trigger | action |
|---|---|
| the canary shows a 100k run with 2 per GPU takes more than 16 h | grid at 50k steps; finals stay at 100k |
| grid not released by Sat 00:00 | grid at 50k steps |
| finals not released by Sat 18:00 | 2 seeds instead of 3 |
| Part B not started by Sun 00:00 | Part B at N ∈ {10, 20} with 10 seeds |
| finals not complete by Mon 06:00 | report the completed seeds as final and the rest as partial; say so in report 01 |

**Upside: the agent assigns spare capacity by this rule.** Whenever a `preempt` GPU starts, and at every hourly
review, give free capacity to the highest item below whose forecast ends before Mon 06:00. Record each assignment
in DECISIONS.
1. Critical-path work that waits for a `general` slot: the 2 extra grid or final runs, and the diagnostic.
2. The 10 remaining grid runs of §6.5 (51 atoms; 32 quantiles; 4 levels; σ/bin 0.5 and 1.0), only while they can
   finish before the affected anchor's selection. If they do, selection uses them, as the sketch intends.
3. Final seeds 4 and 5 for every anchor (back to the sketch's 5 seeds).
4. The diagnostic on the final networks (seeds 1–3), up to 200 states per game.
5. Spare speed on `general`: if the measured speed forecasts that the final runs reach 200k steps before Mon 06:00,
   launch them with a 200k target. The 100k readout stays the main comparison and is reported in any case; the
   longer segment is reported as an extension.

Rules for `preempt` work: write compressed replay checkpoints and requeue (§6.8); keep critical-path runs on
`general` when a `general` slot is free; never run one run in both pools; a run that cannot finish by Mon 06:00 is
reported as partial.

**What each question gets by Monday 11:00 (minimum; upside adds to it).**

| question | minimum answer |
|---|---|
| Atari: how do the six critics compare? | 6 anchors, each at its tuned learning rate, 3 seeds at 100k; IQM of HNS with stratified-bootstrap 95 % intervals; per-game wins; each anchor at the shared lr 1e-4 from the grid |
| Atari: does level k learn the k-step target? | the horizon check, logged throughout the grid and final runs |
| Atari: per-state W1/W2 | 6 grid networks (seed 0, selected lr), 100 states per game, 100 rollouts each |
| Atari: value bias and mechanism logs | logged throughout the grid and final runs |
| 1-D Part A: does each head learn its distribution? | all 5 variants in the tabular stage; the small network on variant C; the rollout check |
| 1-D Part B: does the explorer help? | measurements 1–3 (reduced to N ∈ {10, 20} and 10 seeds under the fallback) |

**Superseded by H1:** "No deadlines are set"; §1.3 Phase 2 criteria 2–4 (now C5, C1, C3); §2.2 step 8; the order in
§5 and §6 and the G1 condition "Start Phase 2 only when"; the small-network stage on D, S, G, T (§5.2); the audit
timing of §6.3 step 4; the 28-run grid (§6.5, now upside item 2); 500k steps and 5 seeds (§6.6); the diagnostic's
networks and states (§6.7, now C3 and upside item 4); the cost table of §6.9 as a plan (it remains the reference for
the full scope).

---

## 1. Objective and success criteria

### 1.1 Phase 1 — 1-D understanding (the 1-D sketch, in full)

- **Q1A (sketch §1–§7).** State by state, does each critic head learn the return distribution it is supposed to
  learn? In particular, does PDC level k learn "k random steps, then the mean value", so that the levels move from
  the mean towards the full return distribution? Heads: MSE, HL-Gauss, C51, preconditioned C51, QR, PDC (HL-Gauss
  base + C51 levels), PDC (MSE base + QR levels). Measure: exact per-state W1 and W2 against computed ground truth.
- **Q1B (sketch §8).** Does the "explorer" reading of the professor's note do anything? The explorer scores
  candidate actions by the top half of a PDC level; the exploiter scores them by the base mean.

### 1.2 Phase 2 — multi-task Atari (the Atari sketch, in full)

- **Q2.** In one multi-task agent trained on 26 Atari games, how do a classification critic (HL-Gauss),
  distributional critics (C51, QR, preconditioned C51) and pseudo-distributional critics (PDC) compare, each with its
  own tuned settings?
- With it: the PDC horizon check (does level 3 learn the 3-step target law from 1-step backups?), value-bias and
  mechanism logs, and the per-state W1/W2 diagnostic on trained networks (H1 C3: the 6 grid networks).

### 1.3 Success criteria

Phase 1 is complete when all of these hold:
1. Every planned run of Part A (§5.2) and Part B (§5.3) is complete, or recorded as cut with a reason. Coverage is
   stated as runs done / planned.
2. Every registered prediction (A1–A6, B1–B4) is marked supported, not supported or undecided, with its evidence.
3. `00 — 1d-understanding.md` holds the results, figures, interpretations, limitations and decisions. The Phase 1
   audit (§10) traced its numbers to files.
4. The W1/W2 library and the rollout-error result are ready for reuse in Phase 2.

Phase 2 is complete when all of these hold:
1. The build passed its tests, the canaries and the audits (H1 C6: audits 1–3, and audit 4 inside the canary check).
2. The learning-rate grid (18 runs, H1 C5; up to 28 under the upside rule, plus any edge runs) is complete; the
   selected settings are recorded with the tie rule applied.
3. The final runs (6 anchors × 3 seeds at 100k, H1 C1; more under the upside rule) are complete, with the per-head
   PDC evaluation.
4. The §6.7 diagnostic ran on the 6 grid networks (H1 C3), or its coverage is stated as partial with the reason.
5. `01 — multi-task-atari.md` reports every anchor and every pairwise comparison, and is audited and certified
   (§10).

---

## 2. Start-up (owner-approved; do not ask)

### 2.1 State of things at handoff (verified 2026-11-19 22:24–22:30 EST)

- Harness: `slurm-agentic-engineering/`, config present (`bin/ae paths`). The workspace was reset on 2026-11-19:
  `state/` holds only the five template files (STATE, CHECKLIST, FINDINGS, DECISIONS, IMPLEMENTATION-LOG); there is
  no `state/LEDGER.jsonl`, no `PROJECT.md`, no `log/`, `exp/`, `inv/` or `results/`. The harness is certified and
  unchanged since the first study: **this is not a first run. Do not run the self-tests.**
- Project repo: `~/Desktop/Research/pdc-study`, branch `main`, remote `git@github.com:FlightVin/pdc-study.git`
  (private). Push to `main`.
- Babel: no jobs under the account. `~/ae-pdc` (this project's `AE_REMOTE_ROOT`, 143 MB) holds the first study's 35
  result folders (prefix `pdc-`). The Babel clone `~/projects/pdc-study` is on `main` at an older commit; `ae
  submit` fetches. `/home` uses 20 GB of 100 GB.

### 2.2 Steps, in order

1. Run `bin/ae paths` from the harness directory. Confirm `config: … (present)`.
2. From the harness directory, link this file as the workspace project file (the workspace is git-ignored; this
   file stays authoritative):
   `ln -s ../reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts/project.md PROJECT.md`.
3. **Schedule the hourly review now** (§8.3), before the long reading. Do not wait for the first job.
4. Read `CLAUDE.md` → `agent.md`, `cluster/CARD.md`, this file in full, and both sketches in full. Then the
   documents of §3.
5. Fill `state/STATE.md` and `state/CHECKLIST.md` from §5 and §6. The checklist covers the full path to both
   reports: every step, test, control, audit and gate, each with its evidence and owner. Start
   `state/DECISIONS.md`, `state/IMPLEMENTATION-LOG.md` and `log/2026-11.md` (dated entries).
6. Run `ae status` and `ae slurm squeue`. Re-measure the limits once with the card's `sacctmgr`/`scontrol`
   commands and update the card's "Verified on this account" table with the date.
7. Do the start-up checks of §2.4 (CPU jobs; see §5.6 if the CPU queue stalls).
8. Start the work in the H1 order (§0.1, C2): the Phase 2 build by parallel sub-agents and `pdc_wdist` at once;
   Phase 1 on the CPUs alongside.

### 2.3 Configuration (values in `config.sh`; keep them)

| item | value |
|---|---|
| `AE_REMOTE_REPO` / `AE_BRANCH` | `'$HOME/projects/pdc-study'` / `main` |
| `AE_REMOTE_ROOT` | `'$HOME/ae-pdc'` (never use `~/ae` or any other project's root) |
| `AE_INV_PREFIX` | `pdc-inv` (tinker branches `pdc-inv/<id>`; give ids the prefixes below) |
| standby names | `ae-pdc-dbg-cpu`, `ae-pdc-dbg`, `ae-pdc-dbg-gen`; all pool sizes 0 by default |
| `AE_DBG_EXCLUDE` | `babel-p9-28,babel-u9-20,babel-v9-28,babel-s5-32,babel-x5-24,babel-x5-28,babel-n9-28,babel-x5-32` |
| `AE_DEFAULT_TIME` / `AE_HARVEST_MAX_KB` | `08:00:00` / `10240` (was `2048`; raised by owner amendment H4, 2026-11-20) |
| **expid prefixes (new)** | `p1d-` for Phase 1, `pmt-` for Phase 2. Never reuse `pdc-`: it names the first study's results. |
| `PROJ_DATA` | `/data/user_data/$USER/pdc-study` (unchanged). Write this study's data under `$PROJ_DATA/study2/` (`p1d/`, `pmt/`, `du-log/`). |

**Known contents of `PROJ_DATA`** (from the first study's records; the login node cannot see `/data/user_data`, so
the inventory is unverified): `venv/` (the first study's environment), `uv-cache/`, `uv-python/`, `probes/` (the
first study's probe-state sets) and `ckpt/<expid>/` (the first study's checkpoints). Anything else there is unknown
until a CPU job lists it.

**Environment.** Build a new uv environment `$PROJ_DATA/venv2` in a CPU job. Do not change `$PROJ_DATA/venv`.
- Start from the pins that worked in the first study: Python 3.11 (uv-managed; 3.11.17 was used),
  `numpy==1.26.4`, `jax[cuda12]==0.5.3`, `flax==0.10.4`, `optax==0.2.4`, `envpool==0.8.4`. JAX 0.4.35 failed there
  (an `nvidia.cuda_nvcc` path error).
- Add what this study needs: `scipy`, `wandb`, `ale-py` (emulator save/restore for §6.7), `matplotlib`, `pytest`.
- Use `UV_CACHE_DIR=$PROJ_DATA/uv-cache` and `UV_PYTHON_INSTALL_DIR=$PROJ_DATA/uv-python`. The first study's
  build scripts are on Babel at `~/ae-pdc/tmp/build_env*.sh` (read them as a pattern; uv is at `~/.local/bin/uv`).
- Write a tracked activation script `scripts/env_study2.sh`, modelled on `scripts_env.sh`: export `PROJ_DATA`,
  activate `venv2`, set `XLA_PYTHON_CLIENT_PREALLOCATE=false`, add `src/` to `PYTHONPATH`.
- Record the exact installed versions in `state/IMPLEMENTATION-LOG.md`.

### 2.4 Start-up checks

| check | how | status at handoff |
|---|---|---|
| no foreign jobs | `ae slurm squeue` | 0 jobs at 22:24 EST on 2026-11-19 |
| `PROJ_DATA` inventory and size | CPU job: `du -sh` of each top-level entry, file counts | unknown |
| `venv2` builds and imports | CPU job now; the GPU check (`jax.devices()` lists a GPU) waits for gate G2.0 | not built |
| W&B login | `~/.netrc` holds one `api.wandb.ai` entry (counted, not read); `WANDB_API_KEY` is unset in the login shell; the key's validity is untested | test with one short online run; never print the key |
| envpool makes all 26 games | CPU job: `envpool.make("<Game>-v5", …)` for each game of §6.1 | unknown |
| `ale-py` ROMs | CPU job: load each of the 26 ROMs | unknown |

---

## 3. Read first

| order | document | why |
|---|---|---|
| 1 | this file; both sketches (in full) | the programs |
| 2 | `reports/2026-11-17-pdc-atari/initial-pondering-on-exploration.md` | background for Part B: the two readings, "optimism over actions only", best-of-N, depth of optimism (§3, §4, §8, §9) |
| 3 | `reports/2026-11-17-pdc-atari/distributional_td_regimes.md` | when TD, QR and C51 estimate values best (predictions A6) |
| 4 | first study: `report.md` §1–§2, `addendum-2026-11-18.md`, `research-artifacts/HANDOVER.md`, `research-artifacts/pdc-spec.md`, `deviations.md` | what was found, how PDC heads were trained, the engineering pitfalls |
| 5 | `reports/2026-11-17-pdc-atari/VINEETH-TODO.md` | the owner's own to-do list; read it, do not edit it |
| 6 | PDC draft (vault, read-only): `agent-docs/pseudo_distributional_critics.pdf`, §2 and §2.1 (Definition 2.1, Lemma 2.1) | the definition of the levels |
| 7 | vault notes 08 and 09 (read-only), especially note 09 §8.8–§8.9 | the earlier small-task results and the measured policy-made spread |
| 8 | papers, as needed: BRC (arXiv:2505.23150, App. C, Table 4); Kastner et al. 2025 (PMLR v267, preconditioned C51); Rowland et al. 2023 (arXiv:2305.18388); Stop Regressing (arXiv:2403.03950, App. A for HL-Gauss); C51 (arXiv:1707.06887); QR-DQN (arXiv:1710.10044); DrQ-ε and `rliable` (arXiv:2108.13264); BBF (arXiv:2305.19452) | protocol and loss details |

Vault folder: `~/Documents/Obsidian-notes/<notes-vault>/01 — Research/RL/Distributional critics/`. The OGPO repo
(`~/Desktop/Research/OGPO`) is not needed for this study. Both are read-only; run nothing there.

---

## 4. What is already known (verified context; do not re-derive)

### 4.1 The first study (closed 2026-11-19)

Single-game Atari (Breakout, Qbert, Seaquest, Asterix), 5M frames, 3 seeds, online only; 13 critic arms; a flow actor
beside each critic. Sources: `report.md` §1, `addendum-2026-11-18.md`, `research-artifacts/HANDOVER.md`.

| finding | numbers |
|---|---|
| HL-Gauss vs MSE depends on the learning rate | 12/12 game–seed pairs at HL-Gauss's own lr; 5/12 with both at MSE's lr (addendum) |
| C51 vs MSE | C51 beat MSE in 2/12 pairs |
| PDC level loss depends on the base loss | MSE base: C51 levels lowered the score in 24/24 pairs and inflated value on every game; QR levels raised it in 21/24. HL-Gauss base: C51 levels beat QR levels in 21/24 |
| the C51-level harm acts through the shared trunk | on Breakout, stopping the level gradients at the trunk removed it (addendum A2) |
| flow actor | kept most of the critic ranking (Spearman ρ 0.70–0.98) |
| features | no single feature measurement explains the score differences; probes give correlations, not causes |
| observability | the effect on the HL-Gauss − MSE gap depends on the game (opposite on Breakout and Asterix) |

Lessons that bind this study's engineering:
- **Reference scores.** The first study's audit found a wrong Asterix human score (7,127.7, Alien's, instead of
  8,503.3). Check every human and random reference score against its cited table.
- **HL-Gauss at the support edge.** As the paper writes it, HL-Gauss is biased inward within about 3σ of the edge
  (mean 9.73 at y = 10 on a ±10 support). Hence the Atari sketch's ±8 normalisation inside ±10.
- **Learning rate.** A loss comparison at one shared learning rate can reverse at another. Hence the grid.
- **envpool.** It resets with one no-op frame (`noop_max = 1`, its minimum); otherwise its frames matched Dopamine
  preprocessing exactly or on ≥ 99.6 % of steps (`deviations.md` D3).
- **Silent CPU fallback.** `babel-u9-20` made JAX fall back to CPU without an error. Assert that a GPU device is in
  use at the start of every GPU job, and fail fast when an allocated GPU already holds more than 2 GB.
- **Queues.** `general` was full at night (5.5 h start estimate once); a `preempt_cpu_qos` job once waited over 4 h.
  CPU work then ran on a `general` GPU node with CUDA hidden (`deviations.md` E3).
- **Throughput and memory (single-game DQN; not transferable, only a scale reference).** One process of 13
  learners with 1M replay ran at about 91 agent steps/s alone on one GPU; with two processes per GPU the steady rate
  was about 68–70 per process (about 1.54× in total). Host memory: 7.3 GB per learner + 12 GB per process
  (first study `DECISIONS.md`, 2026-11-17 00:10–01:04).
- **The first study's code** is `src/pdc_initial/` (commit `cfa2d41`); its tests are not maintained. Its archived
  recipes in `research-artifacts/exp-representative/` call `python -m pdc.train_online`, the module name before the
  move to `src/pdc_initial/`; they no longer run as written. Read them for the recipe pattern only.

### 4.2 Earlier small-task results (vault note 09, read-only)

- The draft's own setting (a stochastic policy, deterministic transitions) was run under SAC and under an OGPO-style
  flow actor. No PDC cell beat the best standalone critic.
- Note 09 measured "the policy-made spread of the one-step target is at most a third of an atom spacing after the
  first few thousand steps, so the levels represent projection blur."
- "Eight copies of level 1 do as well as eight levels." In every arm the actor read the mean of one head; an explorer
  that reads the top of a level was never run.

### 4.3 Tabular literature (from `distributional_td_regimes.md`)

Each method against TD, each at its own best learning rate, tabular policy evaluation:

| setting | QR (Rowland et al. 2023) | C51 (Kastner et al. 2025) | preconditioned C51 (Kastner et al.) |
|---|---|---|---|
| everything deterministic | worse, by a lot | worse | worse |
| random transitions, fixed rewards | better | about equal (our reading of a small figure) | about equal (same) |
| Gaussian reward noise | better, more as noise grows | better (lowest error) | better |
| heavy-tailed (t₂) reward noise | better, by a lot | better | better (lowest on one transition type) |

QR and C51 were never run in the same experiment; compare each column with TD only.

### 4.4 PDC definitions and identities

- Draft Definition 2.1: Q⁰ = Q^π (the mean critic); level k is Law( r(s, a) + γ·Q^(k−1)(s′, a′) ), with
  s′ ∼ P(·|s, a) and a′ ∼ π(·|s′). Lemma 2.1 unrolls it: a level-k sample is
  r₀ + γr₁ + … + γ^(k−1) r_(k−1) + γᵏ·Q⁰(s_k, a_k).
- With deterministic transitions and the true values (exploration note §3.2): every level has mean Q⁰(s, a), and
  Var(level k) = Σ_(j=1..k) γ^(2j)·E[A(s_j, a_j)²], where A is the advantage. The spread is the policy's indecision.
- Preconditioned C51 (Kastner et al. 2025): logits θ, p = softmax(θ); plain C51 descends p − q; the preconditioned
  update descends CᵀC(p − q), with C the lower-triangular matrix of ones (Cp is the CDF). The fixed point is the same.
  Unscaled, CᵀC amplifies a mean shift about 390× at 101 atoms (about 99× at 51).
- W1/W2 on a line: W1 = ∫|F − G| dx = ∫₀¹|F⁻¹ − G⁻¹| du; W2 = (∫₀¹ (F⁻¹ − G⁻¹)² du)^½; |Δmean| ≤ W1 ≤ W2;
  W2² = Δmean² + W2²(centred) ≥ Δmean² + Δsd². W2 is infinite for t₂ rewards.

### 4.5 Exact spread of task B (arithmetic, not a run)

Recomputed 2026-11-19 22:30 with `research-artifacts/scripts/toyB_exact_spread.py`; it matches the 1-D sketch §8.6.
Task B, γ = 0.99, fixed policy "right with probability p"; median over all (state, action) pairs of
gap = (mean of the best half of level k's mass) − (mean of level k). One atom spacing at 101 atoms on [0, 1] is 0.01.

| p | N = 10: k = 1 | 2 | 4 | 8 | N = 20: k = 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.089 | 0.089 | 0.132 | 0.181 | 0.033 | 0.033 | 0.049 | 0.070 |
| 0.7 | 0.018 | 0.033 | 0.038 | 0.051 | 0.013 | 0.024 | 0.028 | 0.041 |
| 0.9 | 0.002 | 0.005 | 0.009 | 0.009 | 0.002 | 0.004 | 0.009 | 0.014 |
| 0.99 | 0.000 | 0.000 | 0.001 | 0.001 | 0.000 | 0.000 | 0.001 | 0.001 |

### 4.6 Not known at handoff

The `PROJ_DATA` inventory; whether the W&B key works; whether envpool 0.8.4 and `ale-py` load all 26 ROMs; BRC's
exact Atari protocol (Table 4 and App. C have not been read in this project; every BRC detail in the Atari sketch is
a claim until audit 3); real throughput and memory of the multi-task agent; the cost of the §6.7 diagnostic.

---

## 5. Phase 1 — 1-D understanding

Source: the 1-D sketch, all sections. Part A is sketch §1–§7. Part B is sketch §8. Run Part A first, then Part B.
All Phase 1 work is CPU work. **H1:** Phase 1 runs alongside the Phase 2 build (C2); the small-network stage covers
variant C only (C7); Phase 1 is due Sunday 2026-11-22 12:00 (M5).

### 5.1 Code

Write all code from scratch. Do not import, copy or adapt `src/pdc_initial/` or its tests (sketch §7.1); you may
read them to recall known pitfalls. Proposed layout (record the final names in DECISIONS):

| path | contents |
|---|---|
| `src/pdc_wdist/` | W1, W2 and the per-head quantile-function readers of sketch §1; exact sums over merged breakpoints. Shared with Phase 2 §6.7. |
| `src/pdc_toy1d/` | environments (chain variants D/C/S/G/T, task B, task B2), the exact ground-truth (GT) solver, level-k targets, tabular and MLP learners, explorer agents, run drivers |
| `tests/p1d/` | unit tests (§5.4 step P1.1–P1.3) |

Use NumPy for the tabular stage, vectorised over seeds and step sizes. Use JAX on CPU for the MLP stage.

### 5.2 Part A — does each head learn its distribution? (sketch §1–§7)

**Environment (sketch §2; clarifications R1–R2 in §11).**
- States 0, 1, …, 19 (N = 20). One action: move right. Leaving state 19 ends the episode. γ = 0.9.
- The delayed coin: on the move 10 → 11 (c = 10), the reward is +1 or −1 with probability ½ each (R = 1). All other
  rewards are 0. From state s ≤ 10 the coin is the (11 − s)-th reward.

| variant | change | regime (§4.3 row) |
|---|---|---|
| D | no coin; all rewards fixed (0) | deterministic |
| C | the delayed coin | randomness at a known distance |
| S | C, plus each move fails with probability 0.25: the agent stays in place with reward 0 (R1) | random transitions |
| G | C, plus Gaussian noise (sd 0.5) added to every reward (R2) | reward noise |
| T | C, plus t₂ noise (scale 0.5) added to every reward (R2) | heavy-tailed reward noise; report W1 only |

**Exact ground truth (sketch §3).**
- Full return per state: iterate η(s) ← Law( R(s) + γ·η(S′) ) on a grid with spacing Δ = 0.001 until the largest
  per-state W1 change is below 10⁻⁷. Projection adds at most Δ / (2(1 − γ)) = 0.005 to W1. D and C also have closed
  forms (point masses and two-point laws): test the solver against them.
- Grid range: wide enough that the GT mass outside it is below 10⁻⁶; for T, record the mass outside (R3).
- Check every state against 10⁶ Monte Carlo episodes. Pass rule: W1(GT, empirical) ≤ 0.005 plus three bootstrap
  standard errors of the empirical W1. Record the numbers. For T, apply the rule to both laws clipped to the grid
  range, and report the outside mass separately (R3).
- Level-k target per state (k = 1 … 8): the law of the first k rewards plus γᵏ·V(S_k). Compute it twice: with the
  true V (the definition), and with the learned base head's value (the target the level actually sees).

**Heads and targets.** One-step targets for every head, as in the first study's `pdc-spec.md` §2–§3, adapted to the
toy (d = 1 at the episode end):

| head | prediction | target (no gradient) | loss |
|---|---|---|---|
| MSE | value v(s) | r + γ(1 − d)·v̄(s′) | ½ squared error |
| HL-Gauss | probabilities on m bins | HL-Gauss encoding of r + γ(1 − d)·mean(p̄(s′)); σ = 0.75 × bin width; bin edges define the integration | cross-entropy |
| C51 | probabilities on m atoms | C51 projection of the shifted, scaled p̄(s′) | cross-entropy |
| preconditioned C51 | as C51 | as C51 | update direction c_m·CᵀC(p − q) on the logits; c_m a fixed scale per atom count (§6.2 rule) |
| QR | m quantile values | samples r + γ(1 − d)·θ̄_j(s′) | quantile Huber, κ = 1; sum over predicted quantiles, mean over target samples |
| PDC HL-Gauss/C51 | base HL-Gauss + L C51 levels | base: as HL-Gauss. Level 1: sharp two-hot of r + γ(1 − d)·mean(base target at s′). Level k ≥ 2: C51 projection of the target level k − 1 at s′, shifted and scaled | sum of all head losses, weight 1 |
| PDC MSE/QR | base MSE + L QR levels | base: as MSE. Level 1: the single sample r + γ(1 − d)·v̄⁰(s′). Level k ≥ 2: samples r + γ(1 − d)·θ̄^(k−1)_j(s′) | sum, weight 1 |

L ∈ {4, 8} for both PDC types. Default representation (R8): m = 101 atoms or bins, 200 quantiles (the Atari centre
values). The support covers every reachable return in D, C and S (the sketch's rule). In G and T returns are
unbounded, so there the support covers the GT with at most 10⁻³ mass outside (R3, R8). For HL-Gauss, leave at least
3σ between the support edge and the returns it must cover. Nine learners per variant: MSE, HL-Gauss, C51, preconditioned C51, QR, and the
two PDC types at L = 4 and L = 8.

**Two stages (sketch §4).**
1. **Tabular:** one set of outputs per state; plain SGD (on values, logits or quantile values). Targets use the
   current table (no separate target table) unless DECISIONS records otherwise (R7).
2. **Small network** (H1 C7: variant C only)**:** input s / 19; MLP with 2 hidden layers of width 64 and LayerNorm; one linear map per head;
   Adam; a target network copied every 100 updates (R7).

**Training protocol (sketch §4; R5–R7).**
- Updates draw one transition from a uniformly drawn state (tabular batch 1; MLP batch 64). About 20,000 updates;
  if the selection metric still falls by more than 5 % over the last tenth of updates, extend once to 40,000 and
  record it. *Amended (DECISIONS 2026-11-20 02:17): tabular stage 200,000 updates, one extension to 400,000, because
  the variant C pilot still fell by 7–37 % between 36,000 and 40,000 updates.*
- Step sizes: about 8 log-spaced values per head, stage and variant. If the best value is at an edge, add one value
  beyond it.
- Seeds: step size chosen on selection seeds 0–2; results reported on seeds 100–109 (10 seeds; separate from
  selection).
- Selection metric (fix in DECISIONS before the first sweep; default R5): MSE and HL-Gauss — mean over states of
  |mean error|; C51, preconditioned C51, QR — mean over states of W1 to the full-return GT; PDC — the mean over its
  heads of (base: |mean error|; level k: W1 to its own level-k target with the true V).

**Measurements (sketch §5).** Per state and head, at the end and at 10 log-spaced points during training:
- W1 and W2 to the full-return GT (W1 only for T);
- for each PDC level, W1 and W2 to its own level-k target (both versions);
- mean error, standard-deviation error, and the 10 %, 50 % and 90 % quantiles of both sides.

**Figures.** Distance against state position, one panel per variant, one line per head. A "ladder" heat map per PDC
learner: level k (rows) × state (columns), coloured by W1 to the full-return GT; a second one coloured by W1 to the
own level-k target.

**Rollout check (sketch §3).** Per state, estimate the return law from K = 100 Monte Carlo rollouts and compute its
W1 and W2 to the exact GT. This measures the estimation error that Phase 2 §6.7 will carry. Optional: K ∈ {25, 400}
to show the 1/√K scaling.

**Predictions (sketch §6, registered before any run; A5 as reconciled in R4).**

| id | prediction |
|---|---|
| A1 | Each PDC level matches its own level-k target at every state (small W1). |
| A2 | Variant C, against the full return: level k is exact at states s ≥ 11 − k, and is a point mass at the mean farther left, where W1 = γ^(10 − s). The ladder shows a diagonal edge; the distance falls as k grows. |
| A3 | The HL-Gauss base is right in the mean everywhere; its shape has a floor set by σ. |
| A4 | MSE is right in the mean; its W1 to the GT equals the mean absolute deviation of the return. |
| A5 | Variant D: each head reaches its representation floor — W1 ≈ 0 for MSE and QR; of the order of the atom spacing for the categorical heads; the σ floor for HL-Gauss (R4). |
| A6 | Variants S, G, T: each of QR, C51 and preconditioned C51, compared with MSE (the TD baseline) in mean error, matches its §4.3 cell in the nearest row (S: random transitions; G: Gaussian noise; T: t₂ noise). QR is not ranked against C51: the literature never compared them directly (R11). |

**Optional controls (only after the required runs; decide and record).**
- Sketch §7 item 4: a control version with two paths of equal mean, one through the coin and one safe, and a
  greedy agent.
- PDC with a 3-step base (mirrors Phase 2's base) on variant C, to show whether the base horizon changes what the
  levels learn.

**Run count (required, H1):** 9 learners × (8 step sizes × 3 selection seeds + 10 reporting seeds) = 306 runs per
variant and stage; tabular on 5 variants + small network on variant C = 6 × 306 = 1,836 runs, each seconds to
minutes. (Both stages on every variant, the sketch's full scope, would be 3,060.)

### 5.3 Part B — does the explorer do anything? (sketch §8)

Run Part B after Part A. The owner's `VINEETH-TODO.md` lists "Review how the explorer toy tasks are sketched, later"
and "Run the toy first (1-D sketch §8, after go-ahead)". H0 directs both sketches to be executed in full; treat H0
as the go-ahead (R10). If the owner amends §8, follow the amendment.

**Tasks.**
- **B (deceptive line):** states 0 … N − 1, N ∈ {10, 20, 40}; actions left and right, each moving one state;
  states 0 and N − 1 end the episode; entering state 0 gives 0.1, entering N − 1 gives 1; start at state 2;
  γ = 0.99; step limit 4N (a truncation: keep the bootstrap, R9).
- **B2 (choice or luck):** a fork with two forced paths of m = 3 steps; safe path ends with 1; coin path ends with
  2 or 0 (B2a, equal means) or 1.8 or 0 (B2b, mean 0.9); γ = 0.99 (R9).

**Critic (all arms, tabular).** Base Q⁰: mean regression toward r + γ × (mean of the target Q⁰ over N = 4 next
actions drawn from π). Levels 1 … 8: categorical, 101 atoms on [0, 1] (B) or [0, 2] (B2); level k fitted to
r + γ × (the target level k − 1 at the N next actions, mixed with equal weight), with a C51 projection. Step size 0.1;
target tables updated every 100 steps. Policy π = softmax(Q⁰ / T), T ∈ {0.02, 0.05, 0.2}.

**Top-half mean** of a law: the mean of its best ½ of probability mass, splitting an atom at the boundary.

**Arms (each collects data; each is evaluated with the exploiter every 10 episodes over 20 episodes):**

| arm | data-collecting rule | depths |
|---|---|---|
| exploiter | best of 4 candidates from π, scored by Q⁰ | — |
| explorer, learned | best of 4, scored by the top-half mean of learned level k | k ∈ {1, 2, 4, 8} |
| explorer, oracle | best of 4, scored by the top-half mean of the **exact** level-k law for the current π and Q⁰ (list all 2ᵏ action paths) | k ∈ {1, 2, 4, 8} |
| explorer, actions only | best of 4, scored by U_k: U₀ = Q⁰; U_k fitted by mean regression to r + γ × (top-half mean of U_(k−1)(s′, ·) over π's action distribution) | k ∈ {1, 2, 4, 8} |
| ε-greedy | the exploiter with ε = 0.1 | — |
| count bonus | best of 4, scored by Q⁰ + β / √n(s, a) | β ∈ {0.01, 0.1} |

**Measurements.**
1. **Spread check (task B, fixed π = right with probability p, p ∈ {0.5, 0.7, 0.9, 0.99}).** First reproduce §4.5
   with the package's own exact solver (to 3 decimals). Then, for every state, action and k ∈ {1, 2, 4, 8}: the exact
   gap, the learned levels' W1 to the exact law, and the learned gap.
2. **Control (task B).** Every arm × N × T, 30 seeds, 2,000 episodes per run:
   - discovery time: episodes until state N − 1 is first reached (censored at 2,000);
   - commitment time: episodes from discovery until an evaluation reaches state N − 1 in at least 90 % of its
     episodes (censored);
   - final return; the explorer's gap at visited states over training.
   Report censored times with Kaplan–Meier medians or the censored share; never drop censored runs.
3. **Choice or luck (task B2a and B2b).** Level explorers (learned and oracle, R9) and the actions-only explorer at
   k ∈ {1, 2, 4}, and the exploiter; T = 0.05; 30 seeds. Report the share of episodes that take the coin path and,
   in B2b, the return lost.

**Predictions (sketch §8.7, registered).**

| id | prediction |
|---|---|
| B1 | The learned gap matches the exact gap where the exact gap exceeds one atom spacing, and collapses below it. |
| B2 | Discovery time grows sharply with N for the exploiter, ε-greedy and every explorer. No explorer is faster than the exploiter; it may be slower. The count bonus is fastest and grows slowly with N. |
| B3 | The oracle explorer commits faster than the exploiter at high T, the advantage growing with k. The learned explorer matches the oracle only where the gap exceeds the atom spacing. At low T no arm differs. |
| B4 | For k < 3 every rule splits about evenly in B2a and prefers the safe path in B2b. For k ≥ 3 the level explorer prefers the coin path in both, and loses return in B2b. The actions-only explorer behaves like the exploiter. |

**Reading the outcomes (sketch §8.8).**

| outcome | meaning | next step (needs the owner's go-ahead) |
|---|---|---|
| oracle and learned explorers both commit faster | reading 1 works in its ideal setting | a deterministic continuous-control task with a stochastic actor |
| oracle faster, learned not | the heads cannot resolve the spread | finer atoms, deeper levels, or the actions-only statistic |
| oracle not faster | reading 1 gives nothing even in its ideal setting | take the result to the professor |
| level explorer prefers the coin path for k ≥ 3 | it gambles wherever there is luck | in a random world use only the actions-only statistic |

**Run count (measurement 2):** 16 configurations (exploiter, ε-greedy, count bonus × 2, three explorer types × 4
depths) × 3 lengths × 3 temperatures × 30 seeds = 4,320 runs, each seconds to minutes. (The sketch's §8.9 estimate,
"about 6 arms × 4 depths × 3 × 3 × 30" = 6,480, gives every arm four depths; R12.) Function approximation and
continuous actions are not part of Part B.

### 5.4 Order of work and gates

| step | work | evidence that it is done |
|---|---|---|
| P1.0 | start-up checks (§2.4); `venv2`; `scripts/env_study2.sh` | IMPLEMENTATION-LOG entry with versions |
| P1.1 | `pdc_wdist` + tests: two point masses (W1 = W2 = \|a − b\|); two Gaussians (W2² = Δmean² + Δsd²); W1 against `scipy.stats.wasserstein_distance`; every head reader | pytest output pasted in CHECKLIST |
| P1.2 | environments, GT solver, level-k targets + tests: closed forms for D and C; the Monte Carlo pass rule; the §4.5 table | pytest output; GT-vs-MC table |
| P1.3 | heads and learners + tests: C51 projection conserves mass and mean (inside the support), terminal case, clipping at both ends; HL-Gauss encoded mean inside and at the edge; preconditioned direction = c_m·CᵀC(p − q); QR loss against a slow reference; each tabular head converges on variant D | pytest output |
| P1.4 | canary: one variant × all heads × 2 seeds as one CPU job | its first result file read and checked |
| P1.5 | Part A tabular: C first, then D, S, G, T (sweep, then reporting seeds) | result files; report 00 §A updated |
| P1.6 | Part A MLP stage, same order | result files; report 00 updated |
| P1.7 | rollout check | result files; report 00 updated |
| P1.8 | Part B: measurement 1, then 2, then 3 | result files; report 00 §B updated |
| P1.9 | Phase 1 audit (§10); report 00 complete; predictions marked | dated audit file; push |

**Gate G1 — Phase 1 complete** (H1: due Sunday 2026-11-22 12:00; it no longer gates the start of Phase 2). All of
these must hold:
1. P1.0–P1.9 are done; every planned run is complete or recorded as cut with its reason.
2. Report 00 states coverage, every prediction's status, interpretations and limitations, and is not marked
   "complete" while any Phase 1 job runs.
3. The Phase 1 audit file exists, and its findings are fixed and re-verified.
4. `pdc_wdist` has passing tests and is documented for reuse.
5. A dated log entry "G1 passed" lists the evidence; STATE and CHECKLIST show Phase 1 closed.

If the owner defers Part B, G1 requires Part A only; record the deferral.

### 5.5 Analysis location

Analysis and plots of harvested files may run on the laptop in a new virtual environment inside the project (the
first study's rule). Training, tests and GT computation run on Babel only.

### 5.6 Compute for Phase 1

- CPU jobs on `preempt_cpu_qos`, at most 30 cores in total. Pack many configurations into one job (for example one
  variant × all heads × all seeds, vectorised). Set `time=` with a margin and a done-predicate per phase.
- **Fallback (precedent: `deviations.md` E3).** If a CPU job has no start after 2 hours and no start estimate, run it
  on a `general` GPU allocation with `CUDA_VISIBLE_DEVICES=` empty and `JAX_PLATFORMS=cpu`, within the 8-GPU limit.
  Record it in DECISIONS.

---

## 6. Phase 2 — multi-task Atari

Source: the Atari sketch, all sections. **H1:** start the Phase 2 build at once, in parallel with Phase 1 (§0.1, C2);
the schedule and the scope changes C1, C3, C5, C6, C8 of §0.1 apply to this section.

### 6.1 Setting (fixed for every anchor)

Status: **owner** = owner decision recorded in the sketch; **sketch** = sketch text, verify in audit 3;
**default** = settle in the build brief, record in DECISIONS, check in audit 3.

| item | value | status |
|---|---|---|
| games | the 26 Atari-100k games: Alien, Amidar, Assault, Asterix, BankHeist, BattleZone, Boxing, Breakout, ChopperCommand, CrazyClimber, DemonAttack, Freeway, Frostbite, Gopher, Hero, Jamesbond, Kangaroo, Krull, KungFuMaster, MsPacman, Pong, PrivateEye, Qbert, RoadRunner, Seaquest, UpNDown | sketch ("BRC's multi-task set"); verify against BRC |
| agent | DrQ-ε + BRC, rebuilt from the BRC paper (App. C, Table 4); the sketch says BRC publishes no Atari code | sketch |
| network | Impala encoder (128, 256, 256) → 32-d learned task embedding (L2-normalised) concatenated → LayerNorm → dense 512 with LayerNorm → dueling output; encoder shared by all games | owner |
| optimiser | AdamW, weight decay 1e-4 | sketch |
| returns | 3-step for every anchor's main head, including the PDC base; PDC levels 1-step | owner |
| discount γ | 0.99 (implied by the sketch's γ⁵⁰⁰ ≈ 0.007, §7) | default (R-P4) |
| exploration | ε 1.0 → 0.01 over 5,000 agent steps per game | sketch; unit is default (R-P8) |
| augmentation | random shift (DrQ) | sketch |
| actions | full 18-action set | sketch |
| replay | 100k transitions per game | sketch |
| target network | Polyak τ = 5e-3 "every step"; default: after every gradient update (R-P15) | sketch; unit default |
| batch, UTD | 256; 2 updates per joint step of all 26 games (each transition sampled about 20 times) | sketch; batch composition default (R-P9) |
| double Q-learning | the online network chooses a′ (argmax of its mean), the target network evaluates it | owner; R-P1 |
| return normalisation | BRC App. C, Eq. 2–3: per game Ḡᵢ = the largest absolute Monte Carlo return so far; rewards scaled by 8 / Ḡᵢ (±8 inside the ±10 support); BRC's entropy term λᵢ = 0 | sketch; Ḡᵢ details default |
| reward clipping | not decided | default (build brief) |
| sticky actions | 0.25 | owner |
| LayerNorm position, critic depth, action repeat, learning starts | from the DrQ-ε reference code | default (build brief) |
| bootstrap action | fixed by the owner's double Q-learning decision; the sketch also lists it among details to settle from DrQ-ε, and the owner decision prevails (R-P16) | owner |
| step count | "100k steps" = 100k agent steps per game (400k frames) = 100k joint steps = 200k updates; 500k = 1M updates | default (R-P8) |
| evaluation | ε = 0.001, sticky actions on, at most 27,000 agent steps per episode, 10 episodes per game at fixed intervals and at the end | default |
| score | human-normalised score HNS = (score − random) / (human − random), references from the table the first study used (Badia et al. 2020; DQN Zoo uses the same values), every value checked (R-P11) | default |

### 6.2 Anchors and the written spec

| # | anchor | heads | acting head |
|---|---|---|---|
| 1 | HL-Gauss | 1 | the only head |
| 2 | C51 | 1 | the only head |
| 3 | QR | 1 | the only head |
| 4 | C51 + preconditioner (Kastner et al. 2025) | 1 | the only head |
| 5 | PDC: HL-Gauss base + C51 levels | base + L levels | base; final evaluation also acts with every head |
| 6 | PDC: MSE base + QR levels | base + L levels | base; final evaluation also acts with every head |

Owner decisions (2026-11-19): no MSE-alone anchor (the question is whether PDC helps in general; "do QR levels help
an MSE base" is not a question of this study); loss weight 1 for every head; all head gradients reach the shared
encoder; log the gradient norm of each head; levels 1-step, base 3-step. L = 8 unless the grid chooses 4.

**PDC targets** (r̃ = normalised reward; d = terminal; reconciliations R-P1, R-P2):

| head | target (no gradient) |
|---|---|
| base | y₃ = r̃₀ + γr̃₁ + γ²r̃₂ + γ³(1 − d)·mean of the target base at (s₃, a′₃), a′₃ = argmax of the online base mean at s₃; HL-Gauss encoding (anchor 5) or squared error (anchor 6) |
| level 1 | y₁ = r̃₀ + γ(1 − d)·mean of the target base at (s₁, a′₁), a′₁ = argmax of the online base mean at s₁; sharp two-hot (C51 levels) or the single sample y₁ (QR levels) |
| level k ≥ 2 | C51: projection of r̃₀ + γ(1 − d)·z under the target level k − 1 at (s₁, a′₁); QR: samples r̃₀ + γ(1 − d)·θ̄^(k−1)_j(s₁, a′₁) |

**Preconditioner scale (sketch §2; default).** One constant c_m per atom count m, fixed before the grid: c_m makes
the mean norm of c_m·CᵀC(p − q) equal the mean norm of p − q over random (p, q) pairs drawn with a fixed seed. Then
the same learning-rate grid applies.

**Before any code, write `research-artifacts/mta-spec.md`** (at most 100 lines, modelled on the first study's
`pdc-spec.md`): every head, target and loss as equations, the settings of §6.1 with their status, and every
reconciliation of §11. Every brief and audit cites it.

### 6.3 Build (sketch §4), then four audits

0. **Free storage (sketch §4 step 0).** Do it at the start of the build, not before.
   1. In a CPU job, list `$PROJ_DATA`: size and file count of every top-level entry. Record it in
      IMPLEMENTATION-LOG.
   2. Delete only the first study's checkpoints: `$PROJ_DATA/ckpt/` (R-P6). Never delete `venv/`, `venv2/`,
      `uv-cache/`, `uv-python/`, `study2/` or anything you cannot identify as a first-study checkpoint.
   3. Record the size and count deleted. Update `reports/2026-11-17-pdc-atari/research-artifacts/HANDOVER.md`,
      which says the checkpoints remain there. Commit and push.
1. **Code from scratch** in a new package (proposed `src/pdc_mta/`; record the name). JAX; one jit-compiled step
   (action selection, n-step targets, replay sampling, augmentation and both updates in `lax.scan`; no host round
   trips; donated buffers); replay on the GPU (frames stored once; about 18 GB in uint8 for 26 × 100k); 26 envpool
   pools, one per game, stepped asynchronously and overlapped with the update (envpool builds one game per pool,
   R-P3). Assert a GPU device at job start.
2. **Tests.** A slow reference implementation of every target and loss (plain code, no optimisation); the fast path
   must match it within tolerance. The preconditioned gradient equals c_m·CᵀC(p − q). Closed-form cases (a
   point-mass target). A test that K packed runs equal K single runs. A test that validates the **real generated
   configuration** of each anchor (agent.md rule). Paste the outputs into CHECKLIST.
3. **Canary:** one 1-hour run per anchor (6 runs). Measure time per update, time in environment stepping, GPU
   utilisation, GPU and host memory, total throughput at K = 1, 2, 4 packed runs, and the compressed size of one
   replay checkpoint. Read each canary's first real metric line before releasing its run family.
4. **Four audits before any grid run** (H1 C6: audits 1–3 run in parallel with the canaries; audit 4 becomes part
   of the canary check), each by a separate sub-agent that did not write the code, each written to
   `research-artifacts/audits/<date>-audit-<n>-<topic>.md`:
   1. code against `mta-spec.md` (every equation);
   2. tests: coverage, and the fast path against the reference;
   3. protocol against BRC Table 4 and the Atari-100k protocol (games, actions, sticky actions, frame skip,
      resets, evaluation, reference scores);
   4. end to end: a short C51 run against BRC's published learning curve (R-P14).
   Fix every finding and re-verify before the grid.

**Speed (sketch §8; owner requirement "as fast as possible, with no regressions").** Measure before optimising.
Take speed-ups in this order: exact speed-ups; several runs per GPU with `vmap` (only runs with the same shapes;
pays only if one run leaves the GPU partly idle; replay limits K to 2 on a 48 GB GPU unless replay moves to host
RAM); numerics-changing speed-ups (bf16 convolutions) only after an equivalence check passes (same seeds, several
games, learning curves and value estimates within the seed spread of fp32 runs). Each audit reviews every
speed-up against the regression guards.

### 6.4 Fixed before the grid (record each in DECISIONS with its computation)

1. **Tie-rule margin** (owner decision: from the seed spread of the first study). Default procedure (R-P10): from the
   first study's Step 2 runs (13 arms × 4 games × 3 seeds; distillates in Babel `~/ae-pdc/results`, tables in
   `reports/2026-11-17-pdc-atari/tables.md`), compute for each arm and seed the IQM of HNS over the 4 games; take
   each arm's standard deviation over its 3 seeds; the margin is the median of these over the 13 arms. State that
   it is a proxy from a different setting.
2. **Storage threshold** for deleting evaluated checkpoints (sketch: "for example 400 GB").
3. **W&B naming:** project `pdc-study`, groups `pmt-grid`, `pmt-final`, `pmt-canary`; run names from expid,
   anchor, setting and seed only (no personal data).
4. The selection script (IQM of HNS over 26 games, last 10 % of training return), tested on canary output.

### 6.5 Grid (sketch §5): 100k steps, 1 seed, one wave

**H1 (C5):** run the 18 learning-rate runs (first row); the other 10 runs are upside item 2 of §0.1. Release at M2
(Fri 20:00). The fallbacks of §0.1 may set the grid to 50k steps.

Centre: lr 1e-4, 101 atoms, 200 quantiles, 8 levels, HL-Gauss σ/bin 0.75. Each run changes one setting.

| setting | values | anchors | runs |
|---|---|---|---|
| lr | 3e-5, 1e-4, 3e-4 | all 6 | 18 (includes the centre) |
| atoms | 51 (vs 101) | HL-Gauss, C51, C51 + preconditioner, PDC HL-Gauss/C51 | 4 |
| quantiles | 32 (vs 200) | QR, PDC MSE/QR | 2 |
| levels | 4 (vs 8) | both PDC anchors | 2 |
| σ/bin | 0.5, 1.0 (vs 0.75) | HL-Gauss; the chosen σ also applies to the PDC base | 2 |

- 28 runs in the sketch (18 under H1), grid seed 0. Release them together on the available slots (§0.1 slot
  arithmetic). If an anchor's best lr is at an edge, add
  one lr further out for that anchor (a second, small wave).
- Selection: per anchor and setting, the value with the best selection metric, subject to the tie rule: keep the
  centre value unless another value beats it by more than the margin. Each anchor takes the best value of each
  setting; this assumes weak interactions (not tested; say so in report 01).
- Report each anchor's result at the shared lr 1e-4, read from the grid runs.

### 6.6 Final comparison (sketch §6; H1 C1: 100k steps, 3 seeds)

- **H1:** 6 anchors × 3 fresh seeds (seeds 1–3) at the selected settings, 100k steps = 18 runs, each anchor released
  as soon as its learning rate is selected (C8), all complete by Mon 06:00 (M7). Seeds 4–5 and a 200k target are
  upside items 3 and 5 of §0.1. The sketch's full scope is 5 seeds at 500k (30 runs).
- The 100k score is the main comparison and the check against BRC's published C51 scores.
- PDC anchors: evaluate the final networks once per head (acting with the base, then each level).
- **Reported metric (sketch §3 item 3):** IQM of HNS on the fresh final seeds (3 under H1) with a stratified-bootstrap 95 % interval;
  per-game win counts; each anchor's result at the shared lr 1e-4, read from the grid runs. Report every anchor and
  every pairwise comparison together; no comparison is singled out in advance (owner decision).
- At 100k steps a run takes about 8–16 h at 2 per GPU (arithmetic, §0.1), well inside the 2-day wall; runs on
  `preempt` still checkpoint and requeue (§6.8).

### 6.7 Diagnostic on the final networks (sketch §7)

**H1 (C3):** run it on the 6 grid networks of seed 0 at each anchor's selected learning rate, with 100 states per
game and K = 100, Saturday–Sunday (due M6, Sun 24:00). Extending it to the final networks and to 200 states is
upside item 4 of §0.1. Keep the grid networks' weights until it has run. The sketch's full scope follows.

Run once on the final 500k networks (all anchors, all 5 seeds).
1. **States:** per game, about 200 states visited by the greedy policy; save the emulator state and the last 4
   frames (`ale-py` `cloneState`/`restoreState`; envpool cannot do this).
2. **Equivalence first:** the `ale-py` stepping wrapper must reproduce the envpool training preprocessing. Compare
   frames on fixed action sequences (as the first study's `tools/check_preproc.py` did); record the largest
   difference.
3. **GT by rollouts:** from each state, K = 100 rollouts with the network's greedy policy (base head for PDC),
   sticky actions on, a new seed per rollout, truncated at 500 steps; record the discounted normalised return. The
   first action is the greedy one (optionally each of the 18).
4. **Predictions:** the C51/HL-Gauss histograms, the QR quantiles, every PDC head.
5. **GT for PDC level k:** the same rollouts cut after k steps, plus γᵏ × the base head's value at the state reached
   (exactly k steps, because levels use 1-step backups).
6. **Measures per state** with `pdc_wdist`: W1, W2, mean, standard deviation, the 10/50/90 % quantiles.
7. **Report:** per game and anchor, mean and spread over states: each head against the full-return GT; each PDC
   level against its own level-k GT and against the full-return GT. Level 3 learned its target well if its W1 to its
   own GT is close to level 1's W1 to its own GT. Judge HL-Gauss on its mean only. MSE-type points: W1 equals the
   mean absolute deviation. Use the Phase 1 rollout-error result to state the estimation error (about 1/√K).
8. **Cost (arithmetic, R-P7).** Under H1: 6 networks × 26 games × 100 states × 100 rollouts × 500 steps = 7.8 × 10⁸
   agent steps. Full scope: 200 × 100 × 500 = 10M agent steps per game per network; × 26 games × 30 networks
   = 7.8 × 10⁹ agent steps, plus a network forward pass per step. Measure the rate on one game and one network
   first, then forecast. Run seeds 1–2 of every anchor first, so that a complete smaller result exists early;
   then the rest. Use batched GPU inference with many CPU cores per job if the measurement favours it.
9. **Debugging:** debug the pipeline on canary or grid networks before they are deleted (R-P5), not on the first
   study's checkpoints (deleted at step 0).

### 6.8 Logging, checkpoints and storage (sketch §9; owner decisions)

**Log everything of value to W&B. This is imperative.** Checkpoints are deleted during the study, so W&B and the
harvested distillates are the permanent record. Per run: the full configuration and commit SHA; per-game training
and evaluation returns; losses and gradient norms per head and per game; value bias; the horizon check; throughput
and memory. Read the W&B key from the environment or `~/.netrc` on Babel; never write it into a recipe, a log or a
file in git. If online logging fails, set `WANDB_MODE=offline`, continue, and `wandb sync` later. Also write compact
curves to `$AE_RESULTS` at least every 10 minutes (under the 2,048 KB harvest cap), so that `ae harvest` brings a
partial run home.

**Mechanism logs (sketch §3 item 4):** per-task loss and gradient-norm spread; per-head gradient norm (PDC);
per-task value bias = predicted value − realised discounted return of the same policy, in normalised units, per
game, throughout training; task-embedding clusters. In the analysis: does any anchor's bias grow; does it differ
between games; do the games where an anchor is biased upward match the games where it scores low. Uneven or
growing bias is the condition for adding pessimism later (owner go-ahead needed), not before.

**PDC horizon check (sketch §3 item 6).** Per game, a fixed probe set of about 2,000 stored windows of L + 1 steps,
drawn once from replay. At each evaluation, keep the windows whose stored actions after the first equal the current
greedy actions; record their share. For each kept window and k ≤ L: y_k = Σ_(j<k) γʲ r̃_j + γᵏ·Q⁰_target(s_k, a_k),
with a_k the online-greedy action at s_k and r̃ at the current normalisation (R-P13). Evaluate level k's predicted
CDF at y_k (randomised for categorical levels); log per game and level the KS distance of these PIT values from
uniform and the mean of (level-k mean − y_k). This checks calibration across states; §6.7 checks shape per state.

**Checkpoints and storage.** The replay buffer (about 18 GB per run uncompressed) is the bulk; 32 concurrent replay
checkpoints would be about 590 GB, above the 500 GB of `/data/user_data`.
1. Replay checkpoints only where a run can be stopped: runs on `preempt`, and runs longer than the 2-day wall on
   `general`. Grid runs on `general` write none. Compress the frames (size measured in the canary).
2. Only the latest checkpoint per run; delete the older one once the new one is written and verified.
3. A small CPU job logs `du` of `/data/user_data/$USER` every 3 hours to `$PROJ_DATA/study2/du-log/` and a copy to
   `$AE_RESULTS`.
4. Above the threshold (§6.4), delete checkpoints of runs that are finished and evaluated.
5. Grid runs: delete their replay checkpoints once the grid's evaluation is complete. Keep the weights of the 6
   seed-0 networks at the selected learning rates until §6.7 has run (H1 C3).
6. Final runs: delete the replay checkpoints when each run ends. Keep the final network weights (small) until §6.7
   has run, if space allows; keeping them after that is desirable but not required.
7. If (compressed size × concurrent runs) would pass the threshold, cap the number of concurrent checkpointing runs.

### 6.9 Cost and scheduling (sketch §10; arithmetic, not measured — the canary replaces it)

**H1:** the plan in force is the `general`-only schedule of §0.1; this table is the reference for the sketch's full
scope.

Per run on one GPU: 6–12 h at 100k steps, 30–60 h at 500k steps.

| scenario | run slots | grid (28 runs) | final (30 runs) | total after the build |
|---|---|---|---|---|
| all GPUs (8 general + 24 preempt) | 32 | 1 wave: ~0.5 day | 1 wave: 1.5–2.5 days | ~2–3 days |
| general only, 1 run per GPU | 8 | 4 waves: 1–2 days | 4 waves: 5–10 days | ~6–12 days |
| general only, 2 runs per GPU at 1.5× throughput | 16 | 2 waves: ~0.7–1.3 days | 2 waves: ~3.3–6.7 days | ~4–8 days |

Replace this table with measured numbers after the canary. Re-forecast at every hourly review from measured
throughput and `bin/ae-capacity`.

### 6.10 Gates of Phase 2

Due times under H1 (§0.1): G2.1 by M1 (Fri 14:00); G2.2–G2.4 by M2 (Fri 20:00); G2.5 by M4 (Sat 12:00); G2.7 by M6
(Sun 24:00); G2.6 by M7 (Mon 06:00); G2.8 by M8 (Mon 10:30). G2.0 comes first, on Friday morning.

| gate | condition |
|---|---|
| G2.0 | storage step 0 done and recorded; `venv2` verified on a GPU job |
| G2.1 | `mta-spec.md` written; code and tests pass (outputs in CHECKLIST) |
| G2.2 | six canaries read; throughput, memory, packing K and checkpoint size recorded; cost table re-forecast |
| G2.3 | audits 1–3 written (H1 C6; audit 4 inside the canary check); every finding fixed and re-verified |
| G2.4 | §6.4 items fixed and recorded; grid released |
| G2.5 | grid complete (and edge wave); selection recorded |
| G2.6 | final runs complete (18 under H1, plus any upside seeds); per-head PDC evaluation done |
| G2.7 | §6.7 diagnostic complete or recorded as partial |
| G2.8 | report 01 complete, audited and certified (§10); not stated as done while any job runs |

---

## 7. Engineering and cluster conventions

- Follow `agent.md`: experiments are `exp/<expid>.sh` from `templates/exp.sh`, with a cheap done-predicate per
  phase and every variable exported; `afterany` dependencies; escape `$` in phase strings; `ae submit` pins every
  run to a commit; `ae harvest` brings distillates home; code changes on tinker branches are verified before
  `ae accept`.
- Release every new run family as one canary first; wait for its first real metric line.
- Monitor with `bin/ae-watch` as a background task (never `& disown`), re-armed after each event. Never poll jobs
  with the model. The hourly review (§8) is the only scheduled model wake-up.
- A job that checkpoints on the preemption signal must call `scontrol requeue` on that exit (pattern in
  `templates/exp.sh`); Slurm does not requeue a FAILED job by itself.
- Exclude the nodes in `AE_DBG_EXCLUDE` in every recipe. Add any node that misbehaves, with a dated card entry.
- Never write checkpoints under `$AE_RUNDIR` (`/home`): a full `/home` kills every job. Large outputs go to
  `$PROJ_DATA/study2/`.
- `/data/user_data` is visible only on compute nodes: inspect it with a CPU job.
- Run the full test suite as its own job, not on a shared standby.
- Use `ae slurm hold|update|release|cancel <jobid>` for this study's jobs only; it refuses others.

---

## 8. The hourly review (recovered from the first study; resume it now)

### 8.1 What the records show

- The first study's `PROJECT.md` §8 (in `reports/2026-11-17-pdc-atari/PROJECT.md`) defined it: a recurring review
  every hour, at most 10 minutes, its result under a dated heading in `log/2026-11.md`.
- It ran as a session cron job created at 2026-11-16 23:26 EST with schedule `7 * * * *` (minute 7 of every hour).
  Its prompt reached the session 41 times, each between minutes 22 and 30 of the hour (a prompt waits until the
  session is free), from 2026-11-17 00:22 to 2026-11-18 16:22. The owner cancelled it on 2026-11-18 at 16:48
  ("Cancel your hourly reviews."). H0 resumes it.
- The cron prompt then was, verbatim: "HOURLY REVIEW (PROJECT.md §8, amended by A3). Take at most 10 minutes. 1)
  `date`; `bin/ae status`; compare with the schedule (A3: Breakout complete for the 10:00 interim, Step 2 on all four
  games for the 14:00 interim; final report afterwards) and state the slip in minutes for each open milestone. 2)
  Reflect on direction: is the current work the highest open priority (lead game first)? Does any result change the
  plan? Any run family with wrong-looking numbers (flat curve, identical arms, out-of-range score)? Investigate
  before launching more. 3) Budget check: GPUs RUNNING + PENDING-not-held per pool (≤2 general/≤6 preempt/≤10 CPU
  cores before 01:00; ≤4/≤20/≤30 from 01:00, standby included); fix any excess; cancel duplicate copies across
  pools; renew standbys before they lapse. 4) Re-forecast each minimum and the final-report time from measured
  throughput. 5) Update state/STATE.md and state/CHECKLIST.md (evidence + owner per item). 6) Write the result under
  a dated heading in log/2026-11.md; commit and push the project repo."
- Each review was logged as `## <YYYY-MM-DD HH:MM> Hourly review <n>` with these parts: **Status** (what runs, what
  ended since the last review), **Budget** (RUNNING + PENDING-not-held per pool against the limits), **Sanity**
  (current numbers per run family and whether anything looks wrong), **Throughput** (measured steps/s), a table of
  jobs with time left, a milestone table (target, forecast, slip), and **Direction** (unchanged or changed, and the
  next actions). The CHECKLIST header was stamped "Updated <time> (review <n>)", and the STATE header "updated
  <time>".

### 8.2 The procedure for this study

Each review takes at most 10 minutes. Take the time from `date`.
1. `date`; `bin/ae status`; `ae slurm squeue`. Compare with the H1 schedule (§0.1, milestones M1–M9), the gate
   tables (§5.4, §6.10) and your last forecast. State the slip in minutes for each open milestone. Apply any §0.1
   fallback whose trigger is met, and assign spare or `preempt` capacity by the §0.1 upside rule; record both.
2. **Reflect on direction.** Is the current work the highest open priority of the current phase? Does any result so
   far change the plan? Does any run family produce numbers that look wrong (a flat curve, two arms identical, a
   value outside its possible range, a W1 below its known floor, a NaN)? Investigate a surprise before launching
   more of the same.
3. **Budget and efficiency.** GPUs RUNNING + PENDING-not-held per pool (≤ 8 `general`, ≤ 24 `preempt`), CPU cores
   on `preempt_cpu_qos` (≤ 30), standby included. Fix any excess at once. Is any GPU idle while a runnable job waits?
   Move work between pools. Cancel a duplicate copy of one run across pools. Renew standbys before they lapse.
4. **Storage (Phase 2).** Read the latest `du` log; apply §6.8 if usage passes the threshold.
5. **Re-forecast** each open gate and the completion of the current phase from measured throughput.
6. **Documents.** Update `state/STATE.md` and `state/CHECKLIST.md` (every item names its evidence and owner). If new
   evidence exists, update the current report (00 or 01): results with their source and status (final or partial),
   interpretations, limitations, decisions.
7. **Mirror and commit.** Copy `state/STATE.md`, `state/CHECKLIST.md`, `state/FINDINGS.md`, `state/DECISIONS.md`,
   `state/IMPLEMENTATION-LOG.md` and `log/*.md` into `research-artifacts/` (same file names; the log as
   `research-artifacts/log/`). Commit and push the project repo.
8. **Log** the review under `## <YYYY-MM-DD HH:MM> Hourly review <n>` in `log/<YYYY-MM>.md`, with the parts listed in
   §8.1. When nothing changed, write a short entry that says so.

### 8.3 How to keep it running

- Create it at session start as a recurring scheduled task at minute 7 of every hour (`7 * * * *`), with this prompt:

  > HOURLY REVIEW (project.md §8.2). Take at most 10 minutes. 1) `date`; `bin/ae status`; `ae slurm squeue`;
  > compare with the H1 schedule (project.md §0.1, M1–M9; deadline Mon 2026-11-23 11:00 EST), the gates and your
  > last forecast; state the slip in minutes per open milestone; apply any §0.1 fallback whose trigger is met;
  > assign spare or preempt capacity by the §0.1 upside rule; record both. 2) Reflect on
  > direction; investigate any wrong-looking numbers before launching more. 3) Budget: GPUs RUNNING +
  > PENDING-not-held ≤ 8 general / ≤ 24 preempt, CPU ≤ 30 cores on preempt_cpu_qos, standby included; no idle GPU
  > while a runnable job waits; renew standbys. 4) Phase 2: read the du log; apply the storage rules. 5) Re-forecast
  > each open gate and the phase completion. 6) Update STATE, CHECKLIST and, if there is new evidence, the current
  > report (00 or 01). 7) Mirror state and log into research-artifacts/; commit and push. 8) Log the review under a
  > dated heading "Hourly review <n>" in log/<YYYY-MM>.md.

- Scheduled tasks live in the session. At every session start, after every context compaction, and at every
  review, list the scheduled tasks; if the review is missing, create it again; never keep two copies.
- The review does not replace event-driven monitoring: keep `bin/ae-watch` armed for job events.
- Keep the review running until both reports are complete, unless the owner cancels it.

---

## 9. Documentation and persistence

| artifact | where | when |
|---|---|---|
| STATE, CHECKLIST, FINDINGS, DECISIONS, IMPLEMENTATION-LOG | `slurm-agentic-engineering/state/` (working copy); mirrored to `research-artifacts/` | continuously; mirrored at each review and each gate |
| log (reasoning, reviews, decisions in context) | `slurm-agentic-engineering/log/YYYY-MM.md`; mirrored to `research-artifacts/log/` | each review and each decision |
| experiment recipes | `slurm-agentic-engineering/exp/`; at each gate copy the recipes of that stage to `research-artifacts/exp/` | at gates |
| specs | `research-artifacts/mta-spec.md` (Phase 2); Phase 1 specs in DECISIONS or `research-artifacts/p1d-spec.md` | before code |
| audits | `research-artifacts/audits/<date>-audit-<n>-<topic>.md` | at gates |
| reports | `00 — 1d-understanding.md`, `01 — multi-task-atari.md`, figures in `figures/` beside them | at each review with new evidence |
| manifests | `p1d-manifest.csv`, `pmt-manifest.csv` beside the reports (one row per run: expid, job ID, commit, config, seed, status, resumes) | at gates |

The workspace (`slurm-agentic-engineering/`) is git-ignored scratch; anything left only there is lost. This rule is
the owner's (first study `HANDOVER.md`): keep every research artifact of the study under its `reports/` folder,
committed and pushed.

**Report rules.** Each report keeps its skeleton: status line; questions; verified context; hypotheses with status;
design; coverage (runs done / planned); results (each with its source file and final or partial); interpretation;
limitations; decisions. Add results only from harvested files. Mark predictions as predictions until tested. Report
negative results with the same weight as positive ones. State uncertainty with intervals. Do not mark a report
complete while any of its jobs runs. In report 01, present every anchor and every pairwise comparison together; do
not single out a comparison in advance; the owner reads the patterns with you.

---

## 10. Audits and certification

Follow `agent.md` "Auditing claims". An audit is due at each phase gate (G1 and G2.8), after the four build audits,
and before any report is called complete.
1. Verify each requirement against ground truth (Slurm, files on disk via a compute node, git, command output).
   Label each finding verified, claimed or unknown.
2. Recompute a sample of reported numbers with code that does not import the project's analysis code. A sub-agent
   that did not write the analysis does this.
3. Check every denominator, label, status, link, manifest row and reference score.
4. Fix in this order: correctness → critical path → missing evaluations → tracking. Re-verify each fix.
5. Write the audit to a dated file; count its rows with a script.
6. End each completed report with a certification statement: what the audit checked, what it did not, and the open
   items. Do not claim that the audit guarantees the absence of all errors.

---

## 11. Reconciliations and open settings

Each row resolves a gap or an inconsistency in a sketch. The default applies unless the owner says otherwise; record
each application in DECISIONS.

| id | source | issue | default applied |
|---|---|---|---|
| R1 | 1-D §2, variant S | the sketch says a slip "stays in place" but not what a slip pays or when the coin is paid | a slip pays 0; the coin is paid only on the actual move 10 → 11 |
| R2 | 1-D §2, G/T | "noise on every reward" | noise is added to the reward of every transition, including the coin move and slips |
| R3 | 1-D §2–§4, G and T | G and T returns are unbounded, so "the support covers every reachable return" cannot hold; the GT grid is finite | supports cover the GT with at most 10⁻³ mass outside (G) or a recorded outside mass (T); GT grid outside mass recorded; heads clip at the support; report the clipped mass; T reports W1 only; the Monte Carlo check of T uses laws clipped to the grid range |
| R4 | 1-D §6 items 3 and 5 | "every head reaches W1 ≈ 0" in D contradicts the HL-Gauss shape floor and atom placement | A5 reads "each head reaches its representation floor" |
| R5 | 1-D §4 | the step-size selection metric is not defined | §5.2 default, fixed in DECISIONS before the first sweep |
| R6 | 1-D §4 | the number of selection seeds is not given | 3 selection seeds (0–2), 10 reporting seeds (100–109) |
| R7 | 1-D §4 | batch size, target updates and convergence are not given ("a fixed number of updates") | tabular batch 1 with current-table targets; MLP batch 64, target copy every 100 updates; one extension from 20,000 to 40,000 updates if the selection metric still falls by more than 5 % over the last tenth (recorded); tabular stage amended to 200,000 → 400,000 (DECISIONS 2026-11-20 02:17) |
| R8 | 1-D §4 | atom, bin and quantile counts and the HL-Gauss width are not given; the sketch's support rule is "the support covers every reachable return" | 101 atoms/bins, 200 quantiles, HL-Gauss σ = 0.75 bin widths (the Atari centre values); the sketch's support rule for D, C and S; R3 for G and T |
| R9 | 1-D §8 | γ for B2, learned or oracle explorers in measurement 3, depth of the actions-only explorer, T in measurement 3, truncation | γ = 0.99; learned and oracle; k ∈ {1, 2, 4}; T = 0.05; truncation keeps the bootstrap |
| R10 | `VINEETH-TODO.md` | the owner's list says to review §8 later and run it after a go-ahead | H0 is the go-ahead; Part B runs after Part A; follow any owner amendment |
| R11 | 1-D §6 item 6 | "the order of MSE, QR, C51 and preconditioned C51 … follows the tabular results", but the literature compares each method with TD only, and S, G, T all contain the coin | A6 compares each method with MSE against its nearest §4.3 cell; no QR-vs-C51 order is predicted |
| R12 | 1-D §8.9 | the sketch estimates "about 6 arms × 4 depths × 3 lengths × 3 temperatures × 30 seeds" (6,480) | 4,320: depths apply only to the three explorer types (§5.3) |
| R13 | 1-D §4 | "a 2-layer MLP" | read as 2 hidden layers of width 64, each with LayerNorm |
| R-P1 | Atari §1 | "one a′ per update … used by every head" predates the 3-step base / 1-step levels decision | one a′ per bootstrap state from the online base head: a′₁ at s₁ for the levels, a′₃ at s₃ for the base |
| R-P2 | first study spec | level 1 used "the same y as the base"; the base is now 3-step | level 1 uses the 1-step y₁ (§6.2) |
| R-P3 | Atari §4 | "all 26 games stepped as one envpool batch"; envpool makes one game per pool | 26 pools stepped asynchronously |
| R-P4 | Atari §1 | γ is not stated | γ = 0.99 (implied by §7's γ⁵⁰⁰ ≈ 0.007); confirm from BRC Table 4 |
| R-P5 | Atari §4 step 0 vs §7 | step 0 deletes the first study's checkpoints; §7 suggests debugging on them | debug on canary or grid networks; the old checkpoints are not needed |
| R-P6 | Atari §4 step 0 | `$PROJ_DATA` also holds the first study's environment | delete only `$PROJ_DATA/ckpt/`, after an inventory |
| R-P7 | Atari §7 | the total diagnostic cost is not stated; the sketch says "10M emulator steps … CPU jobs" | read as 10M agent steps (200 × 100 × 500; consistent with γ⁵⁰⁰ ≈ 0.007); total 7.8 × 10⁹ agent steps (arithmetic); measure, forecast, run seeds 1–2 first; CPU jobs by default, batched GPU inference allowed if the measurement favours it (recorded) |
| R-P8 | Atari §1, §5–§6 | the unit of "steps" is not stated | agent steps per game; 100k = 200k updates at UTD 2 |
| R-P9 | Atari §1 | how a batch of 256 draws from 26 games is not stated | stratified unless BRC says otherwise: 9 transitions per game (234), plus 22 drawn from 22 games chosen at random without replacement for each batch |
| R-P10 | Atari §5 | how to turn the first study's seed spread into a margin is not stated | §6.4 item 1 |
| R-P11 | Atari §3 | reference scores for 26 games | the first study's source table; every value audited |
| R-P12 | Atari §9 | W&B: the first study's code never logged to W&B; its environment pins do not include `wandb` | install in `venv2`; test once; offline fallback with later sync |
| R-P13 | Atari §3 item 6 | sticky actions and the stored action; reward scale in y_k | equality on the stored (chosen) action; sticky actions are part of the environment; a_k online-greedy; current normalisation |
| R-P14 | Atari §4 audit 4 | which BRC curve to compare with is not stated | identify the curve in the BRC paper; if none matches a C51 run, record the substitute and why |
| R-P15 | Atari §1 | "Polyak target update τ = 5e-3 every step", while a joint step has 2 updates | after every gradient update; confirm from BRC Table 4 |
| R-P16 | Atari §1 | the bootstrap action is both fixed (double Q-learning, owner) and listed among details to settle from DrQ-ε | the owner's double Q-learning decision prevails |

---

## 12. Working method, blockers, and when to stop

**Working method.**
- Sub-agents are allowed for speed: parallel implementation, independent reviews against the specs, data
  preparation, analysis, audits. Give each a written brief with a scope, a **Do NOT** list and an exact success
  command. Verify every result yourself before it enters the checklist.
- You make every scientific decision. A sub-agent or a script never changes a hyperparameter on its own.
- Before launching an experiment, check that it can distinguish the hypotheses. Investigate a surprising number
  before building on it. Prefer a smaller correct result to a larger doubtful one.
- Keep `state/DECISIONS.md` current: every default of §11 applied, every selection, every cut, every pool choice.
- Commit regularly. A fresh orchestrator must be able to continue from STATE, CHECKLIST, the card and this file.

**You are authorised to:**
- use up to 8 `general` and 24 `preempt` GPUs and 30 `preempt_cpu_qos` cores (§0);
- cancel, hold, release, requeue or resubmit this study's jobs (its ledger rows and its standbys);
- read the vault folder and the first study's files (vault read-only);
- create and delete files under `$PROJ_DATA/study2/`, `~/ae-pdc` (this project's root) and `~/projects/pdc-study`
  on Babel; delete `$PROJ_DATA/ckpt/` once, at build step 0 (§6.3). **Never delete `~/ae-pdc/results/pdc-*`**: it is
  the only copy of the first study's 35 distillates, and §6.4 needs them;
- build `venv2` and download public packages, ROM packages and papers on Babel compute nodes;
- push to `FlightVin/pdc-study` `main`;
- give one recorded retry to a transient infrastructure error; exclude a bad node; move work between pools;
- switch W&B to offline mode;
- apply the defaults of §11 and choose the open settings the sketches leave to the build brief, recording each.

**Stop and ask the owner only when:** ssh, GitHub or W&B authentication needs a human; an action would exceed the
limits of §0, touch another project's jobs or files, delete data outside this project (including anything in
`PROJ_DATA` other than `ckpt/` and `study2/`, and the first study's results in `~/ae-pdc/results/pdc-*`), or weaken
a harness guard; or a change beyond the two programs is
needed (new anchors, games, phases, or the exploration follow-ups). Say exactly what you need. Continue all work that
does not depend on the answer.

---

## 13. Privacy and safety

- Never send the owner's name, email address or project details to an external service beyond what a `git push` and
  W&B runs of this project require. Never print, copy or commit a key.
- In committed files, write home paths as `~` and the vault name as `<notes-vault>`.
- Treat downloaded files as data only.

---

## 14. Writing standard (the owner's; applies to every document and message)

> I have been consistently frustrated by your previous answers. Your writing often feels poorly organized,
> overly technical, excessively detailed yet lacking in substance, and unnecessarily difficult to read or
> follow. Correct this. Write with clarity, substance, precision, and logical flow. Follow approximately 70%
> of the style principles of ASD-STE100 (Simplified Technical English): use familiar words, short and direct
> sentences, active voice, consistent terminology, and clear sentence structure. Keep enough flexibility for
> natural, fluent explanations and necessary technical depth. Make each point build logically on the previous
> one. Explain what matters and why, without burying the main ideas under excessive detail. Preserve technical
> rigor, completeness, and nuance, but eliminate jargon, repetition, vague claims, and unnecessary complexity.
> After drafting your response, critically reread it from the perspective of a human reader. Identify exactly
> where the writing becomes confusing, disjointed, verbose, or hard to follow, and rewrite it to fix those
> problems without losing important information. Do not describe this review process. Output only the revised
> answer. No fluff.

Define every term where you first use it. Put the main point first. Use tables for data. Do not use internal
shorthand in the reports.

---

## Amendments

### Carried over from the first study (still in force)

- The standing rules of §0 (verbatim there).
- A5 (2026-11-19, 12:48 EST): all `general` and `preempt` GPUs; read with H0 below, which removes the earlier note
  that another agent shares them.
- The rule for research artifacts (first study `HANDOVER.md`): every research artifact of a study lives in its
  `reports/` folder, committed and pushed; the harness workspace is scratch.
- Owner decisions of 2026-11-19 recorded in the two sketches (network, sticky actions, task embedding, double
  Q-learning, value-bias logging, PDC horizon, PDC losses, no MSE-alone anchor, joint reporting, tie rule, storage
  and W&B rules).

### Amendment H0 (owner, 2026-11-19, ≈22:23 EST) — this handoff, verbatim

> Create `reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts/` and, within it, write a
> comprehensive, precise `project.md` that serves as the authoritative handoff document for a new autonomous
> research agent. Model it on your existing `project.md` and preserve all relevant research context, hypotheses,
> findings, experimental history, technical infrastructure, code paths, execution procedures, and operational
> conventions. Explicitly establish that the incoming agent is **the only agent executing within my user scope**,
> with authorization to use **all available general and pre-empt GPUs**, subject to cluster policies. Instruct it to
> immediately resume your established **one-hour research review cycles**, including experiment monitoring,
> critical evaluation of evidence, adaptive research decisions, and persistent documentation. Recover the exact
> review methodology from existing records and specify how the agent should maintain it.
>
> Carefully reread `reports/2026-11-17-pdc-atari/next_1d_task_pdc_sketch.md` and
> `reports/2026-11-17-pdc-atari/next_pdc_multi_task_atari_sketch.md` **in full**, reconstruct their scientific
> reasoning and technical intentions, and cross-reference them against existing implementations, experiments, and
> results. Translate both sketches into rigorous, actionable research programs that the incoming agent must execute
> **sequentially: first 1D understanding, then multi-task Atari**. Specify concrete implementation steps,
> experiments, controls, evaluation criteria, dependencies, and transition conditions, without inventing findings.
> Create two distinct, substantive, evolving research reports under
> `reports/2026-11-19-1d-understanding-and-multi-task-atari/`, named `00 — 1d-understanding.md` and
> `01 — multi-task-atari.md`, respectively. Initialize them with verified context, hypotheses, experimental plans,
> and current status; require the agent to update them continuously with actual results, interpretations,
> limitations, and research decisions.
>
> Also create `research-artifacts/initial_prompt.md`, containing a **ready-to-use initial prompt** for the incoming
> agent, modeled on the instructions and autonomy previously given to you. It must direct the agent to study
> `project.md` and both sketches, assume full research ownership, use the authorized GPU resources efficiently,
> immediately restart hourly reviews, execute both phases in order, maintain rigorous and reproducible experiments,
> and document findings and decisions persistently. The agent should operate independently without unnecessary
> clarification, while respecting research scope and infrastructure constraints. Ensure `project.md`,
> `initial_prompt.md`, and both reports are technically accurate, mutually consistent, and sufficiently detailed for
> the agent to resume execution without relying on undocumented conversational context. **Do not fabricate
> information, overwrite the original sketches, or substitute generic summaries for precise scientific and
> operational instructions.** Verify the created files and conclude with a concise summary of their paths and any
> unresolved blockers.

**Reading applied.** The incoming agent is the only agent in the owner's scope and may use up to the account's
`general` (8) and `preempt` (24) GPU limits; the CPU limit of 30 cores (A3) is unchanged because H0 does not mention
it. The hourly review resumes at once (§8). Phase 1 (the whole 1-D sketch, Parts A and B) precedes Phase 2; gate G1
(§5.4) is the transition condition. H0 is the go-ahead for both programs; work beyond them still needs the owner.
(The order and the transition condition are superseded by H1.)

### Amendment H1 (owner, 2026-11-19, 23:05–23:10 EST) — every answer by Monday 11:00

Verbatim, in order:

> I need all tasks to be done by Monday night. What can we change?

> Now, how would you change to prioritize all answers by Monday morning 11 AM then?

> First tell me whether this plan only assumes access to general GPUs and whether we'll be faster if we get
> pre-empt, and that the agent is to figure out how to prioritize tasks then?
>
> Go ahead. Be precise yet optimistic about compute.

**Reading applied.** The deadline is Monday 2026-11-23, 11:00 EST, for both reports with an answer to every
question. The plan (§0.1) assumes only the 8 `general` GPUs; `preempt` GPUs are upside, assigned by the agent with
the §0.1 priority rule. The scope changes C1–C8 are those the orchestrator proposed and the owner approved with "Go
ahead": final runs at 100k steps with 3 seeds; the Phase 2 build in parallel with Phase 1; the diagnostic on the grid
networks; Part B kept; a learning-rate-only grid; audits in parallel with the canaries; the small-network stage on
variant C only; per-anchor release of the final runs. The schedule M1–M9 and the fallbacks of §0.1 are part of H1.
"Optimistic about compute": the measured speed and every `preempt` GPU go to the upside list, which restores the
sketches' scope step by step (full grid, 5 seeds, diagnostic on the final networks, 200k steps).

### Amendment H2 (owner, 2026-11-20, 12:39–13:25 EST) — history rewrite; Part B mechanism checks

Verbatim, in order (each answers a question the orchestrator asked):

> [force-push `main` to remove the commit containing the username] Go ahead.
>
> [the Part B mechanism checks] Tell me more about this.

> [remove all three commits, or only 1c94770?] Take a sound decision and proceed with it.
>
> [checks 1 and 3, all three, or none?] All three and state the tradeoffs and note things clearly within the report.

**Reading applied.** (1) The username is removed from all three commits that held it; history rewritten and pushed
13:25 (IMPLEMENTATION-LOG; map `research-artifacts/commit-id-map.tsv`). (2) All three Part B mechanism checks run
(lock-in, re-ranking, spurious spread and deep-level lag), designed and pre-registered in DECISIONS 2026-11-20 13:30
before any code; results go into report 00 as a new section with their tradeoffs stated, and that section gets its
own audit. The registered predictions B1–B4 and the certified sections keep their statuses. Phase 2 events keep
priority over this work.

### Amendment H3 (owner, 2026-11-20, ≈ 19:10 EST) — Part B stopped; deeper Part A

Verbatim:

> Let's not do part B of phase 1. Please mark it's relevant sections within the report as "Superseded for now".
>
> Please also diagnose and verify part A of phase 1 with finer details and lens with the extra compute you attain by
> skipping part B. Continue autonomously with precision and accuracy.

**Reading applied.** (1) Part B of Phase 1 stops. This covers the registered measurements 1–3 (done) and the H2
mechanism checks C1–C3 (not started). The two pending check jobs (p1d-b-mech 11226775, p1d-b-mech3 11226776) were
cancelled at 19:13 before they started. H3 supersedes H2 item (2). (2) In report 00, every Part B section is marked
"Superseded for now". Its text and numbers stay in place unchanged, so the work can resume; nothing is deleted.
(3) Part A gets a deeper diagnosis and verification ("finer details and lens") with the compute that Part B would
have used. The design and its predictions are fixed in DECISIONS before any run; the results go into report 00 as a
new section with their own audit; the certified Part A sections keep their statuses unless the new evidence
contradicts them, and any such change is stated where it applies. (4) Priority: the Phase 2 critical path (H1) first,
then this Part A work, then the H1 upside items.

### Amendment H4 (owner, 2026-11-20, received by 22:45 EST) — harvest cap

Verbatim (in reply to "If the final size exceeds the cap, I will compress the large files on Babel before
harvesting, without raising the cap."):

> You are allowed to raise the cap to 10MB.

**Reading applied.** The per-experiment harvest cap (`AE_HARVEST_MAX_KB`, `config.sh`) is raised from 2,048 KB to
10,240 KB (10 MB) for every experiment of this study, at 22:45. Everything else about harvests stays: only distillates
come back; checkpoints, raw arrays and environments stay on compute. The raise is a permission, not a target: jobs
keep emitting compact summaries.


### Amendment H5 (owner, 2026-11-22, received by 19:42 EST) — c51 learning-rate control, after the deadline

Verbatim (in reply to the option table "A. two seeds tonight / B. all three after the seed-5 runs"):

> Let's do "Recommendation: option B. Two seeds give a weak interval. The value-accuracy runs on the final networks are already queued.".

**Reading applied.** Run c51 at the shared learning rate 1e-4, seeds 1–3, 100k steps (`pmt-final-c51-lr1e-4-s1..s3`;
`TAG=lr1e-4 exp/make_finals.sh 100000 preempt c51 1e-4`). They take `general` slots only after the 17 diagnostics on
the final networks have slots; no running or queued work is displaced. They end after the Mon 11:00 deadline
(forecast Mon ≈ 18:00–21:00) and are reported as an addendum to report 01. Report 01 at 11:00 states that this control
is running. Purpose: resolve the learning-rate caveat of §8.1 item 2 (c51 is the only anchor at 3e-4).

### Amendment H6 (owner, 2026-11-22, received by 20:00 EST) — diagnose why recipes win or lose, before the deadline

Verbatim:

> Please prioritize runnnig diagnostics that clearly explain and test
> 1. "│ C51's distributional target gives a richer training signal."
> 2. "Level heads make poor actors (47 of 48 level-head scores are below the base). This has three likely reasons; none is tested." Focus on PDC HL C51 and not the MSE QR.
>
> Over running extra seed evaluations such that we have answers in the report due tomorrow morning. Additionally please also begin the report with a clear eludciation of how training works and what the architecture we use for each training recipe (C51, HLG, PDC, etc.) we have compared.
>
> Let's also make the following observations in the final report:
> 1. "b) pdc-mse-qr is weak because its QR levels take over the shared network:"
>
> Proceed with sound judgement to decide high yield and important experiments. You may spend some time ruminating and thinking deeply to diagnose these issues clearly, and may also start the experiments that you've suggested as the table in your previous response.
>
> The deliverable in the report must be clear diagnostics around what is occuring between different training recipes and why they are either doing well or doing poorly.

Follow-up (20:03, answer to "Cancel the 5 running extra-seed jobs?"): "Cancel all 5 (Recommended)".

**Reading applied.** (1) Extra seeds yield: seed-5 runs qr, c51-precond, c51, pdc-mse-qr and pdc-mse-qr seed 4 (in its final
evaluation) cancelled 20:03; the 15 queued final-network diagnostics held. (2) Question 1: c51 at lr 1e-4 (H5 runs,
brought forward) and a two-hot ablation (anchor 7: C51 head and CE, scalar target two-hot encoded), 3 seeds each, at the
shared lr 1e-4; plus representation measures on the final networks. (3) Question 2: an action-value diagnostic on the
pdc-hl-c51 networks (and hl, c51 for comparison): true Q(s, a) for all 18 actions by rollouts, against every head.
(4) Report 01 opens with a section on training and architecture per recipe, and states observation (b).
(5) Of the earlier table, the MSE-only anchor and the pdc-mse-qr gradient-scaling run are not started (owner: focus
on pdc-hl-c51, not MSE-QR); an HL-Gauss σ sweep is not started (no GPU left before the deadline; the two-hot ablation
is the σ → 0 limit on C51's support).

## Amendment H7 (owner, 2026-11-23 ≈ 12:45–13:00 EST): longer training and a sticky-actions-off control

Owner's words (faithful, from the conversation): "Let's just do 2 seeds" (of C51, HLG and PDC, extended for a maximum
of another 48 hours); "for the 2 free GPUs, let's do full 48 hour runs for C51 and HLG but with sticky actions off";
and, approving the plan with 30 random no-ops for the sticky-off runs: "Yes, go ahead and add an addendum to the
report once the runs complete."

Reading:
1. On the 8 general GPUs, at most 48 hours of wall time:
   - C51 (lr 1e-4), HL-Gauss (lr 1e-4) and PDC HL-Gauss + C51 (lr 1e-4), seeds 1 and 2, resumed from their 100k
     checkpoints (copied first, so the 100k checkpoints are kept), to 300k joint steps (C51 and HL-Gauss may continue
     towards 400k); evaluation every 50k; PDC per-level evaluation at the final point.
   - C51 (lr 1e-4) and HL-Gauss (lr 1e-4), seed 1, from scratch with sticky actions off and up to 30 random no-ops at
     reset, trained and evaluated in that setting, as far as 48 hours allow.
2. When the runs complete: an addendum to report 01 (readings fixed in DECISIONS before the runs).

### Amendment H7, revision (owner, 2026-11-23 ≈ 13:30 EST)
Owner's words: "Do you recall how we stated that PDC should model using gamma and not gamma^3 (which is what C51 and HLG
do)? Now instead of training the existing 100K PDC for more steps using 2 seeds over 2 general GPUs, can we instead
start only the best performing PDC HLG C51 seed in this manner and for the other general GPU start a fresh PDC run that
instead uses gamma^3? Also train all to full 48 hours and don't have caps of 34 hours - let's train how much ever we can."
Reading: resume pdc-hl-c51 seed 3 (best at 100k) with 1-step levels; start a fresh pdc-hl-c51 (seed 3) whose levels use
the 3-step window (gamma^3); all eight runs train for the full 48 h without step caps (DECISIONS 2026-11-23 13:35).

### Owner amendment — 2026-11-23 18:08 (H7, 400k cap)
"Let's do one thing - train everything until 400K final steps since the minimum within 48 hours seems to be 440K. Schedule final evals after it." Supersedes the 13:45 "no step cap" form of H7. Also: "You are explicitly authorized to delete jobs that you submit yourself."

### Owner amendment — 2026-11-25 ≈ 10:50–11:00 EST (H7, 500k, deadline Thu 09:00)
Owner: "if I give you until 9AM tomorrow morning, how many more steps can we squeeze in before the final evals?" After my estimate (450k with the PDC 400k per-head evaluation kept; 500k if stopped), the owner chose: "1 — option 2" (stop the PDC 400k per-head evaluation now; PDC to 500k) and "2 — same final step for every run". Applied: every H7 run trains to 500,000 steps with its final evaluation there (PDC: per-head); safety deadline Thu 2026-11-26 09:00 EST. Supersedes the 400k cap of 2026-11-23 18:08.
