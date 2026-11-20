# 01 — Multi-task Atari: classification, distributional and pseudo-distributional critics in one 26-game agent

**Status: build in progress** (learning core and diagnostic committed; training loop being written). No runs, no results. **Deadline (Amendment H1): complete by Monday 2026-11-23,
11:00 EST.** Under H1 the build starts at once, in parallel with Phase 1; the schedule is project.md §0.1 (M1–M9).
Initialised 2026-11-19 22:39 EST at the handoff; corrected 22:58. Phase 2 of 2 of study 2. Definition of the work:
[`research-artifacts/project.md`](research-artifacts/project.md) §6. Source sketch (read-only):
[`../2026-11-17-pdc-atari/next_pdc_multi_task_atari_sketch.md`](../2026-11-17-pdc-atari/next_pdc_multi_task_atari_sketch.md).

> **How this report is kept (project.md §8.2 step 6, §9).** Update it at every hourly review that brings new
> evidence. Add results only from harvested files or W&B runs, each with its source and the mark *final* or
> *partial*. Report every anchor and every pairwise comparison together; do not single out a comparison in advance
> (owner decision): the owner reads the patterns with you. Add every research decision to §10 with its date and
> reason. Do not mark the report complete while any Phase 2 job runs. At gate G2.8, add the audit summary and the
> certification statement (§11).

## 1. Question

In one multi-task agent trained on 26 Atari games, how do a classification critic (HL-Gauss), distributional critics
(C51, QR, preconditioned C51) and pseudo-distributional critics (PDC) compare, each with its own tuned settings?

With it:
- **Horizon check:** PDC levels are trained only on 1-step backups. Does level 3 still learn the distribution of the
  3-step target?
- **Mechanism logs:** per-task loss and gradient spread, per-head gradient norms, per-task value bias, task-embedding
  clusters.
- **Diagnostic:** on trained networks (H1: the 6 grid networks of seed 0 at the selected learning rates), state by state, W1 and W2 between each head's predicted return distribution
  and a rollout ground truth (the professor's suggestion: "W1 and W2, state-conditioned, between GT and rollouts").

## 2. Verified context

| fact | source |
|---|---|
| First study (4 games, single-game DQN, 5M frames, 3 seeds): HL-Gauss beat MSE in 12/12 game–seed pairs at its own learning rate but in 5/12 at MSE's — the loss comparison depends on the learning rate | `../2026-11-17-pdc-atari/addendum-2026-11-18.md`; `research-artifacts/HANDOVER.md` there |
| First study: on an MSE base, C51 levels lowered the score in 24/24 pairs and inflated value on every game; QR levels raised it in 21/24; on an HL-Gauss base, C51 levels beat QR levels in 21/24; on Breakout, stopping the level gradients at the trunk removed the C51 harm | same |
| HL-Gauss, as the paper writes it, is biased inward near the support edge (mean 9.73 at y = 10 on ±10); hence returns are normalised to ±8 inside ±10 | first study `research-artifacts/STATE.md`; Atari sketch §3 item 1 |
| Unscaled, the preconditioner CᵀC amplifies a mean shift about 390× at 101 atoms; hence a fixed per-atom-count scale | Atari sketch §2 |
| The first study's audit found a wrong Asterix human reference score (7,127.7 instead of 8,503.3) | first study `report.md` |
| envpool resets with one no-op frame (`noop_max = 1`, its minimum); otherwise frames matched Dopamine preprocessing exactly or on ≥ 99.6 % of steps | first study `deviations.md` D3 |
| Tabular literature (each method against TD): QR beats TD whenever targets are noisy; C51 and preconditioned C51 help under reward noise and are about equal under random transitions; all lose when nothing is noisy. Atari with sticky actions sits mostly in the "random transitions" row, with mild reward-noise effects | `../2026-11-17-pdc-atari/distributional_td_regimes.md` |
| Phase 1 results that bear on this phase (rollout estimation error; which heads learn their shapes) | `00 — 1d-understanding.md` (not available yet) |

Not verified at handoff: every BRC protocol detail (BRC App. C and Table 4 have not been read in this project; the
sketch's BRC details are claims until audit 3), envpool and `ale-py` support for all 26 games, real throughput and
memory, the W&B key's validity.

## 3. Design (full specification: project.md §6)

### 3.1 Setting (fixed for every anchor)

- **Games:** the 26 Atari-100k games (Alien, Amidar, Assault, Asterix, BankHeist, BattleZone, Boxing, Breakout,
  ChopperCommand, CrazyClimber, DemonAttack, Freeway, Frostbite, Gopher, Hero, Jamesbond, Kangaroo, Krull,
  KungFuMaster, MsPacman, Pong, PrivateEye, Qbert, RoadRunner, Seaquest, UpNDown); to be checked against BRC.
- **Agent:** DrQ-ε + BRC, rebuilt from the BRC paper. Impala encoder (128, 256, 256) → 32-d L2-normalised task
  embedding → LayerNorm → dense 512 with LayerNorm → dueling output; shared by all games.
- **Training:** AdamW (weight decay 1e-4); 3-step returns (PDC levels 1-step); γ = 0.99 (default, implied by the
  sketch); ε 1.0 → 0.01 over 5,000 steps; random-shift augmentation; 18 actions; replay 100k per game; Polyak
  τ = 5e-3; batch 256; 2 updates per joint step of all 26 games; double Q-learning; BRC return normalisation (±8
  inside ±10); sticky actions 0.25.

### 3.2 Anchors

| # | anchor | acting head |
|---|---|---|
| 1 | HL-Gauss | the only head |
| 2 | C51 | the only head |
| 3 | QR | the only head |
| 4 | C51 + preconditioner (Kastner et al. 2025), scaled to C51's gradient size | the only head |
| 5 | PDC: HL-Gauss base (3-step) + L C51 levels (1-step) | base; final evaluation also acts with every head |
| 6 | PDC: MSE base (3-step) + L QR levels (1-step) | base; final evaluation also acts with every head |

Owner decisions: no MSE-alone anchor; every head has loss weight 1 and sends gradients to the shared encoder; the
gradient norm of each head is logged.

### 3.3 Stages

| stage | content | runs |
|---|---|---|
| build | storage step 0; code from scratch with slow reference tests; written spec `research-artifacts/mta-spec.md` | — |
| canary | one 1-hour run per anchor; throughput, memory, packing, checkpoint size | 6 |
| audits | code vs spec; tests; protocol vs BRC and Atari-100k; end to end vs BRC's C51 curve | 4 audit files |
| grid (H1 C5) | 100k steps, seed 0, learning rate 3e-5 / 1e-4 / 3e-4 per anchor; centre values 101 atoms, 200 quantiles, 8 levels, σ/bin 0.75. Upside: the 10 other settings of the sketch | 18 (+ edge runs; up to 28) |
| final (H1 C1, C8) | 100k steps, 6 anchors × 3 fresh seeds, each anchor released when its lr is selected, per-head PDC evaluation. Upside: seeds 4–5, a 200k target | 18 (up to 30) |
| diagnostic (H1 C3) | the 6 grid networks of seed 0 at the selected lr; 100 states per game, 100 rollouts each; W1/W2 per state for every head. Upside: final networks, 200 states | 6 networks × 26 games |

**Selection:** IQM of human-normalised score over 26 games, from the training return of the last 10 %. Tie rule:
keep the centre value unless another beats it by more than a margin fixed before the grid.
**Reporting:** IQM on the final seeds (3 under H1) with a stratified-bootstrap 95 % interval; per-game win counts; each
anchor's result at the shared lr 1e-4 from the grid.

## 4. Hypotheses and expectations

The owner decided not to single out any comparison in advance: every anchor and every pairwise comparison is
reported together. The sketch frames the following as questions with reading rules, not as directional predictions.
The analysis answers each one.

| id | question or rule (sketch wording) | source | status |
|---|---|---|---|
| Q-E1 | How distributional is each PDC level? Its W1 to the full-return GT is "expected to fall as k grows". | sketch §7 item 6 | open |
| Q-E2 | Does level k learn the k-step target law although it is trained only on 1-step backups? Reading rules: PIT values near uniform (horizon check); "Read level 3 well if its W1 to its own GT is close to level 1's W1 to its own GT". | sketch §3 item 6, §7 item 6 | open |
| Q-E3 | Value bias: does any anchor's bias grow, does it differ between games, and do the games with upward bias match the games with low scores? Rule: uneven or growing bias is the condition for adding pessimism later, not before. | sketch §3 item 4 | open |

An identity used as a check, not a hypothesis: for a point prediction (anchor 6's base), W1 to the GT equals the mean
absolute deviation of the returns around the predicted value.

The agent may register further predictions in `state/DECISIONS.md` (mirrored to `research-artifacts/DECISIONS.md` at
each review) before the first grid result. They do not change what is reported.

Carried-over observations from the first study (context, not predictions). That setting differs: single-game DQN on
4 games, 1-step targets, 4-level PDCs on both MSE and HL-Gauss bases, no task embedding. There, the HL-Gauss advantage
depended on the learning rate; C51 levels harmed an MSE base through the trunk; QR levels helped an MSE base; on an
HL-Gauss base, C51 levels beat QR levels.

## 5. Plan and status

| gate | condition | status |
|---|---|---|
| G1 | Phase 1 complete (`00 — 1d-understanding.md`); no longer gates this phase (H1) | not passed |
| G2.0 | storage step 0 done; `venv2` verified on a GPU job | not started |
| G2.1 | `mta-spec.md`; code and tests pass | not started |
| G2.2 | six canaries read; throughput, memory, packing, checkpoint size recorded | not started |
| G2.3 | audits 1–3 written, in parallel with the canaries (H1 C6; audit 4 inside the canary check); findings fixed | not started |
| G2.4 | tie-rule margin, storage threshold, W&B naming, selection script fixed; grid released | not started |
| G2.5 | grid complete; selection recorded | not started |
| G2.6 | final runs complete (18 under H1); per-head PDC evaluation | not started |
| G2.7 | diagnostic complete or recorded as partial | not started |
| G2.8 | report complete, audited, certified | not started |

**H1 due times:** G2.1 Fri 14:00 (M1); G2.2–G2.4 and grid release Fri 20:00 (M2); grid ends and selection
Sat 04:00–12:00 (M4); diagnostic Sun 24:00 (M6); finals Mon 06:00 (M7); report Mon 10:30 (M8); delivery Mon 11:00.

**Coverage (runs done / planned, H1 minimum):** canary 0 / 6; grid 0 / 18 (+ edge runs); final 0 / 18; diagnostic
0 / 6 networks × 26 games.

**Forecast (arithmetic, not measured; the canary replaces it).** One 100k-step run takes 6–12 h alone on a GPU
and about 8–16 h with 2 runs per GPU. The H1 plan needs only the 8 `general` GPUs (16 run slots): one grid wave
(Fri 20:00 → Sat 04:00–12:00) and one final wave (Sat → Sun night), with 5–15 h of slack before Mon 11:00. Every
`preempt` GPU that starts adds breadth by the upside rule of project.md §0.1: full grid, seeds 4–5, the diagnostic
on the final networks, a 200k target. The reduced diagnostic is 7.8 × 10⁸ agent steps of rollouts (rate unmeasured).

## 6. Results — build, canaries and audits

No results yet.

## 7. Results — grid and selection

No results yet.

## 8. Results — final comparison (H1: 100k steps, 3 seeds; more under the upside rule)

No results yet.

### 8.1 Scores (IQM with intervals; per-game wins; 100k readout)
No results yet.

### 8.2 PDC per-head evaluation
No results yet.

### 8.3 Mechanism logs (value bias, gradient norms, task embeddings)
No results yet.

### 8.4 Horizon check
No results yet.

## 9. Results — diagnostic on trained networks (W1/W2 per state)

No results yet.

## 10. Interpretation, limitations and decisions

### 10.1 Interpretation
None yet.

### 10.2 Limitations (known before any run)

- Under H1 the final comparison is at 100k steps with 3 seeds (the sketch: 500k, 5 seeds), unless the upside rule
  restores seeds or steps. Intervals are wider, and nothing is learned about longer training.
- Under H1 only the learning rate is tuned (unless the upside rule adds the other settings); atoms, quantiles, levels
  and σ keep their centre values.
- Under H1 the diagnostic uses one network per anchor (the grid's seed 0 at the selected lr), not the final seeds.
- The grid uses 1 seed per point and changes one setting at a time; it assumes weak interactions between settings.
- The tie-rule margin comes from the first study's seed spread, a different setting.
- The BRC agent is rebuilt from the paper without its Atari code. Sticky actions (owner decision) may differ from
  BRC's protocol; comparisons with BRC's published scores are then approximate.
- There is no MSE-alone anchor (owner decision), so the effect of QR levels on an MSE base is not isolated.
- The diagnostic's GT comes from 100 rollouts per state (error about 1/√K), truncated at 500 steps (γ⁵⁰⁰ ≈ 0.007),
  under the network's own greedy policy. HL-Gauss is judged on its mean only.
- Checkpoints are deleted during the study; the permanent record is W&B plus the harvested distillates.

### 10.3 Decisions and changes

| date (EST) | decision or change | reason |
|---|---|---|
| 2026-11-19 22:58 | Report initialised at the handoff; defaults R-P1–R-P16 of project.md §11 apply until changed here | owner instruction H0 |
| 2026-11-19 23:14 | Amendment H1: deadline Monday 11:00; build in parallel with Phase 1; learning-rate grid (18), finals at 100k × 3 seeds, diagnostic on the 6 grid networks; `preempt` GPUs and spare speed go to the upside list | owner instruction H1 (project.md §0.1) |
| 2026-11-20 00:34 | Measured update cost (L40S, shared GPU, upper bounds): 178–192 ms for anchors 1–4, 333 ms for anchor 5, 510 ms for anchor 6, i.e. ≈ 10 / 18.5 / 28 h per 100k-step run; the network is compute-bound, so packing runs on one GPU will not help. H1 fallback applied provisionally: grid at 50k steps, finals at 100k (the canary confirms). TF32 kept; bf16 not adopted | DECISIONS 00:34 |
| 2026-11-19 23:42 | Tie-rule margin 0.0087 HNS (first-study Step 2 seed spread); storage threshold 400 GB | DECISIONS 23:42 |

## 11. Audit and certification

Not yet audited. At gate G2.8: write the audit (project.md §10), summarise it here, and end with the certification
statement: what the audit checked, what it did not, and the open items. The audit does not guarantee the absence of
all errors.
