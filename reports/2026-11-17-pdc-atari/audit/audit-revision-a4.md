# Audit of the A4 revision of report.md

Purpose: check every part of `report.md` that the A4 revision changed against ground truth. The changed parts are §2.1,
§5.1, the captions and explanations of Figures 1–6, the figure numbering, the header, and one reference in
`deviations.md`. The baseline is the committed version (HEAD, c61ce94). Date: 2026-11-18.

Method: `audit_revision_a4.py` (this folder) reads the code and the analysis script as text, imports nothing from
`analysis/` or `audit/`, and re-reads the 156 Step 2 scores from the harvested `curves.json` files. It recomputes
HNS, IQM, optimality gap, a stratified bootstrap and every Figure 4 pair. It compares the environment facts with
`results/pdc-task-frames/facts.json`. The auditor viewed the figure images. External reference: Badia et al. (2020),
Agent57, appendix H.4 (read from arXiv 2003.13350); DQN Zoo `atari_data.py` gives the same values.

Run: `.venv-analysis/bin/python reports/2026-11-17-pdc-atari/audit/audit_revision_a4.py [--md]`.

## Result

The script counts **104 items: 92 match, 6 mismatch, 6 cannot verify.**
`numbers.json` is unchanged, and every removed report line is a header line or a caption. The revision changed no
result. One pre-existing error in the reference scores now appears in the new §2.1 table (item 1 below).

## Mismatches

| # | report says | correct value | effect |
|---|---|---|---|
| 1 | Asterix human score 7,127.7 (§2.1 table; `analysis/analyze.py` HUMAN) | 8,503.3 (Badia et al. 2020, H.4). 7,127.7 is Alien's human score. | Every Asterix HNS is 20 % too large (factor 1.199). Best Asterix mean HNS 0.22 → 0.185. Figure 4 ratio "24 to 40" → 28 to 40. Aggregate IQM range 0.021–0.161 → 0.019–0.143; 2 of 13 arms change IQM rank; the top 4 stay. Pair signs and counts do not change. The error predates the revision. |
| 2 | HL-Gauss: "51 probabilities, as above" (on −10, −9.6, …, +10); Figure 2: "fixed points −10 … +10" for twohot, hlgauss, c51 | HL-Gauss uses 51 bins with edges −10 … +10 and centres −9.804, −9.412, …, +9.804 (`pdc/losses.py`; spec O1) | Wording only. |
| 3 | Figure 1 caption: "(the frames the network actually received)" | The frames come from the training environment code under a random policy. No trained network received them. | Wording only. Say "the input exactly as the network receives it". |
| 4 | §5.1 omits "Breakout's ball speed-up is shown only through motion" | Present in `pomdp-analysis.md` item 4 | One hidden quantity is lost. |
| 5 | §5.1 omits the source of the prediction (vault note 13 §7, §7.1 case 2) | Present in `pomdp-analysis.md` | The argument now has no source. |
| 6 | §5.1 P-a: test "probes; the RAM probe failed, so hidden emulator state was not measured" | The old P-a named its F2 targets: the executed action and future life loss. The executed-action probe ran but was set aside as biased (FINDINGS line 81). The life-loss probe is reported in §5.2. | The reason for "not tested directly" is incomplete. |

## Cannot verify

- Action names for all four games (items 2, 7, 12, 17). `facts.json` has no names (`NamespaceNotFound`). The names
  agree with the ALE minimal action sets as the auditor knows them, and the counts (4, 6, 18, 9) match the environment.
- "Breakout's top rows give 7 points". Random play never reached them (largest reward 4).
- "The reference scores are those of Mnih et al. (2015)". The Nature DQN table was not available. As the auditor
  recalls it, its human scores differ for Breakout (31.8) and Seaquest (20,182). Cite Badia et al. (2020) only.

## Objections

1. **IQM explanation.** For all 13 arms, the 3 runs that the IQM drops at the top are the 3 Breakout runs. The IQM
   therefore ranks arms on Qbert, Seaquest and Asterix only. Tell the reader this, because §3 says that Breakout dominates the aggregate.
2. **"Overlapping bars mean the data do not separate the arms."** This is too strong. Overlapping marginal intervals do
   not rule out a consistent paired difference. Write "do not clearly separate".
3. **"Close to the published random scores."** Seaquest (91 vs 68.4) is 34 % higher and Asterix (271 vs 210) is 29 %
   higher. Write "in the same range; the published scores use a different protocol".
4. **Figure 4: "Dot colour shows the pooled choice."** Rows 1–3 pool two choices; the colour shows one of them (level loss
   in row 1, base loss in rows 2–3). Name the coloured choice per row.
5. **"Training (the same for every arm …)"** is followed by learning rates that differ by arm. Write "the same for
   every arm except the learning rate".
6. **P-c "Asterix agrees on training return".** The prediction was that the HL-Gauss lead disappears. On Asterix it
   reverses (−175.9, MSE ahead in 3 of 3 seeds), and the evaluation read does not confirm it. "Agrees" overstates; say
   what happened.
7. **"Written before any Step 2 result."** Supported: the log says "No results yet" at 00:22, and the first Step 2
   numbers appear at 01:22. But the Breakout Step 2 job 11182546 started at 00:23:34, 9 minutes before the commit
   (00:32:26). The old file's own header says 00:40. Write "before any Step 2 result was seen".
8. **Packing.** "Two processes per GPU" holds for 7 of 8 Step 2 jobs; `pdc-s2-asterix-c` ran one process.
9. **Header word count.** The script counts 3,008 words outside tables (2,921 without headings). "About 3,000" is closer.
10. **Unlisted figure change.** `fig3_factors_passenger.png` was also redrawn. The report does not use it, so no
    reader is affected.

## Item table

| # | item | report says | ground truth | verdict |
|---|---|---|---|---|
| 1 | 2.1 Breakout action count | 4 | 4 | match |
| 2 | 2.1 Breakout action names | 4: no-op, fire (launch the ball), right, left | facts.json names 'unavailable: NamespaceNotFound'; plausible for the ALE minimal set of 4 and consistent with the count | cannot verify |
| 3 | 2.1 Breakout lives | 5 | 5 | match |
| 4 | 2.1 Breakout reward values per agent step (count) | 1 (173), 4 (2) | 1 (173), 4 (2) | match |
| 5 | 2.1 Breakout random-play episode length, score | 214 steps, 2 points | 214.1 steps, 1.94 points over 93 episodes | match |
| 6 | 2.1 Qbert action count | 6 | 6 | match |
| 7 | 2.1 Qbert action names | 6: no-op, fire, up, right, left, down | facts.json names 'unavailable: NamespaceNotFound'; plausible for the ALE minimal set of 6 and consistent with the count | cannot verify |
| 8 | 2.1 Qbert lives | 4 | 4 | match |
| 9 | 2.1 Qbert reward values per agent step (count) | 25 (340), 300 (4), 325 (2) | 25 (340), 300 (4), 325 (2) | match |
| 10 | 2.1 Qbert random-play episode length, score | 334 steps, 174 points | 333.7 steps, 174.15 points over 59 episodes | match |
| 11 | 2.1 Seaquest action count | 18 | 18 | match |
| 12 | 2.1 Seaquest action names | 18: no-op, fire, 8 directions, and the 8 directions with fire | facts.json names 'unavailable: NamespaceNotFound'; plausible for the ALE minimal set of 18 and consistent with the count | cannot verify |
| 13 | 2.1 Seaquest lives | 4 | 4 | match |
| 14 | 2.1 Seaquest reward values per agent step (count) | 20 (166) | 20 (166) | match |
| 15 | 2.1 Seaquest random-play episode length, score | 556 steps, 91 points | 555.6 steps, 91.43 points over 35 episodes | match |
| 16 | 2.1 Asterix action count | 9 | 9 | match |
| 17 | 2.1 Asterix action names | 9: no-op and 8 directions | facts.json names 'unavailable: NamespaceNotFound'; plausible for the ALE minimal set of 9 and consistent with the count | cannot verify |
| 18 | 2.1 Asterix lives | 3 | 3 | match |
| 19 | 2.1 Asterix reward values per agent step (count) | 50 (394), 100 (1) | 50 (394), 100 (1) | match |
| 20 | 2.1 Asterix random-play episode length, score | 274 steps, 271 points | 273.8 steps, 270.55 points over 73 episodes | match |
| 21 | 2.1 random play: 20,000 agent steps per game | 20,000 | {'Breakout': 20000, 'Qbert': 20000, 'Seaquest': 20000, 'Asterix': 20000} | match |
| 22 | 2.1 random-play means 'close to' the published random scores | close to 1.7, 163.9, 68.4, 210.0 | measured Breakout 1.9 (1.14x), Qbert 174.2 (1.06x), Seaquest 91.4 (1.34x), Asterix 270.5 (1.29x); Seaquest and Asterix are 29-34 % higher (different protocol); 'close' is loose | match |
| 23 | 2.1 Breakout top rows give 7 points | 7 points | not observed in random play (max 4); a known ALE fact, also in the 00:32 analysis | cannot verify |
| 24 | Figure 1 shows agent step 100, no episode ended before it | agent step 100 of a random-policy episode | {'Breakout': (100, False), 'Qbert': (100, False), 'Seaquest': (100, False), 'Asterix': (100, False)} | match |
| 25 | Figure 1 colour screen and 4 gray 84x84 frames; colour twin matches the training frame | colour screen + four gray 84x84 frames | shapes ok=True; twin gray corr 0.992, 0.974, 0.993, 0.975; pixels changed oldest->newest {'Breakout': 14, 'Qbert': 10, 'Seaquest': 166, 'Asterix': 93} | match |
| 26 | 2.1 gray 84x84, max of two frames, frame skip 4 | gray 84x84; max of last two emulator frames; skip 4 | gray_scale=True, img 84x84, frame_skip=4; max-pool is envpool's default (envs.py docstring, spec §4) | match |
| 27 | 2.1 stack 4, zero frames at episode start | four most recent frames; missing frames are zeros | Envs(stack=4) and _start(): obs[i] = 0, newest slot = first frame | match |
| 28 | 2.1 sticky actions 0.25 per emulator frame | 0.25 at each emulator frame | repeat_action_probability=float(sticky), default sticky=0.25 (ALE v5 applies it per emulator frame) | match |
| 29 | 2.1 episode: last life, 27,000 agent steps = 108,000 frames = 30 min | 27,000 steps, 108,000 frames, 30 min | MAX_EP_STEPS=27000, episodic_life=False; 27000*4=108000; /60 fps = 30 min | match |
| 30 | 2.1 reward clipped to [-1, 1] for learning; scores unclipped | clipped for learning; scores raw | train_online writes np.clip(rew, -1, 1) to replay; reward_clip=False in env; ep_ret sums raw reward | match |
| 31 | 2.1 discount | γ = 0.99 | 0.99 | match |
| 32 | 2.1/Fig 2 trunk: 3 conv + dense 512; diagram sizes 21, 11, 11, 7,744 | conv 32·8/4, 64·4/2, 64·3/1, dense 512 | nets.py convs [('32', '8', '4'), ('64', '4', '2'), ('64', '3', '1')], dense 512, SAME padding -> 21, 11, 11, flatten 7744 | match |
| 33 | 2.1 two-hot/C51 support | 51 points −10, −9.6, …, +10 | 51 atoms -10, -9.6 … 10 | match |
| 34 | 2.1 HL-Gauss support 'as above' (and Fig 2: 'fixed points −10 … +10') | 51 probabilities on −10, −9.6, …, +10 | 51 bins with centres -9.804, -9.412 … 9.804 (edges −10 … +10; spec O1) | mismatch |
| 35 | 2.1 HL-Gauss sigma | σ = 0.75 bin widths | HL_SIGMA = 0.75 * (VMAX-VMIN)/NATOMS | match |
| 36 | 2.1 QR head and loss | 200 quantiles; Huber κ = 1; 200 target samples | NQUANT=200, KAPPA=1.0; targets r + disc*θ̄ (200 samples) in learner.td_loss | match |
| 37 | 2.1 C51 loss | CE to next-state distribution scaled by γ, shifted by r, projected | c51_target = project(r + disc * ATOMS, p_next) | match |
| 38 | 2.1 PDC levels | level 1 fitted to the base's target; higher levels to the level below | learner: level 1 = twohot(y) (C51) or sample y (QR); level k from target level k−1 | match |
| 39 | 2.1 acting rule; rand draws among base + 4 levels per episode | mean of acting head; draw at each episode start | head_means; heads[i] = hrng.integers(0, H) at each done; spec §3 'U{base, L1..L4}' | match |
| 40 | 2.1 learning rates | 6.25e-5 MSE bases; 2.5e-4 HL-Gauss, two-hot, C51; 5e-5 QR | TB1=6.25e-05, TB2=0.00025, QR1=5e-05; standalone mapping ok=True; PDC by base ok=True | match |
| 41 | 2.1 ε schedule | 1.0 for 20,000 steps, linear to 0.01 at 270,000 | eps(0)=1.000, eps(20000)=1.000, eps(145000)=0.505, eps(270000)=0.010, eps(1e6)=0.010 | match |
| 42 | 2.1 replay 1,000,000; learning starts 20,000; update every 4 steps, batch 32; target every 8,000 | 1M; 20k; every 4, batch 32; target 8,000 | capacity default 1_000_000 (overrides in Step 2 recipes: 0); warmup 20000; 't % 4 == 0' and sample_idx(32); 't % 8000 == 0' sync | match |
| 43 | 2.1 run length | 1.25M agent steps (5M frames), 1/40 of 200M | frames default 5e6, T = frames // 4 = 1250000; 5/200 = 1/40 | match |
| 44 | 2.1 packing | 13 arms of one seed per process, two processes per GPU | 12 Step 2 processes, (arms, seeds) per process {(13, 1): 12}; processes per 1-GPU job {2: 7, 1: 1} (pdc-s2-asterix-c ran one; three jobs paired a Step 2 process with another study process) | match |
| 45 | 2.1 pairing by seed | same environment random stream per seed | envs.py: env seed = ENV_SEED0 + s in every pool; train_online shares exploration draws per seed | match |
| 46 | 2.1 score = training return of episodes in the last 10 % (ε 0.01) | last 10 %, ε = 0.01 | score_last10 = mean return of episodes ending after 0.9 T; ε = 0.01 from step 270,000 | match |
| 47 | 2.1 evaluation read: 5 episodes, ε 0.001 | 5 episodes, ε = 0.001 | run_eval: rng.random(n) < 0.001; 5 episodes (D11: 5 of 852 reads have 3-4) | match |
| 48 | 2.1 HNS table equals analyze.py | random [1.7, 163.9, 68.4, 210.0], human [30.5, 13455.0, 42054.7, 7127.7] | analyze.py random [1.7, 163.9, 68.4, 210.0], human [30.5, 13455.0, 42054.7, 7127.7] | match |
| 49 | 2.1 HNS reference Breakout vs Badia et al. 2020 (H.4) | random 1.7, human 30.5 | random 1.7, human 30.5 | match |
| 50 | 2.1 HNS reference Qbert vs Badia et al. 2020 (H.4) | random 163.9, human 13455.0 | random 163.9, human 13455.0 | match |
| 51 | 2.1 HNS reference Seaquest vs Badia et al. 2020 (H.4) | random 68.4, human 42054.7 | random 68.4, human 42054.7 | match |
| 52 | 2.1 HNS reference Asterix vs Badia et al. 2020 (H.4) | random 210.0, human 7127.7 | random 210.0, human 8503.3 (7127.7 is Alien's human score) | mismatch |
| 53 | 2.1 'reference scores are those of Mnih et al. (2015)' | Mnih et al. 2015 values | not checkable here; Badia's human values for Breakout (30.5) and Seaquest (42,054.7) are not the Nature DQN table values as the auditor recalls them (31.8, 20,182) | cannot verify |
| 54 | Step 2 scores re-read from curves.json | 156 runs | 156 (game, arm, seed) scores | match |
| 55 | 2.1 best mean HNS Qbert, Seaquest, Asterix | 0.11, 0.05, 0.22 | 0.112, 0.054, 0.221 | match |
| 56 | 2.1 Breakout arms above human; best | 8 of 13; best 2.19 | 8 of 13; best 2.189 | match |
| 57 | 2.1 score scales | Breakout tens of points; Seaquest hundreds to thousands | Breakout arm means up to 64.7; Seaquest arm means 191-2317 | match |
| 58 | Fig 3: IQM = mean of the middle 6 of 12 HNS; OG = mean of max(0, 1 − HNS) | definitions | recomputed from curves.json; max /Δ/ vs numbers.json IQM 0.0e+00, OG 2.2e-16; rliable aggregate_iqm = trim_mean(0.25), aggregate_optimality_gap = 1 − mean(min(x, 1)) | match |
| 59 | Fig 3: stratified bootstrap, 2,000 resamples, middle 95 % | redraw 3 seeds per game 2,000 times | analyze.py reps=2000, rliable StratifiedBootstrap resamples runs within each task, method 'percentile'; own bootstrap (other RNG) reproduces the IQM intervals within 0.001 HNS | match |
| 60 | Fig 4 pair counts | 12 per game for base loss (and level loss, head); 6 for the last two rows | {'base loss': 12, 'level loss': 12, 'acting head': 12, 'levels on MSE base': 6, 'levels on HL base': 6} | match |
| 61 | Fig 4 plotted means, counts and intervals vs numbers.json dqn_factors | per-row labels and means | recomputed means max /Δ/ 0.0e+00; n_pairs and n_pos equal, mean inside its interval: True | match |
| 62 | Fig 4 colour meaning | colour shows the pooled choice; MSE base blue, HL-Gauss base orange | rows 2-3 coloured by base (#2a78d6 blue, #eb6834 orange); rows 1, 4, 5 by level loss (green C51, purple QR); rows 1-3 pool two choices but colour shows one | match |
| 63 | Fig 4 example: QR beats C51 on MSE base, loses on HL-Gauss base (Breakout, Seaquest) | QR > C51 on MSE base; QR < C51 on HL-Gauss base | (MSE-base pairs > 0, HL-base pairs < 0) of 6 each: {'Breakout': (6, 6), 'Seaquest': (6, 6)} | match |
| 64 | Fig 4 'Breakout base-loss mean is 24 to 40 times the other games' | 24 to 40 | Qbert 32.4, Seaquest 39.8, Asterix 23.5 | match |
| 65 | Fig 4 rule statement vs the report's rule bullet | 10 of 12 (or 5 of 6) pairs on one side of zero | rule bullet: 3 of 3 seeds, 5 of 6 or 10 of 12 pairs in one direction | match |
| 66 | Fig 6 caption: SDE-N1, ODE, best-of-8, greedy | one noisy sample; no noise; critic picks best of 8; critic greedy | learner._act_impl: sde = sample_chain(sigma); ode = sigma 0; bo8 = a8[argmax q_h(a8)] over 8 SDE samples; greedy = argmax q_h; spec §5 reads SDE-N1, ODE (σ = 0), BO8 (argmax_h over 8 SDE samples), greedy-Q | match |
| 67 | Fig 6 markers and layout | filled circle SDE-N1, square ODE, triangle BO8, cross greedy; two games per row | analyze.fig_reads markers o, s, ^, x; only SDE filled; subplots(nr, 2) | match |
| 68 | 5.1 'committed 2026-11-17 00:32, 8d0355b' | 00:32, 8d0355b | commit time 2026-11-17 00:32:26 -0500; adds ['A', 'reports/2026-11-17-pdc-atari/pomdp-analysis.md']; HEAD file identical to 8d0355b: True | match |
| 69 | 5.1 'written before any Step 2 result on the four games' | before any Step 2 result | first Step 2 job (11182546) started 2026-11-17T00:23:34 (9 min before the commit); log 00:22 'No results yet'; first Step 2 numbers in the log at 01:22. Supported for results, not for 'before any Step 2 job ran'. The old file's own header says 00:40, after its commit time. | match |
| 70 | 5.1 merge: velocity over the last 12 emulator frames; Breakout | present | kept | match |
| 71 | 5.1 merge: stack 1 hides the ball's direction | present | now in 2.1 | match |
| 72 | 5.1 merge: sticky 0.25 per emulator frame; executed action unobserved; only its effect appears | present | kept | match |
| 73 | 5.1 merge: return varies with an unobserved coin flip at every step | present | reworded in 2.1 | match |
| 74 | 5.1 merge: flicker removed by max over two frames | present | kept | match |
| 75 | 5.1 merge: hidden timers and RNG for spawns in Seaquest, Asterix | present | kept | match |
| 76 | 5.1 merge: Breakout ball speed-up shown only through motion | absent | dropped | mismatch |
| 77 | 5.1 merge: RAM probes (F2) measure linear RAM encoding | present | updated with the outcome | match |
| 78 | 5.1 merge: 27,000-step limit unobserved; bootstrap kept at truncation | present | kept | match |
| 79 | 5.1 merge: limit binds only for agents that stall (never launching the ball) | present | example dropped | match |
| 80 | 5.1 merge: clipping: Breakout 1/4/7 and Seaquest/Asterix event rewards all become +1 | present | Seaquest/Asterix example dropped | match |
| 81 | 5.1 merge: critic can rank actions differently from the score | present | consequence shortened | match |
| 82 | 5.1 merge: Breakout: velocity and sticky actions strongly | present | 'strongly' for sticky actions lost; table says 'all' | match |
| 83 | 5.1 merge: Qbert: sticky and clipping; discrete hops, single frame carries more state | present | kept | match |
| 84 | 5.1 merge: source: vault note 13 §7 / §7.1 case 2 (fixed insufficient input) | absent | attribution dropped; the conclusion is kept without its source | mismatch |
| 85 | 5.1 merge: every critic fits the same targets as functions of the same input | present | reworded | match |
| 86 | 5.1 merge: distributional critic represents spread; mean-acting agent reads one number | present | kept | match |
| 87 | 5.1 merge: P-a incl. F2 targets: executed action, future life loss | present | named F2 targets dropped; the reason given (RAM probe failed) omits that the executed-action probe ran but was set aside as biased (FINDINGS line 81) and that the life-loss probe is reported in 5.2 | mismatch |
| 88 | 5.1 merge: P-b stack 1: equal loss; no critic's advantage over mse grows (R7) | present | kept | match |
| 89 | 5.1 merge: P-c: paper Fig. 15: HL-Gauss ≈ MSE without sticky, both beat C51 | present | 'both beat C51' and the reasoning (less randomness to fit) dropped | match |
| 90 | 5.1 P-b outcome vs §6 | disagrees on both games tested | §6 R7 row: Breakout 'disagrees', Asterix 'disagrees' | match |
| 91 | 5.1 P-c outcome vs §6 | Breakout disagrees; Asterix agrees on training return only | §6 Fig. 15 row: Breakout 'disagrees: lead grows (3/3)', Asterix 'agrees on training return (MSE ahead 3/3); evaluation 1/3'; §5.2 table: Asterix −175.9 (0/3), a reversal, not a disappearance | match |
| 92 | 5.1 P-a outcome | not tested directly; RAM probe failed | FINDINGS: RAM probe unusable (negative held-out R²) on Breakout and Qbert; life-loss-5-ahead probe was run (§5.2 table) | match |
| 93 | Figure captions numbered 1-10 in order, each under its image | Figures 1-10 | ['1:fig_tasks.png', '2:fig_network.png', '3:fig1_aggregate_dqn.png', '4:fig3_factors_dqn.png', '5:fig8_curves_dqn.png', '6:fig_s3_reads.png', '7:fig_probes_Breakout-dqn-k4-st0.25.png', '8:fig_f4_bias.png', '9:fig_manip_Breakout.png', '10:fig_manip_Asterix.png'] | match |
| 94 | Text references in report.md (How to read Figure 3/4; same layout as Figure 9; header) | point to the right figure | 15 references; wrong: []; header names ok: True | match |
| 95 | deviations.md D13 'Figures 9–10' | Figures 9–10 | fig_manip_Breakout.png, fig_manip_Asterix.png | match |
| 96 | Header: 10 figures | 10 figures | 10 | match |
| 97 | Header: about 3,100 words outside tables | about 3,100 | 3008 words in non-table lines (incl. headings and captions); 2921 without headings | match |
| 98 | Header: 'no result changed' | no result changed | numbers.json unchanged: True; 12 removed report lines, all header or captions: True; deviations.md: one figure reference; tables unchanged | match |
| 99 | Figure 1 image vs caption | 4 games at step 100; colour screen, then 4 gray frames oldest first | image shows that layout; frames labelled t−12 … t (newest); screens agree with their newest gray frame | match |
| 100 | Figure 1 caption '(the frames the network actually received)' | frames the network received | frames from the training environment code under a random policy; no trained network saw them | mismatch |
| 101 | Figure 2 image vs caption and nets.py | shared trunk to 512 features; one head per arm | conv sizes, 7,744 → 512, /A/, /A/×51, /A/×200, 4 level heads match nets.py; 'fixed points −10 … +10' is not exact for HL-Gauss (separate row) | match |
| 102 | Figure 4 image vs caption | dot per pair, open circle mean, grey bar interval, label pairs > 0 | image shows that; per-game x scale; legend explains colours | match |
| 103 | Figure 6 image vs caption | two games per row; four marker types | image shows that | match |
| 104 | Figure 3 image vs new caption | IQM left, optimality gap right | image shows that (figure not redrawn) | match |

## Pass 2 (2026-11-18): the reference-score correction and the fixes

Purpose: check the fixes made after pass 1. The fixes are the Asterix human score, the regenerated
`numbers.json`, `tables.md` and HNS figures, and the text changes. Script: `audit_revision_a4_pass2.py` in this
folder. It recomputes every HNS-dependent number from the 312 harvested `curves.json` runs (Step 2 and Step 3) with
the corrected reference scores, and it compares the new `numbers.json` with the committed one (HEAD).

### Result

The script counts **46 items: 43 match, 2 mismatch, 1 cannot verify.**

- The Asterix human score is now 8,503.3 in `analyze.py` and in the §2.1 table. Badia et al. (2020, H.4) and
  DQN Zoo give this value.
- `numbers.json` equals the recomputation: per-game HNS and intervals, IQM, optimality gap and factor
  pairs, for both steps. Only HNS fields changed (294 values); no per-game value outside Asterix changed.
- Every HNS number in `report.md` and `tables.md` uses the new value. No old value remains outside the header
  sentence that describes the error. `addendum-2026-11-18.md` uses no HNS.
- Header claims hold:
  - The factor is 1.1989.
  - The IQM is lower and the optimality gap higher for all 13 arms in both steps.
  - Pair counts are unchanged.
  - Two adjacent pairs swap in the IQM order: `c51` / `pdc-mse-c51-rand` (Step 2) and `twohot` / `qr` (Step 3).
    The text does not state the order of either pair.
  - The report has 3,136 words outside tables and 10 figures.

### New mismatches (introduced by the fixes)

| # | report says | correct |
|---|---|---|
| 1 | §2.1 table, `c51` row: "51 probabilities, as above" | The row above is now `hlgauss` (bins, centres ±9.8). C51 uses the two-hot atoms −10, −9.6, …, +10. Write "on the same 51 points as `twohot`". |
| 2 | §5.1 P-a: "life loss 5 steps ahead is decodable and tracks score" | The §5.2 table shows ρ −0.13 / −0.10 on Asterix and +0.26 on Qbert v3. It tracks score on Breakout and Seaquest only. |

Cannot verify: "the published random scores … come from another start protocol (1 to 30 no-op actions)". The
protocol of the reference random scores is not in the repository.

### Status of the pass-1 findings

| pass-1 finding | status |
|---|---|
| M1 Asterix human score | fixed |
| M2 HL-Gauss support (text and Figure 2) | partly fixed: the `hlgauss` row and the Figure 2 label are right, but the `c51` row's "as above" is now wrong (new mismatch 1) |
| M3 Figure 1 caption | fixed |
| M4 ball speed-up | fixed |
| M5 source note 13 §7.1 | fixed |
| M6 P-a targets and reason | partly fixed: the targets and reasons are restored, but "tracks score" overstates (new mismatch 2) |
| Cannot verify: "Mnih et al. (2015)" attribution | resolved: the report now cites Badia et al. (2020) and DQN Zoo |
| O1 IQM drops the Breakout runs | fixed (still true: 13 of 13 arms) |
| O2 overlapping bars | fixed |
| O3 "close" random scores | fixed in wording; the new protocol claim cannot be verified |
| O4 Figure 4 colour | fixed |
| O5 training heading | fixed |
| O6 P-c outcome | fixed |
| O7 "before any Step 2 result was seen" | fixed |
| O8 packing | fixed ("most Step 2 jobs") |
| O9 word count | fixed (3,136 counted; "about 3,200") |
| O10 unlisted passenger figure | not fixed; it does no harm, because the report does not use the figure |

### Objections (pass 2)

1. **The header does not name Figure 3.** It lists "Figures 4 and 6 redrawn", but Figure 3 (`fig1_aggregate_dqn.png`)
   now shows different values. Name it.
2. **§3 bullet "the aggregate weights games unequally"** conflicts with the new IQM note: the IQM drops all three
   Breakout runs for every arm. Reword it, for example: "so the mean would be dominated by Breakout; the IQM trims it".
3. **The certification is out of date.** §9 and `audit.md` certify numbers that were checked before the correction.
   For example, `audit.md` row A verifies "9–49×", which is now 11–49. State that the corrected numbers were
   re-checked by this pass, or add a dated note to `audit.md`.
4. **Old snapshot.** `partial-0600/numbers.json` keeps the old Asterix reference. It is a dated partial snapshot, so
   this is acceptable if the folder is clearly historical.

### Pass 2 item table

| # | item | report says | ground truth | verdict |
|---|---|---|---|---|
| 1 | scores re-read from curves.json | 156 Step 2 + 156 Step 3 runs | 312 runs | match |
| 2 | analyze.py Asterix human score | 8503.3 | 8503.3 (Badia et al. 2020 H.4; DQN Zoo) | match |
| 3 | §2.1 human table | / human / 30.5 / 13,455.0 / 42,054.7 / 8,503.3 / | 30.5, 13,455.0, 42,054.7, 8,503.3 | match |
| 4 | §2.1 source of reference scores | tabled by Badia et al. (2020); DQN Zoo uses the same values | both sources give these values (pass 1) | match |
| 5 | numbers.json per-game HNS and intervals (Step 2 and Step 3, 104 cells) | corrected | max /Δ/ 1.4e-17; cells off: [] | match |
| 6 | numbers.json IQM and optimality gap, both steps | corrected | points max /Δ/ 1.1e-16; own bootstrap (other RNG) intervals within 0.002 | match |
| 7 | numbers.json factor means, counts, intervals (both steps) | corrected | means max /Δ/ 5.6e-17; bad cells [] | match |
| 8 | numbers.json: only HNS-dependent fields changed | only HNS values change | 294 changed values in {'passenger_per_game': 39, 'dqn_aggregate': 78, 'passenger_factors': 30, 'passenger_aggregate': 78, 'dqn_per_game': 39, 'dqn_factors': 30}; non-HNS changes []; per-game changes outside Asterix [] | match |
| 9 | tables.md Step 2 HNS [CI], 52 rows | HNS [95 % CI] per arm | 52 rows checked; wrong: [] | match |
| 10 | tables.md Step 3 tables carry no HNS | no HNS column | HNS in Step 3 header: False | match |
| 11 | §2.1 best mean HNS | 0.11, 0.05 and 0.18; Breakout 8 of 13 above human, best 2.19 | 0.112, 0.054, 0.185; 8 of 13, best 2.189 | match |
| 12 | §3 table row 'HL-Gauss base − MSE base' | ['+1.28 (12/12)', '+0.040 (9/12)', '+0.032 (12/12)', '+0.045 (8/12)'] | ['+1.28 (12/12)', '+0.040 (9/12)', '+0.032 (12/12)', '+0.045 (8/12)'] | match |
| 13 | §3 table row 'random head − base head' | ['+0.038 (6/12)', '+0.024 (10/12)', '+0.002 (8/12)', '+0.046 (11/12)'] | ['+0.038 (6/12)', '+0.024 (10/12)', '+0.002 (8/12)', '+0.046 (11/12)'] | match |
| 14 | §3 IQM bullet: top 4 and range; lowest | 0.128–0.143: pdc-hlg-c51-rand, pdc-hlg-qr-rand, hlgauss, pdc-mse-qr-rand; pdc-mse-c51-base lowest 0.019 | ['pdc-hlg-c51-rand', 'pdc-hlg-qr-rand', 'hlgauss', 'pdc-mse-qr-rand'] 0.128–0.143; lowest pdc-mse-c51-base 0.019 | match |
| 15 | §3 'HL-Gauss HNS on Breakout is 11–49 times the other games' | 11–49 | Qbert 19.0, Seaquest 48.7, Asterix 10.8 | match |
| 16 | Figure 4 text 'Breakout 28 to 40 times' | 28 to 40 | Qbert 32.4, Seaquest 39.8, Asterix 28.2 | match |
| 17 | §6 R3 row (base-loss gap vs HL-Gauss − MSE gap) | ['1.28 vs 1.22', '0.040 vs 0.037', '0.032 vs 0.031', '0.045 vs 0.023'] | ['1.28 vs 1.22', '0.040 vs 0.037', '0.032 vs 0.031', '0.045 vs 0.023'] | match |
| 18 | report.md: no old HNS value left (outside the header's description of the error) | none | old strings found outside the header: [] | match |
| 19 | tables.md: Asterix HNS values replaced | 13 new values | old values still present: [] | match |
| 20 | addendum-2026-11-18.md uses no HNS | no HNS | 'HNS' occurrences: 0, 'IQM': 0 | match |
| 21 | HNS figures regenerated with numbers.json | fig1_aggregate_*, fig3_factors_* replaced | all four changed vs HEAD: True; written with numbers.json (±2 min): True; viewed: Figure 3 IQM 0.143 top, Figure 4 Asterix base-loss mean ≈ 0.045 | match |
| 22 | header: Asterix HNS divided by 1.199 | 1.199 | (8503.3 − 210)/(7127.7 − 210) = 1.1989 | match |
| 23 | header: every four-game IQM lower, every optimality gap higher | every arm | IQM lower for all 13 arms: {'dqn': True, 'passenger': True}; gap higher for all 13: {'dqn': True, 'passenger': True} | match |
| 24 | header: no pair count changes | no pair count changes | n_pairs and n_pos equal old vs new, both steps, all factors and games: True | match |
| 25 | header: no arm order stated in the text or conclusion changes | no stated order changes | Step 2 IQM ranks that move: ['c51', 'pdc-mse-c51-rand'] (adjacent swap); Step 3 IQM ranks that move: ['twohot', 'qr']; moved arms named next to 'IQM' in the text: []; per-game orders cannot change (HNS is linear per game) | match |
| 26 | header: about 3,200 words outside tables | about 3,200 | 3136 (incl. headings and captions); 3049 without headings | match |
| 27 | header: 10 figures | 10 | 10 | match |
| 28 | header: list of changed figures | Figures 1–2 new, Figures 4 and 6 redrawn | true but incomplete: Figure 3 (fig1_aggregate_dqn.png) was also regenerated with new values; the header implies it ('every four-game IQM is lower') without naming it (objection, not an error) | match |
| 29 | P1-M2 HL-Gauss support | 51 probabilities on 51 equal bins that span −10 to +10 (centres −9.8, …, +9.8) | edges −10 … +10, centres ±9.804 | match |
| 30 | NEW: `c51` row 'as above' now follows the `hlgauss` row | 51 probabilities, as above | C51 uses the two-hot atoms −10, −9.6, …, +10, not the HL-Gauss bins that are now 'above' | mismatch |
| 31 | P1-M2 Figure 2 head label | 'over the returns −10 … +10 (points or bins)' | fig_network.png viewed: label redrawn | match |
| 32 | P1-M3 Figure 1 caption | made by the same environment code as in training | correct | match |
| 33 | P1-M4 ball speed-up | in the 5.1 velocity row | restored | match |
| 34 | P1-M5 source note 13 §7.1 | cited | restored | match |
| 35 | P1-M6 P-a test variables and reason | executed action and life loss named; reasons given | restored; executed-action probe set aside because it favoured the mse arm, whose policy made probe set v2 (FINDINGS 05:58) | match |
| 36 | NEW: P-a 'life loss 5 steps ahead is decodable and tracks score' | tracks score | §5.2 table: [' +0.84 / +0.95 ', ' +0.41 / +0.26 ', ' +0.60 / +0.72 ', ' −0.13 / −0.10 ']; Asterix ρ is negative and Qbert v3 is 0.26 | mismatch |
| 37 | P1-O1 IQM drops the Breakout runs | stated | still true with corrected references: 13 of 13 arms | match |
| 38 | P1-O2 overlapping bars wording | 'do not clearly separate' | fixed | match |
| 39 | P1-O3 random scores 'close' | 'near … another start protocol (1 to 30 no-op actions)' | wording fixed; the protocol attribution (up to 30 no-ops) is not checkable here | cannot verify |
| 40 | P1-O4 Figure 4 colour | level loss in rows 1, 4, 5; base in rows 2, 3 | matches analyze.py tag() | match |
| 41 | P1-O5 training heading | 'except the learning rate' | fixed | match |
| 42 | P1-O6 P-c outcome | Asterix lead reverses (−175.9, 0/3); eval does not confirm | §5.2 table −175.9 (0/3) | match |
| 43 | P1-O7 'before any Step 2 result was seen' | wording | fixed (first Step 2 numbers in the log at 01:22) | match |
| 44 | P1-O8 packing | 'in most Step 2 jobs' | 7 of 8 jobs | match |
| 45 | P1-O9 word count | about 3,200 | see header row | match |
| 46 | P1-M1 Asterix reference | 8,503.3 | fixed (rows above) | match |
