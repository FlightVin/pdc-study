# ARS source audit

Purpose: fix every behavior of the fresh implementation before production, with its source and status.
Written 2026-11-27 (finished 22:59 EST) from three read-only audits (paper, Dopamine, Study 2) done this evening.

Sources and versions:
- **Paper:** Farebrother et al., "Stop Regressing", arXiv 2403.03950 **v1**, HTML (§2, §3.1, App. A Fig. A.1/A.2,
  App. B.1 Tables B.1–B.3). The PDF text could not be extracted; the HTML was read in full.
- **Dopamine:** github.com/google/dopamine at `485ea995655ebdf58a725dff5ec954b8847cae5f` (2023-11-27). Reconstruction
  reference only; there is no evidence that it is the authors' experiment commit. JAX config:
  `dopamine/jax/agents/rainbow/configs/c51.gin` ("c51.gin").
- **Study 2:** `reports/2026-11-19-1d-understanding-and-multi-task-atari/` (report, `research-artifacts/mta-spec.md`,
  `DECISIONS.md`, `audits/2026-11-20-audit-3-protocol.md`). `src/pdc_mta` was **read only** to verify what Study 2
  executed. No code was copied, imported, adapted or run.

Status codes: **D** = directly documented; **C** = inferred from reference code; **S** = study choice (project.md or
this audit); **U** = uncertainty remains.

## 1. Architecture and initialization
| item | selected behavior | source | status | notes |
|---|---|---|---|---|
| layers | Conv 32@8×8 s4, Conv 64@4×4 s2, Conv 64@3×3 s1 (ReLU each), flatten 11×11×64 = 7,744, Dense 512 ReLU, Dense A×51 | project.md §7; Dopamine `jax/networks.py:270-301` (RainbowNetwork) | D/C | paper says only "standard DQN Nature architecture" (App. B.1) |
| padding | SAME (TF/Flax convention: extra pad on the bottom/right) | Flax `nn.Conv` default; project.md §7 | C | implemented in Flax, so SAME is native |
| kernel init | variance_scaling(scale 1/√3, fan_in, uniform) for every conv and dense kernel | `networks.py:278-281` | C | |
| bias init | zeros | Flax default (no `bias_init` passed) | C | |
| input | uint8 → float32 / 255 | `networks.py:45-47` | C | |
| flatten order | H, W, C row-major (NHWC) | `networks.py` per-example `reshape((-1))` | C | batched NHWC flatten is identical |
| outputs | logits (A, 51); softmax per action; Q = Σ support·p (C51: atoms; HL-Gauss: bin centres) | `networks.py:298-300`; paper Fig. A.1 | C/D | |
| shared init | same parameter tensors for C51 and HL-Gauss per game/seed (init key depends on game and seed only) | project.md §7 | S | |

## 2. Optimizer
| item | selected | source | status | notes |
|---|---|---|---|---|
| optimizer | Adam, lr 2.5e-4, eps 3.125e-4, betas 0.9/0.999, no weight decay, no gradient clipping | project.md §6; paper rows between Tables B.2 and B.3 | D/S | **Differs from Dopamine JAX c51.gin**, which binds no optimizer and so uses the defaults lr 6.25e-5, eps 1.5e-4 (`dqn_agent.py:45-77`). 2.5e-4 / 3.125e-4 appear in Dopamine's TF C51 gin. project.md is explicit; followed. Paper table assignment (B.2 vs B.3) is garbled in the extraction; both classification tables inherit it per §B.1.1. |
| precision | FP32; matmul precision "highest" (no TF32) | project.md §6 | S | set `jax_default_matmul_precision=highest` |

## 3. Preprocessing and environment
| item | selected | source | status | notes |
|---|---|---|---|---|
| emulator | ALE via `ale_py.ALEInterface` directly (no gym wrapper) | S | S | reproduces gym v0 + AtariPreprocessing behavior below; versions recorded in manifest |
| sticky actions | ALE `repeat_action_probability` 0.25 (training); 0.25 or 0.0 (evaluation) | `atari_lib.py:94` (gym `-v0` = 0.25); paper Tab. B.1 | C/D | applied by ALE per emulator frame |
| frame skip | 4 emulator frames per agent step; stop early on game over | `atari_lib.py:349, 465, 479-480` | C | |
| reward | raw sum over the frames of one agent step; **no clipping** anywhere | `atari_lib.py:465`; project.md §8 | C/S | Dopamine clips in the runner (`run_experiment.py:368-370`); removed by the study design |
| observation | `getScreenGrayscale` of the last two frames (steps 2 and 3), elementwise max, `cv2.resize` INTER_AREA to 84×84, uint8 | `atari_lib.py:475-519` | C | after an early game-over break, the observation is not used (never stored) |
| reset | `reset_game()`; frame into buffer 0, zeros into buffer 1, max → resize; no no-ops, no FIRE | `atari_lib.py:415-419` | C | |
| action set | minimal action set (`getMinimalActionSet`) | gym ≤0.25 default (inferred) | C | action meanings recorded per game |
| episode cap | 27,000 agent steps; the cap step is a truncation (stored terminal=False, episode_end=True) | `run_experiment.py:372-384`; paper Tab. B.1 | C/D | |
| life loss | no TD terminal, no env reset (terminal_on_life_loss=False) | `atari_lib.py:349, 467-472` | C | life loss is detected only for normalization segments (§5) |
| frame stack | 4 frames, zeroed at episode start, shift-in newest | `dqn_agent.py:326-327, 365-367, 382-383` | C | |

## 4. Replay
| item | selected | source | status | notes |
|---|---|---|---|---|
| layout | ring of single frames; per row: frame (84×84 uint8), action, raw reward (float32), terminal, episode_end | `circular_replay_buffer.py:237-242` | C | reward stored raw (project.md §8) |
| capacity | 1,000,000 rows (padding rows included) | c51.gin:32 | C | |
| episode padding | 3 zero rows written before the first transition of each episode; counted in `add_count` | `circular_replay_buffer.py:298-303, 335` | C | |
| validity | invalid if: not yet written; within the cursor's invalid range; stack crosses a terminal; n-step window contains a non-terminal episode end (truncation) | `circular_replay_buffer.py:446-471` | C | |
| sampling | **i.i.d. uniform** over valid indices (rejection sampling), batch 32 | project.md §6 | S | Dopamine JAX C51 uses its prioritized buffer with equal priorities: 32-stratum stratified sampling (`prioritized_replay_buffer.py`, `sum_tree.py:162-166`). project.md says "Uniform"; i.i.d. uniform is the plain reading. |
| next state | stack at index+1; masked when terminal | `circular_replay_buffer.py:545, 573-607` | C | |

## 5. Exploration and schedules
| item | selected | source | status | notes |
|---|---|---|---|---|
| epsilon | `eps = 0.01 + clip((1-0.01)*(250000+20000-t)/250000, 0, 0.99)`, t = `training_steps` | `dqn_agent.py:130-151`; c51.gin:16-18 | C | 1.0 for t ≤ 20,000; 0.01 from t = 270,000 |
| action rule | u ~ U[0,1); u ≤ eps → uniform random action, else argmax Q | `dqn_agent.py:190-194` | C | |
| training gate | `add_count > 20000` (add_count includes padding rows) | `rainbow_agent.py:381`; c51.gin:13 | C | first update near t ≈ 20,000 − 3·episodes, rounded to a multiple of 4 |
| update | if gate and `training_steps % 4 == 0`: one Adam update on 32 samples | `rainbow_agent.py:381-439` | C | |
| target copy | if gate and `training_steps % 8000 == 0`: hard copy | same | C | first copy typically at t = 24,000 |
| counter | `training_steps` += 1 per begin_episode and per step; not on end_episode | `dqn_agent.py:450-468` | C | = agent steps − episodes; separate counter `env_steps` gives the 10M horizon |
| step order | observe → store previous transition → train (sample, update, maybe sync) → select next action | `rainbow_agent.py:348-369` | C | |

## 6. Targets
| item | selected | source | status | notes |
|---|---|---|---|---|
| bootstrap action | argmax of **target** network expected values; evaluated with target network; stop-gradient | `rainbow_agent.py:121-131`; paper §2, §3.2; project.md §9 | C/D | not Double DQN |
| mask | m = 1 − terminal (true game over only) | `rainbow_agent.py:121-124` | C | |
| C51 | u_j = r_scaled + 0.99·m·z_j; Dopamine `project_distribution` (clip to support, triangular kernel) | `rainbow_agent.py:442-482` | C | mass-preserving for exact-atom and out-of-support locations; tested |
| HL-Gauss | y = r_scaled + 0.99·m·max_a Q_target(s',a); 51 bins, 52 edges on [-10,10], σ = 0.75·20/51; finite-interval Gaussian mass, normalized; **no scalar clamp** | paper App. A Fig. A.1; §3.1; project.md §9 | D/S | no author training caller found; reconstruction choice = published transform without clamp. Implemented in log space (log_ndtr tails + logsumexp normalization), which equals Fig. A.1 where Fig. A.1 is finite and gives its limit (all mass on the edge bin) where Fig. A.1 divides 0/0. Tested against mpmath. |
| loss | batch-mean softmax cross-entropy on the taken action's logits | `losses.py:48-52`; `rainbow_agent.py:60-71`; paper Fig. A.2 | C/D | |

## 7. Reward normalization (Study 2 contract, verified)
| item | Study 2 executed behavior (verified) | selected | status |
|---|---|---|---|
| segment end | life loss, game over, truncation (`envs.py:172,190`; `train.py:1387-1388`; `mta-spec.md:44-45`) | same | D/C |
| statistic | max over ALL suffixes of abs(discounted raw return-to-go), γ 0.99, zero tail at truncation (`logging_utils.py:62-79`) | same | D/C |
| history | running max M over completed segments, no decay (`train.py:989-993`) | same | C |
| denominator | D = max(1, M) (`replay.py:157`, `config.py:95`; docstrings saying 1e-3 are stale) | same | C |
| fallback | before the first completed segment, D = max(1, largest abs raw per-agent-step reward seen) (`train.py:686, 1386`; `mta-spec.md:47`; DECISIONS 109) | same. A per-agent-step reward is the frame-skip sum, i.e. project.md's "raw accumulated reward". | D/C |
| first segment | M := segment value (replaces the fallback; D can fall, e.g. mixed-sign rewards) | same, logged as a scale event | C |
| scale | α = 8 / D, r_scaled = α · r_raw; applied at sampling; one snapshot per minibatch; no output compensation; no clipping | same | D/C |
| order | Study 2: updates at step t use the scale from data up to t−1, then store t, then update segment stats | here (Dopamine order): after env step t, update segment stats/fallback with r_t, store transition t, then train with the scale of all stored data. Equivalent contract: the scale used by an update reflects exactly the stored data. | S |
| warm-up | normalizer updates from step 0 (random play included) | same | C |
| resume | Study 2 dropped pending segments on resume | **differs:** pending segment rewards are checkpointed and continue (project.md §8) | S |
| frame-skip sum | Study 2 relied on envpool's internal sum | explicit sum here | S |

## 8. Evaluation (study choice; not the paper's protocol)
Dopamine c51.gin runs `continuous_train` with no evaluation phase. The paper reports training curves. The held-out
evaluation in project.md §10 is our study choice: sticky 0.25 and 0, eps 0.001, 27,000-step cap, 10 episodes per
mode at 0, 250k, 500k, 1M…8M, 8.25M…10M (every 250k), 100 fresh episodes per mode at 10M.

## 9. Open items
- U1. ALE version differences (gym-era atari-py vs current ale-py) can change emulation; record versions and ROM MD5.
- U2. Paper Tables B.2/B.3 attribution of lr/eps is garbled in extraction; values themselves are explicit in project.md.
