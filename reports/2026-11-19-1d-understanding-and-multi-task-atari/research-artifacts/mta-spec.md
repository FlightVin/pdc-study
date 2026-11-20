# Multi-task Atari (Phase 2) — implementation spec v1 (2026-11-19, ≈23:33 EST)

Purpose: the exact agent, heads, targets and losses that every Phase 2 brief, test and audit cites. Sources: the Atari
sketch (read-only), project.md §0.1, §6, §11 (R-P1…R-P16); BRC arXiv:2505.23150 Table 4 / App. C (read via a model
summary — audit 3 re-checks every BRC item); Dopamine `atari_100k/configs/DrQ_eps.gin` (verbatim); Kastner et al. 2025
Def. 5.2 / Eq. 9 (verbatim); DQN Zoo `atari_data.py` (verbatim). Status tags: [owner] [sketch] [BRC] [DrQ] [default].

## 1. Environment (envpool 0.8.4; one pool per game, 26 pools, stepped asynchronously, R-P3)
- Games [sketch, BRC E.1]: Alien Amidar Assault Asterix BankHeist BattleZone Boxing Breakout ChopperCommand CrazyClimber
  DemonAttack Freeway Frostbite Gopher Hero Jamesbond Kangaroo Krull KungFuMaster MsPacman Pong PrivateEye Qbert RoadRunner
  Seaquest UpNDown. Task id t ∈ {0..25} in this order.
- `envpool.make(f"{G}-v5", env_type="gymnasium", frame_skip=4, gray_scale=True, img_height=84, img_width=84, stack_num=1,
  noop_max=1, repeat_action_probability=0.25 [owner], full_action_space=True (18 actions) [sketch, BRC], use_fire_reset=False,
  episodic_life=False, reward_clip=False, max_episode_steps=27000)`; max-pool of the last 2 frames is envpool's default.
- Frame stack 4, built by us, zero-padded at the start of each game. Observation uint8 (84, 84, 4).
- Life loss [DrQ: terminal_on_life_loss=True]: a transition where `info["lives"]` decreases is terminal for bootstrapping
  (d = 1); the game continues; the stack is NOT reset. Game over: d = 1 and reset. Time limit (27,000 agent steps): a
  truncation, d = 0, then reset; the replay never samples a window that reaches a truncation or a reset, so
  the last 3 transitions of a truncated game are not trained on (DECISIONS 2026-11-20 01:43).
- One agent step = 4 frames. "100k steps" = 100k agent steps in every game = 100k joint steps [default, R-P8].
- Scores: raw game score of complete games (game over or truncation). Reward clipping: none [default]; the BRC
  normalisation (§3) bounds the targets.

## 2. Network (one shared network per run) [owner, BRC Table 4]
- Impala encoder, channels (128, 256, 256): per stack conv3×3 → maxpool 3×3 stride 2 → 2 residual blocks
  (ReLU-conv3×3-ReLU-conv3×3 + skip); final ReLU; flatten. Input uint8/255.
- Task embedding: learned table 26×32, L2-normalised to unit norm [owner]. (BRC C.4 constrains the L1 norm; recorded.)
- Torso: concat(features, embedding) → LayerNorm → Dense 512 → LayerNorm → ReLU (one block: sketch §1 and BRC Fig. 14;
  Table 4's "critic depth 2" counts the output layer; audit 3 row 36, DECISIONS 2026-11-20).
- Each head is dueling: out(a) = V + A(a) − mean_a A(a), applied per atom/quantile (logits or values). PDC heads each
  have their own dueling output on the shared torso.
- AdamW, weight decay 1e-4 [BRC], Adam ε 1.5e-4 [DrQ], lr from the grid (centre 1e-4). No gradient clipping.
  Target network: Polyak τ = 5e-3 after every gradient update [BRC, R-P15].

## 3. Data, targets, schedule
- Replay: 100k transitions per game [BRC], uniform; frames stored once on the GPU (uint8); stack rebuilt at sample time.
- Batch 256, stratified: 9 per game (234) + 22 games drawn without replacement for one extra each [R-P9].
- UTD: 2 updates per joint step [BRC]. Learning starts after 1,600 joint steps [DrQ min_replay_history].
- ε-greedy: 1.0 for 1,600 steps, then linear to 0.01 over 5,000 steps [sketch, DrQ schedule]; eval ε = 0.001 [DrQ].
- Augmentation: random shift, pad 4 (edge replicate), random 84×84 crop, independently for each observation in the batch
  (s_t and every bootstrap state) [DrQ].
- γ = 0.99 [BRC, R-P4]. Returns: n = 3 for every anchor's main head (PDC base included); PDC levels n = 1 [owner].
  An n-step sum stops at the first d = 1 inside the window (no bootstrap after it).
- Return normalisation [BRC Eq. 2–3; ±8 inside ±10, owner]: per game Ḡ_t = running max over completed segments (a segment
  ends at d = 1 or truncation) of |discounted return-to-go| (γ = 0.99, raw rewards, every step of the segment); a truncated
  segment's tail is not bootstrapped (conservative; recorded). r̃ = r · 8 / max(Ḡ_t, 1) (floor 1: DECISIONS 2026-11-20
  01:43; Atari rewards are integers, so it binds only while Ḡ_t = 0); before a game's first completed segment Ḡ_t := max(1, largest |r| seen in the game) (audit 3 row 49). Applied at sample time with the current Ḡ_t. λ_t (entropy term) = 0.
- Double Q [owner, R-P1]: at each bootstrap state s_j, a′_j = argmax_a mean_online(s_j, a) of the acting head (base for
  PDC); the target network evaluates it. Distributional heads take the target network's distribution at (s_j, a′_j).

## 4. Anchors (all share §1–§3; only heads and losses differ)
Notation: y_n = Σ_{i<n} γ^i r̃_i + γ^n (1−d) m̄(s_n, a′_n), m̄ = target-network mean of the bootstrapping head; z = linspace(−10,
10, m) atoms; Π_C = categorical projection (clip to [−10, 10], split mass linearly between the 2 neighbours; mass and, inside
the support, the mean conserved). Losses are means over the batch; one optimiser over the sum of all head losses (weight 1).
| # | anchor | head | target (no gradient) | loss |
|---|---|---|---|---|
| 1 | HL-Gauss | logits on m bins, edges e = linspace(−10, 10, m+1), centres c | enc_HL(clip(y₃, −10, 10)), σ = 0.75·(20/m) | CE |
| 2 | C51 | logits on atoms z | Π_C[Σ_j p̄_j(s₃,a′₃) δ_{Σ_{i<3}γ^i r̃_i + γ³(1−d) z_j}] | CE |
| 3 | QR | M quantiles θ, τ_i = (2i−1)/(2M) | samples T_j = Σ_{i<3}γ^i r̃_i + γ³(1−d) θ̄_j(s₃,a′₃) | Σ_i mean_j ρ^κ_{τ_i}(T_j − θ_i), κ = 1 |
| 4 | C51 + preconditioner | as C51 | as C51 | logit-gradient replaced by c_m·CᵀC(p − q) (C_ij = 1 if i ≥ j; Kastner Eq. 9) |
| 5 | PDC HL-Gauss/C51 | base: as anchor 1 (n = 3); levels 1..L: logits on z | L1: twohot(y₁) (sharp); Lk≥2: Π_C[r̃₀ + γ(1−d₀)z under p̄^{k−1}(s₁,a′₁)] | CE each |
| 6 | PDC MSE/QR | base: scalar q⁰ (n = 3); levels 1..L: M quantiles | base y₃ with m̄ = q̄⁰; L1: the single sample y₁; Lk≥2: samples r̃₀ + γ(1−d₀)θ̄^{k−1}_j(s₁,a′₁) | base ½(q⁰−y₃)²; levels quantile Huber |
- enc_HL(y)_i = [erf((e_{i+1}−y)/(√2σ)) − erf((e_i−y)/(√2σ))] / [erf((e_m−y)/(√2σ)) − erf((e_0−y)/(√2σ))] (Stop Regressing App. A).
- Head means: categorical Σ p z; HL Σ p c; QR mean θ; scalar q. Acting head = the only head; PDC: base [sketch].
- PDC level targets use y₁/(s₁, a′₁) from the same replay window (R-P2); a′₁ from the online base head at s₁.
- Preconditioner scale c_m [project.md §6.2]: c_m = mean‖p − q‖₂ / mean‖CᵀC(p − q)‖₂ over 10⁴ pairs p, q ~ Dirichlet(1_m),
  numpy seed 0; implemented as a surrogate loss Σ stop_grad(c_m CᵀC(p − q))·logits so autodiff gives that gradient.
- Centre settings [sketch §5]: lr 1e-4; m = 101 atoms/bins; M = 200 quantiles; L = 8; σ/bin 0.75. Grid (H1 C5): lr ∈
  {3e-5, 1e-4, 3e-4} for each anchor at the other centre values.

## 5. Evaluation and scores
- Score of a run = HNS of the training return (mean raw score of games that ended in the last 10 % of steps); selection
  metric = IQM over the 26 games [sketch §3]. Eval read beside it: 10 games per task with ε = 0.001 at 50k and at the end.
- HNS = (score − random)/(human − random), DQN Zoo `atari_data.py` table (verbatim copy in `src/pdc_mta/atari_refs.py`,
  every value audited; Asterix human 8503.3).
- PDC finals: also evaluate acting with each level head [sketch §2].

## 6. Logging (W&B project `pdc-study`, groups pmt-canary/pmt-grid/pmt-final; `$AE_RESULTS` curves every ≤ 10 min)
Config + commit; per game: training/eval returns, Ḡ_t, losses per head, gradient norm per head (PDC) and per game spread,
value bias (predicted mean Q(s_t, a_t) − realised discounted normalised return of the same policy, from eval games),
horizon check (project.md §6.8: 2,000 windows of L+1 steps per game; on-policy share; KS of PIT; mean(level-k mean − y_k)),
task-embedding vectors (every eval), throughput (joint steps/s), GPU and host memory.

## 7. Open points (decided here; listed for audit 3)
O1 terminal on life loss (DrQ) although BRC says "default episode lengths". O2 no reward clipping. O3 Ḡ from completed
segments only. O4 dueling per head (sketch "dueling output"). O5 critic: one hidden block (corrected 2026-11-20, audit 3). O6 L2 vs BRC's L1
embedding norm (owner L2 holds). O7 stratified batch. O8 learning starts 1,600 (DrQ). O9 Adam ε 1.5e-4 (DrQ). O10 c_m rule.
