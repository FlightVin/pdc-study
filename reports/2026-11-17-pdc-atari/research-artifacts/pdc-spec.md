# PDC on Atari — implementation spec (v1, 16 Nov 2026 23:05 EST)

Purpose: the exact heads, targets and losses that every brief and review cites. Sources: PROJECT.md §5,
vault note 13 §2 (collapsed note), note 08 §3.1–3.5, `acx.py::make_targets/fit/qloss`, paper App. A, Tab. B.1–B.3.

## 1. Symbols (notes → here)
- Notes: base `q⁰`, levels `p¹…p^L` (cat) or `θ¹…θ^L` (quantiles), target net = bar. Here: L = 4, per action a ∈ A.
- Trunk: Nature CNN (conv 32·8×8/4, 64·4×4/2, 64·3×3/1, dense 512, ReLU; input uint8/255; xavier-uniform).
  Feature `φ(s) ∈ R^512` = penultimate layer. Every head is one linear map of `φ(s)`.
- Atoms (C51, two-hot, cat levels): `z_i = linspace(-10, 10, 51)`, Δz = 0.4.
- HL-Gauss (paper App. A): 52 **edges** `e = linspace(-10, 10, 52)`, bin width ς = 20/51, σ = 0.75ς; centres
  `c_i = (e_i + e_{i+1})/2`. `enc_HL(y)_i = [erf((e_{i+1}-y)/(√2σ)) − erf((e_i-y)/(√2σ))] / [erf((e_51-y)/(√2σ)) − erf((e_0-y)/(√2σ))]`.
  Mean = Σ p_i c_i. (Open point O1: HL centres differ from C51 atoms by ≤ 2 %; kept as the paper defines them.)
- Quantiles (QR-DQN-1, Dabney et al. 2018): M = 200, τ_i = (2i−1)/(2M), Huber κ = 1 (not divided by κ; κ = 1 makes it moot).
- `y = r̃ + γ(1−d) v̄(s',a')`, r̃ = clip(r, −1, 1), γ = 0.99, d = 1 only at a true terminal (time-limit truncation keeps the bootstrap).

## 2. Standalone arms (loss per sampled transition, mean over batch 32)
| arm | head | target | loss |
|---|---|---|---|
| mse | q(s,·) ∈ R^|A| | y with v̄ = q̄(s',a') | ½(q(s,a) − y)² |
| twohot | logits ∈ R^{|A|×51} on z | twohot(clip(y)) with v̄ = Σ p̄ z | CE |
| hlgauss | logits on HL bins | enc_HL(y), v̄ = Σ p̄ c | CE |
| c51 | logits on z | Π_C[Σ_j p̄_j(s',a') δ_{r̃+γ(1−d)z_j}] | CE |
| qr | θ ∈ R^{|A|×200} | samples T_j = r̃ + γ(1−d) θ̄_j(s',a') | Σ_i mean_j ρ^κ_{τ_i}(T_j − θ_i) |
Bootstrap action (all arms, Step 2): `a' = argmax_a mean(target head at s')` (Dopamine: target net selects and evaluates).
Π_C: clip shifted atoms to [−10, 10], split mass linearly to the two neighbours (mass conserved). twohot(y) = Π_C of δ_y.

## 3. PDC arms `pdc-{base}-{lev}-{act}` (one net: base head + L = 4 level heads, shared trunk)
| head at (s,a) | target (no gradient), from the target net at (s',a') | loss |
|---|---|---|
| base, `mse` | y = r̃ + γ(1−d) q̄⁰(s',a') | ½(q⁰ − y)² |
| base, `hlg` | enc_HL(y), y from the base head's own mean | CE |
| level 1, `c51` | twohot(y) — the same y as the base, sharp (σ = 0) | CE |
| level 1, `qr` | the single sample y (J = 1) | quantile Huber, κ = 1 |
| level k ≥ 2, `c51` | Π_C[Σ_j p̄^{k−1}_j(s',a') δ_{r̃+γ(1−d)z_j}] | CE |
| level k ≥ 2, `qr` | 200 samples r̃ + γ(1−d) θ̄^{k−1}_j(s',a') | quantile Huber, κ = 1 |
- Total loss ℓ = ℓ_base + Σ_{k=1..4} ℓ_k, weight 1 each; one Adam; all head gradients reach the trunk.
- Each level is fitted to the level below; only the base bootstraps from itself. No gradient into any target.
- Head means: base `mse` → q⁰; `hlg` → Σ p c; cat level → Σ p z; qr level → mean_i θ_i.
- **Acting head h.** `base`: h = base always. `rand`: h ~ U{base, L1, L2, L3, L4} (5 heads; PROJECT §5 — note:
  `acx.py` draws among levels only; PROJECT holds). One h per update for `a'` in *every* target of that update;
  one h per episode for acting (redrawn at each episode start, per learner). Greedy action = argmax_a mean_h(s,a).
- `a'` for all heads of one update = argmax_a mean_h(target net at s'). (Matches the MemLab variant, note 08 §3.5.)
- Optimiser: `mse`-base → Tab. B.1 (lr 6.25e-5, Adam ε 1.5e-4); `hlg`-base → Tab. B.2 (lr 2.5e-4, ε 3.125e-4).
  Confound C1: learning rate is tied to the base loss (PROJECT §5). `qr` arm: lr 5e-5, ε 3.125e-4 (QR-DQN-1).
- `pdc-hlg-c51`: base and level 1 differ only in label smoothing (and O1 atom placement). Recorded, unchanged.

## 4. Agent and schedule (Tab. B.1, identical for every arm)
Replay 1,000,000 transitions (uniform), learning starts at 20,000 agent steps, one update per 4 agent steps,
batch 32, hard target copy every 8,000 agent steps, ε: 1.0 until 20k, then linear to 0.01 over 250k
(Dopamine `linearly_decaying_epsilon`), eval ε = 0.001. 1-step targets for every arm (QR-DQN uses 1-step here).
Env: sticky 0.25, no life-loss terminal, no fire reset, no no-op starts, minimal action set, 84×84 gray,
max-pool of last 2 frames, frame skip 4, stack 4 (built by us, zero-padded at episode start, as Dopamine),
27,000 agent steps per episode (truncation), reward clip [−1, 1] for learning only; scores use raw reward.

## 5. Step 3 (OGPO-style flow actor, zeroth-order) — v1, refine after the gate
- Actor input f = stop_grad(φ(s)); latent x ∈ R^|A|; x₀ ~ N(0, I); K = 10 Euler steps, dt = 1/K;
  v(f, x, t): MLP [512+|A|+32 → 256 → 256 → |A|], sinusoidal t-embedding. Action = argmax_i x_K[i].
- SDE: x_{i+1} = x_i + v dt + σ ε_i for i < K−1 (last step deterministic, as OGPO); chain log-prob =
  Σ_{i<K−1} log N(x_{i+1}; x_i + v_i dt, σ²I). OGPO's score correction and ±3σ / [−1,1] clips are dropped
  (latent is unbounded; argmax decodes). σ and PPO clip ε tuned once on Pong (O2). Same normalisation both sides
  of the ratio (OGPO divides old and new log-probs by different constants: K+1 vs K; we do not copy that).
- Critic bootstrap: a' ~ π̄ (EMA copy, τ_actor = 0.05 per actor step), one SDE sample. Base `y` uses q̄_h(s',a').
- Advantage: A_i = Q_h(s,a_i) − mean_j Q_h(s,a_j), G = 8 chains from the reference actor π̄; no std division.
  PPO: −mean min(ρA, clip(ρ,1−ε,1+ε)A), ρ = exp(logπ(chain) − logπ̄(chain)). One actor step per critic update.
- Acting (train): SDE-N1 with the Step 2 ε floor. Eval reads: SDE-N1, ODE (σ = 0), BO8 (argmax_h over 8 SDE
  samples), greedy-Q.

## 6. Open points (decided here, listed in the deviation table)
O1 HL centres vs C51 atoms (above). O2 σ, PPO ε for Step 3 from scratch. O3 `rand` includes the base (PROJECT).
O4 MSE loss is ½·squared error (Dopamine `mse_loss`); scale is absorbed by Adam except via ε.
O5 truncation at 27k steps bootstraps (Dopamine stores it as non-terminal in recent versions).
O6 replay < 1M only if memory forces it (deviation). O7 flow actor's own Adam: lr 4.5e-5 → tuned on Pong.
