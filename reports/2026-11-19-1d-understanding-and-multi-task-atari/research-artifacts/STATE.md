# STATE — pdc-study, study 2 (updated 2026-11-19 23:40 EST)

## Objective
Two programs, both answers by **Mon 2026-11-23 11:00 EST** (H1, project.md §0.1):
- Phase 1 (1-D sketch): state by state, does each critic head (MSE, HL-Gauss, C51, preconditioned C51, QR, two PDC
  types) learn the return law it is meant to learn (exact W1/W2)? Does the "explorer" reading of the professor's
  note do anything (task B, B2)? Due Sun 12:00 (G1).
- Phase 2 (Atari sketch, H1 scope): one 26-game multi-task DrQ-ε+BRC agent; 6 anchors (HL-Gauss, C51, QR,
  preconditioned C51, PDC HL/C51, PDC MSE/QR); lr grid 18 runs at 100k; finals 6 × 3 seeds at 100k; horizon check;
  value bias; per-state W1/W2 diagnostic on 6 grid networks. Due Mon 11:00.

## Established (infrastructure only; no research result yet)
- venv2 built (`$PROJ_DATA/venv2`): Python 3.11.17, jax 0.5.3, flax 0.10.4, optax 0.2.4, envpool 0.8.4, numpy 1.26.4,
  scipy 1.17.1, ale-py 0.12.1, wandb 0.31.1. JAX sees the L40 GPU. (IMPLEMENTATION-LOG 23:25.)
- envpool builds all 26 games with 18 actions; ale-py loads all 26 ROMs and clone/restore works; W&B login valid.
- `PROJ_DATA` holds ckpt/, probes/, uv-cache/, uv-python/, venv/ (+ venv2/, study2/); /data/user_data 173 G / 500 G.
- Kastner et al. Def. 5.2 / Eq. 9 verified: update ϕ ← ϕ − α·CᵀC(p − q), C_ij = 1 if i ≥ j; no scale normalisation.
- BRC Table 4 (via model summary; audit 3 to verify): lr 1e-4, batch 256, buffer 1e5/task, τ 5e-3 every step,
  n = 3, 101 atoms [−10, 10], Impala (128,256,256), LayerNorm, critic depth 2 × 512, task emb. 32 (L1-constrained),
  UTD 2, ε 1→0.01/5000, AdamW wd 1e-4. No C51 curve published; Table 5 gives Atari-100k HNS (MT mean 0.849).

## Uncertain
- Multi-task throughput and memory (the canary decides the H1 fallbacks: >16 h per packed 100k run → grid at 50k).
- Whether `preempt` GPUs start (983 pending at 23:04): upside only.
- BRC protocol details read from a summary (Table 4, Eq. 2–4).

## Recent evidence
- Start-up checks all pass (devrun on standby 11219885, 23:2x).

## Decisions (and why) — see DECISIONS.md
- mta-spec v1 written (research-artifacts/mta-spec.md): life loss terminal (DrQ), no reward clipping, critic depth 2.
- Dev loop: `scripts/study2/devrun.sh` on the `general` standby (AE_DBG_GEN_POOL=1 while developing).

## Blockers
None.

## Next actions
1. Verify the four coding sub-agents' work (wdist, chain, heads, loop) on the standby.
2. Brief Part A heads/learners/driver (after wdist + chain) and the Phase 2 diagnostic (§6.7) and horizon check.
3. Integrate Phase 2, run the 6 canaries (M2: Fri 20:00 grid release).
