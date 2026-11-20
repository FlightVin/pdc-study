"""Multi-task Atari (study 2, Phase 2) package.

The authoritative specification is `reports/2026-11-19-1d-understanding-and-multi-task-atari/research-artifacts/mta-spec.md`.

Learning core: `net.py` (network, spec §2), `heads.py` (distribution primitives, spec §4), `losses.py` (per-head targets
and losses, spec §3–§4), `anchors.py` (the six anchors, `anchors.make(cfg)`), `reference.py` (slow loop reference used
only by tests), `atari_refs.py` (DQN Zoo random/human scores, spec §5).
Environment, replay and training loop: `envs.py`, `replay.py`, `train.py`, `config.py`, `logging_utils.py`.

No submodule is imported here, so that importing one module does not pull in JAX or envpool.
"""
