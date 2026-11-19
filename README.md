# pdc-study

Distributional and pseudo-distributional critics on Atari.

This repository holds the code, tests and reports of a reduced-scale replication of
Farebrother et al. (2024), "Stop Regressing" (arXiv 2403.03950), Figure 4. It adds quantile
critics, pseudo-distributional critics (PDC), an OGPO-style flow policy trained by PPO,
and a study of the critics' features under Atari's partial observability.

- `src/pdc_initial/` — the JAX implementation (agents, losses, environments).
- `tests/` — unit tests for every target and loss.
- `reports/` — the reports.
