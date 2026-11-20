# FINDINGS — append-only durable results

<!-- `ae harvest` appends one line per harvested experiment. Add a dated entry for every durable
     conclusion, with the evidence (result path, numbers, SE) and how it was verified. Correct an
     entry by appending a dated CORRECTION; never edit history silently. -->
- 2026-11-19 23:53 [verification, not a research result] Variant T GT vs 10⁶ Monte Carlo episodes per state, both
  clipped to [−10, 10]: W1 0.0017–0.0066 (all 20 states ≤ 0.005 + 3·SE, SE 0.0005–0.0022); MC-vs-MC baseline
  0.0023–0.0074. Script scripts/study2/t_mc_check.py at aa480ed+; run on standby 11219885 (devrun). Unit tests at
  aa480ed: C, S, G pass the unclipped rule at n = 2×10⁵ (max W1 0.0027 / 0.0026 / 0.0052).
- 2026-11-20  **pmt-canary-hl**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220966  results=slurm-agentic-engineering/results/pmt-canary-hl/
- 2026-11-20  **pmt-canary-c51**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220967  results=slurm-agentic-engineering/results/pmt-canary-c51/
- 2026-11-20  **pmt-canary-qr**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220968  results=slurm-agentic-engineering/results/pmt-canary-qr/
- 2026-11-20  **pmt-canary-c51-precond**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220969  results=slurm-agentic-engineering/results/pmt-canary-c51-precond/
- 2026-11-20  **p1d-a-tabg-C**  COMPLETED  sha=91967f9d80f7d0337719b9ed4dbac0d182532c1b  job=11221390  results=slurm-agentic-engineering/results/p1d-a-tabg-C/
- 2026-11-20  **pmt-canary-pdc-hl-c51**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220971  results=slurm-agentic-engineering/results/pmt-canary-pdc-hl-c51/
- 2026-11-20  **pmt-canary-pdc-mse-qr**  COMPLETED  sha=97196128a207aa27e7b4d375f486c18d5058a0a9  job=11220972  results=slurm-agentic-engineering/results/pmt-canary-pdc-mse-qr/
- 2026-11-20  **p1d-a-mlp-C**  COMPLETED  sha=8ff0f054732f738bbc8af5b5763280820a6ef074  job=11221653  results=slurm-agentic-engineering/results/p1d-a-mlp-C/
- 2026-11-20  **p1d-a-tab200**  COMPLETED  sha=7447e410a2c7840987a4eca076fcb46545052803  job=11221576  results=slurm-agentic-engineering/results/p1d-a-tab200/
- 2026-11-20 04:37 **p1d-a-tab200 (Part A tabular, 5 variants × 9 learners + κ 0.01 control for 3 QR learners;
  sweep 200k, R7 one extension to 400k; 10 reporting seeds).** Selection-metric level only; per-head and per-state
  analysis and the 0.9T→T convergence check at 400k are pending (they need the npz on compute).
  (1) GT MC check (10⁶ episodes): C, D, S, G pass 20/20 (max W1 0.0018, 0, 0.0014, 0.0029); T unclipped 18/20 as
  expected (DECISIONS 23:53; clipped check to rerun). (2) R7 extension to 400k triggered for C 6/12, S 7/12,
  G 10/12, T 0/12 runs; D triggers only at numerical zero (metric ≤ 3e-5 for all learners: D is learned exactly).
  (3) Step size still at the grid edge after the extension: MSE on G and T (low edge, 9.8e-4); D only at numerical
  zero. (4) Quantile Huber κ: κ 0.01 lowers the QR metric from 0.247 → 0.019 (C), 0.223 → 0.018 (S),
  0.461 → 0.038 (G), 0.753 → 0.302 (T); same direction for pdc_mseqr L4/L8 (C 0.069 → 0.011, 0.122 → 0.017).
- 2026-11-20  **p1d-b-m2**  COMPLETED  sha=8ff0f054732f738bbc8af5b5763280820a6ef074  job=11221702  results=slurm-agentic-engineering/results/p1d-b-m2/
- 2026-11-20  **p1d-b-m13**  COMPLETED  sha=8ff0f054732f738bbc8af5b5763280820a6ef074  job=11221703  results=slurm-agentic-engineering/results/p1d-b-m13/
