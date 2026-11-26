# Architecture record (project.md §5.3) — study 3

Source: `src/pdc_mta/net.py` (production commit: see HANDOVER). Counts from dms-core report (one game, 101 atoms/bins,
18 actions), 2026-11-26.

| item | Group A (`--net impala`) | Group B (`--net nature`) |
|---|---|---|
| origin | study-2 network (224a26c), unchanged | study-1 `src/pdc_initial/nets.py` (as `pdc/nets.py` in study 1), re-implemented |
| encoder | IMPALA, channels 128/256/256; per stage conv3×3 → maxpool 3×3/2 → 2 residual blocks (ReLU-conv-ReLU-conv + skip); final ReLU | conv 32 8×8/4 → ReLU → conv 64 4×4/2 → ReLU → conv 64 3×3/1 → ReLU; SAME padding; 11×11×64 = 7,744 features |
| residual connections | yes | no |
| task embedding | learned 1×32 table, L2-normalised, concatenated to encoder features | none |
| torso | LayerNorm → Dense 512 → LayerNorm → ReLU | Dense 512 → ReLU |
| normalisation | 2 LayerNorms | none |
| output heads | dueling per head: V + A − mean A, per atom/bin | one plain linear layer per head (18 × size), not dueling |
| initialisation | flax defaults (lecun-normal kernels, zero biases) | xavier-uniform kernels, zero biases |
| parameters, hl / c51 | 23,125,087 (trunk 22,140,640 + head 984,447) | 4,976,058 (trunk 4,043,424 + head 932,634) |
| parameters, PDC (9 heads) | 31,000,663 | 12,437,130 |
| input | uint8 / 255, 84×84×4 | same |
| precision | float32 | float32 |

Everything outside the network (environment, optimiser, targets, replay, exploration, augmentation, reward
normalisation, evaluation) is the same code path for both groups (`--net` only selects the network; config.py
`Config.net`). PDC heads use each group's head structure (A dueling, B linear) on the shared torso output.
