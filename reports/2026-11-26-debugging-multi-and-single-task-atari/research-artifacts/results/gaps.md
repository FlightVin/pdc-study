# Matched-step gaps

Gap = mean score of 10 evaluation episodes, critic X minus HL-Gauss, same game, seed, step and condition.
HNS gap = difference of human-normalized scores. A-vs-B only at steps ≤ 250k (A4). '—' = not available yet.

## 100,000 steps, sticky_on

| game | seed | A_c51_minus_hl | B_c51_minus_hl | A_gap_minus_B_gap | A_pdc_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|---:|---:|---:|
| Breakout | 1 | +3.4 (+0.118) | +5.4 (+0.188) | -2.0 (-0.069) | — | — |
| Breakout | 2 | — | — | — | — | — |
| Qbert | 1 | +57.5 (+0.004) | +347.5 (+0.026) | -290.0 (-0.022) | — | — |
| Qbert | 2 | — | — | — | — | — |
| Seaquest | 1 | +116.0 (+0.003) | — | — | — | — |
| Seaquest | 2 | — | — | — | — | — |
| Asterix | 1 | +430.0 (+0.052) | — | — | — | — |
| Asterix | 2 | — | — | — | — | — |
| mean HNS gap, seed 1 | | +0.044 (n=4) | +0.107 (n=2) | -0.046 (n=2) | — | — |
| mean HNS gap, seed 2 | | — | — | — | — | — |
| mean HNS gap, all pairs | | +0.044 (n=4) | +0.107 (n=2) | -0.046 (n=2) | — | — |

## 100,000 steps, sticky_off

| game | seed | A_c51_minus_hl | B_c51_minus_hl | A_gap_minus_B_gap | A_pdc_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|---:|---:|---:|
| Breakout | 1 | +2.9 (+0.101) | +20.0 (+0.694) | -17.1 (-0.594) | — | — |
| Breakout | 2 | — | — | — | — | — |
| Qbert | 1 | -2.5 (-0.000) | +225.0 (+0.017) | -227.5 (-0.017) | — | — |
| Qbert | 2 | — | — | — | — | — |
| Seaquest | 1 | -38.0 (-0.001) | — | — | — | — |
| Seaquest | 2 | — | — | — | — | — |
| Asterix | 1 | +70.0 (+0.008) | — | — | — | — |
| Asterix | 2 | — | — | — | — | — |
| mean HNS gap, seed 1 | | +0.027 (n=4) | +0.356 (n=2) | -0.305 (n=2) | — | — |
| mean HNS gap, seed 2 | | — | — | — | — | — |
| mean HNS gap, all pairs | | +0.027 (n=4) | +0.356 (n=2) | -0.305 (n=2) | — | — |

## 250,000 steps, sticky_on

| game | seed | A_c51_minus_hl | B_c51_minus_hl | A_gap_minus_B_gap | A_pdc_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|---:|---:|---:|
| Breakout | 1 | +1.6 (+0.056) | +9.0 (+0.312) | -7.4 (-0.257) | — | — |
| Breakout | 2 | — | — | — | — | — |
| Qbert | 1 | +1737.5 (+0.131) | +127.5 (+0.010) | +1610.0 (+0.121) | — | — |
| Qbert | 2 | — | — | — | — | — |
| Seaquest | 1 | — | — | — | — | — |
| Seaquest | 2 | — | — | — | — | — |
| Asterix | 1 | — | — | — | — | — |
| Asterix | 2 | — | — | — | — | — |
| mean HNS gap, seed 1 | | +0.093 (n=2) | +0.161 (n=2) | -0.068 (n=2) | — | — |
| mean HNS gap, seed 2 | | — | — | — | — | — |
| mean HNS gap, all pairs | | +0.093 (n=2) | +0.161 (n=2) | -0.068 (n=2) | — | — |

## 250,000 steps, sticky_off

| game | seed | A_c51_minus_hl | B_c51_minus_hl | A_gap_minus_B_gap | A_pdc_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|---:|---:|---:|
| Breakout | 1 | -0.8 (-0.028) | +8.8 (+0.306) | -9.6 (-0.333) | — | — |
| Breakout | 2 | — | — | — | — | — |
| Qbert | 1 | +957.5 (+0.072) | -25.0 (-0.002) | +982.5 (+0.074) | — | — |
| Qbert | 2 | — | — | — | — | — |
| Seaquest | 1 | — | — | — | — | — |
| Seaquest | 2 | — | — | — | — | — |
| Asterix | 1 | — | — | — | — | — |
| Asterix | 2 | — | — | — | — | — |
| mean HNS gap, seed 1 | | +0.022 (n=2) | +0.152 (n=2) | -0.130 (n=2) | — | — |
| mean HNS gap, seed 2 | | — | — | — | — | — |
| mean HNS gap, all pairs | | +0.022 (n=2) | +0.152 (n=2) | -0.130 (n=2) | — | — |

## 500,000 steps, sticky_on (Group B extended training)

| game | seed | B_c51_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|
| Breakout | 1 | — | — |
| Breakout | 2 | — | — |
| Qbert | 1 | — | — |
| Qbert | 2 | — | — |
| Seaquest | 1 | — | — |
| Seaquest | 2 | — | — |
| Asterix | 1 | — | — |
| Asterix | 2 | — | — |
| mean HNS gap, seed 1 | | — | — |
| mean HNS gap, seed 2 | | — | — |
| mean HNS gap, all pairs | | — | — |

## 500,000 steps, sticky_off (Group B extended training)

| game | seed | B_c51_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|
| Breakout | 1 | — | — |
| Breakout | 2 | — | — |
| Qbert | 1 | — | — |
| Qbert | 2 | — | — |
| Seaquest | 1 | — | — |
| Seaquest | 2 | — | — |
| Asterix | 1 | — | — |
| Asterix | 2 | — | — |
| mean HNS gap, seed 1 | | — | — |
| mean HNS gap, seed 2 | | — | — |
| mean HNS gap, all pairs | | — | — |

## 1,250,000 steps, sticky_on (Group B extended training)

| game | seed | B_c51_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|
| Breakout | 1 | — | — |
| Breakout | 2 | — | — |
| Qbert | 1 | — | — |
| Qbert | 2 | — | — |
| Seaquest | 1 | — | — |
| Seaquest | 2 | — | — |
| Asterix | 1 | — | — |
| Asterix | 2 | — | — |
| mean HNS gap, seed 1 | | — | — |
| mean HNS gap, seed 2 | | — | — |
| mean HNS gap, all pairs | | — | — |

## 1,250,000 steps, sticky_off (Group B extended training)

| game | seed | B_c51_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|
| Breakout | 1 | — | — |
| Breakout | 2 | — | — |
| Qbert | 1 | — | — |
| Qbert | 2 | — | — |
| Seaquest | 1 | — | — |
| Seaquest | 2 | — | — |
| Asterix | 1 | — | — |
| Asterix | 2 | — | — |
| mean HNS gap, seed 1 | | — | — |
| mean HNS gap, seed 2 | | — | — |
| mean HNS gap, all pairs | | — | — |

## 10,000,000 steps, sticky_on (Group B extended training)

| game | seed | B_c51_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|
| Breakout | 1 | — | — |
| Breakout | 2 | — | — |
| Qbert | 1 | — | — |
| Qbert | 2 | — | — |
| Seaquest | 1 | — | — |
| Seaquest | 2 | — | — |
| Asterix | 1 | — | — |
| Asterix | 2 | — | — |
| mean HNS gap, seed 1 | | — | — |
| mean HNS gap, seed 2 | | — | — |
| mean HNS gap, all pairs | | — | — |

## 10,000,000 steps, sticky_off (Group B extended training)

| game | seed | B_c51_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|
| Breakout | 1 | — | — |
| Breakout | 2 | — | — |
| Qbert | 1 | — | — |
| Qbert | 2 | — | — |
| Seaquest | 1 | — | — |
| Seaquest | 2 | — | — |
| Asterix | 1 | — | — |
| Asterix | 2 | — | — |
| mean HNS gap, seed 1 | | — | — |
| mean HNS gap, seed 2 | | — | — |
| mean HNS gap, all pairs | | — | — |

