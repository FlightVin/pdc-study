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
| Seaquest | 1 | +116.0 (+0.003) | +190.0 (+0.004) | -74.0 (-0.002) | — | — |
| Seaquest | 2 | — | — | — | — | — |
| Asterix | 1 | +430.0 (+0.052) | — | — | — | — |
| Asterix | 2 | — | — | — | — | — |
| mean HNS gap, seed 1 | | +0.044 (n=4) | +0.073 (n=3) | -0.031 (n=3) | — | — |
| mean HNS gap, seed 2 | | — | — | — | — | — |
| mean HNS gap, all pairs | | +0.044 (n=4) | +0.073 (n=3) | -0.031 (n=3) | — | — |

## 100,000 steps, sticky_off

| game | seed | A_c51_minus_hl | B_c51_minus_hl | A_gap_minus_B_gap | A_pdc_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|---:|---:|---:|
| Breakout | 1 | +2.9 (+0.101) | +20.0 (+0.694) | -17.1 (-0.594) | — | — |
| Breakout | 2 | — | — | — | — | — |
| Qbert | 1 | -2.5 (-0.000) | +225.0 (+0.017) | -227.5 (-0.017) | — | — |
| Qbert | 2 | — | — | — | — | — |
| Seaquest | 1 | -38.0 (-0.001) | -78.0 (-0.002) | +40.0 (+0.001) | — | — |
| Seaquest | 2 | — | — | — | — | — |
| Asterix | 1 | +70.0 (+0.008) | — | — | — | — |
| Asterix | 2 | — | — | — | — | — |
| mean HNS gap, seed 1 | | +0.027 (n=4) | +0.236 (n=3) | -0.203 (n=3) | — | — |
| mean HNS gap, seed 2 | | — | — | — | — | — |
| mean HNS gap, all pairs | | +0.027 (n=4) | +0.236 (n=3) | -0.203 (n=3) | — | — |

## 250,000 steps, sticky_on

| game | seed | A_c51_minus_hl | B_c51_minus_hl | A_gap_minus_B_gap | A_pdc_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|---:|---:|---:|
| Breakout | 1 | +1.6 (+0.056) | +9.0 (+0.312) | -7.4 (-0.257) | — | — |
| Breakout | 2 | — | — | — | — | — |
| Qbert | 1 | +1737.5 (+0.131) | +127.5 (+0.010) | +1610.0 (+0.121) | — | — |
| Qbert | 2 | — | — | — | — | — |
| Seaquest | 1 | — | +392.0 (+0.009) | — | — | — |
| Seaquest | 2 | — | — | — | — | — |
| Asterix | 1 | +505.0 (+0.061) | — | — | — | — |
| Asterix | 2 | — | — | — | — | — |
| mean HNS gap, seed 1 | | +0.082 (n=3) | +0.110 (n=3) | -0.068 (n=2) | — | — |
| mean HNS gap, seed 2 | | — | — | — | — | — |
| mean HNS gap, all pairs | | +0.082 (n=3) | +0.110 (n=3) | -0.068 (n=2) | — | — |

## 250,000 steps, sticky_off

| game | seed | A_c51_minus_hl | B_c51_minus_hl | A_gap_minus_B_gap | A_pdc_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|---:|---:|---:|
| Breakout | 1 | -0.8 (-0.028) | +8.8 (+0.306) | -9.6 (-0.333) | — | — |
| Breakout | 2 | — | — | — | — | — |
| Qbert | 1 | +957.5 (+0.072) | -25.0 (-0.002) | +982.5 (+0.074) | — | — |
| Qbert | 2 | — | — | — | — | — |
| Seaquest | 1 | — | +234.0 (+0.006) | — | — | — |
| Seaquest | 2 | — | — | — | — | — |
| Asterix | 1 | -105.0 (-0.013) | — | — | — | — |
| Asterix | 2 | — | — | — | — | — |
| mean HNS gap, seed 1 | | +0.011 (n=3) | +0.103 (n=3) | -0.130 (n=2) | — | — |
| mean HNS gap, seed 2 | | — | — | — | — | — |
| mean HNS gap, all pairs | | +0.011 (n=3) | +0.103 (n=3) | -0.130 (n=2) | — | — |

## 500,000 steps, sticky_on (Group B extended training)

| game | seed | B_c51_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|
| Breakout | 1 | +6.3 (+0.219) | — |
| Breakout | 2 | — | — |
| Qbert | 1 | +3475.0 (+0.262) | — |
| Qbert | 2 | — | — |
| Seaquest | 1 | — | — |
| Seaquest | 2 | — | — |
| Asterix | 1 | — | — |
| Asterix | 2 | — | — |
| mean HNS gap, seed 1 | | +0.240 (n=2) | — |
| mean HNS gap, seed 2 | | — | — |
| mean HNS gap, all pairs | | +0.240 (n=2) | — |

## 500,000 steps, sticky_off (Group B extended training)

| game | seed | B_c51_minus_hl | B_pdc_minus_hl |
|---|---:|---:|---:|
| Breakout | 1 | +2.0 (+0.069) | — |
| Breakout | 2 | — | — |
| Qbert | 1 | +3125.0 (+0.235) | — |
| Qbert | 2 | — | — |
| Seaquest | 1 | — | — |
| Seaquest | 2 | — | — |
| Asterix | 1 | — | — |
| Asterix | 2 | — | — |
| mean HNS gap, seed 1 | | +0.152 (n=2) | — |
| mean HNS gap, seed 2 | | — | — |
| mean HNS gap, all pairs | | +0.152 (n=2) | — |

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

