# H3 Part A deep check — tables and verdicts

Rules: DECISIONS 2026-11-20 19:19 (quoted in scripts/study2/analyze_deepA.py). State means at the final checkpoint unless a state is named. Brackets: 95 % percentile bootstrap interval over seeds.

Fixed points above their residual tolerance: 0.

## P-D1 — QR fixed point versus total error: **supported**

| variant | QR κ = 1: e_fp | e_tot | e_fp / e_tot | QR κ = 0.01: e_fp |
|---|---|---|---|---|
| C | 0.2711 | 0.2470 | 1.098 | 0.0084 |
| S | 0.2338 | 0.2235 | 1.046 | 0.0084 |
| G | 0.4588 | 0.4608 | 0.996 | 0.0146 |
| T | 0.7982 | 0.7533 | 1.060 | 0.1785 |

κ = 1 part: supported; κ = 0.01 part: supported.

## P-D2 — C51 fixed point versus total error: **supported**

| variant | C51 e_fp | e_tot | e_fp / e_tot | e_rep (nearest atom) |
|---|---|---|---|---|
| C | 0.0097 | 0.0385 | 0.251 | 0.0034 |
| S | 0.0076 | 0.0248 | 0.306 | 0.0041 |

## P-D3 — preconditioned C51: same fixed point, larger optimisation noise: **undecided**

| variant | C51 e_sgd | pc51 e_sgd | pc51 higher, disjoint | max |Δp| FP | pc51 residual (solved) | code check |
|---|---|---|---|---|---|---|
| C | 0.0298 [0.0231, 0.0376] | 0.0621 [0.0509, 0.0768] | yes | 0.000000000000 | 6.1e-17 | pass |
| S | 0.0203 [0.0147, 0.0263] | 0.0406 [0.0309, 0.0504] | yes | 0.000000000000 | 9.4e-17 | pass |
| G | 0.0535 [0.0496, 0.0577] | 0.0566 [0.0509, 0.0639] | no | 0.000000000000 | 4.5e-17 | pass |
| T | 0.1819 [0.1693, 0.1936] | 0.1196 [0.1142, 0.1256] | no | 0.000000000000 | 5.6e-18 | pass |

Disjoint and higher in 2 of 4; point estimate higher in 3 of 4.

## P-D4 — HL-Gauss fixed point versus total error: **supported**

| variant | HL-Gauss e_fp | e_tot | e_fp / e_tot | e_rep (nearest bin centre) |
|---|---|---|---|---|
| C | 0.2933 | 0.2967 | 0.989 | 0.0038 |
| S | 0.2552 | 0.2544 | 1.003 | 0.0044 |
| G | 0.4563 | 0.4506 | 1.013 | 0.0297 |
| T | 1.1391 | 1.0576 | 1.077 | 0.1446 |

## P-D5 — C51 levels at the coin state: **supported**

| level | own-target e_fp (s = 10) | e_sgd (s = 10) | own-target e_tot, true V (s = 10) | own-target e_rep |
|---|---|---|---|---|
| L1 | 0.0133 | 0.0867 [0.0530, 0.1239] | 0.0989 | 0.0100 |
| L2 | 0.0133 | 0.0858 [0.0526, 0.1227] | 0.0983 | 0.0100 |
| L3 | 0.0133 | 0.0860 [0.0527, 0.1228] | 0.0985 | 0.0100 |
| L4 | 0.0133 | 0.0863 [0.0530, 0.1232] | 0.0989 | 0.0100 |
| L5 | 0.0133 | 0.0863 [0.0530, 0.1232] | 0.0989 | 0.0100 |
| L6 | 0.0133 | 0.0863 [0.0533, 0.1231] | 0.0989 | 0.0100 |
| L7 | 0.0133 | 0.0866 [0.0535, 0.1234] | 0.0992 | 0.0100 |
| L8 | 0.0133 | 0.0867 [0.0536, 0.1233] | 0.0993 | 0.0100 |

## P-D6 — κ = 1 QR levels: own-target e_fp grows with k: **supported**

| variant | own e_fp L1 | own e_fp L4 | own e_fp L8 | increasing |
|---|---|---|---|---|
| C | 0.0193 | 0.1095 | 0.2140 | yes |
| S | 0.0146 | 0.0799 | 0.1566 | yes |
| G | 0.1291 | 0.3180 | 0.4197 | yes |
| T | 0.1583 | 0.4748 | 0.6868 | yes |

## P-N1 — step-size test of the noise floor: **supported**

| quantity | registered step size (main) | α/4, 4 × updates (N) | factor |
|---|---|---|---|
| c51 (κ 1) | 0.0298 | 0.0166 | 1.791 |
| pdc_hlc51_L8 (κ 1) | 0.0177 | 0.0110 | 1.612 |
| qr (κ 0.01) | 0.0109 | 0.0056 | 1.956 |
| PDC HL+C51 L8, level 1: own-target W1 at s = 10 | 0.0989 | 0.0582 | 1.700 |
| PDC HL+C51 L8, level 2: own-target W1 at s = 10 | 0.0983 | 0.0580 | 1.695 |
| PDC HL+C51 L8, level 3: own-target W1 at s = 10 | 0.0985 | 0.0582 | 1.692 |
| PDC HL+C51 L8, level 4: own-target W1 at s = 10 | 0.0989 | 0.0584 | 1.692 |
| PDC HL+C51 L8, level 5: own-target W1 at s = 10 | 0.0989 | 0.0585 | 1.691 |
| PDC HL+C51 L8, level 6: own-target W1 at s = 10 | 0.0989 | 0.0585 | 1.689 |
| PDC HL+C51 L8, level 7: own-target W1 at s = 10 | 0.0992 | 0.0588 | 1.687 |
| PDC HL+C51 L8, level 8: own-target W1 at s = 10 | 0.0993 | 0.0591 | 1.681 |

## P-S1 — QR: κ against M: **supported**

| variant | M | e_fp κ = 1 | κ = 0.1 | κ = 0.01 | κ effect | M effect | κ = 1 > κ = 0.01 | κ effect > M effect |
|---|---|---|---|---|---|---|---|---|
| C | 32 | 0.2722 | 0.0839 | 0.0084 | 0.2627 | 0.0011 | yes | yes |
| C | 200 | 0.2711 | 0.0840 | 0.0084 | 0.2627 | 0.0011 | yes | yes |
| S | 32 | 0.2350 | 0.0839 | 0.0091 | 0.2255 | 0.0011 | yes | yes |
| S | 200 | 0.2338 | 0.0845 | 0.0084 | 0.2255 | 0.0011 | yes | yes |
| G | 32 | 0.4719 | 0.1134 | 0.0544 | 0.4176 | 0.0398 | yes | yes |
| G | 200 | 0.4588 | 0.0895 | 0.0146 | 0.4176 | 0.0398 | yes | yes |
| T | 32 | 0.9787 | 0.4598 | 0.3881 | 0.5906 | 0.2096 | yes | n/a |
| T | 200 | 0.7982 | 0.2586 | 0.1785 | 0.5906 | 0.2096 | yes | n/a |

## P-M1 — MLP bimodality: **supported**

| step size | lr | seeds | seeds with metric > 0.05 | share | 95 % Wilson interval |
|---|---|---|---|---|---|
| R5 | 0.0015538424037693642 | 40 | 15 | 0.375 | [0.242, 0.530] |
| lower neighbour | 0.0005792093186649751 | 40 | 0 | 0.000 | [0.000, 0.088] |

Failing seeds at R5 (selection metric > 0.05): 15.
- seed 102: metric 0.1523; worst head L4 (w1_own_true state mean 0.2633, worst state 10 at 0.8559)
- seed 103: metric 0.1521; worst head L4 (w1_own_true state mean 0.2630, worst state 10 at 0.8560)
- seed 104: metric 0.1493; worst head L4 (w1_own_true state mean 0.2619, worst state 10 at 0.8568)
- seed 106: metric 0.1575; worst head L4 (w1_own_true state mean 0.2628, worst state 10 at 0.8573)
- seed 111: metric 0.1504; worst head L4 (w1_own_true state mean 0.2618, worst state 10 at 0.8572)
- seed 112: metric 0.1513; worst head L4 (w1_own_true state mean 0.2626, worst state 10 at 0.8558)
- seed 116: metric 0.1548; worst head L4 (w1_own_true state mean 0.2642, worst state 10 at 0.8555)
- seed 118: metric 0.1571; worst head L4 (w1_own_true state mean 0.2659, worst state 10 at 0.8559)
- seed 120: metric 0.1525; worst head L4 (w1_own_true state mean 0.2630, worst state 10 at 0.8566)
- seed 122: metric 0.1541; worst head L4 (w1_own_true state mean 0.2622, worst state 10 at 0.8585)
- seed 126: metric 0.1512; worst head L4 (w1_own_true state mean 0.2643, worst state 10 at 0.8569)
- seed 127: metric 0.1561; worst head L4 (w1_own_true state mean 0.2623, worst state 10 at 0.8572)
- seed 134: metric 0.1511; worst head L4 (w1_own_true state mean 0.2623, worst state 10 at 0.8567)
- seed 136: metric 0.1508; worst head L4 (w1_own_true state mean 0.2627, worst state 10 at 0.8563)
- seed 139: metric 0.1520; worst head L4 (w1_own_true state mean 0.2652, worst state 10 at 0.8541)

Failing seeds at lower neighbour (selection metric > 0.05): 0.

## V1 — independent W1 recomputation: **supported**

Entries checked: 48000; max |Δ| = 2.9e-07; entries with |Δ| > 1e-3: 0; NaN mismatches: 0; missing runs: 0.

## V2 — Phase 1 test suites: **supported**

pytest summary: `127 passed in 88.55s (0:01:28)`

## V3 — report-phase rerun is bit-identical: **supported**

| comparison | table arrays | tables bit-identical | every array bit-identical |
|---|---|---|---|
| v3_C_c51 | 1 | yes | yes |
| v3_G_pdc_mseqr_L8 | 9 | yes | yes |

## V4 — per-state statements of report 00: **refuted**

| statement | stated | computed | precision | check |
|---|---|---|---|---|
| A4 C: max over states |W1 − MAD| (§6.3) | 0.0000 | 5.0e-11 | 5e-05 | ok |
| A4 S: max over states |W1 − MAD| (§6.3) | 0.0008 | 0.0008 | 5e-05 | ok |
| A4 G: max over states |W1 − MAD| (§6.3) | 0.0003 | 0.0003 | 5e-05 | ok |
| A4 T: max over states |W1 − MAD| (§6.3) | 0.0015 | 0.0015 | 5e-05 | ok |
| A2 C: HL-Gauss + C51 levels, L4 and L8: W1 at s = 0 (§6.4) | 0.345–0.346 | 0.3450–0.3456 | 0.0005 | ok |
| A2 C: HL-Gauss + C51 levels, L4 and L8: largest deviation from γ^(10 − s) (§6.4) | 0.098–0.099 | 0.0983–0.0993 | 0.0005 | ok |
| A2 C: HL-Gauss + C51 levels, L4 and L8: state of the largest deviation (§6.4) | [10] | [10] | 0 | ok |
| A2 C: MSE + QR levels, κ = 0.01, L4: W1 at s = 0 (§6.4) | 0.348–0.348 | 0.3478–0.3485 | 0.0005 | ok |
| A2 C: MSE + QR levels, κ = 0.01, L4: largest deviation from γ^(10 − s) (§6.4) | 0.017–0.028 | 0.0173–0.0280 | 0.0005 | ok |
| A2 C: MSE + QR levels, κ = 0.01, L8: W1 at s = 0 (§6.4) | 0.346–0.349 | 0.3461–0.3485 | 0.0005 | ok |
| A2 C: MSE + QR levels, κ = 0.01, L8: largest deviation from γ^(10 − s) (§6.4) | 0.029–0.044 | 0.0289–0.0441 | 0.0005 | ok |
| A2 C: MSE + QR levels, κ = 1, L4 and L8: W1 at s = 0 (§6.4) | 0.329–0.341 | 0.3285–0.3406 | 0.0005 | OFF |
| A2 C: MSE + QR levels, κ = 1, L4 and L8: largest deviation from γ^(10 − s) (§6.4) | 0.39–0.62 | 0.3870–0.6185 | 0.005 | ok |
| A2 C: MSE + QR levels, κ = 1, L4 and L8: state of the largest deviation (§6.4) | [8, 9, 10] | [8, 9, 10] | 0 | ok |
| A1 C, HL+C51 L8 own target (true V): below about 0.02 left of s = 10 − k (§6.4) | below about 0.02 left of s = 10 − k | 0.006–0.035 | 0.02 | ok |
| A1 C, HL+C51 L8 own target (true V): about 0.06 on s = 10 − k (§6.4) | about 0.06 on s = 10 − k | 0.062–0.067 | 0.02 | ok |
| A1 C, HL+C51 L8 own target (true V): about 0.04 between s = 10 − k and the coin (§6.4) | about 0.04 between s = 10 − k and the coin | 0.041–0.061; off: L2 s9 0.060, L3 s9 0.060, L4 s9 0.060, L5 s9 0.061, L6 s9 0.061, L7 s9 0.061, L8 s9 0.061 | 0.02 | OFF |
| A1 C, HL+C51 L8 own target (true V): about 0.1 at the coin state s = 10 (§6.4) | about 0.1 at the coin state s = 10 | 0.098–0.099 | 0.02 | ok |

Informational (state means, not part of the V4 verdict):

| statement | stated | computed | check |
|---|---|---|---|
| A1 state means, C51 and κ = 0.01 QR levels in C and S | 0.011–0.03 | 0.0107–0.0281 | ok |
| A1 state means, the same in G | 0.02–0.09 | 0.0226–0.0944 | ok |
| A1 state means, the same in T | 0.19–0.29 | 0.1949–0.2943 | ok |
| A1 state means, κ = 1 QR levels, C (pdc_mseqr_L4): 0.037 at L1, 0.126 at L4 | 0.037, 0.126 | 0.037 at L1, 0.126 at L4 | ok |
| A1 state means, κ = 1 QR levels, C (pdc_mseqr_L8): 0.037 at L1, 0.126 at L4 | 0.037, 0.126 | 0.043 at L1, 0.122 at L4 | OFF |

## Summary

| prediction | verdict |
|---|---|
| P-D1 | supported |
| P-D2 | supported |
| P-D3 | undecided |
| P-D4 | supported |
| P-D5 | supported |
| P-D6 | supported |
| P-N1 | supported |
| P-S1 | supported |
| P-M1 | supported |
| V1 | supported |
| V2 | supported |
| V3 | supported |
| V4 | refuted |
