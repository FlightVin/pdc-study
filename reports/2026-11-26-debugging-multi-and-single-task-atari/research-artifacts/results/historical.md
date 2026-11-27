# Historical comparison: study-2 multi-task agents on the four study-3 games

Evaluation score = mean of 10 episodes (sticky 0.25, eps 0.001). One multi-task network per seed was trained
on 26 games; the step count is per game. Cells: mean over seeds [per-seed values].

## 100,000 steps per game

| game | HL-Gauss (lr 1e-4) | C51 (lr 1e-4) | C51 (lr 3e-4, study-2 main) | PDC HL-Gauss + C51 (lr 1e-4) |
|---|---|---|---|---|
| Breakout | 19.2 [s1 13, s2 18, s3 20, s4 22, s5 23] | 27.9 [s1 28, s2 26, s3 29] | 25.8 [s1 21, s2 29, s3 27, s4 27] | 34.2 [s1 31, s2 35, s3 35, s4 36] |
| Qbert | 807.0 [s1 765, s2 1150, s3 660, s4 745, s5 715] | 640.8 [s1 350, s2 885, s3 688] | 928.1 [s1 798, s2 1165, s3 512, s4 1238] | 696.2 [s1 895, s2 775, s3 755, s4 360] |
| Seaquest | 384.4 [s1 344, s2 430, s3 340, s4 310, s5 498] | 568.0 [s1 438, s2 612, s3 654] | 781.5 [s1 994, s2 642, s3 760, s4 730] | 578.5 [s1 520, s2 570, s3 558, s4 666] |
| Asterix | 764.0 [s1 650, s2 570, s3 925, s4 955, s5 720] | 1180.0 [s1 1210, s2 1075, s3 1255] | 1167.5 [s1 940, s2 1000, s3 1385, s4 1345] | 1208.8 [s1 1210, s2 1020, s3 1320, s4 1285] |

C51 (lr 1e-4) minus HL-Gauss (lr 1e-4), raw score, per seed present in both:

- Breakout: s1 +15.3, s2 +8.1, s3 +9.1
- Qbert: s1 -415.0, s2 -265.0, s3 +27.5
- Seaquest: s1 +94.0, s2 +182.0, s3 +314.0
- Asterix: s1 +560.0, s2 +505.0, s3 +330.0

## 500,000 steps per game

| game | HL-Gauss (lr 1e-4) | C51 (lr 1e-4) | PDC HL-Gauss + C51 (lr 1e-4) |
|---|---|---|---|
| Breakout | 19.3 [s1 19, s2 19] | 32.2 [s1 36, s2 29] | 33.3 [s1 32, s3 35] |
| Qbert | 1277.5 [s1 1215, s2 1340] | 4766.2 [s1 4762, s2 4770] | 1322.5 [s1 1422, s3 1222] |
| Seaquest | 485.0 [s1 500, s2 470] | 1020.0 [s1 986, s2 1054] | 947.0 [s1 836, s3 1058] |
| Asterix | 1062.5 [s1 1035, s2 1090] | 2052.5 [s1 1895, s2 2210] | 2015.0 [s1 2015, s3 2015] |

C51 (lr 1e-4) minus HL-Gauss (lr 1e-4), raw score, per seed present in both:

- Breakout: s1 +16.5, s2 +9.4
- Qbert: s1 +3547.5, s2 +3430.0
- Seaquest: s1 +486.0, s2 +584.0
- Asterix: s1 +860.0, s2 +1120.0

