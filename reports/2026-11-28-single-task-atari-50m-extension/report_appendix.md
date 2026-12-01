# Appendix to the preliminary report: per-run results, comparators and reproduction

This appendix holds the detailed tables behind [report.md](report.md). Every number comes from the analysis outputs in
`research-artifacts/results/interim-20261201/` (64 finished runs). The plain and LayerNorm control values are
identical to the earlier analysis of the 48 controls.

## A. Per-run results

### A.1a Per-run evaluation summary, sticky 0.25 (primary)

Final = mean of 100 episodes at 50M (± standard error over episodes). Area = trapezoidal area under the evaluation curve divided by the step span. Last 5M = mean (± standard deviation) of the 20 evaluation points from 45.25M to 50M.

| network | behavior | game | method | seed | 10M | 50M ± SE | area 0–50M | area 0–10M | area 10–50M | last 5M mean ± sd |
|---|---|---|---|---|---|---|---|---|---|---|
| plain | mean | Breakout | C51 | 1 | 60.0 | 57.3 ± 3.5 | 36.6 | 28.0 | 38.8 | 44.7 ± 15.1 |
| plain | mean | Breakout | C51 | 2 | 36.5 | 20.1 ± 1.3 | 30.5 | 28.7 | 31.0 | 20.1 ± 7.6 |
| plain | mean | Breakout | HL-Gauss | 1 | 34.7 | 39.7 ± 2.6 | 39.1 | 31.3 | 41.1 | 25.1 ± 12.3 |
| plain | mean | Breakout | HL-Gauss | 2 | 26.4 | 30.3 ± 2.0 | 33.3 | 24.0 | 35.6 | 32.5 ± 12.4 |
| plain | mean | Breakout | PDC | 1 | 23.7 | 10.7 ± 1.1 | 23.3 | 27.3 | 22.3 | 24.3 ± 10.6 |
| plain | mean | Breakout | PDC | 2 | 23.5 | 19.6 ± 1.7 | 26.8 | 28.5 | 26.3 | 24.8 ± 8.6 |
| plain | mean | Qbert | C51 | 1 | 2,590.0 | 4,336.8 ± 190.9 | 3,989.6 | 1,361.7 | 4,646.6 | 4,598.6 ± 715.7 |
| plain | mean | Qbert | C51 | 2 | 3,532.8 | 5,440.8 ± 67.6 | 3,828.4 | 1,553.3 | 4,397.2 | 4,734.4 ± 655.5 |
| plain | mean | Qbert | HL-Gauss | 1 | 4,903.8 | 5,443.0 ± 95.0 | 4,385.4 | 2,250.7 | 4,919.1 | 6,490.9 ± 1,549.2 |
| plain | mean | Qbert | HL-Gauss | 2 | 4,360.0 | 8,035.2 ± 121.7 | 5,099.3 | 1,884.0 | 5,903.2 | 7,630.9 ± 764.7 |
| plain | mean | Qbert | PDC | 1 | 2,518.8 | 4,674.5 ± 110.3 | 3,496.5 | 1,373.0 | 4,027.4 | 4,134.5 ± 653.8 |
| plain | mean | Qbert | PDC | 2 | 1,482.8 | 4,349.8 ± 139.9 | 3,029.9 | 1,235.4 | 3,478.5 | 3,760.6 ± 1,031.9 |
| plain | mean | Seaquest | C51 | 1 | 1,868.2 | 1,898.9 ± 175.9 | 2,905.0 | 1,228.2 | 3,324.2 | 2,447.4 ± 1,065.4 |
| plain | mean | Seaquest | C51 | 2 | 2,468.6 | 1,811.8 ± 107.8 | 1,340.4 | 1,377.4 | 1,331.2 | 1,673.3 ± 322.2 |
| plain | mean | Seaquest | HL-Gauss | 1 | 3,590.0 | 6,215.4 ± 157.8 | 5,072.4 | 2,452.0 | 5,727.5 | 6,539.7 ± 737.7 |
| plain | mean | Seaquest | HL-Gauss | 2 | 5,202.8 | 6,686.0 ± 163.7 | 5,489.9 | 2,748.6 | 6,175.2 | 6,221.8 ± 1,195.2 |
| plain | mean | Seaquest | PDC | 1 | 4,184.4 | 6,136.4 ± 159.1 | 3,890.2 | 2,016.9 | 4,358.6 | 5,024.8 ± 914.8 |
| plain | mean | Seaquest | PDC | 2 | 1,683.4 | 782.4 ± 29.5 | 1,922.1 | 1,725.6 | 1,971.3 | 631.5 ± 210.6 |
| plain | mean | Asterix | C51 | 1 | 7,153.0 | 7,254.5 ± 486.8 | 5,793.0 | 4,474.6 | 6,122.6 | 5,902.5 ± 1,893.9 |
| plain | mean | Asterix | C51 | 2 | 6,052.0 | 4,896.0 ± 335.4 | 5,501.5 | 3,692.4 | 5,953.8 | 7,543.3 ± 2,360.5 |
| plain | mean | Asterix | HL-Gauss | 1 | 3,971.0 | 5,372.5 ± 530.5 | 5,980.7 | 3,115.0 | 6,697.1 | 6,840.6 ± 2,513.3 |
| plain | mean | Asterix | HL-Gauss | 2 | 3,309.5 | 9,242.0 ± 848.6 | 5,576.1 | 3,054.4 | 6,206.5 | 7,668.1 ± 3,259.8 |
| plain | mean | Asterix | PDC | 1 | 4,564.5 | 3,748.5 ± 336.5 | 5,200.2 | 2,710.7 | 5,822.6 | 6,811.4 ± 2,699.4 |
| plain | mean | Asterix | PDC | 2 | 4,636.5 | 7,992.5 ± 502.2 | 5,372.6 | 3,210.1 | 5,913.2 | 6,407.4 ± 1,654.0 |
| plain | upper-tail | Breakout | C51 | 1 | 37.9 | 46.2 ± 2.1 | 38.6 | 27.1 | 41.5 | 41.1 ± 14.2 |
| plain | upper-tail | Breakout | C51 | 2 | 13.2 | 6.0 ± 0.6 | 25.8 | 23.8 | 26.3 | 13.3 ± 9.1 |
| plain | upper-tail | Breakout | PDC | 1 | 24.4 | 11.2 ± 0.9 | 25.5 | 31.3 | 24.0 | 17.2 ± 3.8 |
| plain | upper-tail | Breakout | PDC | 2 | 30.4 | 17.2 ± 1.3 | 26.7 | 26.5 | 26.7 | 18.5 ± 5.9 |
| plain | upper-tail | Qbert | C51 | 1 | 1,925.5 | 8,841.5 ± 310.0 | 4,686.5 | 3,404.9 | 5,006.9 | 6,855.6 ± 2,369.1 |
| plain | upper-tail | Qbert | C51 | 2 | 3,932.2 | 3,938.2 ± 220.3 | 4,542.1 | 2,815.6 | 4,973.8 | 5,281.4 ± 1,477.0 |
| plain | upper-tail | Qbert | PDC | 1 | 1,452.8 | 4,425.5 ± 85.5 | 3,034.8 | 1,239.8 | 3,483.6 | 4,071.7 ± 411.9 |
| plain | upper-tail | Qbert | PDC | 2 | 1,199.0 | 4,832.5 ± 106.6 | 3,232.4 | 1,225.6 | 3,734.1 | 4,021.0 ± 747.3 |
| plain | upper-tail | Seaquest | C51 | 1 | 3,313.8 | 1,753.1 ± 77.6 | 1,562.6 | 1,604.8 | 1,552.1 | 1,877.8 ± 252.2 |
| plain | upper-tail | Seaquest | C51 | 2 | 4,235.4 | 6,521.0 ± 103.2 | 4,881.7 | 2,394.9 | 5,503.5 | 6,253.6 ± 578.8 |
| plain | upper-tail | Seaquest | PDC | 1 | 1,356.0 | 275.0 ± 9.8 | 1,411.0 | 1,461.6 | 1,398.3 | 636.4 ± 321.4 |
| plain | upper-tail | Seaquest | PDC | 2 | 1,501.6 | 1,147.4 ± 39.3 | 1,100.5 | 1,242.9 | 1,064.9 | 1,219.2 ± 316.5 |
| plain | upper-tail | Asterix | C51 | 1 | 5,815.0 | 7,219.0 ± 399.6 | 6,122.7 | 4,153.3 | 6,615.1 | 6,391.4 ± 1,549.9 |
| plain | upper-tail | Asterix | C51 | 2 | 7,197.5 | 5,544.0 ± 286.8 | 5,354.7 | 4,532.0 | 5,560.4 | 4,969.9 ± 957.0 |
| plain | upper-tail | Asterix | PDC | 1 | 3,736.5 | 5,231.5 ± 262.9 | 5,114.0 | 2,987.1 | 5,645.7 | 6,153.1 ± 1,032.7 |
| plain | upper-tail | Asterix | PDC | 2 | 4,195.0 | 7,187.5 ± 329.7 | 5,247.1 | 2,848.1 | 5,846.9 | 6,767.4 ± 1,398.2 |
| layernorm | mean | Breakout | C51 | 1 | 27.2 | 160.5 ± 11.4 | 86.9 | 21.2 | 103.3 | 184.7 ± 53.7 |
| layernorm | mean | Breakout | C51 | 2 | 31.3 | 157.5 ± 11.5 | 102.7 | 34.2 | 119.8 | 188.9 ± 54.9 |
| layernorm | mean | Breakout | HL-Gauss | 1 | 51.9 | 86.3 ± 6.8 | 61.1 | 35.3 | 67.5 | 82.1 ± 25.7 |
| layernorm | mean | Breakout | HL-Gauss | 2 | 59.6 | 71.1 ± 5.4 | 64.5 | 42.1 | 70.1 | 63.2 ± 20.7 |
| layernorm | mean | Breakout | PDC | 1 | 31.3 | 39.9 ± 3.4 | 41.4 | 37.3 | 42.4 | 41.6 ± 7.5 |
| layernorm | mean | Breakout | PDC | 2 | 36.3 | 40.0 ± 4.0 | 39.9 | 26.0 | 43.3 | 45.8 ± 16.7 |
| layernorm | mean | Qbert | C51 | 1 | 4,634.0 | 15,293.2 ± 648.1 | 10,982.6 | 2,048.6 | 13,216.1 | 18,643.3 ± 3,611.3 |
| layernorm | mean | Qbert | C51 | 2 | 4,723.0 | 18,143.2 ± 364.7 | 11,018.1 | 2,095.5 | 13,248.7 | 17,655.7 ± 2,772.8 |
| layernorm | mean | Qbert | HL-Gauss | 1 | 4,338.8 | 18,227.5 ± 294.7 | 9,945.8 | 2,169.7 | 11,889.9 | 16,046.4 ± 1,613.5 |
| layernorm | mean | Qbert | HL-Gauss | 2 | 4,856.5 | 15,942.5 ± 242.3 | 11,233.0 | 2,159.6 | 13,501.4 | 15,626.1 ± 932.9 |
| layernorm | mean | Qbert | PDC | 1 | 4,284.0 | 14,073.2 ± 324.1 | 9,008.2 | 2,095.9 | 10,736.3 | 13,923.3 ± 1,236.9 |
| layernorm | mean | Qbert | PDC | 2 | 4,826.0 | 13,988.8 ± 301.9 | 8,803.6 | 1,869.5 | 10,537.1 | 14,319.3 ± 1,342.9 |
| layernorm | mean | Seaquest | C51 | 1 | 2,202.5 | 10,093.1 ± 650.8 | 5,779.7 | 1,963.3 | 6,733.7 | 10,134.3 ± 2,898.6 |
| layernorm | mean | Seaquest | C51 | 2 | 3,010.8 | 8,941.7 ± 654.7 | 5,881.1 | 1,567.2 | 6,959.5 | 8,889.1 ± 1,976.0 |
| layernorm | mean | Seaquest | HL-Gauss | 1 | 6,198.6 | 8,760.9 ± 187.3 | 6,937.4 | 3,369.9 | 7,829.3 | 8,404.4 ± 658.7 |
| layernorm | mean | Seaquest | HL-Gauss | 2 | 5,150.4 | 7,492.6 ± 200.4 | 6,603.9 | 3,448.3 | 7,392.9 | 8,138.9 ± 746.2 |
| layernorm | mean | Seaquest | PDC | 1 | 5,798.4 | 8,956.8 ± 239.6 | 7,073.9 | 4,585.1 | 7,696.1 | 8,589.4 ± 836.7 |
| layernorm | mean | Seaquest | PDC | 2 | 2,258.3 | 4,083.1 ± 332.9 | 4,907.6 | 1,871.3 | 5,666.7 | 7,227.4 ± 1,829.0 |
| layernorm | mean | Asterix | C51 | 1 | 7,376.0 | 27,079.0 ± 2,560.0 | 17,526.5 | 4,122.4 | 20,877.5 | 28,119.2 ± 12,900.1 |
| layernorm | mean | Asterix | C51 | 2 | 4,277.0 | 29,529.0 ± 3,076.9 | 14,818.6 | 3,591.9 | 17,625.3 | 26,943.2 ± 10,133.2 |
| layernorm | mean | Asterix | HL-Gauss | 1 | 5,015.0 | 17,668.5 ± 1,849.8 | 11,845.4 | 4,098.1 | 13,782.2 | 19,385.7 ± 8,111.2 |
| layernorm | mean | Asterix | HL-Gauss | 2 | 6,307.5 | 30,917.5 ± 2,220.3 | 11,130.5 | 3,822.8 | 12,957.5 | 20,427.1 ± 7,214.2 |
| layernorm | mean | Asterix | PDC | 1 | 5,515.5 | 28,825.0 ± 2,517.1 | 10,200.5 | 3,321.9 | 11,920.2 | 18,478.2 ± 11,087.4 |
| layernorm | mean | Asterix | PDC | 2 | 4,775.5 | 28,801.5 ± 2,874.7 | 11,899.8 | 3,618.9 | 13,970.0 | 19,704.6 ± 7,598.1 |

### A.1b Per-run evaluation summary, sticky 0

Final = mean of 100 episodes at 50M (± standard error over episodes). Area = trapezoidal area under the evaluation curve divided by the step span. Last 5M = mean (± standard deviation) of the 20 evaluation points from 45.25M to 50M.

| network | behavior | game | method | seed | 10M | 50M ± SE | area 0–50M | area 0–10M | area 10–50M | last 5M mean ± sd |
|---|---|---|---|---|---|---|---|---|---|---|
| plain | mean | Breakout | C51 | 1 | 61.7 | 44.6 ± 1.1 | 50.1 | 33.3 | 54.2 | 58.9 ± 39.7 |
| plain | mean | Breakout | C51 | 2 | 22.2 | 8.3 ± 0.3 | 34.2 | 35.3 | 33.9 | 22.1 ± 17.2 |
| plain | mean | Breakout | HL-Gauss | 1 | 37.8 | 55.6 ± 1.2 | 56.4 | 35.6 | 61.7 | 41.7 ± 31.6 |
| plain | mean | Breakout | HL-Gauss | 2 | 54.2 | 31.5 ± 1.7 | 36.0 | 29.6 | 37.6 | 34.5 ± 19.8 |
| plain | mean | Breakout | PDC | 1 | 27.8 | 9.3 ± 0.6 | 31.0 | 34.7 | 30.1 | 33.2 ± 20.3 |
| plain | mean | Breakout | PDC | 2 | 21.5 | 11.3 ± 0.7 | 33.3 | 26.5 | 35.0 | 30.6 ± 24.2 |
| plain | mean | Qbert | C51 | 1 | 1,266.5 | 5,263.2 ± 15.8 | 4,279.1 | 1,553.3 | 4,960.5 | 5,069.5 ± 463.8 |
| plain | mean | Qbert | C51 | 2 | 4,605.0 | 5,711.2 ± 17.7 | 4,146.7 | 1,585.4 | 4,787.1 | 5,169.1 ± 554.5 |
| plain | mean | Qbert | HL-Gauss | 1 | 5,097.8 | 5,896.5 ± 47.1 | 5,172.9 | 2,107.7 | 5,939.1 | 9,739.1 ± 5,027.7 |
| plain | mean | Qbert | HL-Gauss | 2 | 4,687.0 | 8,346.5 ± 8.2 | 5,714.6 | 2,041.3 | 6,632.9 | 8,363.0 ± 484.1 |
| plain | mean | Qbert | PDC | 1 | 4,414.5 | 4,949.0 ± 54.7 | 3,848.6 | 1,501.0 | 4,435.5 | 4,320.9 ± 1,311.9 |
| plain | mean | Qbert | PDC | 2 | 1,226.8 | 5,139.0 ± 57.0 | 3,621.6 | 1,226.9 | 4,220.3 | 4,514.3 ± 1,554.1 |
| plain | mean | Seaquest | C51 | 1 | 2,365.4 | 1,213.0 ± 73.9 | 2,873.5 | 1,200.5 | 3,291.8 | 2,472.9 ± 1,313.8 |
| plain | mean | Seaquest | C51 | 2 | 2,319.1 | 2,329.9 ± 52.4 | 1,406.7 | 1,434.9 | 1,399.6 | 1,795.4 ± 833.5 |
| plain | mean | Seaquest | HL-Gauss | 1 | 4,800.4 | 5,895.6 ± 71.9 | 5,372.2 | 2,614.3 | 6,061.7 | 6,609.1 ± 1,361.4 |
| plain | mean | Seaquest | HL-Gauss | 2 | 5,274.4 | 5,994.4 ± 148.5 | 5,651.1 | 2,685.9 | 6,392.4 | 6,681.3 ± 1,577.2 |
| plain | mean | Seaquest | PDC | 1 | 4,549.6 | 6,619.6 ± 135.3 | 4,102.3 | 2,218.7 | 4,573.2 | 5,542.1 ± 1,068.6 |
| plain | mean | Seaquest | PDC | 2 | 891.8 | 760.0 ± 14.6 | 1,916.0 | 1,682.3 | 1,974.5 | 605.6 ± 374.3 |
| plain | mean | Asterix | C51 | 1 | 9,707.0 | 8,079.5 ± 213.3 | 6,761.5 | 4,994.6 | 7,203.2 | 7,710.0 ± 4,432.9 |
| plain | mean | Asterix | C51 | 2 | 8,234.0 | 5,960.0 ± 209.5 | 7,501.9 | 5,008.2 | 8,125.4 | 9,846.2 ± 4,381.5 |
| plain | mean | Asterix | HL-Gauss | 1 | 2,665.5 | 1,576.0 ± 102.0 | 7,110.6 | 3,390.3 | 8,040.7 | 7,670.3 ± 4,927.1 |
| plain | mean | Asterix | HL-Gauss | 2 | 2,258.5 | 20,898.0 ± 633.3 | 6,385.1 | 3,339.5 | 7,146.5 | 7,006.4 ± 5,041.6 |
| plain | mean | Asterix | PDC | 1 | 4,701.5 | 2,066.5 ± 181.9 | 6,441.1 | 3,008.3 | 7,299.3 | 8,117.8 ± 5,183.1 |
| plain | mean | Asterix | PDC | 2 | 5,881.5 | 8,474.0 ± 359.3 | 5,516.6 | 3,558.6 | 6,006.1 | 7,753.4 ± 4,313.7 |
| plain | upper-tail | Breakout | C51 | 1 | 38.3 | 46.5 ± 1.7 | 42.7 | 23.8 | 47.5 | 42.2 ± 16.5 |
| plain | upper-tail | Breakout | C51 | 2 | 9.3 | 3.6 ± 0.1 | 29.8 | 25.1 | 31.0 | 14.9 ± 13.6 |
| plain | upper-tail | Breakout | PDC | 1 | 15.4 | 16.1 ± 0.8 | 28.7 | 38.8 | 26.2 | 17.6 ± 9.6 |
| plain | upper-tail | Breakout | PDC | 2 | 40.4 | 8.2 ± 0.2 | 32.6 | 26.7 | 34.1 | 22.5 ± 16.8 |
| plain | upper-tail | Qbert | C51 | 1 | 1,717.8 | 11,905.5 ± 77.9 | 5,429.9 | 4,380.1 | 5,692.4 | 8,164.1 ± 2,818.9 |
| plain | upper-tail | Qbert | C51 | 2 | 4,132.5 | 4,986.8 ± 56.0 | 5,830.0 | 3,679.6 | 6,367.6 | 6,692.3 ± 2,671.5 |
| plain | upper-tail | Qbert | PDC | 1 | 1,417.8 | 4,728.5 ± 4.2 | 3,231.6 | 1,338.8 | 3,704.8 | 4,505.3 ± 313.7 |
| plain | upper-tail | Qbert | PDC | 2 | 1,294.2 | 5,192.2 ± 13.4 | 3,628.4 | 1,290.9 | 4,212.8 | 4,817.9 ± 956.5 |
| plain | upper-tail | Seaquest | C51 | 1 | 3,762.2 | 278.2 ± 38.5 | 1,651.3 | 1,597.0 | 1,664.9 | 1,953.6 ± 817.8 |
| plain | upper-tail | Seaquest | C51 | 2 | 5,308.4 | 4,636.8 ± 71.5 | 5,196.0 | 2,369.5 | 5,902.6 | 6,684.3 ± 901.6 |
| plain | upper-tail | Seaquest | PDC | 1 | 1,198.2 | 261.0 ± 4.0 | 1,374.1 | 1,401.8 | 1,367.2 | 623.7 ± 301.0 |
| plain | upper-tail | Seaquest | PDC | 2 | 1,671.6 | 994.6 ± 31.2 | 1,119.1 | 1,327.2 | 1,067.1 | 1,253.1 ± 446.9 |
| plain | upper-tail | Asterix | C51 | 1 | 3,841.5 | 6,528.5 ± 206.5 | 7,707.3 | 4,226.8 | 8,577.5 | 7,125.7 ± 3,979.4 |
| plain | upper-tail | Asterix | C51 | 2 | 8,261.0 | 5,741.0 ± 197.5 | 6,720.2 | 5,167.1 | 7,108.5 | 6,604.1 ± 3,272.3 |
| plain | upper-tail | Asterix | PDC | 1 | 3,900.0 | 8,196.0 ± 74.6 | 5,767.7 | 3,332.6 | 6,376.5 | 6,949.1 ± 2,283.6 |
| plain | upper-tail | Asterix | PDC | 2 | 4,392.0 | 5,457.0 ± 180.0 | 5,980.8 | 2,898.9 | 6,751.3 | 7,700.6 ± 1,849.5 |
| layernorm | mean | Breakout | C51 | 1 | 11.6 | 248.9 ± 6.9 | 126.4 | 29.1 | 150.7 | 270.6 ± 108.0 |
| layernorm | mean | Breakout | C51 | 2 | 32.8 | 275.3 ± 4.8 | 133.5 | 39.0 | 157.1 | 202.2 ± 92.2 |
| layernorm | mean | Breakout | HL-Gauss | 1 | 58.7 | 49.6 ± 2.8 | 83.2 | 37.0 | 94.8 | 107.1 ± 65.2 |
| layernorm | mean | Breakout | HL-Gauss | 2 | 53.8 | 102.0 ± 4.9 | 88.1 | 52.5 | 97.0 | 135.0 ± 105.1 |
| layernorm | mean | Breakout | PDC | 1 | 36.8 | 53.9 ± 3.6 | 47.6 | 39.7 | 49.6 | 71.5 ± 48.0 |
| layernorm | mean | Breakout | PDC | 2 | 44.7 | 8.4 ± 0.3 | 58.0 | 26.1 | 65.9 | 58.4 ± 42.3 |
| layernorm | mean | Qbert | C51 | 1 | 4,660.5 | 22,695.0 ± 222.3 | 12,964.0 | 2,477.2 | 15,585.7 | 22,497.0 ± 3,606.6 |
| layernorm | mean | Qbert | C51 | 2 | 5,268.8 | 21,657.8 ± 149.8 | 13,834.7 | 2,593.1 | 16,645.1 | 20,440.0 ± 4,682.6 |
| layernorm | mean | Qbert | HL-Gauss | 1 | 5,066.5 | 27,815.5 ± 633.6 | 11,247.0 | 2,313.5 | 13,480.4 | 18,714.4 ± 2,948.9 |
| layernorm | mean | Qbert | HL-Gauss | 2 | 4,802.2 | 17,018.5 ± 18.0 | 11,950.6 | 2,281.2 | 14,367.9 | 16,773.2 ± 377.0 |
| layernorm | mean | Qbert | PDC | 1 | 4,115.8 | 15,737.8 ± 78.4 | 10,041.0 | 2,340.9 | 11,966.0 | 15,464.8 ± 259.4 |
| layernorm | mean | Qbert | PDC | 2 | 5,368.8 | 15,304.0 ± 48.9 | 9,621.9 | 1,859.2 | 11,562.6 | 15,222.5 ± 1,993.5 |
| layernorm | mean | Seaquest | C51 | 1 | 1,732.4 | 9,474.9 ± 791.8 | 6,420.1 | 2,304.5 | 7,449.0 | 12,415.0 ± 4,960.3 |
| layernorm | mean | Seaquest | C51 | 2 | 3,020.0 | 8,992.8 ± 475.5 | 5,708.1 | 1,805.6 | 6,683.7 | 9,531.2 ± 3,736.2 |
| layernorm | mean | Seaquest | HL-Gauss | 1 | 5,421.4 | 9,525.2 ± 169.9 | 7,102.3 | 3,495.4 | 8,004.0 | 9,240.2 ± 1,023.1 |
| layernorm | mean | Seaquest | HL-Gauss | 2 | 4,269.6 | 8,185.8 ± 154.9 | 6,960.7 | 3,519.5 | 7,821.0 | 8,487.7 ± 1,335.2 |
| layernorm | mean | Seaquest | PDC | 1 | 4,287.6 | 9,406.0 ± 232.2 | 7,371.7 | 4,641.4 | 8,054.3 | 8,959.6 ± 1,274.4 |
| layernorm | mean | Seaquest | PDC | 2 | 2,276.5 | 2,775.6 ± 152.8 | 4,219.0 | 1,497.6 | 4,899.4 | 6,654.7 ± 3,052.9 |
| layernorm | mean | Asterix | C51 | 1 | 3,322.5 | 13,540.0 ± 2,116.1 | 23,094.6 | 4,951.8 | 27,630.2 | 35,897.0 ± 18,073.9 |
| layernorm | mean | Asterix | C51 | 2 | 1,664.0 | 58,966.0 ± 3,453.5 | 21,814.0 | 3,763.3 | 26,326.7 | 43,108.1 ± 18,312.2 |
| layernorm | mean | Asterix | HL-Gauss | 1 | 5,683.0 | 11,306.5 ± 1,407.1 | 17,322.0 | 4,525.9 | 20,521.0 | 23,231.6 ± 14,282.1 |
| layernorm | mean | Asterix | HL-Gauss | 2 | 7,883.0 | 44,769.5 ± 1,737.5 | 13,911.9 | 3,897.2 | 16,415.5 | 28,437.7 ± 13,870.0 |
| layernorm | mean | Asterix | PDC | 1 | 7,357.0 | 37,335.0 ± 1,765.7 | 14,998.8 | 3,253.2 | 17,935.1 | 27,022.8 ± 22,866.7 |
| layernorm | mean | Asterix | PDC | 2 | 7,912.0 | 13,423.0 ± 2,211.8 | 16,049.5 | 4,018.3 | 19,057.3 | 36,305.7 ± 24,297.9 |

### A.2 Seed-matched method differences within each condition (50M score and 0–50M area)

A difference is *consistent* when the 50M difference has the same sign for both seeds and both sticky modes.

| network | behavior | game | comparison | 50M, sticky 0.25 (s1 / s2) | 50M, sticky 0 (s1 / s2) | area, sticky 0.25 (s1 / s2) | consistent |
|---|---|---|---|---|---|---|---|
| plain | mean | Breakout | C51 − HL-Gauss | +17.6 / -10.2 | -11.0 / -23.2 | -2.5 / -2.7 | no |
| plain | mean | Breakout | PDC − HL-Gauss | -29.1 / -10.7 | -46.3 / -20.3 | -15.8 / -6.5 | yes, − |
| plain | mean | Breakout | PDC − C51 | -46.7 / -0.5 | -35.3 / +2.9 | -13.3 / -3.8 | no |
| plain | mean | Qbert | C51 − HL-Gauss | -1,106.2 / -2,594.5 | -633.2 / -2,635.2 | -395.8 / -1,270.9 | yes, − |
| plain | mean | Qbert | PDC − HL-Gauss | -768.5 / -3,685.5 | -947.5 / -3,207.5 | -888.9 / -2,069.5 | yes, − |
| plain | mean | Qbert | PDC − C51 | +337.8 / -1,091.0 | -314.2 / -572.2 | -493.1 / -798.5 | no |
| plain | mean | Seaquest | C51 − HL-Gauss | -4,316.5 / -4,874.2 | -4,682.6 / -3,664.5 | -2,167.4 / -4,149.5 | yes, − |
| plain | mean | Seaquest | PDC − HL-Gauss | -79.0 / -5,903.6 | +724.0 / -5,234.4 | -1,182.2 / -3,567.7 | no |
| plain | mean | Seaquest | PDC − C51 | +4,237.5 / -1,029.4 | +5,406.6 / -1,569.9 | +985.2 / +581.7 | no |
| plain | mean | Asterix | C51 − HL-Gauss | +1,882.0 / -4,346.0 | +6,503.5 / -14,938.0 | -187.7 / -74.6 | no |
| plain | mean | Asterix | PDC − HL-Gauss | -1,624.0 / -1,249.5 | +490.5 / -12,424.0 | -780.5 / -203.5 | no |
| plain | mean | Asterix | PDC − C51 | -3,506.0 / +3,096.5 | -6,013.0 / +2,514.0 | -592.8 / -128.9 | no |
| plain | upper-tail | Breakout | PDC − C51 | -35.0 / +11.2 | -30.5 / +4.6 | -13.2 / +0.8 | no |
| plain | upper-tail | Qbert | PDC − C51 | -4,416.0 / +894.2 | -7,177.0 / +205.5 | -1,651.7 / -1,309.8 | no |
| plain | upper-tail | Seaquest | PDC − C51 | -1,478.1 / -5,373.6 | -17.2 / -3,642.2 | -151.6 / -3,781.3 | yes, − |
| plain | upper-tail | Asterix | PDC − C51 | -1,987.5 / +1,643.5 | +1,667.5 / -284.0 | -1,008.8 / -107.6 | no |
| layernorm | mean | Breakout | C51 − HL-Gauss | +74.2 / +86.4 | +199.3 / +173.4 | +25.8 / +38.2 | yes, + |
| layernorm | mean | Breakout | PDC − HL-Gauss | -46.4 / -31.1 | +4.3 / -93.6 | -19.7 / -24.6 | no |
| layernorm | mean | Breakout | PDC − C51 | -120.6 / -117.5 | -195.0 / -266.9 | -45.5 / -62.8 | yes, − |
| layernorm | mean | Qbert | C51 − HL-Gauss | -2,934.2 / +2,200.8 | -5,120.5 / +4,639.2 | +1,036.7 / -214.9 | no |
| layernorm | mean | Qbert | PDC − HL-Gauss | -4,154.2 / -1,953.8 | -12,077.8 / -1,714.5 | -937.6 / -2,429.4 | yes, − |
| layernorm | mean | Qbert | PDC − C51 | -1,220.0 / -4,154.5 | -6,957.2 / -6,353.8 | -1,974.4 / -2,214.5 | yes, − |
| layernorm | mean | Seaquest | C51 − HL-Gauss | +1,332.2 / +1,449.1 | -50.3 / +807.0 | -1,157.7 / -722.9 | no |
| layernorm | mean | Seaquest | PDC − HL-Gauss | +195.9 / -3,409.5 | -119.2 / -5,410.2 | +136.5 / -1,696.3 | no |
| layernorm | mean | Seaquest | PDC − C51 | -1,136.3 / -4,858.6 | -68.9 / -6,217.2 | +1,294.3 / -973.4 | yes, − |
| layernorm | mean | Asterix | C51 − HL-Gauss | +9,410.5 / -1,388.5 | +2,233.5 / +14,196.5 | +5,681.1 / +3,688.1 | no |
| layernorm | mean | Asterix | PDC − HL-Gauss | +11,156.5 / -2,116.0 | +26,028.5 / -31,346.5 | -1,644.9 / +769.2 | no |
| layernorm | mean | Asterix | PDC − C51 | +1,746.0 / -727.5 | +23,795.0 / -45,543.0 | -7,326.0 / -2,918.8 | no |

### A.2b Architecture interaction (planned contrast): change of each method difference from plain to LayerNorm (50M score)

Each value is (difference with LayerNorm) − (difference with the plain network) for the same seed and sticky setting.
Consistent = same sign for both seeds and both settings.

| game | contrast | sticky 0.25 (s1 / s2) | sticky 0 (s1 / s2) | consistent |
|---|---|---|---|---|
| Breakout | (C51 − HL-Gauss)_LayerNorm − (C51 − HL-Gauss)_plain | +56.6 / +96.6 | +210.3 / +196.6 | yes, + |
| Breakout | (PDC − HL-Gauss)_LayerNorm − (PDC − HL-Gauss)_plain | -17.4 / -20.4 | +50.6 / -73.3 | no |
| Breakout | (PDC − C51)_LayerNorm − (PDC − C51)_plain | -74.0 / -117.0 | -159.7 / -269.9 | yes, − |
| Qbert | (C51 − HL-Gauss)_LayerNorm − (C51 − HL-Gauss)_plain | -1,828.0 / +4,795.2 | -4,487.2 / +7,274.5 | no |
| Qbert | (PDC − HL-Gauss)_LayerNorm − (PDC − HL-Gauss)_plain | -3,385.8 / +1,731.8 | -11,130.2 / +1,493.0 | no |
| Qbert | (PDC − C51)_LayerNorm − (PDC − C51)_plain | -1,557.8 / -3,063.5 | -6,643.0 / -5,781.5 | yes, − |
| Seaquest | (C51 − HL-Gauss)_LayerNorm − (C51 − HL-Gauss)_plain | +5,648.7 / +6,323.3 | +4,632.3 / +4,471.5 | yes, + |
| Seaquest | (PDC − HL-Gauss)_LayerNorm − (PDC − HL-Gauss)_plain | +274.9 / +2,494.1 | -843.2 / -175.8 | no |
| Seaquest | (PDC − C51)_LayerNorm − (PDC − C51)_plain | -5,373.8 / -3,829.2 | -5,475.5 / -4,647.3 | yes, − |
| Asterix | (C51 − HL-Gauss)_LayerNorm − (C51 − HL-Gauss)_plain | +7,528.5 / +2,957.5 | -4,270.0 / +29,134.5 | no |
| Asterix | (PDC − HL-Gauss)_LayerNorm − (PDC − HL-Gauss)_plain | +12,780.5 / -866.5 | +25,538.0 / -18,922.5 | no |
| Asterix | (PDC − C51)_LayerNorm − (PDC − C51)_plain | +5,252.0 / -3,824.0 | +29,808.0 / -48,057.0 | no |

### A.2c Consistency of every method comparison on all three measures

For each measure, the entry names the method that is higher in both seeds under both sticky settings; "—" means the
signs disagree. Final = 50M score; area = 0–50M learning-curve area; late = mean of the last 20 evaluation points.

| network | behavior | game | comparison | final 50M | curve area 0–50M | late-training mean |
|---|---|---|---|---|---|---|
| plain | mean | Breakout | C51 vs HL-Gauss | — | HL-Gauss higher | — |
| plain | mean | Qbert | C51 vs HL-Gauss | HL-Gauss higher | HL-Gauss higher | HL-Gauss higher |
| plain | mean | Seaquest | C51 vs HL-Gauss | HL-Gauss higher | HL-Gauss higher | HL-Gauss higher |
| plain | mean | Asterix | C51 vs HL-Gauss | — | — | — |
| plain | mean | Breakout | C51 vs PDC | — | C51 higher | — |
| plain | mean | Qbert | C51 vs PDC | — | C51 higher | C51 higher |
| plain | mean | Seaquest | C51 vs PDC | — | PDC higher | — |
| plain | mean | Asterix | C51 vs PDC | — | C51 higher | — |
| plain | mean | Breakout | HL-Gauss vs PDC | HL-Gauss higher | HL-Gauss higher | HL-Gauss higher |
| plain | mean | Qbert | HL-Gauss vs PDC | HL-Gauss higher | HL-Gauss higher | HL-Gauss higher |
| plain | mean | Seaquest | HL-Gauss vs PDC | — | HL-Gauss higher | HL-Gauss higher |
| plain | mean | Asterix | HL-Gauss vs PDC | — | HL-Gauss higher | — |
| layernorm | mean | Breakout | C51 vs HL-Gauss | C51 higher | C51 higher | C51 higher |
| layernorm | mean | Qbert | C51 vs HL-Gauss | — | — | C51 higher |
| layernorm | mean | Seaquest | C51 vs HL-Gauss | — | HL-Gauss higher | C51 higher |
| layernorm | mean | Asterix | C51 vs HL-Gauss | — | C51 higher | C51 higher |
| layernorm | mean | Breakout | C51 vs PDC | C51 higher | C51 higher | C51 higher |
| layernorm | mean | Qbert | C51 vs PDC | C51 higher | C51 higher | C51 higher |
| layernorm | mean | Seaquest | C51 vs PDC | C51 higher | — | C51 higher |
| layernorm | mean | Asterix | C51 vs PDC | — | C51 higher | C51 higher |
| layernorm | mean | Breakout | HL-Gauss vs PDC | — | HL-Gauss higher | HL-Gauss higher |
| layernorm | mean | Qbert | HL-Gauss vs PDC | HL-Gauss higher | HL-Gauss higher | HL-Gauss higher |
| layernorm | mean | Seaquest | HL-Gauss vs PDC | — | — | — |
| layernorm | mean | Asterix | HL-Gauss vs PDC | — | — | — |
| plain | upper-tail | Breakout | C51 vs PDC | — | — | — |
| plain | upper-tail | Qbert | C51 vs PDC | — | C51 higher | C51 higher |
| plain | upper-tail | Seaquest | C51 vs PDC | C51 higher | C51 higher | C51 higher |
| plain | upper-tail | Asterix | C51 vs PDC | — | C51 higher | — |

### A.3 Upper-tail minus mean behavior (plain network)

The sticky-0 curve-area and late-training differences are in `results/interim-20261201/behavior/behavior_effects.csv`
(columns `d_area_s*_0.00`, `d_late_s*_0.00`); the final reward scale D of every matched run is in
`results/interim-20261201/final_reward_scale.txt`.

Each row pairs runs with the same game, method, network and seed. The third row per game is the difference of the two behavior effects (C51 effect minus PDC effect). Consistency as in A.2; the area column has its own consistency flag.

| game | comparison | 50M diff, sticky 0.25 (s1 / s2) | sticky 0 (s1 / s2) | area 0–50M diff, sticky 0.25 (s1 / s2) | last-5M diff, sticky 0.25 (s1 / s2) | 50M consistent | area consistent |
|---|---|---|---|---|---|---|---|
| Breakout | UT C51 − mean C51 | -11.1 / -14.1 | +1.9 / -4.7 | +2.0 / -4.7 | -3.6 / -6.7 | no | no |
| Breakout | UT PDC − mean PDC | +0.6 / -2.4 | +6.7 / -3.0 | +2.2 / -0.1 | -7.1 / -6.3 | no | no |
| Breakout | C51 effect − PDC effect | -11.7 / -11.7 | -4.8 / -1.7 | -0.1 / -4.6 | — / — | yes, - | yes, - |
| Qbert | UT C51 − mean C51 | +4,504.8 / -1,502.5 | +6,642.2 / -724.5 | +696.9 / +713.7 | +2,257.0 / +547.0 | no | yes, + |
| Qbert | UT PDC − mean PDC | -249.0 / +482.8 | -220.5 / +53.2 | -461.7 / +202.5 | -62.8 / +260.4 | no | no |
| Qbert | C51 effect − PDC effect | +4,753.8 / -1,985.2 | +6,862.8 / -777.8 | +1,158.6 / +511.3 | — / — | no | yes, + |
| Seaquest | UT C51 − mean C51 | -145.8 / +4,709.2 | -934.8 / +2,306.9 | -1,342.4 / +3,541.3 | -569.6 / +4,580.4 | no | no |
| Seaquest | UT PDC − mean PDC | -5,861.4 / +365.0 | -6,358.6 / +234.6 | -2,479.3 / -821.7 | -4,388.4 / +587.7 | no | yes, - |
| Seaquest | C51 effect − PDC effect | +5,715.6 / +4,344.2 | +5,423.8 / +2,072.3 | +1,136.8 / +4,363.0 | — / — | yes, + | yes, + |
| Asterix | UT C51 − mean C51 | -35.5 / +648.0 | -1,551.0 / -219.0 | +329.7 / -146.8 | +489.0 / -2,573.4 | no | no |
| Asterix | UT PDC − mean PDC | +1,483.0 / -805.0 | +6,129.5 / -3,017.0 | -86.3 / -125.4 | -658.4 / +360.0 | no | no |
| Asterix | C51 effect − PDC effect | -1,518.5 / +1,453.0 | -7,680.5 / +2,798.0 | +416.0 / -21.4 | — / — | no | no |

### A.4 Human-normalized score per run (final 50M evaluation)

HNS = (mean raw return − random) / (human − random), unclipped; reference values from DQN Zoo `atari_data.py` (commit 359945d): Breakout 1.7 / 30.5, Qbert 163.9 / 13,455.0, Seaquest 68.4 / 42,054.7, Asterix 210.0 / 8,503.3 (random / human).

| network | behavior | game | method | HNS s1 / s2 (sticky 0.25) | seed mean | HNS s1 / s2 (sticky 0) | seed mean |
|---|---|---|---|---|---|---|---|
| plain | mean | Breakout | C51 | 1.931 / 0.641 | 1.286 | 1.490 / 0.230 | 0.860 |
| plain | mean | Breakout | HL-Gauss | 1.321 / 0.993 | 1.157 | 1.873 / 1.036 | 1.455 |
| plain | mean | Breakout | PDC | 0.311 / 0.622 | 0.466 | 0.265 / 0.332 | 0.299 |
| plain | mean | Qbert | C51 | 0.314 / 0.397 | 0.355 | 0.384 / 0.417 | 0.401 |
| plain | mean | Qbert | HL-Gauss | 0.397 / 0.592 | 0.495 | 0.431 / 0.616 | 0.523 |
| plain | mean | Qbert | PDC | 0.339 / 0.315 | 0.327 | 0.360 / 0.374 | 0.367 |
| plain | mean | Seaquest | C51 | 0.044 / 0.042 | 0.043 | 0.027 / 0.054 | 0.041 |
| plain | mean | Seaquest | HL-Gauss | 0.146 / 0.158 | 0.152 | 0.139 / 0.141 | 0.140 |
| plain | mean | Seaquest | PDC | 0.145 / 0.017 | 0.081 | 0.156 / 0.016 | 0.086 |
| plain | mean | Asterix | C51 | 0.849 / 0.565 | 0.707 | 0.949 / 0.693 | 0.821 |
| plain | mean | Asterix | HL-Gauss | 0.622 / 1.089 | 0.856 | 0.165 / 2.495 | 1.330 |
| plain | mean | Asterix | PDC | 0.427 / 0.938 | 0.683 | 0.224 / 0.996 | 0.610 |
| layernorm | mean | Breakout | C51 | 5.514 / 5.410 | 5.462 | 8.583 / 9.501 | 9.042 |
| layernorm | mean | Breakout | HL-Gauss | 2.939 / 2.410 | 2.674 | 1.664 / 3.482 | 2.573 |
| layernorm | mean | Breakout | PDC | 1.326 / 1.330 | 1.328 | 1.813 / 0.233 | 1.023 |
| layernorm | mean | Qbert | C51 | 1.138 / 1.353 | 1.246 | 1.695 / 1.617 | 1.656 |
| layernorm | mean | Qbert | HL-Gauss | 1.359 / 1.187 | 1.273 | 2.080 / 1.268 | 1.674 |
| layernorm | mean | Qbert | PDC | 1.047 / 1.040 | 1.043 | 1.172 / 1.139 | 1.155 |
| layernorm | mean | Seaquest | C51 | 0.239 / 0.211 | 0.225 | 0.224 / 0.213 | 0.218 |
| layernorm | mean | Seaquest | HL-Gauss | 0.207 / 0.177 | 0.192 | 0.225 / 0.193 | 0.209 |
| layernorm | mean | Seaquest | PDC | 0.212 / 0.096 | 0.154 | 0.222 / 0.064 | 0.143 |
| layernorm | mean | Asterix | C51 | 3.240 / 3.535 | 3.388 | 1.607 / 7.085 | 4.346 |
| layernorm | mean | Asterix | HL-Gauss | 2.105 / 3.703 | 2.904 | 1.338 / 5.373 | 3.355 |
| layernorm | mean | Asterix | PDC | 3.450 / 3.448 | 3.449 | 4.477 / 1.593 | 3.035 |
| plain | upper-tail | Breakout | C51 | 1.546 / 0.150 | 0.848 | 1.556 / 0.067 | 0.811 |
| plain | upper-tail | Breakout | PDC | 0.331 / 0.538 | 0.434 | 0.498 / 0.227 | 0.363 |
| plain | upper-tail | Qbert | C51 | 0.653 / 0.284 | 0.468 | 0.883 / 0.363 | 0.623 |
| plain | upper-tail | Qbert | PDC | 0.321 / 0.351 | 0.336 | 0.343 / 0.378 | 0.361 |
| plain | upper-tail | Seaquest | C51 | 0.040 / 0.154 | 0.097 | 0.005 / 0.109 | 0.057 |
| plain | upper-tail | Seaquest | PDC | 0.005 / 0.026 | 0.015 | 0.005 / 0.022 | 0.013 |
| plain | upper-tail | Asterix | C51 | 0.845 / 0.643 | 0.744 | 0.762 / 0.667 | 0.714 |
| plain | upper-tail | Asterix | PDC | 0.605 / 0.841 | 0.723 | 0.963 / 0.633 | 0.798 |

### A.5 IQM of HNS (original four games; 8 runs per cell = 4 games × 2 seeds; 2 lowest and 2 highest dropped)

| network | behavior | method | sticky 0.25 | sticky 0 |
|---|---|---|---|---|
| plain | mean | C51 | 0.479 | 0.431 |
| plain | mean | HL-Gauss | 0.651 | 0.562 |
| plain | mean | PDC | 0.348 | 0.295 |
| layernorm | mean | C51 | 2.317 | 3.001 |
| layernorm | mean | HL-Gauss | 1.765 | 1.588 |
| layernorm | mean | PDC | 1.185 | 1.034 |
| plain | upper-tail | C51 | 0.433 | 0.475 |
| plain | upper-tail | PDC | 0.385 | 0.362 |

### A.6 Behavior counters and coverage proxy (plain and layernorm C51/PDC runs)

Changed share = fraction of greedy training actions where the upper-tail score chose a different action from the mean value. Coverage = mean number of distinct coarse screen cells visited per 250K-step window, over the windows from 40M to 50M (40 windows per run); the plain controls record coverage only from their move to the amendment code, so only this history-independent per-window measure is compared.

| network | game | method | behavior | changed share s1 / s2 | coverage s1 / s2 |
|---|---|---|---|---|---|
| plain | Breakout | C51 | mean | — / — | 30,313 / 20,761 |
| plain | Breakout | C51 | upper-tail | 0.184 / 0.181 | 33,689 / 17,482 |
| plain | Breakout | PDC | mean | — / — | 25,125 / 25,326 |
| plain | Breakout | PDC | upper-tail | 0.421 / 0.300 | 5,655 / 16,224 |
| plain | Qbert | C51 | mean | — / — | 39,070 / 38,885 |
| plain | Qbert | C51 | upper-tail | 0.239 / 0.235 | 37,283 / 34,585 |
| plain | Qbert | PDC | mean | — / — | 32,097 / 36,518 |
| plain | Qbert | PDC | upper-tail | 0.374 / 0.374 | 33,423 / 40,153 |
| plain | Seaquest | C51 | mean | — / — | 70,191 / 60,005 |
| plain | Seaquest | C51 | upper-tail | 0.329 / 0.259 | 55,424 / 62,776 |
| plain | Seaquest | PDC | mean | — / — | 58,713 / 56,037 |
| plain | Seaquest | PDC | upper-tail | 0.463 / 0.489 | 58,010 / 50,644 |
| plain | Asterix | C51 | mean | — / — | 159,176 / 165,664 |
| plain | Asterix | C51 | upper-tail | 0.201 / 0.207 | 145,611 / 139,418 |
| plain | Asterix | PDC | mean | — / — | 142,900 / 150,179 |
| plain | Asterix | PDC | upper-tail | 0.318 / 0.322 | 127,090 / 131,857 |
| layernorm | Breakout | C51 | mean | — / — | 43,722 / 45,087 |
| layernorm | Breakout | PDC | mean | — / — | 28,312 / 32,868 |
| layernorm | Qbert | C51 | mean | — / — | 24,379 / 36,305 |
| layernorm | Qbert | PDC | mean | — / — | 31,491 / 35,170 |
| layernorm | Seaquest | C51 | mean | — / — | 89,398 / 85,179 |
| layernorm | Seaquest | PDC | mean | — / — | 60,368 / 73,498 |
| layernorm | Asterix | C51 | mean | — / — | 184,660 / 187,967 |
| layernorm | Asterix | PDC | mean | — / — | 166,420 / 168,894 |

### A.7 Training return over the last 1M frames (behavior policy, ε 0.01, sticky 0.25; raw mean of 2 seeds [HNS])

| network | behavior | method | Breakout | Qbert | Seaquest | Asterix | run-level IQM | game-level IQM |
|---|---|---|---|---|---|---|---|---|
| plain | mean | C51 | 25.9 [0.842] | 4,418.3 [0.320] | 1,973.0 [0.045] | 6,289.0 [0.733] | 0.478 | 0.527 |
| plain | mean | HL-Gauss | 25.6 [0.829] | 6,513.4 [0.478] | 6,394.5 [0.151] | 6,119.4 [0.713] | 0.575 | 0.595 |
| plain | mean | PDC | 21.9 [0.701] | 4,139.6 [0.299] | 2,890.8 [0.067] | 5,781.8 [0.672] | 0.485 | 0.485 |
| layernorm | mean | C51 | 151.2 [5.189] | 15,172.7 [1.129] | 8,962.9 [0.212] | 28,086.9 [3.361] | 2.245 | 2.245 |
| layernorm | mean | HL-Gauss | 84.6 [2.877] | 14,732.4 [1.096] | 8,171.1 [0.193] | 15,969.0 [1.900] | 1.498 | 1.498 |
| layernorm | mean | PDC | 43.4 [1.447] | 12,886.8 [0.957] | 7,478.6 [0.176] | 15,659.8 [1.863] | 1.135 | 1.202 |
| plain | upper-tail | C51 | 26.6 [0.864] | 5,717.1 [0.418] | 3,942.5 [0.092] | 4,185.2 [0.479] | 0.418 | 0.449 |
| plain | upper-tail | PDC | 6.8 [0.178] | 3,556.5 [0.255] | 719.8 [0.016] | 3,958.7 [0.452] | 0.217 | 0.217 |

## B. Comparators

### B.1 Comparator overview

| comparator | budget per game | policy | sticky | score | seeds/runs | tier |
|---|---|---|---|---|---|---|
| ours (plain, mean behavior) | 50M steps = 200M frames | one per game | 0.25 train; eval 0.25 and 0 | eval: 100 episodes, final 50M; also training return, last 1M frames | 2 | — |
| Dopamine JAX baselines, Nature CNN (C51, DQN, Rainbow, IQN, QR-DQN) | 200M frames | one per game | 0.25 | training return, last 1M frames (ε 0.01), iteration 199 | 5 runs | **matched** (training-return metric) |
| Machado et al. 2018, DQN (Table 9) | 200M frames, frame skip 5 | one per game | 0.25 | training return, last 100 episodes; 18 actions; 18K-frame cap | 5 trials (mean) | partial |
| pdc-study single-task 10M ("ars", same code family) | 10M steps = 40M frames | one per game | 0.25 train; eval 0.25 and 0 | eval: 100 episodes, final 10M | 2 | earlier study, smaller budget |
| pdc-study multi-task (study 2) | 100k or 500k steps per game = 0.4M or 2M frames per game; 10.4M or 52M frames in total over 26 games | **one shared policy** for 26 games | 0.25 | eval: 10 episodes per game, final; 1 no-op per reset; 18 actions | 3 (100k), 2 (500k) | earlier study, much smaller budget |
| Rainbow paper (C51, DQN, Rainbow; Table 6), IQN paper, MuZero (Table S1), Agent57, MEME@200M (Table 6), BBF | 200M frames to tens of billions; BBF 0.4M frames | one per game | none, except MEME Table 6 | evaluation; 30 no-op starts or as stated; Rainbow/IQN use the best snapshot | 1 value per game | **context only** |

The Dopamine C51 configuration (`jax/agents/rainbow/configs/c51.gin`, google/dopamine@1cba1f9) has the same
hyperparameters as our C51. The known differences are reward processing (Dopamine clips rewards to [−1, 1]), the
implementation and the number of runs. Dopamine publishes training returns, so our matched number is the mean raw
return of training episodes that ended in the last 1M frames (env steps 49.75M–50M).

### B.2 Matched comparison with Dopamine baselines (plain network; training return, last 1M frames, sticky 0.25; raw [HNS])

| method | Breakout | Qbert | Seaquest | Asterix | run-level IQM |
|---|---|---|---|---|---|
| ours C51 (2 seeds) | 25.9 [0.84] | 4,418 [0.32] | 1,973 [0.045] | 6,289 [0.73] | 0.478 |
| ours HL-Gauss (2 seeds) | 25.6 [0.83] | 6,513 [0.48] | 6,395 [0.15] | 6,119 [0.71] | 0.575 |
| ours PDC (2 seeds) | 21.9 [0.70] | 4,140 [0.30] | 2,891 [0.067] | 5,782 [0.67] | 0.485 |
| Dopamine C51 (5 runs) | 314.2 [10.85] | 13,308 [0.99] | 1,914 [0.044] | 25,834 [3.09] | 2.039 |
| Dopamine DQN | 199.4 [6.86] | 11,097 [0.82] | 5,515 [0.13] | 16,655 [1.98] | 1.403 |
| Dopamine Rainbow | 122.0 [4.18] | 18,458 [1.38] | 17,007 [0.40] | 18,125 [2.16] | 1.768 |
| Dopamine IQN | 91.5 [3.12] | 14,780 [1.10] | 25,758 [0.61] | 13,048 [1.55] | 1.324 |
| Dopamine QR-DQN | 71.3 [2.42] | 14,423 [1.07] | 5,552 [0.13] | 5,167 [0.60] | 0.835 |
| Machado 2018 DQN (partial match) | 35.1 [1.16] | 9,876 [0.73] | 1,486 [0.034] | 2,867 [0.32] | 0.526 (game-level) |

Run-level IQM: over the individual (game, run) values, 25% trimmed each side (8 values for ours, 20 for Dopamine).
Game-level IQM: over the 4 per-game means (middle 2 of 4), used only where a source gives means.

### B.3 "Stop Regressing" (Farebrother et al. 2024, arXiv 2403.03950v1), plain network

The paper publishes no per-game table or data. The values are **digitized estimates** from the vector paths of appendix
Figure C.1 (file `atari-200m-per-game-new-colors.pdf` in the arXiv source), at iteration 199 (200M frames), with linear
axes calibrated from the tick labels (fit residual ≤ 0.01). Each curve is a mean of 5 seeds; the shaded band's
statistic is not stated. Only a game-level IQM can be formed. Raw [HNS]; ours: training return over the last 1M frames
(two-seed mean). Our evaluation-based game-level IQMs (sticky 0.25) are C51 0.531, HL-Gauss 0.675, PDC 0.397.

| game | paper C51 | paper HL-Gauss | ours C51 plain | ours HL-Gauss plain | ours PDC plain |
|---|---|---|---|---|---|
| Breakout | 204.7 [7.05] (band 197.6–211.8) | 313.0 [10.81] (305.4–320.6) | 25.9 [0.84] | 25.6 [0.83] | 21.9 [0.70] |
| Qbert | 9,632 [0.71] (9,259–10,006) | 12,382 [0.92] (11,920–12,844) | 4,418 [0.32] | 6,513 [0.48] | 4,140 [0.30] |
| Seaquest | 32,090 [0.76] (22,883–41,298) | 31,537 [0.75] (18,983–44,090) | 1,973 [0.045] | 6,395 [0.15] | 2,891 [0.067] |
| Asterix | 13,754 [1.63] (12,899–14,609) | 21,660 [2.59] (21,385–21,935) | 6,289 [0.73] | 6,119 [0.71] | 5,782 [0.67] |
| game-level IQM | 1.198 | 1.753 | 0.527 | 0.595 | 0.485 |

### B.4 LayerNorm runs against Dopamine C51 and "Stop Regressing" (training return, last 1M frames, sticky 0.25; raw [HNS])

| method | Breakout | Qbert | Seaquest | Asterix | run-level IQM | game-level IQM |
|---|---|---|---|---|---|---|
| ours C51 LayerNorm (2 seeds) | 151.2 [5.19] | 15,173 [1.13] | 8,963 [0.21] | 28,087 [3.36] | 2.245 | 2.245 |
| ours HL-Gauss LayerNorm (2 seeds) | 84.6 [2.88] | 14,732 [1.10] | 8,171 [0.19] | 15,969 [1.90] | 1.498 | 1.498 |
| ours PDC LayerNorm (2 seeds) | 43.4 [1.45] | 12,887 [0.96] | 7,479 [0.18] | 15,660 [1.86] | 1.135 | 1.202 |
| Dopamine C51 (5 runs; B.2) | 314.2 [10.85] | 13,308 [0.99] | 1,914 [0.044] | 25,834 [3.09] | 2.039 | — |
| paper C51 (digitized; B.3) | 204.7 [7.05] | 9,632 [0.71] | 32,090 [0.76] | 13,754 [1.63] | — | 1.198 |
| paper HL-Gauss (digitized; B.3) | 313.0 [10.81] | 12,382 [0.92] | 31,537 [0.75] | 21,660 [2.59] | — | 1.753 |

### B.5 Protocol differences between this study and "Stop Regressing"

"Not stated" means the paper does not say. Dopamine defaults are noted but not assumed to be what the paper ran.

| item | ours | paper | status |
|---|---|---|---|
| reward processing | raw rewards × α, α = 8/D, D = max(1, largest absolute discounted suffix return seen in training) | not stated; built on Dopamine, whose runner clips rewards to [−1, 1] by default | **unresolved** (clipping likely, not confirmed) |
| C51 support | 51 atoms, linspace(−10, 10) | 51 locations, [−10, 10] (Table B.2) | same |
| HL-Gauss bins | 51 bins, edges linspace(−10, 10, 52), decoded at bin centres | Listing 1: edges linspace(min, max, bins + 1); bins = 51 inherited from Table B.2 | same as the listing; Atari code not released |
| HL-Gauss smoothing | σ/ς = 0.75 (σ = 0.294) | σ/ς = 0.75 (Table B.3) | same |
| bootstrap target | target-network greedy action on the mean | not stated (built on Dopamine C51) | unresolved |
| network | Nature CNN; LayerNorm variant adds 4 LN layers | Nature CNN (B.1); no LayerNorm | same for plain; LayerNorm has no paper counterpart |
| optimizer | Adam, lr 2.5e-4, ε 3.125e-4, β 0.9/0.999 | Adam, lr 2.5e-4, ε 3.125e-4 (Table B.2); β not stated | same where stated |
| replay and updates | uniform 1M, batch 32, start 20K, update every 4 steps, target every 8,000, n = 1, γ 0.99 | same values (Table B.1); replay scheme not stated | same where stated |
| environment | minimal action set, frame skip 4, no no-op starts, life loss not terminal, 27K-step cap | 27K-step cap (B.1); the rest not stated | partly unresolved |
| exploration | ε 0.01 after linear decay over 250K steps | same (Table B.1) | same |
| sticky actions | 0.25 | 0.25 (Table B.1) | same |
| budget | 200M frames | 200M frames | same |
| seeds | 2 | 5 | differs |
| score | training return, last 1M frames; also final evaluation (100 episodes) | "Episode Return" per iteration from training curves; averaging window not stated (a Dopamine iteration is 1M frames); final iteration ("relative final performance", Fig. C.2) | close; window inferred |
| value type | computed from logs | digitized from the figure | differs |

Dopamine also publishes an older TensorFlow C51 baseline (`dopamine_legacy`, same hyperparameters, iteration 198): Breakout
202.4, Qbert 9,761.9, Seaquest 31,025.8, Asterix 13,453.4 (game-level IQM of HNS ≈ 1.17). These are close to the
digitized paper C51. Dopamine's newer JAX C51 baseline is not the paper's C51: with the same listed hyperparameters the two disagree on
three games (Breakout 314 vs ≈ 205, Seaquest 1,914 vs ≈ 32,090, Asterix 25,834 vs ≈ 13,754). The reason is unknown.

### B.6 Earlier pdc-study runs (evaluation, sticky 0.25; per-game seed-mean HNS; IQM run-level over 4 games × seeds)

| comparator | Breakout | Qbert | Seaquest | Asterix | IQM |
|---|---|---|---|---|---|
| ours C51 / HL-Gauss / PDC, 50M (eval, 2 seeds) | 1.29 / 1.16 / 0.47 | 0.36 / 0.50 / 0.33 | 0.043 / 0.15 / 0.081 | 0.71 / 0.86 / 0.68 | 0.479 / 0.651 / 0.348 |
| single-task 10M C51 / HL-Gauss (2 seeds) | 1.62 / 1.00 | 0.22 / 0.34 | 0.050 / 0.10 | 0.77 / 0.41 | 0.494 / 0.375 |
| multi-task 500k C51 (lr 1e-4) / HL-Gauss / PDC (2 seeds) | 1.06 / 0.61 / 1.10 | 0.35 / 0.084 / 0.087 | 0.023 / 0.010 / 0.021 | 0.22 / 0.10 / 0.22 | 0.284 / 0.093 / 0.152 |
| multi-task 100k C51 (lr 3e-4) / HL-Gauss / PDC (3 seeds) | 0.83 / 0.53 / 1.11 | 0.050 / 0.052 / 0.048 | 0.017 / 0.007 / 0.011 | 0.11 / 0.061 / 0.12 | 0.079 / 0.057 / 0.083 |

The multi-task runs had 100 to 500 times fewer frames per game, one shared network for 26 games and 10 evaluation
episodes; the 500k PDC seeds were the best two of four at 100k. They give context for scale only. The 10M single-task
runs are the first 10M steps of the plain C51 and HL-Gauss runs of this study.

### B.7 Published results, context only (game-level IQM over the 4 games)

Rainbow-paper C51 (Table 6): 11.2; Rainbow: 8.5; IQN: 13.7; MEME@200M with sticky actions (Table 6): 14.7; MuZero
(Table S1): 26.9; Agent57: 35.5; BBF (0.4M frames): 0.39. These use no-op or human starts, mostly no sticky actions,
best-snapshot or unstated checkpoint selection, and much larger compute for MuZero, Agent57 and MEME. Sources,
extracted values and protocol details: `research-artifacts/results/comparators/` (README there).

## C. Run integrity

- Truncated final-evaluation episodes (27,000-step cap): 15 of 64 runs have at least one; the counts per run and sticky
  setting, with the mean score of the truncated episodes, are produced by `results/interim-20261201/truncated_episodes.py`
  (most are Breakout runs; worst case 30 of 100, `ars-c51-ut-breakout-s1` at sticky 0).

- All 64 runs reached exactly 50,000,000 agent steps, with 74 evaluation points per sticky mode, 100 + 100 final
  episodes at 50M and at 10M, and exact counter identities (updates, sampled transitions = 32 × updates, target copies).
  PDC runs also have 16 auxiliary-head evaluations at 50M (8 heads × 2 sticky modes, 10 episodes each).
- No run recorded a non-finite loss, gradient, parameter or target.
- 39 of 64 runs restarted at least once: all 24 plain controls (preemptions and a graceful move to updated, behavior-
  neutral code; 1–4 restarts each), 9 LayerNorm controls and 6 plain upper-tail runs (node hangs and moves, and one
  cluster storage failure). Every restart restored a checksum-verified checkpoint, including the replay buffer, and any
  outputs written after it were set aside before resuming, so no step was counted twice.
- The plain C51 and HL-Gauss runs continue the earlier 10M study's runs (read-only milestone, commit `e072643`); each
  continuation's checkpoint hash matches its continuation record.

## D. Reproduction and verification

| item | location |
|---|---|
| run data (compute storage) | `/data/user_data/vineethb/pdc-study/arx/runs/<run_id>`; 0–10M of the continuations in the read-only `.../ars/runs/` |
| run identities | `research-artifacts/run_manifest.json` |
| analysis plan (fixed before results) | `research-artifacts/analysis_plan.md` |
| figures, summary and paired tables | `scripts/ars/analyze_arx.py` → `research-artifacts/results/interim-20261201/analysis/` |
| HNS and IQM | `scripts/ars/hns_iqm.py` → `.../interim-20261201/hns/`; reference table `research-artifacts/results/hns/atari_human_random_reference.json` (DQN Zoo `atari_data.py` @ 359945d) |
| training return, last 1M frames | `scripts/ars/train_last_iteration.py` → `.../interim-20261201/train_last_iter.csv` |
| comparisons | `scripts/ars/compare_hns.py` → `.../interim-20261201/cmp/`; sources in `research-artifacts/results/comparators/` |
| learning-curve grid (Figures 4–5) | `scripts/ars/curve_grid.py` → `.../interim-20261201/grid/` (PNG per sticky setting; `curve_grid_status.json` holds each panel's completeness and every plotted point) |
| behavior effects, counters, coverage | `scripts/ars/behavior_effects.py` → `.../interim-20261201/behavior/` |
| independent verification | `.../interim-20261201/verify_interim.py` and `research-artifacts/results/comparators/verify_comparison.py`; output in `.../interim-20261201/verification_output.txt` |

The independent verifier shares no code with the analysis scripts, finds runs by directory name rather than the
manifest, and uses numpy and `scipy.stats.trim_mean` with a hard-coded reference table. It reproduced all 128 per-run
HNS values (maximum difference 0), all 16 complete IQMs (maximum difference 6 × 10⁻¹⁷), the training-return IQMs of all
8 conditions, all 32 upper-tail-minus-mean differences in final score and late-training mean (maximum difference 0),
their consistency labels, and the behavior counters. The comparison verifier reproduced five comparator aggregates
(maximum difference 1.1 × 10⁻⁸, from 3-decimal rounding in the extracted Dopamine values). W&B logs:
https://forge.coreweave.com/wandb/RL-experiments/pdc-study (group `arx`).
