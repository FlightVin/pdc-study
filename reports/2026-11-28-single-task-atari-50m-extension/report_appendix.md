# Appendix to the final report: per-run results, comparators and reproduction

This appendix holds the detailed tables behind [report.md](report.md). Every number in section A and C comes from the analysis outputs in
`research-artifacts/results/final-20261202/` (all 80 runs); the comparator values in section B come from
`research-artifacts/results/comparators/`.

## A. Per-run results

### A.1a Per-run evaluation summary, sticky 0.25 (primary)

Final = mean of 100 episodes at 50M (± standard error over episodes). 10M = mean of 100 episodes (continuations: from the 10M milestone run). Area = trapezoidal area under the evaluation curve divided by the step span. Last 5M = mean (± standard deviation) of the 20 evaluation points from 45.25M to 50M.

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
| layernorm | upper-tail | Breakout | C51 | 1 | 40.3 | 105.2 ± 11.4 | 100.7 | 29.0 | 118.7 | 162.6 ± 73.8 |
| layernorm | upper-tail | Breakout | C51 | 2 | 58.9 | 192.4 ± 13.7 | 121.8 | 38.7 | 142.5 | 210.7 ± 56.1 |
| layernorm | upper-tail | Breakout | PDC | 1 | 42.8 | 30.0 ± 1.3 | 33.5 | 47.1 | 30.1 | 35.2 ± 6.7 |
| layernorm | upper-tail | Breakout | PDC | 2 | 43.4 | 42.4 ± 2.0 | 44.8 | 39.2 | 46.3 | 55.0 ± 10.3 |
| layernorm | upper-tail | Qbert | C51 | 1 | 3,894.5 | 17,151.0 ± 676.0 | 11,282.8 | 1,886.7 | 13,631.8 | 16,204.0 ± 1,811.5 |
| layernorm | upper-tail | Qbert | C51 | 2 | 5,350.5 | 20,718.0 ± 441.2 | 10,740.3 | 3,008.9 | 12,673.1 | 17,037.2 ± 2,786.2 |
| layernorm | upper-tail | Qbert | PDC | 1 | 3,295.8 | 11,312.2 ± 142.4 | 6,696.3 | 1,414.0 | 8,016.9 | 10,602.4 ± 886.9 |
| layernorm | upper-tail | Qbert | PDC | 2 | 3,730.2 | 10,406.8 ± 307.9 | 4,975.6 | 1,420.7 | 5,864.3 | 10,606.5 ± 873.6 |
| layernorm | upper-tail | Seaquest | C51 | 1 | 3,787.6 | 6,529.1 ± 424.5 | 4,325.6 | 2,015.1 | 4,903.3 | 8,221.3 ± 2,255.1 |
| layernorm | upper-tail | Seaquest | C51 | 2 | 4,801.0 | 6,730.4 ± 280.9 | 5,163.7 | 2,663.4 | 5,788.8 | 7,236.9 ± 1,276.6 |
| layernorm | upper-tail | Seaquest | PDC | 1 | 2,139.5 | 7,929.1 ± 280.1 | 4,910.8 | 1,666.0 | 5,722.0 | 8,636.6 ± 1,220.0 |
| layernorm | upper-tail | Seaquest | PDC | 2 | 1,242.3 | 9,928.0 ± 403.0 | 4,706.0 | 2,109.3 | 5,355.1 | 8,133.9 ± 1,439.9 |
| layernorm | upper-tail | Asterix | C51 | 1 | 7,893.5 | 30,733.0 ± 2,156.4 | 15,699.5 | 4,047.0 | 18,612.6 | 27,533.4 ± 7,127.8 |
| layernorm | upper-tail | Asterix | C51 | 2 | 7,589.5 | 27,605.0 ± 2,076.1 | 16,696.0 | 4,052.7 | 19,856.9 | 26,709.0 ± 7,904.5 |
| layernorm | upper-tail | Asterix | PDC | 1 | 6,517.0 | 23,071.0 ± 1,156.7 | 12,832.2 | 4,043.4 | 15,029.5 | 21,617.3 ± 4,157.5 |
| layernorm | upper-tail | Asterix | PDC | 2 | 6,398.0 | 22,917.0 ± 1,321.6 | 12,340.5 | 3,926.9 | 14,443.9 | 19,992.3 ± 5,315.0 |

### A.1b Per-run evaluation summary, sticky 0

Final = mean of 100 episodes at 50M (± standard error over episodes). 10M = mean of 100 episodes (continuations: from the 10M milestone run). Area = trapezoidal area under the evaluation curve divided by the step span. Last 5M = mean (± standard deviation) of the 20 evaluation points from 45.25M to 50M.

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
| layernorm | upper-tail | Breakout | C51 | 1 | 21.2 | 315.0 ± 14.8 | 172.3 | 32.4 | 207.3 | 266.3 ± 101.2 |
| layernorm | upper-tail | Breakout | C51 | 2 | 49.3 | 299.8 ± 12.9 | 169.2 | 38.7 | 201.8 | 271.9 ± 103.8 |
| layernorm | upper-tail | Breakout | PDC | 1 | 23.5 | 57.0 ± 1.1 | 36.4 | 46.4 | 33.9 | 35.0 ± 12.2 |
| layernorm | upper-tail | Breakout | PDC | 2 | 29.4 | 69.8 ± 0.6 | 50.4 | 46.6 | 51.3 | 60.8 ± 22.1 |
| layernorm | upper-tail | Qbert | C51 | 1 | 5,594.0 | 20,744.0 ± 347.7 | 12,883.8 | 1,870.4 | 15,637.2 | 20,375.2 ± 3,692.0 |
| layernorm | upper-tail | Qbert | C51 | 2 | 4,167.8 | 26,159.2 ± 460.1 | 11,843.8 | 3,660.6 | 13,889.7 | 19,441.2 ± 6,162.5 |
| layernorm | upper-tail | Qbert | PDC | 1 | 4,529.2 | 11,412.8 ± 39.3 | 7,317.7 | 1,523.7 | 8,766.2 | 11,482.6 ± 835.0 |
| layernorm | upper-tail | Qbert | PDC | 2 | 4,078.2 | 11,939.5 ± 11.2 | 5,249.4 | 1,346.8 | 6,225.0 | 11,555.7 ± 863.7 |
| layernorm | upper-tail | Seaquest | C51 | 1 | 4,430.6 | 5,731.3 ± 241.2 | 4,318.5 | 2,180.7 | 4,852.9 | 8,346.5 ± 3,566.4 |
| layernorm | upper-tail | Seaquest | C51 | 2 | 3,357.6 | 11,561.8 ± 335.4 | 5,988.3 | 2,742.8 | 6,799.6 | 8,820.6 ± 3,020.6 |
| layernorm | upper-tail | Seaquest | PDC | 1 | 875.7 | 10,928.6 ± 352.1 | 4,940.5 | 1,920.0 | 5,695.7 | 9,475.0 ± 1,882.9 |
| layernorm | upper-tail | Seaquest | PDC | 2 | 636.0 | 11,112.6 ± 292.3 | 5,085.6 | 2,081.7 | 5,836.6 | 9,481.9 ± 2,395.9 |
| layernorm | upper-tail | Asterix | C51 | 1 | 5,590.5 | 34,285.0 ± 1,442.4 | 20,386.9 | 4,328.5 | 24,401.5 | 35,212.5 ± 14,605.7 |
| layernorm | upper-tail | Asterix | C51 | 2 | 8,048.0 | 52,632.0 ± 1,930.1 | 22,351.1 | 5,172.0 | 26,645.9 | 39,653.1 ± 12,076.2 |
| layernorm | upper-tail | Asterix | PDC | 1 | 7,745.0 | 29,633.5 ± 894.1 | 15,604.5 | 4,589.9 | 18,358.2 | 27,316.9 ± 8,341.7 |
| layernorm | upper-tail | Asterix | PDC | 2 | 7,630.0 | 35,508.0 ± 668.9 | 15,472.6 | 4,554.2 | 18,202.2 | 28,071.2 ± 7,958.0 |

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
| layernorm | upper-tail | Breakout | PDC − C51 | -75.2 / -150.0 | -258.1 / -230.0 | -67.2 / -76.9 | yes, − |
| layernorm | upper-tail | Qbert | PDC − C51 | -5,838.8 / -10,311.2 | -9,331.2 / -14,219.8 | -4,586.5 / -5,764.7 | yes, − |
| layernorm | upper-tail | Seaquest | PDC − C51 | +1,400.0 / +3,197.6 | +5,197.3 / -449.2 | +585.2 / -457.7 | no |
| layernorm | upper-tail | Asterix | PDC − C51 | -7,662.0 / -4,688.0 | -4,651.5 / -17,124.0 | -2,867.2 / -4,355.5 | yes, − |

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
| layernorm | upper-tail | Breakout | C51 vs PDC | C51 higher | C51 higher | C51 higher |
| layernorm | upper-tail | Qbert | C51 vs PDC | C51 higher | C51 higher | C51 higher |
| layernorm | upper-tail | Seaquest | C51 vs PDC | — | — | PDC higher |
| layernorm | upper-tail | Asterix | C51 vs PDC | C51 higher | C51 higher | C51 higher |

### A.3 Upper-tail minus mean behavior (both networks)

The sticky-0 curve-area and late-training differences are in `results/final-20261202/behavior/behavior_effects.csv`
(columns `d_area_s*_0.00`, `d_late_s*_0.00`); the final reward scale D of every matched run is in
`results/final-20261202/final_reward_scale.txt`.

Each row pairs runs with the same game, method, network and seed. The third row per game is the difference of the two
behavior effects (C51 effect minus PDC effect). A difference is consistent when it has the same sign for both seeds and
both sticky settings; the area column has its own consistency flag.

| arch | game | comparison | 50M diff, sticky 0.25 (s1 / s2) | sticky 0 (s1 / s2) | area 0–50M diff, sticky 0.25 (s1 / s2) | last-5M diff, sticky 0.25 (s1 / s2) | 50M consistent | area consistent |
|---|---|---|---|---|---|---|---|---|
| plain | Breakout | upper-tail C51 − mean C51 | -11.1 / -14.1 | +1.9 / -4.7 | +2.0 / -4.7 | -3.6 / -6.7 | no | no |
| plain | Breakout | upper-tail PDC − mean PDC | +0.6 / -2.4 | +6.7 / -3.0 | +2.2 / -0.1 | -7.1 / -6.3 | no | no |
| plain | Breakout | C51 effect − PDC effect | -11.7 / -11.7 | -4.8 / -1.7 | -0.1 / -4.6 | — / — | yes, - | yes, - |
| plain | Qbert | upper-tail C51 − mean C51 | +4,504.8 / -1,502.5 | +6,642.2 / -724.5 | +696.9 / +713.7 | +2,257.0 / +547.0 | no | yes, + |
| plain | Qbert | upper-tail PDC − mean PDC | -249.0 / +482.8 | -220.5 / +53.2 | -461.7 / +202.5 | -62.8 / +260.4 | no | no |
| plain | Qbert | C51 effect − PDC effect | +4,753.8 / -1,985.2 | +6,862.8 / -777.8 | +1,158.6 / +511.3 | — / — | no | yes, + |
| plain | Seaquest | upper-tail C51 − mean C51 | -145.8 / +4,709.2 | -934.8 / +2,306.9 | -1,342.4 / +3,541.3 | -569.6 / +4,580.4 | no | no |
| plain | Seaquest | upper-tail PDC − mean PDC | -5,861.4 / +365.0 | -6,358.6 / +234.6 | -2,479.3 / -821.7 | -4,388.4 / +587.7 | no | yes, - |
| plain | Seaquest | C51 effect − PDC effect | +5,715.6 / +4,344.2 | +5,423.8 / +2,072.3 | +1,136.8 / +4,363.0 | — / — | yes, + | yes, + |
| plain | Asterix | upper-tail C51 − mean C51 | -35.5 / +648.0 | -1,551.0 / -219.0 | +329.7 / -146.8 | +489.0 / -2,573.4 | no | no |
| plain | Asterix | upper-tail PDC − mean PDC | +1,483.0 / -805.0 | +6,129.5 / -3,017.0 | -86.3 / -125.4 | -658.4 / +360.0 | no | no |
| plain | Asterix | C51 effect − PDC effect | -1,518.5 / +1,453.0 | -7,680.5 / +2,798.0 | +416.0 / -21.4 | — / — | no | no |
| layernorm | Breakout | upper-tail C51 − mean C51 | -55.3 / +34.9 | +66.1 / +24.4 | +13.8 / +19.1 | -22.1 / +21.8 | no | yes, + |
| layernorm | Breakout | upper-tail PDC − mean PDC | -9.9 / +2.4 | +3.0 / +61.4 | -7.9 / +5.0 | -6.4 / +9.2 | no | no |
| layernorm | Breakout | C51 effect − PDC effect | -45.4 / +32.4 | +63.1 / -37.0 | +21.7 / +14.1 | — / — | no | yes, + |
| layernorm | Qbert | upper-tail C51 − mean C51 | +1,857.8 / +2,574.8 | -1,951.0 / +4,501.5 | +300.2 / -277.8 | -2,439.2 / -618.5 | no | no |
| layernorm | Qbert | upper-tail PDC − mean PDC | -2,761.0 / -3,582.0 | -4,325.0 / -3,364.5 | -2,311.9 / -3,828.1 | -3,320.9 / -3,712.9 | yes, - | yes, - |
| layernorm | Qbert | C51 effect − PDC effect | +4,618.8 / +6,156.8 | +2,374.0 / +7,866.0 | +2,612.1 / +3,550.3 | — / — | yes, + | yes, + |
| layernorm | Seaquest | upper-tail C51 − mean C51 | -3,564.0 / -2,211.3 | -3,743.6 / +2,569.0 | -1,454.0 / -717.4 | -1,913.0 / -1,652.2 | no | no |
| layernorm | Seaquest | upper-tail PDC − mean PDC | -1,027.7 / +5,844.9 | +1,522.6 / +8,337.0 | -2,163.1 / -201.7 | +47.2 / +906.5 | no | no |
| layernorm | Seaquest | C51 effect − PDC effect | -2,536.3 / -8,056.2 | -5,266.2 / -5,768.0 | +709.1 / -515.7 | — / — | yes, - | no |
| layernorm | Asterix | upper-tail C51 − mean C51 | +3,654.0 / -1,924.0 | +20,745.0 / -6,334.0 | -1,827.1 / +1,877.4 | -585.8 / -234.2 | no | no |
| layernorm | Asterix | upper-tail PDC − mean PDC | -5,754.0 / -5,884.5 | -7,701.5 / +22,085.0 | +2,631.7 / +440.7 | +3,139.0 / +287.8 | no | no |
| layernorm | Asterix | C51 effect − PDC effect | +9,408.0 / +3,960.5 | +28,446.5 / -28,419.0 | -4,458.8 / +1,436.7 | — / — | no | no |


**Final reward scale D** (last training diagnostic, rounded):

| network | game | method | mean behavior s1 / s2 | upper-tail s1 / s2 |
|---|---|---|---|---|
| plain | Breakout | C51 | 139 / 130 | 128 / 134 |
| plain | Breakout | PDC | 130 / 135 | 119 / 120 |
| plain | Qbert | C51 | 3,969 / 3,481 | 3,496 / 3,535 |
| plain | Qbert | PDC | 3,322 / 3,478 | 3,545 / 3,488 |
| plain | Seaquest | C51 | 2,108 / 2,063 | 2,074 / 637 |
| plain | Seaquest | PDC | 1,134 / 1,338 | 2,075 / 1,331 |
| plain | Asterix | C51 | 3,507 / 3,824 | 2,617 / 3,032 |
| plain | Asterix | PDC | 3,286 / 2,724 | 1,910 / 2,181 |
| layernorm | Breakout | C51 | 139 / 139 | 139 / 139 |
| layernorm | Breakout | PDC | 135 / 134 | 117 / 129 |
| layernorm | Qbert | C51 | 3,541 / 4,001 | 3,603 / 3,587 |
| layernorm | Qbert | PDC | 3,281 / 4,078 | 4,069 / 3,908 |
| layernorm | Seaquest | C51 | 6,327 / 6,364 | 4,395 / 2,069 |
| layernorm | Seaquest | PDC | 721 / 3,518 | 4,270 / 4,050 |
| layernorm | Asterix | C51 | 7,283 / 7,699 | 6,215 / 6,365 |
| layernorm | Asterix | PDC | 7,384 / 7,387 | 4,710 / 4,895 |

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
| plain | upper-tail | Breakout | C51 | 1.546 / 0.150 | 0.848 | 1.556 / 0.067 | 0.811 |
| plain | upper-tail | Breakout | PDC | 0.331 / 0.538 | 0.434 | 0.498 / 0.227 | 0.363 |
| plain | upper-tail | Qbert | C51 | 0.653 / 0.284 | 0.468 | 0.883 / 0.363 | 0.623 |
| plain | upper-tail | Qbert | PDC | 0.321 / 0.351 | 0.336 | 0.343 / 0.378 | 0.361 |
| plain | upper-tail | Seaquest | C51 | 0.040 / 0.154 | 0.097 | 0.005 / 0.109 | 0.057 |
| plain | upper-tail | Seaquest | PDC | 0.005 / 0.026 | 0.015 | 0.005 / 0.022 | 0.013 |
| plain | upper-tail | Asterix | C51 | 0.845 / 0.643 | 0.744 | 0.762 / 0.667 | 0.714 |
| plain | upper-tail | Asterix | PDC | 0.605 / 0.841 | 0.723 | 0.963 / 0.633 | 0.798 |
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
| layernorm | upper-tail | Breakout | C51 | 3.595 / 6.621 | 5.108 | 10.879 / 10.349 | 10.614 |
| layernorm | upper-tail | Breakout | PDC | 0.983 / 1.414 | 1.198 | 1.918 / 2.364 | 2.141 |
| layernorm | upper-tail | Qbert | C51 | 1.278 / 1.546 | 1.412 | 1.548 / 1.956 | 1.752 |
| layernorm | upper-tail | Qbert | PDC | 0.839 / 0.771 | 0.805 | 0.846 / 0.886 | 0.866 |
| layernorm | upper-tail | Seaquest | C51 | 0.154 / 0.159 | 0.156 | 0.135 / 0.274 | 0.204 |
| layernorm | upper-tail | Seaquest | PDC | 0.187 / 0.235 | 0.211 | 0.259 / 0.263 | 0.261 |
| layernorm | upper-tail | Asterix | C51 | 3.680 / 3.303 | 3.492 | 4.109 / 6.321 | 5.215 |
| layernorm | upper-tail | Asterix | PDC | 2.757 / 2.738 | 2.747 | 3.548 / 4.256 | 3.902 |

### A.5 IQM of HNS (original four games; 8 runs per cell = 4 games × 2 seeds; 2 lowest and 2 highest dropped)

| network | behavior | method | sticky 0.25 | sticky 0 |
|---|---|---|---|---|
| plain | mean | C51 | 0.479 | 0.431 |
| plain | mean | HL-Gauss | 0.651 | 0.562 |
| plain | mean | PDC | 0.348 | 0.295 |
| plain | upper-tail | C51 | 0.433 | 0.475 |
| plain | upper-tail | PDC | 0.385 | 0.362 |
| layernorm | mean | C51 | 2.317 | 3.001 |
| layernorm | mean | HL-Gauss | 1.765 | 1.588 |
| layernorm | mean | PDC | 1.185 | 1.034 |
| layernorm | upper-tail | C51 | 2.431 | 3.484 |
| layernorm | upper-tail | PDC | 1.002 | 1.504 |

### A.6 Behavior counters and coverage proxy (C51 and PDC runs)

Changed share = fraction of greedy training actions where the upper-tail score chose a different action from the mean value. Coverage = mean number of distinct coarse screen cells visited per 250K-step window, over the windows from 40M to 50M (40 windows per run); the plain mean-behavior runs record coverage only from their move to the final code version, so only this history-independent per-window measure is compared.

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
| layernorm | Breakout | C51 | upper-tail | 0.181 / 0.174 | 43,950 / 44,386 |
| layernorm | Breakout | PDC | mean | — / — | 28,312 / 32,868 |
| layernorm | Breakout | PDC | upper-tail | 0.537 / 0.550 | 9,605 / 19,200 |
| layernorm | Qbert | C51 | mean | — / — | 24,379 / 36,305 |
| layernorm | Qbert | C51 | upper-tail | 0.227 / 0.223 | 30,608 / 26,354 |
| layernorm | Qbert | PDC | mean | — / — | 31,491 / 35,170 |
| layernorm | Qbert | PDC | upper-tail | 0.354 / 0.368 | 35,487 / 37,707 |
| layernorm | Seaquest | C51 | mean | — / — | 89,398 / 85,179 |
| layernorm | Seaquest | C51 | upper-tail | 0.299 / 0.275 | 82,389 / 67,530 |
| layernorm | Seaquest | PDC | mean | — / — | 60,368 / 73,498 |
| layernorm | Seaquest | PDC | upper-tail | 0.497 / 0.492 | 71,309 / 72,357 |
| layernorm | Asterix | C51 | mean | — / — | 184,660 / 187,967 |
| layernorm | Asterix | C51 | upper-tail | 0.196 / 0.195 | 174,024 / 175,059 |
| layernorm | Asterix | PDC | mean | — / — | 166,420 / 168,894 |
| layernorm | Asterix | PDC | upper-tail | 0.323 / 0.329 | 151,262 / 154,404 |

### A.7 Training return over the last 1M frames (behavior policy, ε 0.01, sticky 0.25; raw mean of 2 seeds [HNS])

| network | behavior | method | Breakout | Qbert | Seaquest | Asterix | run-level IQM | game-level IQM |
|---|---|---|---|---|---|---|---|---|
| plain | mean | C51 | 25.9 [0.842] | 4,418.3 [0.320] | 1,973.0 [0.045] | 6,289.0 [0.733] | 0.478 | 0.527 |
| plain | mean | HL-Gauss | 25.6 [0.829] | 6,513.4 [0.478] | 6,394.5 [0.151] | 6,119.4 [0.713] | 0.575 | 0.595 |
| plain | mean | PDC | 21.9 [0.701] | 4,139.6 [0.299] | 2,890.8 [0.067] | 5,781.8 [0.672] | 0.485 | 0.485 |
| plain | upper-tail | C51 | 26.6 [0.864] | 5,717.1 [0.418] | 3,942.5 [0.092] | 4,185.2 [0.479] | 0.418 | 0.449 |
| plain | upper-tail | PDC | 6.8 [0.178] | 3,556.5 [0.255] | 719.8 [0.016] | 3,958.7 [0.452] | 0.217 | 0.217 |
| layernorm | mean | C51 | 151.2 [5.189] | 15,172.7 [1.129] | 8,962.9 [0.212] | 28,086.9 [3.361] | 2.245 | 2.245 |
| layernorm | mean | HL-Gauss | 84.6 [2.877] | 14,732.4 [1.096] | 8,171.1 [0.193] | 15,969.0 [1.900] | 1.498 | 1.498 |
| layernorm | mean | PDC | 43.4 [1.447] | 12,886.8 [0.957] | 7,478.6 [0.176] | 15,659.8 [1.863] | 1.135 | 1.202 |
| layernorm | upper-tail | C51 | 164.2 [5.644] | 13,410.3 [0.997] | 6,908.8 [0.163] | 15,553.0 [1.850] | 1.423 | 1.423 |
| layernorm | upper-tail | PDC | 9.9 [0.284] | 8,278.6 [0.611] | 3,839.9 [0.090] | 7,084.0 [0.829] | 0.447 | 0.447 |

### A.8 Behavior effect at the matched 10M budget

Upper-tail minus mean-behavior final score at 10M (100 episodes each; for the plain C51 mean-behavior runs, the 10M
evaluation of the earlier study's run, which these runs continue). The 50M difference is repeated for reference.

| arch | game | method | seed | upper-tail − mean at 10M, sticky 0.25 | sticky 0 | 50M, sticky 0.25 (for reference) |
|---|---|---|---|---|---|---|
| plain | Breakout | C51 | 1 | -22.2 | -23.4 | -11.1 |
| plain | Breakout | C51 | 2 | -23.2 | -13.0 | -14.1 |
| plain | Breakout | PDC | 1 | +0.7 | -12.4 | +0.6 |
| plain | Breakout | PDC | 2 | +6.9 | +18.9 | -2.4 |
| plain | Qbert | C51 | 1 | -664.5 | +451.2 | +4,504.8 |
| plain | Qbert | C51 | 2 | +399.5 | -472.5 | -1,502.5 |
| plain | Qbert | PDC | 1 | -1,066.0 | -2,996.8 | -249.0 |
| plain | Qbert | PDC | 2 | -283.8 | +67.5 | +482.8 |
| plain | Seaquest | C51 | 1 | +1,445.6 | +1,396.8 | -145.8 |
| plain | Seaquest | C51 | 2 | +1,766.8 | +2,989.3 | +4,709.2 |
| plain | Seaquest | PDC | 1 | -2,828.4 | -3,351.4 | -5,861.4 |
| plain | Seaquest | PDC | 2 | -181.8 | +779.8 | +365.0 |
| plain | Asterix | C51 | 1 | -1,338.0 | -5,865.5 | -35.5 |
| plain | Asterix | C51 | 2 | +1,145.5 | +27.0 | +648.0 |
| plain | Asterix | PDC | 1 | -828.0 | -801.5 | +1,483.0 |
| plain | Asterix | PDC | 2 | -441.5 | -1,489.5 | -805.0 |
| layernorm | Breakout | C51 | 1 | +13.1 | +9.7 | -55.3 |
| layernorm | Breakout | C51 | 2 | +27.6 | +16.5 | +34.9 |
| layernorm | Breakout | PDC | 1 | +11.5 | -13.3 | -9.9 |
| layernorm | Breakout | PDC | 2 | +7.1 | -15.3 | +2.4 |
| layernorm | Qbert | C51 | 1 | -739.5 | +933.5 | +1,857.8 |
| layernorm | Qbert | C51 | 2 | +627.5 | -1,101.0 | +2,574.8 |
| layernorm | Qbert | PDC | 1 | -988.2 | +413.5 | -2,761.0 |
| layernorm | Qbert | PDC | 2 | -1,095.8 | -1,290.5 | -3,582.0 |
| layernorm | Seaquest | C51 | 1 | +1,585.1 | +2,698.2 | -3,564.0 |
| layernorm | Seaquest | C51 | 2 | +1,790.2 | +337.6 | -2,211.3 |
| layernorm | Seaquest | PDC | 1 | -3,658.9 | -3,411.9 | -1,027.7 |
| layernorm | Seaquest | PDC | 2 | -1,016.0 | -1,640.5 | +5,844.9 |
| layernorm | Asterix | C51 | 1 | +517.5 | +2,268.0 | +3,654.0 |
| layernorm | Asterix | C51 | 2 | +3,312.5 | +6,384.0 | -1,924.0 |
| layernorm | Asterix | PDC | 1 | +1,001.5 | +388.0 | -5,754.0 |
| layernorm | Asterix | PDC | 2 | +1,622.5 | -282.0 | -5,884.5 |

Consistency at 10M (both seeds, both sticky settings):

- plain Breakout C51: consistent −
- plain Breakout PDC: mixed
- plain Qbert C51: mixed
- plain Qbert PDC: mixed
- plain Seaquest C51: consistent +
- plain Seaquest PDC: mixed
- plain Asterix C51: mixed
- plain Asterix PDC: consistent −
- layernorm Breakout C51: consistent +
- layernorm Breakout PDC: mixed
- layernorm Qbert C51: mixed
- layernorm Qbert PDC: mixed
- layernorm Seaquest C51: consistent +
- layernorm Seaquest PDC: consistent −
- layernorm Asterix C51: consistent +
- layernorm Asterix PDC: mixed

### A.9 Discovery measures and discovery followed by sustained improvement

*Reward values seen*: number of distinct single-step raw reward values first observed by 10M and by 50M. This is
recorded from step 0 only for runs trained from step 0 on the current code ("n/a" for the plain mean-behavior runs).
*Max single-step reward*: running maximum of the raw reward of one agent step, from 250K-step windows (all runs).
*Best training episode*: highest raw training-episode return so far. *Events*: windows in [1M, 45M] in which the running
maximum single-step reward rises. *Sustained*: events after which each of the five following 1M blocks has a higher mean
evaluation return (sticky 0.25) than the 2M before the event. This definition was fixed after the curves had been seen
(post hoc; analysis plan §7). It is descriptive and says nothing about cause.

| arch | game | method | behavior | seed | reward values seen 10M / 50M | max single-step reward 10M / 50M | best training episode 10M / 50M | events | sustained |
|---|---|---|---|---|---|---|---|---|---|
| plain | Breakout | c51 | mean | 1 | n/a | 7 / 7 | 303 / 390 | 1 | 1 |
| plain | Breakout | c51 | mean | 2 | n/a | 7 / 7 | 351 / 351 | 0 | 0 |
| plain | Breakout | c51 | upper_tail | 1 | 4 / 4 | 7 / 7 | 245 / 327 | 0 | 0 |
| plain | Breakout | c51 | upper_tail | 2 | 4 / 4 | 7 / 7 | 249 / 335 | 1 | 1 |
| plain | Breakout | hlgauss | mean | 1 | n/a | 7 / 7 | 232 / 363 | 0 | 0 |
| plain | Breakout | hlgauss | mean | 2 | n/a | 7 / 7 | 280 / 352 | 0 | 0 |
| plain | Breakout | pdc | mean | 1 | n/a | 7 / 7 | 138 / 300 | 0 | 0 |
| plain | Breakout | pdc | mean | 2 | n/a | 7 / 7 | 216 / 323 | 0 | 0 |
| plain | Breakout | pdc | upper_tail | 1 | 4 / 4 | 7 / 7 | 243 / 251 | 1 | 1 |
| plain | Breakout | pdc | upper_tail | 2 | 4 / 4 | 7 / 7 | 239 / 274 | 0 | 0 |
| plain | Qbert | c51 | mean | 1 | n/a | 525 / 600 | 6,700 / 10,275 | 2 | 1 |
| plain | Qbert | c51 | mean | 2 | n/a | 525 / 600 | 6,575 / 10,525 | 2 | 2 |
| plain | Qbert | c51 | upper_tail | 1 | 8 / 10 | 525 / 625 | 10,825 / 13,750 | 2 | 2 |
| plain | Qbert | c51 | upper_tail | 2 | 8 / 9 | 525 / 600 | 9,775 / 11,725 | 1 | 1 |
| plain | Qbert | hlgauss | mean | 1 | n/a | 525 / 525 | 6,775 / 12,350 | 1 | 1 |
| plain | Qbert | hlgauss | mean | 2 | n/a | 525 / 600 | 6,400 / 12,275 | 1 | 0 |
| plain | Qbert | pdc | mean | 1 | n/a | 525 / 600 | 6,300 / 9,825 | 1 | 0 |
| plain | Qbert | pdc | mean | 2 | n/a | 525 / 525 | 6,000 / 10,700 | 0 | 0 |
| plain | Qbert | pdc | upper_tail | 1 | 8 / 10 | 525 / 625 | 5,700 / 8,600 | 1 | 0 |
| plain | Qbert | pdc | upper_tail | 2 | 8 / 10 | 525 / 625 | 5,725 / 9,225 | 1 | 1 |
| plain | Seaquest | c51 | mean | 1 | n/a | 40 / 120 | 2,480 / 12,380 | 4 | 1 |
| plain | Seaquest | c51 | mean | 2 | n/a | 100 / 150 | 6,690 / 6,770 | 4 | 0 |
| plain | Seaquest | c51 | upper_tail | 1 | 6 / 11 | 60 / 150 | 4,620 / 6,580 | 2 | 0 |
| plain | Seaquest | c51 | upper_tail | 2 | 6 / 6 | 60 / 60 | 7,660 / 8,560 | 2 | 2 |
| plain | Seaquest | hlgauss | mean | 1 | n/a | 60 / 60 | 7,780 / 9,440 | 1 | 1 |
| plain | Seaquest | hlgauss | mean | 2 | n/a | 60 / 60 | 8,220 / 12,880 | 1 | 1 |
| plain | Seaquest | pdc | mean | 1 | n/a | 60 / 60 | 7,200 / 9,190 | 1 | 1 |
| plain | Seaquest | pdc | mean | 2 | n/a | 60 / 90 | 4,950 / 8,890 | 2 | 1 |
| plain | Seaquest | pdc | upper_tail | 1 | 6 / 8 | 60 / 100 | 3,180 / 5,040 | 4 | 0 |
| plain | Seaquest | pdc | upper_tail | 2 | 6 / 7 | 60 / 100 | 3,660 / 5,080 | 2 | 1 |
| plain | Asterix | c51 | mean | 1 | n/a | 400 / 800 | 19,300 / 38,100 | 4 | 1 |
| plain | Asterix | c51 | mean | 2 | n/a | 600 / 800 | 37,300 / 40,100 | 5 | 2 |
| plain | Asterix | c51 | upper_tail | 1 | 6 / 7 | 400 / 400 | 14,100 / 33,300 | 3 | 3 |
| plain | Asterix | c51 | upper_tail | 2 | 7 / 8 | 400 / 600 | 15,900 / 34,500 | 5 | 3 |
| plain | Asterix | hlgauss | mean | 1 | n/a | 300 / 800 | 8,900 / 42,100 | 5 | 1 |
| plain | Asterix | hlgauss | mean | 2 | n/a | 300 / 800 | 10,300 / 38,900 | 6 | 2 |
| plain | Asterix | pdc | mean | 1 | n/a | 300 / 600 | 9,900 / 33,700 | 3 | 1 |
| plain | Asterix | pdc | mean | 2 | n/a | 300 / 600 | 12,500 / 33,700 | 5 | 2 |
| plain | Asterix | pdc | upper_tail | 1 | 5 / 7 | 200 / 400 | 8,100 / 17,800 | 4 | 2 |
| plain | Asterix | pdc | upper_tail | 2 | 5 / 7 | 200 / 400 | 7,000 / 19,300 | 2 | 1 |
| layernorm | Breakout | c51 | mean | 1 | 4 / 4 | 7 / 7 | 300 / 432 | 1 | 1 |
| layernorm | Breakout | c51 | mean | 2 | 4 / 4 | 7 / 7 | 242 / 428 | 1 | 1 |
| layernorm | Breakout | c51 | upper_tail | 1 | 4 / 4 | 7 / 7 | 358 / 430 | 0 | 0 |
| layernorm | Breakout | c51 | upper_tail | 2 | 4 / 4 | 7 / 7 | 355 / 434 | 0 | 0 |
| layernorm | Breakout | hlgauss | mean | 1 | 4 / 4 | 7 / 7 | 340 / 415 | 0 | 0 |
| layernorm | Breakout | hlgauss | mean | 2 | 4 / 4 | 7 / 7 | 404 / 423 | 0 | 0 |
| layernorm | Breakout | pdc | mean | 1 | 4 / 4 | 7 / 7 | 356 / 399 | 0 | 0 |
| layernorm | Breakout | pdc | mean | 2 | 4 / 4 | 7 / 7 | 279 / 399 | 0 | 0 |
| layernorm | Breakout | pdc | upper_tail | 1 | 4 / 4 | 7 / 7 | 182 / 314 | 0 | 0 |
| layernorm | Breakout | pdc | upper_tail | 2 | 4 / 4 | 7 / 7 | 256 / 308 | 0 | 0 |
| layernorm | Qbert | c51 | mean | 1 | 8 / 8 | 525 / 525 | 8,850 / 28,175 | 1 | 1 |
| layernorm | Qbert | c51 | mean | 2 | 8 / 10 | 525 / 800 | 9,400 / 27,125 | 1 | 0 |
| layernorm | Qbert | c51 | upper_tail | 1 | 8 / 10 | 525 / 625 | 8,975 / 25,650 | 2 | 2 |
| layernorm | Qbert | c51 | upper_tail | 2 | 9 / 9 | 600 / 600 | 12,200 / 25,900 | 1 | 1 |
| layernorm | Qbert | hlgauss | mean | 1 | 9 / 10 | 600 / 825 | 8,925 / 24,750 | 3 | 2 |
| layernorm | Qbert | hlgauss | mean | 2 | 8 / 11 | 525 / 800 | 9,100 / 20,425 | 1 | 1 |
| layernorm | Qbert | pdc | mean | 1 | 8 / 10 | 525 / 825 | 6,075 / 17,025 | 2 | 2 |
| layernorm | Qbert | pdc | mean | 2 | 8 / 8 | 525 / 525 | 6,750 / 20,775 | 0 | 0 |
| layernorm | Qbert | pdc | upper_tail | 1 | 8 / 11 | 525 / 800 | 5,975 / 16,450 | 3 | 1 |
| layernorm | Qbert | pdc | upper_tail | 2 | 8 / 9 | 525 / 600 | 5,900 / 16,300 | 2 | 1 |
| layernorm | Seaquest | c51 | mean | 1 | 9 / 24 | 100 / 500 | 8,200 / 51,680 | 9 | 6 |
| layernorm | Seaquest | c51 | mean | 2 | 9 / 21 | 100 / 400 | 8,900 / 45,260 | 8 | 5 |
| layernorm | Seaquest | c51 | upper_tail | 1 | 6 / 19 | 60 / 350 | 6,000 / 26,150 | 7 | 2 |
| layernorm | Seaquest | c51 | upper_tail | 2 | 6 / 10 | 60 / 120 | 7,840 / 13,280 | 4 | 0 |
| layernorm | Seaquest | hlgauss | mean | 1 | 6 / 6 | 60 / 60 | 8,600 / 15,340 | 2 | 0 |
| layernorm | Seaquest | hlgauss | mean | 2 | 6 / 6 | 60 / 60 | 9,580 / 16,650 | 2 | 2 |
| layernorm | Seaquest | pdc | mean | 1 | 6 / 6 | 60 / 60 | 12,490 / 18,860 | 1 | 1 |
| layernorm | Seaquest | pdc | mean | 2 | 8 / 12 | 100 / 200 | 8,050 / 22,780 | 6 | 4 |
| layernorm | Seaquest | pdc | upper_tail | 1 | 9 / 16 | 100 / 250 | 5,610 / 18,420 | 8 | 3 |
| layernorm | Seaquest | pdc | upper_tail | 2 | 7 / 15 | 100 / 250 | 5,100 / 18,410 | 7 | 5 |
| layernorm | Asterix | c51 | mean | 1 | 8 / 12 | 600 / 1,000 | 31,300 / 96,000 | 5 | 3 |
| layernorm | Asterix | c51 | mean | 2 | 8 / 12 | 600 / 1,000 | 33,300 / 155,000 | 6 | 3 |
| layernorm | Asterix | c51 | upper_tail | 1 | 7 / 12 | 400 / 1,000 | 20,800 / 87,500 | 6 | 2 |
| layernorm | Asterix | c51 | upper_tail | 2 | 7 / 11 | 400 / 1,000 | 33,300 / 80,000 | 5 | 1 |
| layernorm | Asterix | hlgauss | mean | 1 | 7 / 12 | 400 / 1,000 | 26,800 / 93,500 | 6 | 4 |
| layernorm | Asterix | hlgauss | mean | 2 | 7 / 12 | 400 / 1,000 | 14,100 / 91,500 | 6 | 4 |
| layernorm | Asterix | pdc | mean | 1 | 6 / 11 | 400 / 1,000 | 12,300 / 89,000 | 5 | 2 |
| layernorm | Asterix | pdc | mean | 2 | 7 / 12 | 400 / 1,000 | 14,700 / 103,500 | 6 | 2 |
| layernorm | Asterix | pdc | upper_tail | 1 | 5 / 9 | 200 / 800 | 8,700 / 45,700 | 4 | 2 |
| layernorm | Asterix | pdc | upper_tail | 2 | 6 / 10 | 300 / 800 | 9,500 / 44,900 | 5 | 2 |

### A.10 Upper-tail quantities over the last 5M training steps (upper-tail runs)

Per-batch medians from the training diagnostics, then the median (or mean, for shares and sacrifices) over the last 5M
steps. Units are rescaled returns, where the C51 atom spacing is 0.4. Premium = U₀.₅ − μ of the distribution used for the bonus
(C51: the C51 distribution; PDC: head 4). Changed share = fraction of greedy decisions in the sampled batch whose action
the score changes. Sacrifice = mean value given up by the chosen action when it differs from the mean-greedy action.
Bonus / top-2 gap = bonus difference between the chosen and the second-best mean action, divided by the gap between
the two best mean values. The mean-behavior runs do not compute these quantities ("n/a"). The changed share here is measured on training
batches in the last 5M steps; it differs from the whole-run share of actual training actions in A.6. The last two columns give
the training return of the last 1M frames and the 50M evaluation score.

| arch | game | method | behavior | seed | premium U−μ (median) | premium / spacing | changed share | sacrifice when changed | bonus / top-2 gap (median) | top-2 mean gap (median) | train last 1M | eval 50M (0.25) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain | Breakout | c51 | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 34.4 | 57.3 |
| plain | Breakout | c51 | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 17.5 | 20.1 |
| plain | Breakout | c51 | upper_tail | 1 | 0.2596 | 0.649 | 0.161 | 0.0008 | 0.10 | 0.0013 | 40.2 | 46.2 |
| plain | Breakout | c51 | upper_tail | 2 | 0.2354 | 0.588 | 0.089 | 0.0008 | 1.00 | 0.0009 | 13.0 | 6.0 |
| plain | Breakout | pdc | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 21.6 | 10.7 |
| plain | Breakout | pdc | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 22.2 | 19.6 |
| plain | Breakout | pdc | upper_tail | 1 | 0.1238 | 0.309 | 0.639 | 0.0034 | 0.40 | 0.0014 | 4.3 | 11.2 |
| plain | Breakout | pdc | upper_tail | 2 | 0.0962 | 0.240 | 0.417 | 0.0029 | 0.29 | 0.0018 | 9.4 | 17.2 |
| plain | Qbert | c51 | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 4,438 | 4,337 |
| plain | Qbert | c51 | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 4,399 | 5,441 |
| plain | Qbert | c51 | upper_tail | 1 | 0.7206 | 1.802 | 0.248 | 0.0054 | 0.11 | 0.0054 | 6,997 | 8,842 |
| plain | Qbert | c51 | upper_tail | 2 | 0.3797 | 0.949 | 0.242 | 0.0029 | 0.12 | 0.0027 | 4,437 | 3,938 |
| plain | Qbert | pdc | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 4,111 | 4,674 |
| plain | Qbert | pdc | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 4,168 | 4,350 |
| plain | Qbert | pdc | upper_tail | 1 | 0.1724 | 0.431 | 0.355 | 0.0075 | 0.40 | 0.0043 | 3,411 | 4,426 |
| plain | Qbert | pdc | upper_tail | 2 | 0.1738 | 0.435 | 0.370 | 0.0078 | 0.44 | 0.0046 | 3,702 | 4,832 |
| plain | Seaquest | c51 | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 2,100 | 1,899 |
| plain | Seaquest | c51 | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 1,846 | 1,812 |
| plain | Seaquest | c51 | upper_tail | 1 | 0.5438 | 1.359 | 0.308 | 0.0033 | 0.52 | 0.0025 | 1,679 | 1,753 |
| plain | Seaquest | c51 | upper_tail | 2 | 0.7717 | 1.929 | 0.210 | 0.0033 | 0.05 | 0.0041 | 6,206 | 6,521 |
| plain | Seaquest | pdc | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 5,225 | 6,136 |
| plain | Seaquest | pdc | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 556.1 | 782.4 |
| plain | Seaquest | pdc | upper_tail | 1 | 0.1420 | 0.355 | 0.382 | 0.0059 | 1.01 | 0.0019 | 361.4 | 275.0 |
| plain | Seaquest | pdc | upper_tail | 2 | 0.1234 | 0.308 | 0.437 | 0.0059 | 1.09 | 0.0021 | 1,078 | 1,147 |
| plain | Asterix | c51 | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 6,212 | 7,254 |
| plain | Asterix | c51 | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 6,366 | 4,896 |
| plain | Asterix | c51 | upper_tail | 1 | 0.6411 | 1.603 | 0.207 | 0.0050 | 0.12 | 0.0046 | 4,285 | 7,219 |
| plain | Asterix | c51 | upper_tail | 2 | 0.5734 | 1.433 | 0.210 | 0.0039 | 0.14 | 0.0040 | 4,085 | 5,544 |
| plain | Asterix | pdc | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 5,662 | 3,748 |
| plain | Asterix | pdc | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 5,902 | 7,992 |
| plain | Asterix | pdc | upper_tail | 1 | 0.1978 | 0.495 | 0.316 | 0.0111 | 0.36 | 0.0058 | 3,825 | 5,232 |
| plain | Asterix | pdc | upper_tail | 2 | 0.2008 | 0.502 | 0.330 | 0.0112 | 0.35 | 0.0055 | 4,092 | 7,188 |
| layernorm | Breakout | c51 | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 130.2 | 160.5 |
| layernorm | Breakout | c51 | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 172.1 | 157.5 |
| layernorm | Breakout | c51 | upper_tail | 1 | 0.3266 | 0.816 | 0.152 | 0.0017 | 0.07 | 0.0019 | 168.4 | 105.2 |
| layernorm | Breakout | c51 | upper_tail | 2 | 0.3503 | 0.876 | 0.142 | 0.0018 | 0.10 | 0.0022 | 160.1 | 192.4 |
| layernorm | Breakout | pdc | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 41.9 | 39.9 |
| layernorm | Breakout | pdc | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 44.8 | 40.0 |
| layernorm | Breakout | pdc | upper_tail | 1 | 0.1677 | 0.419 | 0.514 | 0.0028 | 0.00 | 0.0015 | 6.6 | 30.0 |
| layernorm | Breakout | pdc | upper_tail | 2 | 0.1165 | 0.291 | 0.486 | 0.0027 | 0.39 | 0.0016 | 13.2 | 42.4 |
| layernorm | Qbert | c51 | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 14,625 | 15,293 |
| layernorm | Qbert | c51 | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 15,721 | 18,143 |
| layernorm | Qbert | c51 | upper_tail | 1 | 0.6406 | 1.602 | 0.225 | 0.0033 | 0.02 | 0.0039 | 12,532 | 17,151 |
| layernorm | Qbert | c51 | upper_tail | 2 | 0.6281 | 1.570 | 0.224 | 0.0031 | 0.04 | 0.0036 | 14,288 | 20,718 |
| layernorm | Qbert | pdc | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 13,576 | 14,073 |
| layernorm | Qbert | pdc | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 12,197 | 13,989 |
| layernorm | Qbert | pdc | upper_tail | 1 | 0.1789 | 0.447 | 0.335 | 0.0082 | 0.23 | 0.0049 | 8,282 | 11,312 |
| layernorm | Qbert | pdc | upper_tail | 2 | 0.1843 | 0.461 | 0.322 | 0.0091 | 0.21 | 0.0060 | 8,275 | 10,407 |
| layernorm | Seaquest | c51 | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 8,608 | 10,093 |
| layernorm | Seaquest | c51 | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 9,318 | 8,942 |
| layernorm | Seaquest | c51 | upper_tail | 1 | 0.5242 | 1.310 | 0.258 | 0.0029 | 0.28 | 0.0026 | 6,732 | 6,529 |
| layernorm | Seaquest | c51 | upper_tail | 2 | 0.5365 | 1.341 | 0.243 | 0.0023 | 0.20 | 0.0025 | 7,086 | 6,730 |
| layernorm | Seaquest | pdc | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 7,762 | 8,957 |
| layernorm | Seaquest | pdc | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 7,195 | 4,083 |
| layernorm | Seaquest | pdc | upper_tail | 1 | 0.1520 | 0.380 | 0.461 | 0.0071 | 1.02 | 0.0028 | 3,618 | 7,929 |
| layernorm | Seaquest | pdc | upper_tail | 2 | 0.1473 | 0.368 | 0.486 | 0.0065 | 1.17 | 0.0025 | 4,062 | 9,928 |
| layernorm | Asterix | c51 | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 25,824 | 27,079 |
| layernorm | Asterix | c51 | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 30,350 | 29,529 |
| layernorm | Asterix | c51 | upper_tail | 1 | 0.5183 | 1.296 | 0.201 | 0.0029 | 0.10 | 0.0032 | 15,802 | 30,733 |
| layernorm | Asterix | c51 | upper_tail | 2 | 0.4774 | 1.193 | 0.206 | 0.0028 | 0.11 | 0.0029 | 15,304 | 27,605 |
| layernorm | Asterix | pdc | mean | 1 | n/a | n/a | n/a | n/a | n/a | n/a | 10,379 | 28,825 |
| layernorm | Asterix | pdc | mean | 2 | n/a | n/a | n/a | n/a | n/a | n/a | 20,940 | 28,802 |
| layernorm | Asterix | pdc | upper_tail | 1 | 0.1624 | 0.406 | 0.331 | 0.0080 | 0.52 | 0.0036 | 7,198 | 23,071 |
| layernorm | Asterix | pdc | upper_tail | 2 | 0.1492 | 0.373 | 0.343 | 0.0066 | 0.53 | 0.0031 | 6,970 | 22,917 |

### A.11 PDC head-4 projection error

Mean absolute change of the mean when head 4's target is projected onto the fixed atoms, its preprojection mass outside
[−10, 10] (both averaged over all training diagnostics and over the last 5M), and head-4 mean minus base mean on the
same state-action pairs. Units are rescaled returns (atom spacing 0.4). The last column repeats the behavior effect at 50M.

| arch | game | behavior | seed | level-4 |proj change| (all / last 5M) | level-4 preprojection mass outside (all) | level-4 − base mean (last 5M) | behavior effect at 50M (0.25) |
|---|---|---|---|---|---|---|---|
| plain | Breakout | mean | 1 | 3.14e-07 / 6.43e-08 | 6.18e-08 | -0.0053 |  |
| plain | Breakout | mean | 2 | 3.78e-07 / 6.49e-08 | 1.42e-07 | -0.0054 |  |
| plain | Breakout | upper_tail | 1 | 2.01e-06 / 1.09e-07 | 1.01e-06 | -0.0001 | +0.6 |
| plain | Breakout | upper_tail | 2 | 9.42e-07 / 9.04e-08 | 4.87e-07 | -0.0029 | -2.4 |
| plain | Qbert | mean | 1 | 1.88e-06 / 6.86e-07 | 6.96e-06 | -0.0118 |  |
| plain | Qbert | mean | 2 | 1.05e-06 / 5.90e-07 | 2.89e-06 | -0.0116 |  |
| plain | Qbert | upper_tail | 1 | 1.77e-06 / 7.27e-07 | 8.25e-06 | -0.0107 | -249.0 |
| plain | Qbert | upper_tail | 2 | 7.14e-06 / 7.04e-07 | 3.50e-05 | -0.0113 | +482.8 |
| plain | Seaquest | mean | 1 | 1.51e-06 / 1.01e-06 | 4.63e-07 | -0.0064 |  |
| plain | Seaquest | mean | 2 | 1.65e-06 / 3.05e-07 | 1.22e-06 | -0.0179 |  |
| plain | Seaquest | upper_tail | 1 | 1.51e-06 / 2.59e-07 | 1.30e-06 | -0.0152 | -5,861.4 |
| plain | Seaquest | upper_tail | 2 | 1.26e-06 / 2.82e-07 | 2.08e-06 | -0.0118 | +365.0 |
| plain | Asterix | mean | 1 | 1.58e-06 / 7.52e-07 | 1.42e-06 | -0.0080 |  |
| plain | Asterix | mean | 2 | 1.33e-06 / 8.01e-07 | 7.64e-07 | -0.0081 |  |
| plain | Asterix | upper_tail | 1 | 1.74e-06 / 1.20e-06 | 2.74e-06 | -0.0096 | +1,483.0 |
| plain | Asterix | upper_tail | 2 | 2.47e-06 / 1.16e-06 | 6.30e-06 | -0.0101 | -805.0 |
| layernorm | Breakout | mean | 1 | 4.65e-07 / 1.61e-07 | 3.77e-07 | -0.0023 |  |
| layernorm | Breakout | mean | 2 | 2.52e-07 / 1.73e-07 | 1.90e-07 | -0.0033 |  |
| layernorm | Breakout | upper_tail | 1 | 6.03e-07 / 1.52e-07 | 2.99e-07 | -0.0001 | -9.9 |
| layernorm | Breakout | upper_tail | 2 | 1.56e-06 / 1.31e-07 | 7.91e-07 | -0.0007 | +2.4 |
| layernorm | Qbert | mean | 1 | 1.51e-06 / 1.12e-06 | 3.71e-06 | -0.0097 |  |
| layernorm | Qbert | mean | 2 | 2.30e-06 / 8.87e-07 | 9.38e-07 | -0.0094 |  |
| layernorm | Qbert | upper_tail | 1 | 3.03e-06 / 8.74e-07 | 1.55e-05 | -0.0086 | -2,761.0 |
| layernorm | Qbert | upper_tail | 2 | 1.24e-05 / 8.41e-07 | 6.61e-05 | -0.0094 | -3,582.0 |
| layernorm | Seaquest | mean | 1 | 2.18e-06 / 1.48e-06 | 9.62e-07 | -0.0048 |  |
| layernorm | Seaquest | mean | 2 | 1.77e-06 / 2.89e-07 | 1.54e-06 | -0.0051 |  |
| layernorm | Seaquest | upper_tail | 1 | 1.20e-06 / 4.30e-07 | 1.08e-06 | -0.0076 | -1,027.7 |
| layernorm | Seaquest | upper_tail | 2 | 7.05e-07 / 3.98e-07 | 4.67e-07 | -0.0061 | +5,844.9 |
| layernorm | Asterix | mean | 1 | 8.23e-07 / 5.17e-07 | 5.83e-07 | -0.0030 |  |
| layernorm | Asterix | mean | 2 | 1.30e-06 / 6.06e-07 | 3.16e-06 | -0.0031 |  |
| layernorm | Asterix | upper_tail | 1 | 1.44e-06 / 4.81e-07 | 1.25e-06 | -0.0036 | -5,754.0 |
| layernorm | Asterix | upper_tail | 2 | 1.32e-06 / 4.45e-07 | 1.28e-06 | -0.0041 | -5,884.5 |

### A.12 Diagnostics per run

Probe = a fixed set of game frames per game. Rank = effective rank of the penultimate-layer feature covariance on the
probe; action gap = mean gap between the best and second-best mean action values on the probe (rescaled units). PDC
trunk ratio and cosine = norm ratio and cosine between the shared-trunk gradients of the summed auxiliary losses and of
the base loss, averaged over the heavy diagnostics of the last 5M steps. LayerNorm near-zero-variance fraction = share
of normalized vectors with near-zero variance on the probe. The column below takes its maximum over every fourth
probe, including step 0. A separate scan of all 201 probes per LayerNorm run (`pending/ln_near_zero_var.txt`) finds
the fraction is 0 at every probe after step 0 in all 40 LayerNorm runs, so the non-zero values come from the untrained
network.

| run | train_diag rows (first step) | non-finite flag | probe rank 10M / 50M | probe action gap 10M / 50M | PDC trunk ratio / cos (aux sum vs base, last 5M) | LN near-zero-var max | LN final gain medians (ln1, ln2, ln3, fc) |
|---|---|---|---|---|---|---|---|
| ars-c51-asterix-s1 | 12495 (23768) | False | 16.2 / 7.5 | 0.0104 / 0.0049 | n/a | n/a | n/a |
| ars-c51-asterix-s2 | 12495 (23784) | False | 11.0 / 7.3 | 0.0084 / 0.0040 | n/a | n/a | n/a |
| ars-c51-breakout-s1 | 12495 (23688) | False | 12.5 / 6.8 | 0.0045 / 0.0027 | n/a | n/a | n/a |
| ars-c51-breakout-s2 | 12495 (23672) | False | 5.2 / 5.8 | 0.0042 / 0.0025 | n/a | n/a | n/a |
| ars-c51-ln-asterix-s1 | 12495 (23772) | False | 10.1 / 5.8 | 0.0097 / 0.0035 | n/a | 0.303 | 1.45, 1.15, 1.09, 1.10 |
| ars-c51-ln-asterix-s2 | 12495 (23772) | False | 11.6 / 6.6 | 0.0109 / 0.0037 | n/a | 0.303 | 1.43, 1.28, 1.16, 0.99 |
| ars-c51-ln-breakout-s1 | 12495 (23688) | False | 10.1 / 8.4 | 0.0040 / 0.0025 | n/a | 0.452 | 1.37, 1.23, 1.01, 1.46 |
| ars-c51-ln-breakout-s2 | 12495 (23692) | False | 12.8 / 8.1 | 0.0047 / 0.0020 | n/a | 0.452 | 1.27, 1.30, 1.06, 1.37 |
| ars-c51-ln-qbert-s1 | 12495 (23820) | False | 25.3 / 15.9 | 0.0037 / 0.0074 | n/a | 0.379 | 1.29, 1.21, 1.10, 1.27 |
| ars-c51-ln-qbert-s2 | 12495 (23820) | False | 24.3 / 19.9 | 0.0062 / 0.0085 | n/a | 0.379 | 1.32, 1.18, 1.13, 1.28 |
| ars-c51-ln-seaquest-s1 | 12495 (23876) | False | 13.5 / 16.0 | 0.0024 / 0.0013 | n/a | 0.034 | 1.12, 0.92, 0.86, 1.22 |
| ars-c51-ln-seaquest-s2 | 12495 (23888) | False | 12.4 / 17.2 | 0.0023 / 0.0014 | n/a | 0.034 | 1.09, 0.94, 0.81, 1.05 |
| ars-c51-ln-ut-asterix-s1 | 12495 (23772) | False | 13.7 / 7.1 | 0.0124 / 0.0039 | n/a | 0.303 | 1.50, 1.22, 1.19, 1.13 |
| ars-c51-ln-ut-asterix-s2 | 12495 (23776) | False | 10.2 / 7.4 | 0.0085 / 0.0035 | n/a | 0.303 | 1.54, 1.19, 1.24, 1.03 |
| ars-c51-ln-ut-breakout-s1 | 12495 (23676) | False | 16.2 / 11.3 | 0.0043 / 0.0020 | n/a | 0.452 | 1.33, 1.23, 1.01, 1.34 |
| ars-c51-ln-ut-breakout-s2 | 12495 (23696) | False | 10.8 / 10.2 | 0.0027 / 0.0019 | n/a | 0.452 | 1.33, 1.26, 0.98, 1.19 |
| ars-c51-ln-ut-qbert-s1 | 12495 (23820) | False | 27.4 / 20.1 | 0.0049 / 0.0061 | n/a | 0.379 | 1.30, 1.23, 1.20, 1.26 |
| ars-c51-ln-ut-qbert-s2 | 12495 (23820) | False | 28.2 / 18.5 | 0.0043 / 0.0052 | n/a | 0.379 | 1.35, 1.26, 1.18, 1.32 |
| ars-c51-ln-ut-seaquest-s1 | 12495 (23880) | False | 16.4 / 17.1 | 0.0042 / 0.0021 | n/a | 0.034 | 1.09, 0.98, 0.83, 1.09 |
| ars-c51-ln-ut-seaquest-s2 | 12495 (23884) | False | 13.9 / 19.4 | 0.0076 / 0.0034 | n/a | 0.034 | 1.22, 1.05, 0.95, 1.02 |
| ars-c51-qbert-s1 | 12495 (23820) | False | 15.1 / 12.0 | 0.0049 / 0.0053 | n/a | n/a | n/a |
| ars-c51-qbert-s2 | 12495 (23820) | False | 18.7 / 10.6 | 0.0035 / 0.0053 | n/a | n/a | n/a |
| ars-c51-seaquest-s1 | 12495 (23896) | False | 15.9 / 12.3 | 0.0102 / 0.0015 | n/a | n/a | n/a |
| ars-c51-seaquest-s2 | 12495 (23888) | False | 12.8 / 15.2 | 0.0031 / 0.0030 | n/a | n/a | n/a |
| ars-c51-ut-asterix-s1 | 12495 (23784) | False | 13.9 / 6.3 | 0.0106 / 0.0068 | n/a | n/a | n/a |
| ars-c51-ut-asterix-s2 | 12495 (23784) | False | 13.5 / 10.6 | 0.0107 / 0.0058 | n/a | n/a | n/a |
| ars-c51-ut-breakout-s1 | 12495 (23676) | False | 4.2 / 6.3 | 0.0046 / 0.0037 | n/a | n/a | n/a |
| ars-c51-ut-breakout-s2 | 12495 (23676) | False | 9.9 / 5.9 | 0.0031 / 0.0023 | n/a | n/a | n/a |
| ars-c51-ut-qbert-s1 | 12495 (23820) | False | 21.2 / 11.4 | 0.0040 / 0.0057 | n/a | n/a | n/a |
| ars-c51-ut-qbert-s2 | 12495 (23820) | False | 20.7 / 15.0 | 0.0025 / 0.0064 | n/a | n/a | n/a |
| ars-c51-ut-seaquest-s1 | 12495 (23884) | False | 10.9 / 11.2 | 0.0065 / 0.0030 | n/a | n/a | n/a |
| ars-c51-ut-seaquest-s2 | 12495 (23884) | False | 11.8 / 9.9 | 0.0067 / 0.0059 | n/a | n/a | n/a |
| ars-hlgauss-asterix-s1 | 12495 (23780) | False | 11.3 / 3.4 | 0.0184 / 0.0045 | n/a | n/a | n/a |
| ars-hlgauss-asterix-s2 | 12495 (23772) | False | 11.0 / 5.1 | 0.0182 / 0.0044 | n/a | n/a | n/a |
| ars-hlgauss-breakout-s1 | 12495 (23676) | False | 6.6 / 4.8 | 0.0048 / 0.0034 | n/a | n/a | n/a |
| ars-hlgauss-breakout-s2 | 12495 (23676) | False | 9.7 / 6.3 | 0.0027 / 0.0031 | n/a | n/a | n/a |
| ars-hlgauss-ln-asterix-s1 | 12495 (23772) | False | 10.8 / 4.7 | 0.0120 / 0.0043 | n/a | 0.303 | 1.54, 1.29, 1.03, 1.73 |
| ars-hlgauss-ln-asterix-s2 | 12495 (23784) | False | 11.5 / 3.9 | 0.0172 / 0.0058 | n/a | 0.303 | 1.55, 1.31, 1.02, 1.70 |
| ars-hlgauss-ln-breakout-s1 | 12495 (23688) | False | 10.2 / 4.5 | 0.0029 / 0.0023 | n/a | 0.452 | 1.32, 1.22, 0.95, 1.70 |
| ars-hlgauss-ln-breakout-s2 | 12495 (23676) | False | 12.4 / 6.1 | 0.0023 / 0.0025 | n/a | 0.452 | 1.31, 1.23, 1.02, 1.62 |
| ars-hlgauss-ln-qbert-s1 | 12495 (23820) | False | 34.4 / 25.5 | 0.0064 / 0.0047 | n/a | 0.379 | 1.24, 1.26, 1.04, 1.50 |
| ars-hlgauss-ln-qbert-s2 | 12495 (23820) | False | 39.3 / 27.6 | 0.0083 / 0.0054 | n/a | 0.379 | 1.27, 1.29, 1.04, 1.42 |
| ars-hlgauss-ln-seaquest-s1 | 12495 (23892) | False | 17.1 / 20.1 | 0.0056 / 0.0115 | n/a | 0.034 | 1.45, 1.12, 0.99, 1.32 |
| ars-hlgauss-ln-seaquest-s2 | 12495 (23876) | False | 12.5 / 20.1 | 0.0055 / 0.0094 | n/a | 0.034 | 1.18, 1.04, 1.07, 1.25 |
| ars-hlgauss-qbert-s1 | 12495 (23820) | False | 16.5 / 14.1 | 0.0082 / 0.0075 | n/a | n/a | n/a |
| ars-hlgauss-qbert-s2 | 12495 (23820) | False | 18.3 / 10.0 | 0.0127 / 0.0067 | n/a | n/a | n/a |
| ars-hlgauss-seaquest-s1 | 12495 (23884) | False | 10.8 / 11.8 | 0.0036 / 0.0050 | n/a | n/a | n/a |
| ars-hlgauss-seaquest-s2 | 12495 (23884) | False | 8.5 / 13.0 | 0.0043 / 0.0053 | n/a | n/a | n/a |
| ars-pdc-asterix-s1 | 12495 (23772) | False | 17.2 / 8.0 | 0.0195 / 0.0086 | 9.85 / 0.872 | n/a | n/a |
| ars-pdc-asterix-s2 | 12495 (23776) | False | 13.5 / 11.8 | 0.0142 / 0.0073 | 10.22 / 0.872 | n/a | n/a |
| ars-pdc-breakout-s1 | 12495 (23688) | False | 8.9 / 10.2 | 0.0080 / 0.0032 | 31.63 / 0.705 | n/a | n/a |
| ars-pdc-breakout-s2 | 12495 (23688) | False | 10.2 / 10.8 | 0.0048 / 0.0029 | 31.98 / 0.735 | n/a | n/a |
| ars-pdc-ln-asterix-s1 | 12495 (23768) | False | 27.0 / 6.5 | 0.0176 / 0.0045 | 11.02 / 0.880 | 0.303 | 1.39, 1.16, 0.93, 1.93 |
| ars-pdc-ln-asterix-s2 | 12495 (23768) | False | 17.3 / 5.6 | 0.0203 / 0.0038 | 10.69 / 0.885 | 0.303 | 1.31, 1.21, 1.00, 1.94 |
| ars-pdc-ln-breakout-s1 | 12495 (23680) | False | 20.9 / 15.4 | 0.0031 / 0.0060 | 18.74 / 0.754 | 0.452 | 1.40, 1.16, 0.85, 1.52 |
| ars-pdc-ln-breakout-s2 | 12495 (23700) | False | 15.5 / 15.7 | 0.0037 / 0.0031 | 17.38 / 0.756 | 0.452 | 1.31, 1.19, 0.85, 1.57 |
| ars-pdc-ln-qbert-s1 | 12495 (23824) | False | 29.8 / 16.9 | 0.0124 / 0.0149 | 10.41 / 0.843 | 0.379 | 1.22, 1.11, 0.94, 1.99 |
| ars-pdc-ln-qbert-s2 | 12495 (23820) | False | 14.0 / 17.5 | 0.0090 / 0.0077 | 10.90 / 0.841 | 0.379 | 1.23, 1.16, 0.93, 1.82 |
| ars-pdc-ln-seaquest-s1 | 12495 (23884) | False | 28.2 / 21.8 | 0.0130 / 0.0123 | 12.63 / 0.853 | 0.034 | 1.25, 1.08, 0.97, 1.98 |
| ars-pdc-ln-seaquest-s2 | 12495 (23880) | False | 17.3 / 21.5 | 0.0026 / 0.0042 | 14.67 / 0.794 | 0.034 | 1.36, 0.98, 0.83, 2.50 |
| ars-pdc-ln-ut-asterix-s1 | 12495 (23780) | False | 21.1 / 5.4 | 0.0174 / 0.0062 | 11.43 / 0.868 | 0.303 | 1.51, 1.18, 1.09, 1.87 |
| ars-pdc-ln-ut-asterix-s2 | 12495 (23784) | False | 17.8 / 5.5 | 0.0143 / 0.0052 | 11.99 / 0.877 | 0.303 | 1.50, 1.27, 1.03, 1.90 |
| ars-pdc-ln-ut-breakout-s1 | 12495 (23692) | False | 17.6 / 15.8 | 0.0048 / 0.0044 | 32.23 / 0.743 | 0.452 | 1.45, 1.29, 0.97, 1.34 |
| ars-pdc-ln-ut-breakout-s2 | 12495 (23676) | False | 19.7 / 18.3 | 0.0048 / 0.0029 | 26.00 / 0.788 | 0.452 | 1.49, 1.26, 1.01, 1.45 |
| ars-pdc-ln-ut-qbert-s1 | 12495 (23820) | False | 15.5 / 18.0 | 0.0065 / 0.0105 | 10.75 / 0.838 | 0.379 | 1.38, 1.16, 0.97, 1.92 |
| ars-pdc-ln-ut-qbert-s2 | 12495 (23820) | False | 16.5 / 16.6 | 0.0087 / 0.0086 | 10.05 / 0.853 | 0.379 | 1.38, 1.24, 1.03, 2.06 |
| ars-pdc-ln-ut-seaquest-s1 | 12495 (23884) | False | 19.6 / 19.2 | 0.0033 / 0.0029 | 13.55 / 0.830 | 0.034 | 1.27, 1.11, 0.86, 2.37 |
| ars-pdc-ln-ut-seaquest-s2 | 12495 (23888) | False | 18.7 / 19.0 | 0.0030 / 0.0033 | 13.59 / 0.828 | 0.034 | 1.63, 1.02, 0.86, 2.34 |
| ars-pdc-qbert-s1 | 12495 (23816) | False | 32.5 / 13.9 | 0.0057 / 0.0107 | 11.76 / 0.837 | n/a | n/a |
| ars-pdc-qbert-s2 | 12495 (23820) | False | 33.3 / 5.9 | 0.0047 / 0.0055 | 11.19 / 0.857 | n/a | n/a |
| ars-pdc-seaquest-s1 | 12495 (23892) | False | 14.7 / 17.2 | 0.0045 / 0.0048 | 15.27 / 0.766 | n/a | n/a |
| ars-pdc-seaquest-s2 | 12495 (23880) | False | 9.6 / 11.7 | 0.0044 / 0.0026 | 12.97 / 0.782 | n/a | n/a |
| ars-pdc-ut-asterix-s1 | 12495 (23780) | False | 14.7 / 13.0 | 0.0159 / 0.0144 | 11.44 / 0.876 | n/a | n/a |
| ars-pdc-ut-asterix-s2 | 12495 (23788) | False | 18.3 / 12.4 | 0.0188 / 0.0082 | 10.77 / 0.877 | n/a | n/a |
| ars-pdc-ut-breakout-s1 | 12495 (23664) | False | 10.1 / 5.2 | 0.0064 / 0.0039 | 33.43 / 0.735 | n/a | n/a |
| ars-pdc-ut-breakout-s2 | 12495 (23688) | False | 12.3 / 10.4 | 0.0027 / 0.0034 | 24.53 / 0.774 | n/a | n/a |
| ars-pdc-ut-qbert-s1 | 12495 (23816) | False | 38.0 / 14.9 | 0.0040 / 0.0074 | 10.97 / 0.821 | n/a | n/a |
| ars-pdc-ut-qbert-s2 | 12495 (23820) | False | 19.9 / 14.4 | 0.0057 / 0.0075 | 11.30 / 0.828 | n/a | n/a |
| ars-pdc-ut-seaquest-s1 | 12495 (23884) | False | 11.0 / 3.6 | 0.0046 / 0.0029 | 13.12 / 0.773 | n/a | n/a |
| ars-pdc-ut-seaquest-s2 | 12495 (23892) | False | 13.8 / 9.7 | 0.0025 / 0.0029 | 16.62 / 0.713 | n/a | n/a |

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
| ours HL-Gauss (2 seeds) | 25.6 [0.83] | 6,513 [0.48] | 6,394 [0.15] | 6,119 [0.71] | 0.575 |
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
| Seaquest | 32,090 [0.76] (22,883–41,298) | 31,537 [0.75] (18,983–44,090) | 1,973 [0.045] | 6,394 [0.15] | 2,891 [0.067] |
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

Rainbow-paper C51: 11.2 (Table 6, no-op starts) and 10.1 (Table 5, human starts); Rainbow: 8.5 (Table 6) and 7.2 (Table 5); IQN: 13.7; MEME@200M with sticky actions (Table 6): 14.7; MuZero
(Table S1): 26.9; Agent57: 35.5; BBF (0.4M frames): 0.39. These use no-op or human starts, mostly no sticky actions,
best-snapshot or unstated checkpoint selection, and much larger compute for MuZero, Agent57 and MEME. Sources,
extracted values and protocol details: `research-artifacts/results/comparators/` (README there).

## C. Run integrity

- All 80 runs reached exactly 50,000,000 agent steps, with TRAIN_DONE and EVAL_DONE (job-end check of every run,
  `results/fin80.out`). The 64 runs trained from step 0 have 74 evaluation points per sticky mode, with 100 episodes at
  10M and at 50M. The 16 continuations have the 55 points from 11M to 50M in this study's tree and 19 points up to 10M
  in the read-only milestone tree, with 100 episodes at 50M (and at 10M in the milestone). PDC runs also have 16
  auxiliary-head evaluations at 50M (8 heads × 2 sticky modes, 10 episodes each). No run has a missing-evaluation record.
- The update count, sampled transitions (32 × updates) and target copies (6,248) match their expected values in every
  run. At the final checkpoint (50M) of all 80 runs, the target network equals the online network in every module,
  including all eight PDC auxiliary heads (`results/final-20261202/target_all.out`).
- No run recorded a non-finite loss, gradient, parameter or target.
- Truncated final-evaluation episodes (27,000-step cap): 19 of 80 runs have at least one (16 Breakout runs and 3 PDC
  Seaquest runs; worst case 30 of 100, `ars-c51-ut-breakout-s1` at sticky 0); counts per run and setting, with the
  mean score of the truncated episodes, are in `results/final-20261202/truncated_episodes.txt`.
- 45 of 80 runs restarted at least once:
  - all 24 plain mean-behavior runs (preemptions and a graceful move to the final, behavior-neutral code version; 1–4 restarts each);
  - 9 LayerNorm controls;
  - 6 plain and 6 LayerNorm upper-tail runs (node hangs, moves between partitions, and cluster storage write errors;
    at most 2 restarts).

  Every restart restored a checksum-verified checkpoint, including the replay buffer. Outputs written after the
  checkpoint were set aside before resuming, so no step was counted twice.
- **Counter and code-record start in the plain mean-behavior runs.** In all 24 plain mean-behavior runs, the action counters
  (random, greedy) and the per-segment code record begin at the move to the final code version, not at step 0. This move
  happened at 22.0–24.1M steps for the 16 C51 and HL-Gauss continuations and at 11.8–13.7M steps for the 8 plain PDC runs.
  For these runs, random + greedy actions = env steps − counter start − 1 holds exactly. Their earlier history rests
  on other records:
  - continuations: the continuation record and the checkpoint hashes;
  - plain PDC runs: the submission ledger's commit hashes.

  The same move is why the coverage history of these runs starts late (A.6) and why distinct reward values are not
  available for them (A.9).
- The plain C51 and HL-Gauss runs continue the earlier 10M study's runs (read-only milestone, commit `e072643`). For all 16,
  the sha256 of the 10M checkpoint (state and completion record) matches the continuation record, and the 10M
  configuration equals the milestone configuration.

## D. Reproduction and verification

| item | location |
|---|---|
| run data (compute storage) | `/data/user_data/vineethb/pdc-study/arx/runs/<run_id>`; 0–10M of the continuations in the read-only `.../ars/runs/` |
| run identities | `research-artifacts/run_manifest.json` |
| analysis plan (fixed before results; post hoc changes dated in §7) | `research-artifacts/analysis_plan.md` |
| pipeline script | `research-artifacts/results/final-20261202/run_final.sh` (all steps below, in order) |
| figures, summary and paired tables | `scripts/ars/analyze_arx.py` → `research-artifacts/results/final-20261202/analysis/` |
| HNS and IQM | `scripts/ars/hns_iqm.py` → `.../final-20261202/hns/`; reference table `research-artifacts/results/hns/atari_human_random_reference.json` (DQN Zoo `atari_data.py` @ 359945d) |
| training return, last 1M frames | `scripts/ars/train_last_iteration.py` → `.../final-20261202/train_last_iter.csv` |
| comparisons | `scripts/ars/compare_hns.py` → `.../final-20261202/cmp/`; sources in `research-artifacts/results/comparators/` |
| learning-curve grid (Figures 5–6) | `scripts/ars/curve_grid.py` → `.../final-20261202/grid/` (`curve_grid_status.json` holds each panel's completeness and every plotted point) |
| behavior effects, counters, coverage | `scripts/ars/behavior_effects.py` → `.../final-20261202/behavior/` |
| matched 10M, discovery, mechanism, projection, diagnostics (A.8–A.12) | `scripts/ars/pending_analyses.py` → `.../final-20261202/pending/` |
| appendix tables A.1, A.2, A.4–A.7 | `.../final-20261202/build_appendix_tables.py` (formatting only) |
| independent verification | `.../interim-20261201/verify_interim.py` and `research-artifacts/results/comparators/verify_comparison.py`; output in `.../final-20261202/verification_output.txt` |

The independent verifier shares no code with the analysis scripts, finds runs by directory name rather than the
manifest, and uses numpy and `scipy.stats.trim_mean` with a hard-coded reference table. On all 80 runs it reproduced:
- all 160 per-run HNS values (maximum difference 0);
- all 20 four-game IQMs (maximum difference 6 × 10⁻¹⁷);
- the training-return IQMs of all 10 conditions;
- all 64 upper-tail-minus-mean differences in final score and late-training mean (maximum difference 0), with their
  consistency labels;
- the behavior counters.

The comparison verifier reproduced five comparator aggregates (maximum difference 1.1 × 10⁻⁸, from 3-decimal rounding
in the extracted Dopamine values). The A.8–A.12 tables come from one script and have not been checked by an
independent script. W&B logs: https://forge.coreweave.com/wandb/RL-experiments/pdc-study (group `arx`).
