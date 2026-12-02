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

