| configuration | Peak VRAM (GB) | Throughput (tokens/sec) | Cost per 1M tokens (Rs), at the assumed T4 rate 3.50/h | Cost per 1M tokens (Rs), at the assumed A100 rate 12.00/h | status |
|---|---|---|---|---|---|
| 1. BF16 baseline | 3.1048576 | 12.065180642337985 | 80.58082601851748 | 276.27711777777427 | measured |
| 2. 4-bit NF4 | 1.859972608 | 9.942943238060295 | 97.78012394767396 | 335.24613924916787 | measured |
| 3. 4-bit NF4 + speculative decoding | 2.856816128 | 9.41191785428334 | 103.29693026164337 | 354.16090375420583 | measured |
