| configuration | Peak VRAM (GB) | Throughput (tokens/sec) | Cost per 1M tokens (Rs), at the assumed T4 rate 3.50/h | Cost per 1M tokens (Rs), at the assumed A100 rate 12.00/h | status |
|---|---|---|---|---|---|
| 1. BF16 baseline | 3.104856576 | 10.605024547651956 | 91.67562204629509 | 314.3164184444403 | measured |
| 2. 4-bit NF4 | 1.859972608 | 9.184056452922459 | 105.85978289722418 | 362.9478270761972 | measured |
| 3. 4-bit NF4 + speculative decoding | 2.856816128 | 8.531095044814927 | 113.96218388319616 | 390.7274875995297 | measured |
