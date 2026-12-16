| configuration | Peak VRAM (GB) | Throughput (tokens/sec) | Cost per 1M tokens (Rs), at the assumed T4 rate 3.50/h | Cost per 1M tokens (Rs), at the assumed A100 rate 12.00/h | status |
|---|---|---|---|---|---|
| 1. BF16 baseline | 3.104856576 | 14.780615987570668 | 65.77684062963169 | 225.52059644445154 | measured |
| 2. 4-bit NF4 | 1.859972608 | 11.583225669755283 | 83.93363385475354 | 287.7724589305836 | measured |
| 3. 4-bit NF4 + speculative decoding | 2.856816128 | 10.968367963509358 | 88.6387314372299 | 303.9042220705025 | measured |
