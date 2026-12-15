| configuration | Peak VRAM (GB) | Throughput (tokens/sec) | Cost per 1M tokens (Rs), at the assumed T4 rate 3.50/h | Cost per 1M tokens (Rs), at the assumed A100 rate 12.00/h | status |
|---|---|---|---|---|---|
| 1. BF16 baseline | 3.104856576 | 13.314676122703375 | 73.0188412592664 | 250.35031288891332 | measured |
| 2. 4-bit NF4 | 1.859972608 | 10.544485830771373 | 92.20195634243649 | 316.12099317406796 | measured |
| 3. 4-bit NF4 + speculative decoding | 2.856816128 | 9.600049248711333 | 101.27262861205935 | 347.22044095563206 | measured |
