# Batch 3 progress (round 2, branch r2/batch3)

Frozen baselines at cec4daa: adversarial 15 = 1,222,191 B, controls 5 = 319,240 B,
Kodak K4 = 1,488,788 B. Speed baseline (kodim05 encode-only retired
instructions) = 32,282,383,262; +10% ceiling = 35,580,861,950.

| item | status | adv | ctl | kodak | instr | note |
|---|---|---:|---:|---:|---:|---|
| baseline | - | 1,222,191 | 319,240 | 1,488,788 | 32,282,383,262 | verified |
| R04 | ACCEPTED | 98,011 | 319,240 | 1,488,788 | 32,254,891,310 | -1,124,180 adv (-91.98%); v10 header + minimal local spatial selection overlap |
| R07 | ACCEPTED | 78,589 | 319,240 | 1,488,788 | 32,245,487,452 | -19,422 adv (-19.82%); direct periodic lag candidate, ties prefer periodic |
| R08 | REVERTED | 78,589 | 319,240 | 1,488,788 | - | normalized match gave only 76,503 (-2,086, 0.3% of estimate; threshold 390,000) because local R04/R07 spatial+periodic already covers the same adversarial cases |
| R11 | REVERTED | 78,589 | 319,240 | 1,488,788 | - | prefix-divergence rescue measured 78,933 (+344, threshold -4,000); exact periodic rows leave almost no prefix divergence to rescue |
| R12 | REVERTED | 78,589 | 319,240 | 1,488,788 | - | 4-byte spatial hashes measured 77,895 (-694, H0<4 armed) / 77,444 (-1,145, all spatial); both below the -2,000 gate; also needs a stored entropy proxy not in the v10 contract |
| R26 | REVERTED | 78,589 | 319,240 | 1,488,788 | - | residual-run slot16 measured 78,279 (-310, threshold -2,000); R07 periodic rows leave only seed rows for contexts |
| R29 | ACCEPTED | 76,138 | 319,240 | 1,488,788 | 32,276,255,298 | -2,451 adv (-3.12%); two-value indirect-v2 entries (bit6), lazy 2x table |
| R32 | REVERTED | 76,138 | 319,240 | 1,488,788 | - | limit63 output-identical to current indirect sm (shift cap), and minimal periodic phase slot17 only saved 560 B (75,578) vs -2,500 gate |
| R33 | REVERTED | 76,138 | 319,240 | 1,488,788 | - | direct 22-bit slot4 (L,U) index measured 76,134 (-4 B, threshold -4,000); R07 predicts repeated rows directly so hash-collision contexts only see seed rows |
| R46 | ACCEPTED | 76,138 | 319,240 | 1,488,788 | 32,260,200,706 | 0 B change (all .paq byte-identical); rolling u64 match window, speed -0.02..0.05% instr |

Final accepted state: adversarial 76,138 B (-93.77% vs 1,222,191), controls
319,240 B, Kodak 1,488,788 B, kodim05 32.26G instructions. Full report in
`docs/impl-batch3.md`.
