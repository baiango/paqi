# Batch 2 progress (round 3, impl #2)

Base `be5605b`. Baselines: adv 1,789,902 B, controls 319,240 B, Kodak 1,488,788 B,
kodim05 encode 29,935,557,336 instructions (ceiling 32,929,113,070).

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R11 causal row-Q reference | 1,789,902 | 934,918 | -854,984 | accepted |
| R12 causal column-Q reference | 934,918 | 832,405 | -2,102 | accepted |
| R13 eight-sample modular DC + sparse-near selection | 832,405 | 385,024 | -447,381 | accepted |
| R14 parity second-period schedule | 385,024 | 385,024 | 0 | skipped (near scan already covers rowbase_two_periods at 9,311 B) |
| R15 phase-shifted row references | 385,024 | 297,885 | -87,139 | accepted |
