# Batch 2 progress (round 3, impl #2)

Base `be5605b`. Baselines: adv 1,789,902 B, controls 319,240 B, Kodak 1,488,788 B,
kodim05 encode 29,935,557,336 instructions (ceiling 32,929,113,070).

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R11 causal row-Q reference + v11 container | 1,789,902 | 934,918 | -854,984 | accepted |
| R12 causal column-Q reference | 934,918 | 832,405 | -2,102 | accepted |
| R13 eight-sample modular DC + sparse-near selection | 832,405 | 385,024 | -447,381 | accepted (R16 DC-state half included) |
| R14 parity second-period schedule | 385,024 | 385,024 | 0 | skipped: near scan already codes `rowbase_two_periods` at 9,311 B (< 45,000) |
| R15 phase-shifted row references | 385,024 | 297,885 | -87,139 | accepted |
| R16 drift-tolerant Q/2Q median | 297,885 | 297,885 | 0 | partial: `ReferenceDc` + `dc_mode=2` landed in R13; median slots 21/27 not needed (`rowbase_drift` 8,820 B vs PNG 18,892) |
| R17 dual-direction additive reference | 297,885 | 297,885 | 0 | skipped: `dual_dir_offset` 30,380 B vs PNG 30,302, base-row floor ~27.6 kB |
| R18 transformed-plane references | 297,885 | 297,885 | 0 | skipped: `correlated_rowbase_ycocg` 13,104 B vs PNG 18,807; period extension already solved it |
| R19 causal residual stream | 297,885 | 297,885 | 0 | skipped: high risk, residuals already near zero |
| R20 warm-up / adjacent reference | 297,885 | 297,885 | 0 | skipped: warm-up rows are the incompressible base period (`rowbase_q41` 14,715 B vs ~11 kB floor) |

Final: adv **297,885 B** (-83.36 %), controls **319,240 B** (0),
Kodak **1,488,788 B** (0), kodim05 **30.33 G** instructions (+1.31 % vs budget),
peak RSS ~127.6 MB.
