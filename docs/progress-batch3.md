# Batch 3 progress (round 4)

Base `3eaaaf0` (batch 2 on `7f71f9b`), branch `r3/batch2`. Baselines:
adversarial 15 = 639,950 B, controls 5 = 385,861 B, Kodak K4 = 1,515,904 B,
kodim05 encode = 33.925 G instructions (ceiling 33.930 G).

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R21 within-row multi-period candidate revalidation | 639,950 | 499,734 | -140,216 | accepted: row prefix errors folded into fast/slow scores, exact-prefix + R19-margin re-rank at x=16..240; multi_period 130,982->21,344, period_switch 46,311->16,862, block_shear -316, cluster_jitter -448, block_permute -365; controls/Kodak exact; 33.70G |
| R22 independent lag scores in four 64-column banks | 499,734 | 499,734 | 0 | reverted: best attempt col_outlier_jitter 51,793->30,904 (-20,889, 40.3%, passes item 40% test but below half-estimate gate -32,150), Kodak +482 B regression (1,516,386), adv ~-20.9k; bank overfitting/sum-of-banks rounding and cross-bank boundary residual left gain below gate |
| R23 causal 2D shifted reference vectors (q,s), slots 25/26 per bank | 499,734 | 499,734 | 0 | reverted: best attempt adv ~494,214 (-5.5k; gate -32,150), indep_hf_channels 18,021->10,669 (-7,352) and rowbase_shift3 -496, but two_phase +2,438, diagonal_tile +189 (item test missed), period_switch +455; remaining diagonal gains largely already captured by R11/R17 |
| R24 adaptive raw diagonal-neighbour expert slot 28 | 499,734 | 499,734 | 0 | reverted: adv ~486,539 (-13,195; below half-estimate gate -19,300), diagonal_ramp 26,225->24,321 only -1,904, indep_hf -3,700, per_channel_lut -5,239, fast_drift -1,078, rowbase_shift3 -1,011; controls -140, Kodak -696, but 35.03G instructions > 33.93G ceiling (16-candidate per-byte scoring too costly) |
| R25 diagonal linear continuation in slot 28 | 499,734 | 499,734 | 0 | skipped: depends on R24 slot-28 diagonal expert (reverted, over-ceiling predictor cost); standalone combined would repeat always-live predictor cost > remaining ~0.2G headroom |
| R30 reference mismatch and exact-run context 23 | 499,734 | 499,734 | 0 | reverted: measured adv 499,583 (-151; gate -3,200), cluster_jitter 5,128->5,137, controls 385,899 (+38), Kodak 1,515,043 (-861), 33.75G |
| R28 tile phase context 25 | 499,734 | 499,734 | 0 | reverted: without R26 tile mapping selection the tile-phase/unselected hash measured adv 499,625 (-109; gate -3,200), controls 385,795 (-66), Kodak exact, 33.73G; block_permute 43,400->43,321 |
| R26 eight-way dihedral tile candidate in indirect input | 499,734 | 499,734 | 0 | reverted: tile candidate path implemented in IndirectModel but the fixed single-path CLI preset (`Tuning::level(2)`) has `use_indirect=false`, so ordinary/tile indirect input is disabled and bytes were unchanged (499,734); added ~111M instructions from code layout/wider state, no ratio effect |
| R27 per-tile candidate modular DC state | 499,734 | 499,734 | 0 | skipped: depends on R26 (reverted/inactive because indirect input disabled in fixed preset) |
| R29 sparse long lags replacing slot 22 | 499,734 | 499,734 | 0 | reverted: adv 499,533 (-201; gate -12,850), controls/Kodak exact, diagonal_ramp 26,225->26,084 but block_shear +4, multi_period +6; 33.946G > 33.930G ceiling (row-boundary long-lag mismatch scans) |

Final accepted state (R21 only): adversarial 15 **499,734 B**, controls **385,861 B**,
Kodak **1,515,904 B**, kodim05 **~33.70G** instructions (ceiling 33.930G).
