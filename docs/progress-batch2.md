# Batch 2 progress (round 4, impl #2)

Base `d2cbefd` (batch 1 on `7f71f9b`). Baselines: adv 1,097,671 B,
controls 385,879 B, Kodak 1,515,905 B, kodim05 encode 33.88 G instructions
(ceiling 33.930 G).

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R11 always-on causal shifted-row reference search | 1,097,671 | 738,670 | -359,001 | accepted |
| R12 temporal shift tracking and velocity extrapolation | 738,670 | 738,670 | 0 | reverted: measured 735,515 (-3,155, gate -19,300), ctl +3, 34.02G > ceiling; ±16 search cannot observe alternating parity shift 22 needed to seed velocity |
| R13 full-width coarse-to-fine shift search | 738,670 | 738,670 | 0 | reverted: measured 733,797 (-4,873; gate -51,500), 34.04G > ceiling; coarse grid misses narrow non-multiple-of-8 shifts on lags not landing on q=64 |
| R14 independent per-lag/channel shift memory | 738,670 | 738,670 | 0 | skipped: velocity/slot-26 and full-width search from R12/R13 were reverted; R11 already ranks `(q,s)` per channel and per-q state has no observable consumer |
| R15 precomputed wrap-safe shift maps | 738,670 | 738,670 | 0 | reverted: bytes unchanged (R11 already used exact rem_euclid wrap), but instruction growth +0.35% (33.92G -> 34.04G) over perf gate; map build/load cost not offset on this path |
| R16 shifted-Up column reference (slot 27) | 738,670 | 738,670 | 0 | reverted: measured 735,730 (-2,940; gate -12,800), col_outlier_jitter 51,793->50,311, rowbase_shift_col unchanged, 34.01G > ceiling |
| R17 retarget shifts after causal prefix | 738,670 | 672,906 | -65,764 | accepted (switch checkpoint at x=16, strong <=6.25% prefix mismatch; block_shear 22,065->6,277, two_phase 117,000->89,490, multi_period 152,252->130,886; period_switch unchanged) |
| R18 fold shift quality into contexts 24/25 | 672,906 | 672,906 | 0 | reverted: measured 672,677 (-229; gate -3,200), Kodak +1,476 B, 34.00G > ceiling |
| R19 causal candidate-switch hysteresis | 672,906 | 639,950 | -32,956 | accepted; Kodak 1,515,904 unchanged, 33.925G; controls 385,858->385,861 (+3 tiny regression, still below baseline); stored-cost incumbent comparison keeps speed under ceiling; diagonal_tile 37,757->7,484, two_phase 89,490->87,391 |
| R20 deterministic two-phase score subsampling | 639,950 | 639,950 | 0 | reverted: v1 measured adv 640,358 (+408 regression total; two_phase -2,517 but multi_period +2,602, period_switch +837), ctl 385,805, kodak 1,515,903, 33.955G > ceiling; v2 with incumbent validation matched R19 bytes but 34.05G (subsampling/split/validation overhead exceeded SIMD mismatch savings) |

Final accepted state (R11, R17, R19): adv **639,950 B**, controls **385,861 B**,
Kodak **1,515,904 B**, kodim05 **33.925 G** instructions (ceiling 33.930 G).
