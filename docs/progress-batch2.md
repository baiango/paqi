# Batch 2 progress (round 5, impl #2)

Base `fd385dc`. Baselines: adversarial 15 = 1,231,943 B, controls 5 = 385,395 B,
Kodak K4 = 1,515,581 B, kodim05 encode ~33.83 G instructions (ceiling
33,930,094,955).

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R11 vertical-Up normalized match domain + v14 shim | 1,231,943 | 244,720 | -987,223 | ACCEPTED adv=244720 ctl=385395 kodak=1515532 instr=33.30G; indep_hf_mixed 182899->5860, col_row_lut 183514->7214, diag_periodic_2d 142879->6800; includes output-identical context-loop split (direct contexts 0/1 hoisted, model loops unswitched) and split 59/63 mixer layout/init so unarmed v14 expert slots cost nothing |
| R12 second-vertical-difference match domain | 244,720 | 232,403 | -12,317 | ACCEPTED adv=232403 ctl=385395 kodak=1515513 instr=33.39G; Z=B-2U+UU table (bits-3), word-confirmed 8, origin4, y<2 border rule; small streams select Z at len>=9 to keep controls exact; match_domain_trap 2639->~2250 (base fd385dc 21075) |
| R13 direct diagonal-Up match candidates | 232,403 | 232,403 | 0 | REVERTED adv attempt 227,035 (-5,368; gate >=-20,000), ctl 385,395, Kodak 1,515,510 (-3), instr 33.40G; wrapped four-lag lanes reduced indep_hf_mixed 5858->2688 and sparse_impulse 100259->98326 but regressed col_two_period 18799->22913 etc; nonwrapped variant adv 230,516, len>=16 adv 227,486; below half-estimate gate after R11/R12 coverage |
| R14 two-lane longest-match retention | 232,403 | 232,403 | 0 | REVERTED adv trial 232,499 / table2 232,359 (gate >=-2,500), sparse_impulse_grid unchanged 98,326 (gate >=2% smaller), controls 385,396..385,420 regressed; raw hash lanes are no longer selected on sparse_impulse_grid after R11/R12 vertical/Z coverage |
| R15 row-DC normalized match | 232,403 | 229,349 | -2,554 | REVERTED attempt delta -2,554 (gate >=-4,000), controls 385,397 (+2 regression), five_period_rows 23,687 unchanged (already predicted by v13 horizontal normalized domain) and match_domain_trap 2,257 unchanged (covered by R11/R12); mode/nbuf implementation confirmed offers but predictions tied existing normalized domain |
| R18 256-bin match confidence StateMap | 232,403 | 231,557 | -846 | REVERTED attempt delta -846 (gate >=-9,000), controls 385,409 (+14 regression), sparse_impulse_grid 98,326->98,212 (0.1%, gate >=5%), match_domain_trap 2,257->2,233; origin conditioning adds little after R11/R12 domain mixing |
| R19 origin/delta match mixer state | 232,403 | 232,403 | 0 | REVERTED attempt adv unchanged 232,403 (gate >=-4,000), controls 385,340 (-55) but Kodak 1,515,513->1,515,820 (+307 regression); len_bucket four-state remap net zero on adversarial |
| R20 materialized normalized-delta buffer (perf) | 232,403 | 232,403 | 0 | ACCEPTED adv=232403 ctl=385395 kodak=1515513 instr=33.25G; all 24 .paq files byte-identical to pre-R20 manifest; v14 dbuf contiguous confirmation/prediction, old-v13 norm_d_at path unchanged; RSS 93.9 MB |
