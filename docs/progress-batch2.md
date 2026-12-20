# Batch 2 progress (round 5, impl #2)

Base `fd385dc`. Baselines: adversarial 15 = 1,231,943 B, controls 5 = 385,395 B,
Kodak K4 = 1,515,581 B, kodim05 encode ~33.83 G instructions (ceiling
33,930,094,955).

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R11 vertical-Up normalized match domain + v14 shim | 1,231,943 | 244,720 | -987,223 | ACCEPTED adv=244720 ctl=385395 kodak=1515532 instr=33.30G; indep_hf_mixed 182899->5860, col_row_lut 183514->7214, diag_periodic_2d 142879->6800; includes output-identical context-loop split (direct contexts 0/1 hoisted, model loops unswitched) and split 59/63 mixer layout/init so unarmed v14 expert slots cost nothing |
| R12 second-vertical-difference match domain | 244,720 | 232,403 | -12,317 | ACCEPTED adv=232403 ctl=385395 kodak=1515513 instr=33.39G; Z=B-2U+UU table (bits-3), word-confirmed 8, origin4, y<2 border rule; small streams select Z at len>=9 to keep controls exact; match_domain_trap 2639->~2250 (base fd385dc 21075) |
