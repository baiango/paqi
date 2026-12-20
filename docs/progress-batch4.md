# Batch 4 progress (round 4)

Base `6c9048b` (batch 3 on `7f71f9b`), branch `r3/batch2`. Baselines:
adversarial 15 = 499,734 B, controls 5 = 385,861 B, Kodak K4 = 1,515,904 B,
kodim05 encode = ~33.71–33.74 G instructions (ceiling 33.930 G, ~190–215 M headroom).

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R31 source-RGB spatial prediction mapped through fixed lift | 499,734 | 499,794 | +60 | reverted: slot29 raw MED added as always-live predictor regressed adv +60 (controls +43, Kodak +658) and raised kodim05 to 34.624G > 33.930G ceiling; raw reconstruction/MED verified on c0..3, no gain over existing MED/mixer inputs |
| R32 raw source terms in hash 6 | 499,734 | 499,625 | -109 | reverted: best variant (c>=2 raw previous channels + raw left target) adv -109 only (per_channel_lut -32, subpixel -13, block_permute -52), gate missed (>=half of -10.3k estimate); controls +62 and Kodak +2,726 regressed; speed 33.783G. Variant applying all c: adv 499,636 (-98), ctl +64, Kodak +2,567, 33.905G |
| R33 raw terms in cross-channel contexts 12/13 | 499,734 | 499,780 | +46 | reverted: spec formula (all c>0, full raw) adv 499,658 (-76) but controls +2,426 and Kodak +66,948 (heavy context fragmentation); c>=2 full adv +78, ctl +2,343, Kodak +52,569; q8-quantised c>=2 adv +46, ctl +1,435, Kodak +18,077, speed 33.779G |
| R34 modular LUT candidate in indirect model | 499,734 | 499,734 | 0 | reverted: implemented paired LUT/ordinary lookup in IndirectModel (same table, count priority, selected-key update) but fixed CLI preset `Tuning::level(2)` keeps `use_indirect=false`, so output bytes unchanged (0 delta; per_channel_lut unchanged); code layout raised kodim05 to 33.830G, no ratio gate met. Temporarily enabling ordinary indirect regressed adv to 504,184 (+4,450), ctl +1,011, Kodak +993, 34.164G/RSS +17 MB |
| R35 modular fold and wrap-signature context 15 | 499,734 | 499,707 | -27 | reverted: three interpretations measured, all far below half-estimate (gate ~-4.5k) and controls/Kodak regressed. (a) P=raw MED target, eq L/U/UL: adv 500,048 (+314), ctl +19, Kodak +681, 33.976G over; (b) available previous raw channels R/G gradients at c>=2: adv 499,907 (+173), ctl +18, Kodak +128, 33.774G; (c) modular MED errors + raw L/U equality: adv 499,707 (-27), ctl +16, Kodak +198, 33.851G. Target traps per_channel_lut/subpixel unchanged within 1-2 B |
