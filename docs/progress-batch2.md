# Batch 2 progress (round 6, impl #2)

Base `3eed60a`. Baselines: adversarial 15 = 995,659 B, controls 5 = 385,194 B,
Kodak K4 = 1,515,065 B, kodim05 encode ~33.51-33.68 G instructions (ceiling
33,930,094,955). Local v15 shim applied with R11.

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R11 Vertical triple successor | 995,659 | 942,326 | -53,333 | ACCEPTED adv=942326 ctl=385194 kodak=1515065 instr=33.78G; v15 shim + vertical V-triple u64 successor table (origin 5, len16); 12/16, Up+4, and 128-byte consecutive-hit stability gate keeps controls/Kodak exactly unchanged; col_shift_shear -46,042, lut_cycle -4,812, col_four_period -2,479 |
| R13 Two-way vertical table | 890,281 | 844,380 | -45,901 | ACCEPTED adv=844380 ctl=385194 kodak=1515065 instr=33.61G; R11 triple table now 32768 two-way sets (32768×2 u64), full-key match first, invalid/smaller-support/tie-way0 replacement, 3-bit support (+1 equal, -2 conflict, replace at 0); col_shift_shear -43,101, col_four_period -1,173, lut_cycle_constraint -1,627; packed per-byte match state cut hot-path cost |
| R14 Confirm a fourth delta | 844,380 | 769,488 | -74,892 | ACCEPTED adv=769488 ctl=385194 kodak=1515065 instr=33.68G; four-V u32 key, c mixed with c*0x85ebca77, multiply-high 65536 u64 table packing exact c+key+successor; 12/16 wins over Up misses counted over eligible probes; circular magnitude gate on successor and either previous V (>8) keeps controls/Kodak exact; col_cluster_wide adds -27,181, diag_dual_blocks -19,652, sparse_impulse_v2 -16,230, two_smooth_one_hf -8,263 |
| R15 Keep a vertical pointer through one bad V | 769,488 | 769,844 | +356 | REVERTED adv=769844 (+356; col_four_period +451, sparse_impulse_v2 unchanged 81872 so no recovery gain over R14), ctl=385194 exact, kodak=1515063 (-2), instr=33.69G; grace restore rarely selected and added code overhead |
| R16 Shorten vertical eligibility by evidence | 769,488 | 766,924 | -2,564 | ACCEPTED adv=766924 ctl=385194 kodak=1515065 instr=33.76G; tracks confirmed vertical length-8/9 proposals per channel in 16-bit rolling mask, permits V from length 8 in small streams when 15/16 hits (14/16 admitted one control byte grain_cells +1); col_four_period -77, diag_dual_blocks -77, sparse_impulse_v2 -77, col_phase_switch -84 |
