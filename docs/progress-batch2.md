# Batch 2 progress (round 6, impl #2)

Base `3eed60a`. Baselines: adversarial 15 = 995,659 B, controls 5 = 385,194 B,
Kodak K4 = 1,515,065 B, kodim05 encode ~33.51-33.68 G instructions (ceiling
33,930,094,955). Local v15 shim applied with R11.

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R11 Vertical triple successor | 995,659 | 942,326 | -53,333 | ACCEPTED adv=942326 ctl=385194 kodak=1515065 instr=33.78G; v15 shim + vertical V-triple u64 successor table (origin 5, len16); 12/16, Up+4, and 128-byte consecutive-hit stability gate keeps controls/Kodak exactly unchanged; col_shift_shear -46,042, lut_cycle -4,812, col_four_period -2,479 |
