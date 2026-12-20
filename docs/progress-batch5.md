# Batch 5 progress (round 4)

Base `745c324` (batch 4 snapshot, accepted R01–R37; R38–R40 not present).
Baselines: adversarial 15 = 494,675 B, controls 5 = 385,399 B, Kodak K4 =
1,515,599 B, kodim05 encode = 33,793,459,889 instructions (ceiling
33,930,094,955; 33.84G reference), peak RSS = 115,867,648 B.

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R41 real tables only for active slots | 494,675 | 494,675 | 0 | accepted: byte-identical adv/ctl/Kodak; RSS 115,867,648 -> 85,032,960 B (-30.83 MB); instr 33,774,949,366 |
