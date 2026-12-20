# Batch 5 progress (round 4)

Base `745c324` (batch 4 snapshot, accepted R01–R37; R38–R40 not present).
Baselines: adversarial 15 = 494,675 B, controls 5 = 385,399 B, Kodak K4 =
1,515,599 B, kodim05 encode = 33,793,459,889 instructions (ceiling
33,930,094,955; 33.84G reference), peak RSS = 115,867,648 B.

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R41 real tables only for active slots | 494,675 | 494,675 | 0 | accepted: byte-identical adv/ctl/Kodak; RSS 115,867,648 -> 85,032,960 B (-30.83 MB); instr 33,774,949,366 |
| R42 DC-normalized second match domain | 494,675 | 319,339 | -175,336 | accepted: [[rowbase_shift3 3486->2564, two_phase 87084->4693, block_permute 42814->9813, per_channel_lut 61350->27898, diagonal_tile 7037->2748]]; ctl 385,399->385,395 (-4), Kodak 1,515,599->1,515,581 (-18); instr 33,909,745,937; RSS 87,146,496 B (+2.11 MB over R41). Six-byte D hash domain with 8-byte confirmation and raw hash length on large images to keep Kodak/controls non-regressing. |
