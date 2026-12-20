# Round-8 batch 5 progress (instruction savings + narrow evidence)

Base `3268f2c`. Baselines: adversarial 15 = 918,087 B, controls 5 = 383,886 B,
Kodak K4 = 1,514,567 B. Instruction ceiling 33,930,094,955 on kodim05
(encode-only, `/usr/bin/time -l`). Base measured encode-only 31.328G (median
instruction runs reported below).

R41 ACCEPTED adv=918087 ctl=383886 kodak=1514567 instr=30.823G (all 24 files byte-identical to base v16; median of 3 30.823G vs base 31.328G, -0.505G / -1.61%; 64-row circular H history per column-lane capped at 32768 blocks, row 0 seeded, split reversed slices vectorized by LLVM; max RSS 96.9MB / footprint 96.0MB)
