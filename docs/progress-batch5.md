# Round-7 batch 5 progress (instruction savings + match recovery)

Base `8a43eb2`. Baselines: adversarial 15 = 1,342,280 B, controls 5 = 384,725 B,
Kodak K4 = 1,514,643 B. Ceiling 33,930,094,955 instructions on kodim05
(encode-only, `/usr/bin/time -l`). Paired comparisons below use alternating
base/candidate runs.

R41 ACCEPTED adv=1342280 ctl=384725 kodak=1514643 instr=32.944G (v15 byte-identical all 24 files; 8/8 paired runs negative, median -0.359G (-1.08%) vs base; batched [4][65] column increments flushed in update_best before decay; pending flush + row-boundary reference test updated)
R42 ACCEPTED adv=1342280 ctl=384725 kodak=1514643 instr=32.590G (v15 byte-identical all 24 files; 8/8 paired runs negative, median -0.343G (-1.04%) vs R41; [4][128] mirrored circular V history seeded at x=0, stale entries fenced by p<=min(x,64); updated reference test + width 1/63/64/65 scalar comparison test)
