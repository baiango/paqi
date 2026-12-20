# Round-6 batch 5 progress (output-identical instruction savings)

Base `3eed60a`. Baselines: adversarial 15 = 995,659 B, controls 5 = 385,194 B,
Kodak K4 = 1,515,065 B. Ceiling 33,930,094,955 instructions on kodim05
(encode-only, `/usr/bin/time -l`); base binary measured ~33.53-33.83 G under
parallel load, paired medians below compare candidate and saved base binary
interleaved.

R41 ACCEPTED adv=995659 ctl=385194 kodak=1515065 instr=32.718G
