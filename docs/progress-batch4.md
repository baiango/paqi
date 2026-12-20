# Round-8 batch 4 progress (R31–R40)

Base `3268f2c` (v16). Baselines: adversarial 15 = 918,087 B, controls 5 = 383,886 B,
Kodak K4 = 1,514,567 B, kodim05 encode = 31.318G instructions (ceiling 33.930G).
V17 shim introduced with R32 (frozen v16 fixture added).

R32 ACCEPTED adv=791708 ctl=383886 kodak=1514567 instr=31.550G (delta adv -126379; estimate -15300; ctl 0, Kodak 0; RSS 96.75MB)
R31 ACCEPTED adv=730142 ctl=383870 kodak=1514467 instr=31.832G (delta adv -61566 vs R32; estimate -10400; ctl -16, Kodak -100; RSS 96.81MB)
