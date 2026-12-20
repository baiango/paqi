# Round-7 batch 4 progress (R31–R40)

Base `8a43eb2` (v15). Baselines: adversarial 15 = 1,342,280 B, controls 5 = 384,725 B,
Kodak K4 = 1,514,643 B, kodim05 encode = 33.297G instructions (ceiling 33.930G).
V16 shim introduced with R31 (frozen v15 fixture added).

R31 ACCEPTED adv=1310816 ctl=384724 kodak=1514643 instr=33.330G (delta adv -31464; estimate -43000; ctl -1, Kodak 0)
R32 SKIPPED alternative to accepted R31 (both claim slot 29; R31 measured -31464 vs R32 estimate -29000).
R33 ACCEPTED adv=1308339 ctl=384725 kodak=1514643 instr=33.376G (delta -2477 vs parent; estimate -2700; ctl +1 vs parent but equal frozen baseline, Kodak 0)
R34 ACCEPTED adv=1257132 ctl=384725 kodak=1514643 instr=33.336G (delta -51207 vs parent; estimate -25000; ctl 0, Kodak 0)
R35 ACCEPTED adv=1254611 ctl=384725 kodak=1514643 instr=33.528G (delta -2521 vs parent; estimate -4100, half -2050 met; ctl 0, Kodak 0)
R36 SKIPPED alternative to accepted R34 (R34 measured -51207 vs R36 estimate -19200; both target low-bit logit on bits 2..7).
R37 ACCEPTED adv=1235982 ctl=383989 kodak=1514588 instr=33.631G (delta -18629 vs parent; estimate -20500; ctl -736, Kodak -55; RSS 96.06MB vs 95.09MB)
