# Round-6 batch 4 progress (R31–R40)

Base `3eed60a`. Baselines: adversarial 15 = 995,659 B, controls 5 = 385,194 B,
Kodak K4 = 1,515,065 B, kodim05 encode = ~33.63 G median in this worktree
(ceiling 33.930 G).

R31 REVERTED adv=995254 ctl=385194 kodak=1515064 instr=33.527G (delta -405; gate -2800 missed; controls 0, Kodak -1)
R32 REVERTED adv=995360 ctl=385208 kodak=1515067 instr=33.518G (delta -299; gate -3650 missed; controls +14, Kodak +2 regressed)
