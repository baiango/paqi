# Round-9 batch3 progress (R21-R30)

Base d89eb56: adv=993702 ctl=384799 kodak=1514188 instr=32.789G

- R21 ACCEPTED adv=773316 ctl=384799 kodak=1514188 instr=32.927G (v18 shim + frozen v17 fixture; own local alignment from row-0 circular G H&7 length-8 keys in two-way 4096-slot table, x=9 unique match, double-buffered P/C aligned gradient prediction L+P[t]+C[x], per t&3/lane 32-trial exact-vs-MED vote +-1280 before clamp; -220386 adv, controls/Kodak exact)
- R22 ACCEPTED adv=759739 ctl=384799 kodak=1514188 instr=32.919G (R21 per-t + folded t mod 4/8/16/32 rolling 32-trial miss masks, p=(e+1)/(n+2) with n>=32 warmup, scale chosen by prior 64-trial Q8 squared-error sum, +-1536 below 1/32 / +-640 below 1/4 added before clamp while candidate prefix matches, trained every trial; -13577 adv, controls/Kodak exact)
- R23 ACCEPTED adv=704449 ctl=384799 kodak=1514188 instr=32.692G (R21 C kept as "last" learned value at x%4==0 when source xprev%4==0 instead of zeroing: R21+R22 state becomes 706980 (-52759 vs d605060); R23 two-row corrected-H extrapolation 2P1-P2+C[x]+L on consecutive stamped aligned rows, slope nonzero/zero split with t&7/lane/class 16-trial E-vs-P1 masks, >=14 hits and +3 over P1, +-1280 before clamp: 706980->704449 = -2531 marginal; controls/Kodak exact)
