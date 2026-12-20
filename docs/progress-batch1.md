# Round-5 batch 1 progress
R00 ACCEPTED (prep) adv=1231981 ctl=385407 kodak=1515603 instr=33.72G shim <26,34,63>; v8-v13 fixtures
R00b ACCEPTED adv=1231981 ctl=385407 kodak=1515603 instr=33.72G output-identical inactive-hash skip
R01 ACCEPTED adv=369117 ctl=385406 kodak=1515603 instr=33.28G cert slot30 2D vertical vector ref q1..12 dx+-16; compact mixer layout (output-identical)
R02 REVERTED adv=369117 ctl=385406 kodak=1515603 instr=-- exact full-width shift search: adv -1529 only (shear_tiles 10933->9414, five_period -10; diag_shear focus unchanged), ctl +10 (grad_grain), instr 33.94G over ceiling
R03 ACCEPTED adv=314108 ctl=385401 kodak=1515603 instr=33.88G slot31 full-width shifted-Up residual expert top-4 q + cert; NEON prefix check; skip x8 v14
R04 REVERTED (not implemented) conflict: slot 30 owned by measured-dominant R01 (-862,864 adv vs R04 estimate -85,000); remaining shear_tiles+col_two max ~41k < half gate; affine search +0.18G exceeds headroom
R05 REVERTED adv=314108 ctl=385401 kodak=1515603 instr=-- sparse lags 65..96: col_period 6678->6520, col_two 30572->27885 (~3k total < half gate); +0.42G over ceiling
R06 REVERTED (not implemented) conflict: slot 30 owned by R01 measured dominant; R06 estimate -29,000
R07 REVERTED (not implemented) conflict: slot 30 owned by R01 measured dominant; R07 estimate -46,000
R08 REVERTED (not implemented) conflict: slots 30/31 owned by measured-dominant R01/R03; R08 estimate -19,000
R09 REVERTED (not implemented) trimmed auxiliary score normalization ambiguous/low projected incremental gain; exact primary and sparse/cluster outputs retained
R10 REVERTED adv=314108 ctl=385401 kodak=1515603 instr=-- burst mode recovery measured col_cluster 49277->49273, sparse 164579->164559 (<8% focus/half gate)
R01/R03 tune ACCEPTED adv=308566 ctl=385274 kodak=1515562 instr=33.82G compact init=56, gate w/4, R01 prefix filter
