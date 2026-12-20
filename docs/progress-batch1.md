# Round-6 batch 1 progress

Baseline at 3eed60a: adv=995659 ctl=385194 kodak=1515065 instr~33.56G (local build; ceiling 33.930G)
R00 ACCEPTED (prep shim v15) adv=995659 ctl=385194 kodak=1515065 instr=33.56G payload-identical; header version 15, legacy v8-v14 retained
R01 ACCEPTED adv=774142 ctl=385088 kodak=1514848 instr=33.60G vertical raw reconstruction slot26 SourceCert(16,>=14,>=med+4); col_cluster 125967->64619, col_shift 124145->64500, col_phase 133107->65701, mixed_axis 88584->57970
R02 ACCEPTED adv=631862 ctl=384933 kodak=1514712 instr=33.69G horizontal raw slopes slot27 (two equal slopes x>=3 + SourceCert); two_smooth 93389->44147, diag_dual 97777->44523, impulse_checker 12135->10807, mixed_axis 57970->38409, col_row 49783->31402
R03 REVERTED adv=631862 ctl=384933 kodak=1514712 instr=-- incremental over R01+R02 only -1706 adv (mixed_axis 38409->37702, col_row 31402->30808) < half estimate -13500; controls -48/kodak -20 but gate fail
R04 REVERTED adv=631862 ctl=384933 kodak=1514712 instr=-- portfolio slot26 on top of R02: adv 628195 (-3667 < half estimate -77500), ctl -111, kodak +84 regression; standalone replacement of R01+R02: adv 629909 (-1953), k +298; R01+R02 measured dominant
R05 REVERTED adv=631862 ctl=384933 kodak=1514712 instr=-- replacing R02 slot27 with 3-slope majority vote +13/16 mask: adv 632024 (+162 regression; impulse_checker 10807->10170, two_smooth 44147->44414), ctl -852, kodak +13; R02 dominant
R06 REVERTED adv=631862 ctl=384933 kodak=1514712 instr=-- replacing R02 slot27 with B-R gap ramp: adv 729970 (+98108), ctl 385088/kodak 1514848 (equal R01-only); R02 dominant
R07 REVERTED adv=631862 ctl=384933 kodak=1514712 instr=-- raw-left run gate in slot26 over R01: adv 630788 (-1074 < half estimate -8000), ctl -13, kodak -563; mostly redundant with R02 slot27
R08 REVERTED adv=631862 ctl=384933 kodak=1514712 instr=-- modular gradient in slot26 over R01: adv 627843 (-4019 < half estimate -33500), ctl -51, kodak +1 regression
R09 REVERTED adv=631862 ctl=384933 kodak=1514712 instr=-- per-column cert slot26 over R01: adv 631861 (-1 < half estimate -43500), ctl -14, kodak -542; R01 already covers
R10 ACCEPTED adv=629867 ctl=384895 kodak=1514649 instr=33.25G slot26 pooled confidence idx bitpos*256+16*c+(pred>>4) via conf_lo/set_pooled, sign+rescue preserved; includes output-identical bitpos/prefix hoist in predict live loops
