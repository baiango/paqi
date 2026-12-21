# Round-8 batch3 progress (R21-R30)

Base 3268f2c: adv=918,087 ctl=383,886 kodak=1,514,567 instr=31.333G

- R21 ACCEPTED adv=770,618 ctl=383,873 kodak=1,514,567 instr=31.397G (v17 shim + frozen v16 fixture; #11 194,561->67,457, #13 41,203->24,926)
- R22 REVERTED adv=768,033 (trial -2,585 vs parent) ctl=383,758 kodak=1,514,589 (+22 vs base) instr=31.4G (below half-estimate -9,500; C/K gate fails; R21 lanes already near-free)
- R23 REVERTED adv=769,377 (trial -1,241 vs parent) ctl=383,870 kodak=1,514,567 instr=~31.4G (below half-estimate -3,250; set_pooled(pred,c) for certified R21 in slot 27)
- R24 ACCEPTED adv=741,343 ctl=383,805 kodak=1,514,561 instr=31.615G (two-row raw gradient in slot 26, both lanes, set() unpooled, last-trial exact guard; #12 103,916->93,240; -29,275 vs parent)
- R25 ACCEPTED adv=735,022 ctl=383,649 kodak=1,514,561 instr=31.823G (T-error hist -1/0/+1/other per lane, half-stretch Laplace prefix bias capped 1024; -6,321 vs parent)
- R26 ACCEPTED adv=730,742 ctl=383,649 kodak=1,514,561 instr=31.852G (c0 suffix bias 768 from confirmed G-step residue mod4 + T_R geometry; -4,280 vs parent; causal guards: 128-step persistence, last step nonzero, reset suffix history, bit7 consistency)
- R27 ACCEPTED adv=727,056 ctl=383,626 kodak=1,514,561 instr=31.979G (per-lane/parity raw H mod4 run>=16 nonzero residue, 896 suffix bias bits6/7 at c1/c2; combined r8 bias clipped 1536; -3,686 vs parent)
- R28 ACCEPTED adv=713,395 ctl=383,625 kodak=1,514,554 instr=32.026G (per-column/lane last-64 raw V ring, top-4 leaders/counts recomputed every 16 samples; slot 26 offers U_raw+leader0-pc_cur when cover>=62, top4-membership hits>=12/32, MED<=4/32, pooled by lane; -13,661 vs parent; #9 61,405->56,482)
- R29 ACCEPTED adv=698,500 ctl=383,623 kodak=1,514,514 instr=32.050G (R28 histogram pre-eligibility top-4 mass>=63/64 & MED<=6/32; four translated modes summed by prefix/bit half-stretch bias cap 1152; #6 51,241->44,163; -14,895 vs parent)
- R30 ACCEPTED adv=682,199 ctl=383,249 kodak=1,514,319 instr=32.151G (per-lane raw H in {0,1} run>=12; two equally weighted S_L/S_L+1 translated candidates; +-768 bias when surviving prefix candidates agree; MED<=6/16 checked at run arming, cleared on outlier; -16,301 vs parent)
