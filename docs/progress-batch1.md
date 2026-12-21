# Round-9 batch 1 progress

Baseline d89eb56 (v17): adv=993,702 ctl=384,799 kodak=1,514,188 instr=~32.80G (median; ceiling 33.930G)
R01 ACCEPTED adv=927,886 (-65,816; est -51,800) ctl=384,799 (0) kodak=1,514,188 (0) instr=32.84G (+~0.04G; <=33.930G) v18 format shim + frozen v17 fixture; horizontal bounded raw-step joint distribution (64-pixel all-lane ring, >=14 distinct, triangular A, conditional uniform G/D, 63:1 mixer blend); four horizontal schedule files each -16.3..16.6kB; vertical #3 untouched (R02 parent)
R02 ACCEPTED adv=908,811 (-19,075 vs R01; est -15,200) ctl=384,799 (0) kodak=1,514,188 (0) instr=32.87G (+~0.03G; <=33.930G) vertical bounded raw-step joint distribution (128-pixel pooled ring across x, y=0 border excluded, U neighbors, equal average with H before 63:1 blend); column_period 117781->98706
R03 ACCEPTED adv=908,055 (-756 vs R02; est -620) ctl=384,799 (0) kodak=1,514,188 (0) instr=32.83G (<=33.930G) endpoint-burst posterior (per-pixel all-raw-step {0,15} flag, previous two true mixes 7/8 endpoint triples + 1/8 uniform, enumeration filtered by decoded A/G, reset at x=0, update after D); period_switch_plus_outliers 98629->97873
