# Round-8 batch 1 progress

Baseline at 3268f2c (v16): adv=918,087 ctl=383,886 kodak=1,514,567 instr=31.365G (median; ceiling 33.930G)
R00 ACCEPTED (prep shim v17) adv=918,087 ctl=383,886 kodak=1,514,567 instr=31.349G payloads identical, header version 17, legacy v8-v16 decode retained + frozen v16 fixture
R01 ACCEPTED adv=867,387 (-50,700; est -53,000) ctl=383,886 (0) kodak=1,514,567 (0) instr=31.508G (+0.159G vs R00; <=33.930G) separate v17 1024x2 delayed joint row directory keyed by stored H x=5..12 across lanes, query/insert at x=13,c=0 age 1..128 exact-byte verify, offer L+Hsource slot22 from x=13, column-joint drop after 3 consecutive misses; v16 directory untouched; eight_period 41170->21883, two_period 38428->15697, period_burst 28693->21031, period_switch 36622->35603, two_smooth 41203->41202
