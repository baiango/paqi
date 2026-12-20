# Round-8 batch 5 progress (instruction savings + narrow evidence)

Base `3268f2c`. Baselines: adversarial 15 = 918,087 B, controls 5 = 383,886 B,
Kodak K4 = 1,514,567 B. Instruction ceiling 33,930,094,955 on kodim05
(encode-only, `/usr/bin/time -l`). Base measured encode-only 31.328G (median
instruction runs reported below).

R41 ACCEPTED adv=918087 ctl=383886 kodak=1514567 instr=30.823G (all 24 files byte-identical to base v16; median of 3 30.823G vs base 31.328G, -0.505G / -1.61%; 64-row circular H history per column-lane capped at 32768 blocks, row 0 seeded, split reversed slices vectorized by LLVM; max RSS 96.9MB / footprint 96.0MB)
R42 REVERTED adv=918087 ctl=383886 kodak=1514567 instr=31.243G (tested alone on base as alternative to R41: all 24 byte-identical, median 31.243G vs base 31.328G = -0.085G / -0.27%; R41 saved -0.505G and owns the same row-score loop, so R41 retained)
R43 ACCEPTED adv=918087 ctl=383886 kodak=1514567 instr=30.384G (all 24 files byte-identical to base v16; median of 3 30.384G vs R41 30.823G = -0.439G / -1.42%; dense active-only counter storage indexed by active ordinal, active hashes packed once per byte, direct contexts retain original slot ids; max RSS 96.9MB / footprint 96.0MB)
R44 REVERTED adv=918087 ctl=383886 kodak=1514567 instr=31.304G (tested alone on common parent R41 after restoring p_premasked body; all 24 byte-identical, median 31.304G vs R41 30.823G = +0.481G / +1.56%; saving counter words adds stores/reads and register pressure; R43 dense counters retained instead)
R45 REVERTED adv=918087 ctl=383886 kodak=1514567 instr=30.415G (tested alone on R43; all 24 byte-identical, median 30.415G vs R43 30.384G = +0.031G / +0.10%; compiler already merges dot loops and unconditional bias add slightly worsens codegen)
R46 REVERTED adv=918087 ctl=383886 kodak=1514567 instr=34.228G (tested alone on R43; all 24 byte-identical, median 34.228G vs R43 30.384G = +3.844G / +12.65%; chunked update defeats existing LLVM auto-vectorization of the simple zip loop)
R47 ACCEPTED adv=918087 ctl=383886 kodak=1514567 instr=30.221G (all 24 files byte-identical to base v16; median of 3 30.221G vs R43 30.384G = -0.163G / -0.54%; invalid experts cleared during live-list construction, permanent spatial slots 0..13/16 never cleared, pred_experts=false clears previous live list once)
R48 ACCEPTED adv=918087 ctl=383886 kodak=1514567 instr=30.211G (all 24 files byte-identical to base v16; 6-run median 30.211G vs R47 30.223G = -0.012G / -0.04%; initial 3-run median 30.204G vs 30.221G = -0.018G; precomputed rec_coord per row offset and maintained rec_row eliminates per-byte division/remainder; new width/channel/planar coordinate test)
