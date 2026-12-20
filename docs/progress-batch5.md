# Round-7 batch 5 progress (instruction savings + match recovery)

Base `8a43eb2`. Baselines: adversarial 15 = 1,342,280 B, controls 5 = 384,725 B,
Kodak K4 = 1,514,643 B. Ceiling 33,930,094,955 instructions on kodim05
(encode-only, `/usr/bin/time -l`). Paired comparisons below use alternating
base/candidate runs.

R41 ACCEPTED adv=1342280 ctl=384725 kodak=1514643 instr=32.944G (v15 byte-identical all 24 files; 8/8 paired runs negative, median -0.359G (-1.08%) vs base; batched [4][65] column increments flushed in update_best before decay; pending flush + row-boundary reference test updated)
R42 ACCEPTED adv=1342280 ctl=384725 kodak=1514643 instr=32.590G (v15 byte-identical all 24 files; 8/8 paired runs negative, median -0.343G (-1.04%) vs R41; [4][128] mirrored circular V history seeded at x=0, stale entries fenced by p<=min(x,64); updated reference test + width 1/63/64/65 scalar comparison test)
R43 ACCEPTED adv=1342280 ctl=384725 kodak=1514643 instr=32.556G (v15 byte-identical all 24 files; 16-lane mirrored block chosen after an 8-lane trial regressed +0.020G 0/8 pairs; 20 pairs total 17/20 negative, median -0.044G (-0.13%) vs R42; R42 scalar loop was already LLVM auto-vectorized, manual 16-lane removes per-sample alias/preheader checks; widths 1/63/64/65 scalar-equivalence test green)
R44 ACCEPTED adv=1342280 ctl=384725 kodak=1514643 instr=32.557G (v15 byte-identical all 24 files; paired vs R43 median -0.004G (-0.014%), 17/26 pairs negative across two runs; pred*9*0x9E37_79B1 cached in PredExpert::set/set_pooled and bitpos term hoisted once per Model::predict; exhaustive 256-proposal/prefix test updated)
R45 ACCEPTED adv=1342280 ctl=384725 kodak=1514643 instr=31.395G (v15 byte-identical all 24 files; 10/10 paired runs negative, median -1.123G (-3.45%) vs R44; four-way chunks_exact(4) live-expert prediction with packed offsets + scalar remainder; new test covers all live counts 0..34 with noncontiguous valid experts)
R46 ACCEPTED adv=1342280 ctl=384725 kodak=1514643 instr=31.114G (v15 byte-identical all 24 files; 10/10 paired runs negative, median -0.345G (-1.10%) vs R45; prefix_low and shift hoisted once per Model::predict, rescue hash keeps original prefix and bitpos; exhaustive 255-prefix test updated)
R47 ACCEPTED adv=1342280 ctl=384725 kodak=1514643 instr=31.040G (v15 byte-identical all 24 files; 9/10 paired runs negative, median -0.041G (-0.13%) vs R46; v31 x=16 prefix rejects both-halves-differ candidates via u64::from_ne_bytes, keeps exact incumbent cost, skips cost>1; new incumbent-outside-shortlist test)
