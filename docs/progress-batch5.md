# Round-6 batch 5 progress (output-identical instruction savings)

Base `3eed60a`. Baselines: adversarial 15 = 995,659 B, controls 5 = 385,194 B,
Kodak K4 = 1,515,065 B. Ceiling 33,930,094,955 instructions on kodim05
(encode-only, `/usr/bin/time -l`); base binary measured ~33.53-33.83 G under
parallel load, paired medians below compare candidate and saved base binary
interleaved.

R41 ACCEPTED adv=995659 ctl=385194 kodak=1515065 instr=32.718G
R42 REVERTED adv=995659 ctl=385194 kodak=1515065 instr=33.056G (standalone paired delta -0.562G vs base, but direct A/B shows R41 faster by 0.267G; byte-identical, dominated alternative)
R43 REVERTED adv=995659 ctl=385194 kodak=1515065 instr=33.854G (standalone paired delta +0.278G vs base regression; +1.059G slower than R41; packed meta shift load dependency loses; unit tests passed)
R44 REVERTED adv=995659 ctl=385194 kodak=1515065 instr=32.861G (R41 parent; no verify run since branchless masks regressed: 9-pair direct A/B median +0.086G vs R41, unit stream-equivalence tests passed; compiler selects already optimal)
R45 ACCEPTED adv=995659 ctl=385194 kodak=1515065 instr=32.929G (v14 byte-identical all 24 files; paired A/B vs R41 median -0.044G, all 5 pairs negative; fused v30/v31 vertical residual row loop, widths 15/16/4096/4097 unit test)
R46 ACCEPTED adv=995659 ctl=385194 kodak=1515065 instr=32.674G (v14 byte-identical all 24 files; paired A/B vs R45 median -0.071G, 11/11 fresh pairs negative; precomputed rescue hash factor, old wrapper kept + exhaustive unit test)
R47 ACCEPTED adv=995659 ctl=385194 kodak=1515065 instr=32.738G (v14 byte-identical all 24 files; paired A/B vs R46 median -0.174G, 5/5 pairs negative; single live predictor list/clear loop, n_base_live removed, alternating 30-32 input unit test)
R48 REVERTED adv=995659 ctl=385194 kodak=1515065 instr=32.515G (no confirmed gain: 28 interleaved pairs vs R47 split 14/14 sign, median ~0; unit tests for v13 planar/v14 narrow rows passed; compiler/layout noise dominates tiny theoretical saving)
R49 ACCEPTED adv=995659 ctl=385194 kodak=1515065 instr=32.667G (v14 byte-identical all 24 files; paired A/B vs R47 median -0.162G, 5/5 pairs negative; hoisted actual-left/up differences; 65-row full prefix/col error reference-array unit test 1-4 channels)
R50 ACCEPTED adv=995659 ctl=385194 kodak=1515065 instr=32.480G (v14 byte-identical all 24 files; paired A/B vs R49 median -0.173G, 5/5 pairs negative; chunks_exact(4) explicit ordered update + remainder, live counts 0-34 reference unit test)
