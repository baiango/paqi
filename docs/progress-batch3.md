# Batch 3 progress (round 6)

Base `3eed60a`. Baselines (verified): adversarial 15 = 995,659 B, controls 5 =
385,194 B, Kodak K4 = 1,515,065 B, kodim05 encode median 33.510 G instructions
(three runs 33.5099/33.5130/33.5073 G; ceiling 33,930,094,955), peak RSS
93,716,480 B, peak footprint 92,864,944 B.

Common v15 shim committed (`VERSION=15`, v15 header clause, model
`CURRENT_FORMAT_VERSION=15`, updated current-version assertions and unknown
version test to 16). Payload semantics unchanged: adv=995,659, ctl=385,194,
K4=1,515,065; instructions ~33.565 G (run under parallel load; bytes exact).

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R21 learn diagonal sign per column (slot 28) | 995,659 | 903,577 | -92,082 | ACCEPTED: two_smooth_one_hf 93,401->49,920 (-43,481), diag_dual_blocks 97,801->49,201 (-48,600), col_four_period -1; controls 385,194->385,154 (-40), Kodak 1,515,065->1,515,064 (-1); instr median 33.690G (33.724/33.685/33.690); 24/24 bit exact, legacy v14 cross-decode ok; unit test r21_diagonal_mask_selection_and_bounds |
| R22 shared row DC across diagonal signs (slot 28, replaces R21) | 903,577 | 896,079 | -7,498 | REVERTED: bytes better on all sets (adv 995,659->896,079 base, -7,498 vs R21; 385,194->385,068; 1,515,065->1,514,997) but speed over ceiling: instr median 34.055G (34.05-34.36G across variants; ceiling 33.930G), ~+0.5G from two ring/hist pushes per byte + dirty 256-bin rebuilds; RSS ~93.8MB |
| R24 local cyclic tile search (slot 28 fallback after R21) | 903,577 | 889,909 | -13,668 | ACCEPTED: tiled_shear_mix 17,980->8,435 (-9,545), shear_tile_lut 12,703->8,613 (-4,090), impulse_checker_phase -33, col_four_period -1; controls 385,154->385,122 (-32), Kodak 1,515,064->1,515,060 (-4); instr median 33.832G (33.835/33.827/33.832; relative-to-base interleaved delta ~+0.15G); 24/24 exact, v14 cross-decode ok; span rotation both signs/partial-span unit test; 64-column spans, 7/8 first-8 + 7/8 whole span, abstain<8, all-zero span guard |
| R27 prefix repair at local boundaries (slot 28, on R24) | 889,909 | 889,483 | -426 | REVERTED: tiled_shear_mix 8,435->8,218 (-217), shear_tile_lut 8,613->8,390 (-223), impulse_checker_phase +14; controls 385,122->385,143 (+21), Kodak 1,515,060->1,515,062 (+2); gate -5,000 missed and C/K regress; instr median 33.686G |
| R29 column-local shifted Up (slot 28, merged with R21 H ranking) | 889,909 | 879,943 | -9,966 | ACCEPTED: col_four_period 26,738->22,559 (-4,179), lut_cycle_constraint 22,218->16,538 (-5,680), col_shift_shear -106, col_cluster_wide -1; controls 385,122->385,083 (-39), Kodak 1,515,060->1,515,059 (-1); instr median 33.878G (33.886/33.852/33.878; ceiling 33.930G); 24/24 exact, v14 cross-decode; R29 border/tie unit test; four-lane H-/H+/V-/V+ masks ranked hits, ties H-,H+,V-,V+ |
