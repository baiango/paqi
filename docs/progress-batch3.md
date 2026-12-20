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
