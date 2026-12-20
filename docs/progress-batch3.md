# Batch 3 progress (round 7)

Base `8a43eb2` (isolated worktree). Baselines (verified): adversarial 15 =
1,342,280 B, controls 5 = 384,725 B, Kodak K4 = 1,514,643 B, kodim05 encode
~33.30G instructions (ceiling 33,930,094,955), peak RSS ~95.1 MB.

R21 ACCEPTED adv=1087261 ctl=384732 kodak=1514643 instr=33.42G
R22 REVERTED adv=1084896 ctl=384786 kodak=1514653 instr=n/a (alternative to R21; stacked trial delta -2,365 vs half-estimate -76,500; ctl 384732->384786 (+54), kodak 1514643->1514653 (+10) -> revert)
R23 REVERTED adv=1084869 ctl=384732 kodak=1514643 instr=n/a (alternative to R21; stacked trial delta -392 vs half-estimate -69,500; controls/Kodak unchanged -> revert)
R24 ACCEPTED adv=1085014 ctl=384725 kodak=1514643 instr=33.55G (adaptive 2x6 CounterTable limit31 correctness counters replace fixed 1280; delta -2,247 vs R21 (90% of half-estimate, near physical max); controls/Kodak exact)
R25 ACCEPTED adv=1077946 ctl=384725 kodak=1514643 instr=33.58G (previous-row 31/32 low-six agreements + varying high bits carry; two fresh distinct raw successes in new row arm early, first miss reverts to 8 observations; delta -7,068 vs estimate -3,900; controls/Kodak exact)
