# Batch 3 progress (round 5)

Base `fd385dc`. Baselines: adversarial 15 = 1,231,943 B, controls 5 =
385,395 B, Kodak K4 = 1,515,581 B, kodim05 encode 33.83 G instructions
(ceiling 33,930,094,955).

Common v14 shim (`VERSION=14`, `<26,34,63>` v14 dispatch, v8–v13 frozen,
v13 fixture): adv=1,231,981 (+38), ctl=385,407 (+12), K4=1,515,603 (+22)
from mixer input-width initialisation; instr=34.10–34.13 G (rebuilt local
binary; baseline binary measured 34.00 G here).

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R21 certified wrapping vertical extrapolation (slot 32) | 1,231,981 | 1,221,401 | -10,580 | ACCEPTED: match_domain_trap 21,077->10,500 (-50.2%); ctl 385,407 (=), K4 1,515,603 (=); instr 34.27-34.29G; exhaustive wrap + cert gate tests pass |
| R27 exact-G raw-B mapping for channel 2 (slot 33) | 1,221,401 | 1,221,402 | +1 | REVERTED: adversarial +1, indep_hf_mixed unchanged 182,899 B (raw column-DC fields cannot match local raw neighbours 12/16); controls 385,407 (=), Kodak 1,515,296 (-307); instr 34.25-34.27G |
| R28 vertical first-difference context 24 | 1,221,401 | 1,216,057 | -5,344 | ACCEPTED: exceeds estimate; colbase_vshift3 72,962->70,772 (-3.0%), col_row_lut -1,751, diag_periodic_2d -508, indep_hf_mixed -623, two_axis_rows -84, col_drift_down -21, col_cluster_outliers -7; controls 385,407->385,322 (-85), Kodak 1,515,603->1,515,174 (-429); instr 34.32-34.34G |
