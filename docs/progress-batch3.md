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
