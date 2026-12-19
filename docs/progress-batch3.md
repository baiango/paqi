# Batch 3 progress

Baselines at `b559ffa`: T15 1,672,815 B, T15_NONE 758,015 B, K4 1,526,676 B.

| item | status | T15 | T15_NONE | K4 | note |
|---|---|---|---|---|---|
| R21 | ACCEPTED | 1672815 | 758015 | 1526676 | byte-identical perf change (skip zero mixer inputs) |
| R22 | REVERTED | 1675635 | 760269 | 1528861 | 16-way match×indirect gates fragment training |
| R23 | REVERTED | 1679915 | 765047 | 1527742 | slower low-bit learning loses more than it gains |
| R24 | REVERTED | 1684966 | 766463 | 1530278 | halved chroma rate loses on all totals |
| R25 | REVERTED | 1672926 | 758096 | 1525694 | context clamp: +81 raw (needs −3,000) |
| R26 | REVERTED | 1678396 | 755510 | 1546450 | APM: −2,505 raw but Kodak +19,774 |
| R27 | REVERTED | 1667477 | 750805 | 1533923 | second mixer: −7,210 raw, Kodak +7,247, ~+30–50% user time |
| R28 | REVERTED | 1673004 | 758153 | 1526736 | nonuniform init: +138 raw, +60 Kodak |
| R29 | REVERTED | 1693010 | 772853 | 1547350 | dedup loses 14,838 raw (duplicate confidences carry signal) |
| R30 | REVERTED | 1670827 | 761696 | 1526115 | channel conf: −1,988 default but +3,681 raw |

Final accepted state = baselines: T15 1,672,815 / T15_NONE 758,015 / K4 1,526,676.
