# Batch 3 progress (round 4)

Base `3eaaaf0` (batch 2 on `7f71f9b`), branch `r3/batch2`. Baselines:
adversarial 15 = 639,950 B, controls 5 = 385,861 B, Kodak K4 = 1,515,904 B,
kodim05 encode = 33.925 G instructions (ceiling 33.930 G).

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R21 within-row multi-period candidate revalidation | 639,950 | 499,734 | -140,216 | accepted: row prefix errors folded into fast/slow scores, exact-prefix + R19-margin re-rank at x=16..240; multi_period 130,982->21,344, period_switch 46,311->16,862, block_shear -316, cluster_jitter -448, block_permute -365; controls/Kodak exact; 33.70G |
