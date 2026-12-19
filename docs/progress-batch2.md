# Batch 2 progress (round 4, impl #2)

Base `d2cbefd` (batch 1 on `7f71f9b`). Baselines: adv 1,097,671 B,
controls 385,879 B, Kodak 1,515,905 B, kodim05 encode 33.88 G instructions
(ceiling 33.930 G).

| item | before adv | after adv | delta | status |
| --- | ---: | ---: | ---: | --- |
| R11 always-on causal shifted-row reference search | 1,097,671 | 738,670 | -359,001 | accepted |
