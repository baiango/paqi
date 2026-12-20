# Round-7 integrated result

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2`, branch `r3/batch2`.
All 24 benchmark files verify bit exact.

## Totals

| set | round-7 start (`8a43eb2`) | final | delta |
| --- | ---: | ---: | ---: |
| round-7 adversarial 15 | 1,342,280 B | **917,724 B** | **−424,556 B (−31.63%)** |
| controls 5 | 384,725 B | **383,886 B** | −839 B |
| Kodak K4 | 1,514,643 B | **1,514,567 B** | −76 B |

Adversarial ratio vs PNG (1,065,062 B): **1.26× PNG → 0.862× PNG**.

## Speed / memory (`kodim05`)

- Instructions retired: **31.34 G** (31,337,539,109–31,343,398,472), well under
  33.93 G ceiling (−5.9% vs round-start ~33.29 G).
- Peak memory footprint: ~95.9 MB.

## Accepted items integrated

- Batch 1: R01 early joint row nomination, R03 normalized row fingerprint directory,
  R08 strong-row lag promotion.
- Batch 2: R11 persistent local column partner, R13/R14 raw R/B reconstruction,
  R15 reliable suffix prediction.
- Batch 3: R21 raw low-bit evidence through the lift, R24 adaptive reliability counters,
  R25 row confidence transfer, R28 wrapped smooth-channel slopes.
- Batch 4: R31 repeated segment gradient dictionary, R33 start after two differences,
  R34 reuse G match for lifted channel, R35 segment identity transitions,
  R37 long same-column recurrence.
- Batch 5: R41–R47, R49, R50 (output-identical perf + short normalized-interruption bridge).

Single unconditional encode path preserved; legacy v8–v15 decode fixtures pass,
`cargo test --release` green.
