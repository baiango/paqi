# Round-9 integrated result

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2`, branch `r3/batch2`.
All 24 benchmark files verify bit exact.

## Totals

| set | round-9 start (`d89eb56`) | final | delta |
| --- | ---: | ---: | ---: |
| round-9 adversarial 15 | 993,702 B | **587,308 B** | **−406,394 B (−40.90%)** |
| controls 5 | 384,799 B | **383,907 B** | −892 B |
| Kodak K4 | 1,514,188 B | **1,514,186 B** | −2 B |

Adversarial ratio vs PNG (864,081 B): **1.15× PNG → 0.680× PNG**.

## Speed / memory (`kodim05`)

- Instructions retired: **32.85 G** (32,845,325,124–32,848,087,134), under 33.93 G ceiling.
- Peak memory footprint: ~99.0 MB.

## Accepted items integrated

- Batch 1: R01 horizontal joint step distribution, R02 vertical joint step distribution,
  R03 endpoint burst posterior, R05 prefix escape calibration, R07 rolling burst recovery.
- Batch 2: R11 rotated gradient and column offset tables, R13 short unique phase probe,
  R16 permutation exclusion prior, R17 three-bit phase suffix, R18 pause-tolerant gradient
  alignment, R19 lane-specific nonzero successor, R20 partial phase votes for band changes.
- Batch 3: R21 previous-row aligned tile gradients, R22 multiscale seam map,
  R23 boundary tint extrapolation, R24 nested-block modular escape, R25 phase carry over
  damaged key, R26 tile-edge consensus, R29 column correction from clean repeats.
- Batch 5: R41/R43/R44/R46–R50 output-identical performance items.
- Batch 4: R00 v18 shim only; its semantic models (phase dictionary/diagonal continuation)
  overlap batch 2 R11 / batch 3 R21 on the same structures and its branch remains standalone.

Single unconditional encode path preserved; legacy v8–v17 decode fixtures pass,
`cargo test --release` green.

## Cumulative persistent image benchmark (script-only, 140 images)

Runner: `python3 /Users/arin/work/paq-image/scripts/image_benchmark.py` with the final
accepted binary copied to `/Users/arin/work/paq-image/target/release/paqi`.

```
Per round:
  round1: n=15 paqi=  1042052 png=  1345769 ratio=0.77
  round2: n=20 paqi=   450249 png=   675601 ratio=0.67
  round3: n=15 paqi=   318812 png=   366838 ratio=0.87
  round4: n=15 paqi=   165259 png=   258753 ratio=0.64
  round5: n=15 paqi=   151014 png=   175612 ratio=0.86
  round6: n=15 paqi=   411604 png=   683823 ratio=0.60
  round7: n=15 paqi=   905874 png=  1065062 ratio=0.85
  round8: n=15 paqi=   444867 png=   731835 ratio=0.61
  round9: n=15 paqi=   587308 png=   864081 ratio=0.68

Per role:
  adversarial: n=135 paqi=  4093132 png=  5657171 ratio=0.72
  control: n= 5 paqi=   383907 png=   510203 ratio=0.75

TOTAL: n=140 paqi=4477039 png=6167374 ratio=0.73
```
